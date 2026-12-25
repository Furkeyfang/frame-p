"""Our method (FRAME, eval/methods/frame.py) against the references on the same samples.

python -m analysis.frame_summary --preds $E/preds/frame_tune --split $E/data/v2_tune.jsonl --model qwen2.5-vl-7b \
    [--ref-preds $E/preds/v3] [--refs ivcprune_kpid fastv_kpid resize] [--out report.md]

Cells: every prediction directory under --preds/<model> whose name starts with "frame" (ours) and, from --ref-preds
(default --preds), the --refs tags plus "none" (uncompressed).  Score = Acc@0.5 on the samples with >= 1 target
(analysis.aggregate.per_sample_iou: the official IoU / class rule; failed rows score 0), at every ratio present.
Each FRAME cell is compared, paired on the samples both cells have, with every reference and with the best reference
at that ratio (highest Acc): Δ = mean difference with the paired bootstrap 95% CI (analysis.p6_summary.boot, 1000
resamples, seed 0), fixed / broken = reference wrong -> ours right / reference right -> ours wrong.  "best" marks a
FRAME cell whose CI against the best reference is entirely above 0.
--official (dev / main-table comparison): the references are EVERY admissible cell of --ref-preds (analysis.official:
official position setting, methods without one, baselines; never variants or diagnostics; not "none"), each with its
budget use = mean kept / mean n_keep(N) (Compressor.n_keep, ceil(N r)); "best" = the highest-Acc reference whose budget
use is <= 1.02 (resize keeps >= 1 tile + thumbnail on InternVL, so it exceeds the budget at small ratios); FRAME cells
are compared with the best and the runner-up only.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import math

import numpy as np

from analysis.aggregate import load_preds, per_sample_iou
from analysis.official import admissible
from analysis.p6_summary import boot
from eval.schema import load_samples


def correct_by_cell(root: Path, model: str, samples, keep) -> dict:
    out = {}
    for tag, by_r in load_preds(root, model).items():
        if not keep(tag):
            continue
        for r, pm in by_r.items():
            out[(tag, r)] = {bid: float(per_sample_iou(p, samples[bid])[0] >= 0.5)
                             for bid, p in pm.items() if bid in samples and not samples[bid].is_no_target}
    return out


def budget_use(root: Path, model: str, keep) -> dict:
    """(tag, r) -> mean kept visual tokens / mean ceil(N r) over the rows that record both.  N = the sample's
    uncompressed visual token count, taken from a cell that does not resize the input: a Qwen resize row records the
    RESIZED count as n_visual_tokens_full (kept == full), which would put every resize cell at budget use ~1/r."""
    # r comes from the file name (retain0.0555556: 6 significant digits, 4e-8 above 1/18), so N r overshoots an integer
    # by more than the 1e-6 of Compressor.n_keep once N > ~23, and ceil counted one token too many whenever 18 | N
    # (11-11).  Snap r to its fraction, as the plans' 10-digit decimals give n_keep the fraction.
    snap = lambda r: (lambda q: float(q) if abs(float(q) - r) < 1e-5 else r)(Fraction(r).limit_denominator(1000))  # noqa: E731
    preds = load_preds(root, model)
    n_full = {bid: p["n_visual_tokens_full"] for tag, by_r in preds.items() if not tag.startswith(("resize", "hyb", "up"))
              for pm in by_r.values() for bid, p in pm.items() if p.get("n_visual_tokens_full")}
    out = {}
    for tag, by_r in preds.items():
        if not keep(tag):
            continue
        for r, pm in by_r.items():
            k = [(p["n_visual_tokens_kept"], max(1, math.ceil(n_full[bid] * snap(r) - 1e-6)))
                 for bid, p in pm.items() if p.get("n_visual_tokens_kept") and bid in n_full]
            out[(tag, r)] = (np.mean([x for x, _ in k]) / np.mean([y for _, y in k])) if k else float("nan")
    return out


def paired(a: dict, b: dict):
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    x, y = np.array([a[i] for i in ids]), np.array([b[i] for i in ids])
    m, lo, hi = boot([x - y])
    return dict(n=len(ids), a=x.mean(), b=y.mean(), d=m, lo=lo, hi=hi, fixed=int(((x == 1) & (y == 0)).sum()),
                broken=int(((x == 0) & (y == 1)).sum()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--ref-preds", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--refs", nargs="*", default=["ivcprune_kpid", "fastv_kpid", "resize"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--official", action="store_true", help="every admissible cell of --ref-preds is a reference")
    a = ap.parse_args(argv)
    samples = {s.bench_id: s for s in load_samples(a.split)}
    ours = correct_by_cell(Path(a.preds), a.model, samples, lambda t: t.startswith(("frame", "hyb-frame")))
    if a.official:
        is_ref = lambda t: t == "none" or (admissible(t, a.model) and not t.startswith("frame"))   # noqa: E731
    else:
        is_ref = lambda t: t in set(a.refs) | {"none"}                                          # noqa: E731
    refs = correct_by_cell(Path(a.ref_preds or a.preds), a.model, samples, is_ref)
    use = budget_use(Path(a.ref_preds or a.preds), a.model, is_ref)
    ratios = sorted({r for (_, r) in ours} | {r for (t, r) in refs if t != "none"}, reverse=True)
    n_tgt = sum(1 for s in samples.values() if not s.is_no_target)
    lines = [f"# FRAME vs references -- {a.model}", "",
             f"Split {a.split} ({n_tgt} samples with a target); ours from {a.preds}, references from "
             f"{a.ref_preds or a.preds}.  Acc@0.5; Δ = paired difference [bootstrap 95% CI]; f/b = fixed / broken "
             f"against the reference.", ""]
    base = refs.get(("none", 1.0))
    if base:
        lines += [f"Uncompressed: {np.mean(list(base.values())):.3f} (n = {len(base)})", ""]
    for r in ratios:
        rc = {t: c for (t, rr), c in refs.items() if abs(rr - r) < 1e-4 and t != "none"}
        oc = {t: c for (t, rr), c in ours.items() if abs(rr - r) < 1e-4}
        if not oc and not rc:
            continue
        u = {t: next((v for (tt, rr), v in use.items() if tt == t and abs(rr - r) < 1e-4), float("nan")) for t in rc}
        inb = [t for t in rc if not (u[t] > 1.02)] if a.official else list(rc)
        ranked = sorted(inb, key=lambda t: -np.mean(list(rc[t].values())))
        best = ranked[0] if ranked else None
        cols = ranked[:2] if a.official else list(rc)
        lines += [f"## retain {r:g}", "", "| cell | n | Acc | budget use | " + " | ".join(f"Δ vs {t} | f/b" for t in cols)
                  + " | vs best |", "|---|---|---|---|" + "---|---|" * len(cols) + "---|"]
        for t in sorted(rc, key=lambda t: -np.mean(list(rc[t].values()))):
            lines.append(f"| {t} (ref) | {len(rc[t])} | {np.mean(list(rc[t].values())):.3f} | {u[t]:.2f} |"
                         + " | |" * len(cols) + (" best ref |" if t == best else (" over budget |" if t not in inb else " |")))
        for t in sorted(oc, key=lambda t: -np.mean(list(oc[t].values()))):
            row = f"| **{t}** | {len(oc[t])} | {np.mean(list(oc[t].values())):.3f} | |"
            win = ""
            for rt in cols:
                p = paired(oc[t], rc[rt])
                row += (f" {p['d']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | {p['fixed']}/{p['broken']} |" if p
                        else " n/a | |")
                if rt == best and p:
                    win = "**SOTA**" if p["lo"] > 0 else ("tie" if p["hi"] >= 0 else "below")
            lines.append(row + f" {win} |")
        lines.append("")
    txt = "\n".join(lines)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
