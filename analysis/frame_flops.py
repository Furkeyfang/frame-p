"""FRAME on a compute axis: compute-matched comparison with every admissible reference cell.

python -m analysis.frame_flops --preds $E/preds/frame_dev --ref-preds $E/preds/v3 --split $E/data/v2_dev.jsonl \
    --model qwen2.5-vl-7b [--out report.md]

analysis.frame_summary compares cells at the same keep RATIO (the decode-time KV budget: FRAME also drops the earlier
layers' KV, so every method keeps ceil(N r) visual tokens per layer while decoding).  Prefill compute is a different
axis: FRAME and IVC-Prune let the first K layers see every token, FastV / SparseVLM 2, encoder-stage methods 0, and
resize also shrinks the vision tower.  Here every cell -- the admissible references of --ref-preds (analysis.official,
as in frame_summary --official), the uncompressed model and our frame* and hyb-frame* cells of --preds (hyb-: FRAME
after a resize to sqrt(r), eval/methods/__init__.py) -- sits at its relative prefill FLOPs
(analysis.flops_view.cell_flops: mean visual tokens of the uncompressed rows, the method's pruning layer, resize at its
measured kept fraction), LLM decoder only and end-to-end (vision tower + merger + LLM).  Acc@0.5 on the samples with
>= 1 target.  For each FRAME cell: the best reference whose FLOPs are <= ours (any ratio, no budget filter), paired
Δ [bootstrap 95% CI] and fixed / broken as in frame_summary; and the Pareto front over all cells.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis.aggregate import load_preds, per_sample_iou
from analysis.flops_view import CFG, TAG, VIT, cell_flops
from analysis.frame_summary import paired
from analysis.official import admissible
from eval.schema import load_samples


def cells_of(preds: dict, samples, keep, none_full: dict) -> dict:
    """(tag, r) -> (correct by bench_id, kept visual tokens / uncompressed visual tokens on the same samples or None).
    The denominator is the uncompressed cell's count: a resize row's own n_visual_tokens_full is already resized."""
    out = {}
    for tag, by_r in preds.items():
        if not keep(tag):
            continue
        for r, pm in by_r.items():
            c = {bid: float(per_sample_iou(p, samples[bid])[0] >= 0.5)
                 for bid, p in pm.items() if bid in samples and not samples[bid].is_no_target}
            k = [(p["n_visual_tokens_kept"], none_full[bid]) for bid, p in pm.items()
                 if p.get("n_visual_tokens_kept") and bid in none_full]
            out[(tag, r)] = (c, sum(x for x, _ in k) / sum(y for _, y in k) if k else None)
    return out


def front(pts):
    """Pareto front of (flops, acc, label) points: lowest compute first, each point beats every cheaper one."""
    out, best = [], -1.0
    for p in sorted(pts, key=lambda p: (round(p[0], 6), -p[1])):
        if p[1] > best:
            out.append(p)
            best = p[1]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--ref-preds", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cfg, vit = CFG[a.model], VIT[a.model]
    samples = {s.bench_id: s for s in load_samples(a.split)}
    ref_preds = load_preds(Path(a.ref_preds or a.preds), a.model)
    none_full = {bid: p["n_visual_tokens_full"] for bid, p in ref_preds.get("none", {}).get(1.0, {}).items()
                 if p.get("n_visual_tokens_full")}
    if not none_full:
        raise SystemExit("no uncompressed cell (none/retain1.jsonl with n_visual_tokens_full) under --ref-preds")
    n_vis = float(np.mean(list(none_full.values())))
    ours = cells_of(load_preds(Path(a.preds), a.model), samples, lambda t: t.startswith(("frame", "hyb-frame")), none_full)
    refs = cells_of(ref_preds, samples, lambda t: t == "none" or (admissible(t, a.model) and not t.startswith("frame")),
                    none_full)
    base = refs.pop(("none", 1.0))
    rows = []                                    # (fl_llm, fl_e2e, acc, tag, r, correct, ours?)
    for src, is_ours in ((refs, False), (ours, True)):
        for (tag, r), (c, eff) in src.items():
            if not c:
                continue
            b = TAG.match(tag)["base"]
            try:
                fl, fe = cell_flops(b, r, n_vis, cfg, eff_ratio=eff), cell_flops(b, r, n_vis, cfg, vit, eff)
            except Exception as e:               # a tag the FLOPs model does not know: say so, never drop silently
                print(f"skipped {tag} r={r:g}: {type(e).__name__}: {e}")
                continue
            rows.append((fl, fe, float(np.mean(list(c.values()))), tag, r, c, is_ours))
    acc0 = float(np.mean(list(base[0].values())))
    lines = [f"# FRAME on the compute axis -- {a.model}", "",
             f"Split {a.split}; ours from {a.preds}, references from {a.ref_preds or a.preds} (admissible cells).  "
             f"Mean visual tokens (uncompressed) {n_vis:.0f}.  Uncompressed Acc@0.5 {acc0:.3f} (n = {len(base[0])}, "
             f"rel FLOPs 1.0).  rel FLOPs = prefill FLOPs / uncompressed; LLM = decoder only, e2e = vision tower + "
             f"merger + decoder.", ""]
    for key, name in ((0, "LLM"), (1, "e2e")):
        lines += [f"## Compute-matched ({name} FLOPs): best reference with FLOPs <= ours", "",
                  f"| FRAME cell | ratio | rel FLOPs | Acc | best ref at <= FLOPs | its ratio | its FLOPs | its Acc | "
                  f"Δ [95% CI] | f/b | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for o in sorted((x for x in rows if x[6]), key=lambda x: (x[3], -x[4])):
            cand = [x for x in rows if not x[6] and x[key] <= o[key] + 1e-9]
            if not cand:
                lines.append(f"| {o[3]} | {o[4]:.3g} | {o[key]:.3f} | {o[2]:.3f} | (none cheaper) | | | | | | |")
                continue
            r = max(cand, key=lambda x: x[2])
            p = paired(o[5], r[5])
            v = "ahead" if p["lo"] > 0 else ("tie" if p["hi"] >= 0 else "behind")
            lines.append(f"| {o[3]} | {o[4]:.3g} | {o[key]:.3f} | {o[2]:.3f} | {r[3]} | {r[4]:.3g} | {r[key]:.3f} | "
                         f"{r[2]:.3f} | {p['d']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | {p['fixed']}/{p['broken']} | {v} |")
        fr = front([(x[key], x[2], f"{'**' + x[3] + '**' if x[6] else x[3]}", x[4]) for x in rows] + [(1.0, acc0, "none", 1.0)])
        lines += ["", f"Pareto front ({name} FLOPs; ours in bold):", "", "| rel FLOPs | Acc | cell | ratio |",
                  "|---|---|---|---|"] + [f"| {f:.3f} | {ac:.3f} | {t} | {r:.3g} |" for f, ac, t, r in fr] + [""]
    lines += ["## All cells", "", "| cell | ratio | rel FLOPs (LLM) | rel FLOPs (e2e) | n | Acc |", "|---|---|---|---|---|---|"]
    for x in sorted(rows, key=lambda x: (x[0], -x[2])):
        lines.append(f"| {'**' + x[3] + '**' if x[6] else x[3]} | {x[4]:.3g} | {x[0]:.3f} | {x[1]:.3f} | {len(x[5])} | {x[2]:.3f} |")
    txt = "\n".join(lines)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
