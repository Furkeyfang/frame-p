"""Summary of the cross-architecture position-reference test (H1-H3).

Per model (Qwen2.5-VL-7B, InternVL3.5-8B) x position policy (gather = given-<set>_kpid, reindex = given-<set>), keep-only
1/9 cells: control (GT + fill), top (GT + the top row: grid row 0 / mosaic row 0), rnd (its count-matched random
placebo), before / after (k extras before / after the target, scripts/make_seqcue_sets.py), head (InternVL: the first k
tokens), thumbtop and its placebo (InternVL).  Per cell: n, Acc@0.5, and the first box vs the GT box normalised by the
image size: dy / dx (mean signed centre shift, < 0 = up / left), |dy|, lw (mean log width ratio).  Contrasts A − B
paired on the samples of both cells, on all samples and on the matched subset (before and after not short), bootstrap
95% CI (1000 resamples, seed 0).  Dose: before / after / head lines binned by n_pre (kept tokens before the target's
first token, the target's sequence index under reindex), mean dy and Acc per bin.

    python -m analysis.seqcue_summary --roles-preds $E/preds/v2_roles --split $E/data/v2_dev.jsonl --sets $E/sets \
        --out $E/reports/xarch/seqcue.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.token_anatomy import fate
from eval.schema import load_samples, read_jsonl

CELLS = {
    "qwen2.5-vl-7b": dict(control="only_gall", top="only_gall_top", rnd="only_gall_rndgw", before="only_gall_before",
                          after="only_gall_after"),
    "internvl3.5-8b": dict(control="only_gall_ivl", top="only_gall_ivl_imgtop", rnd="only_gall_ivl_imgtop_rnd",
                           before="only_gall_ivl_before", after="only_gall_ivl_after", head="only_gall_ivl_head",
                           thumbtop="only_gall_ivl_thumbtop", thumbrnd="only_gall_ivl_thumbtop_rnd"),
}
CONTRASTS = [("before", "after"), ("before", "rnd"), ("after", "rnd"), ("head", "rnd"), ("top", "rnd"),
             ("before", "top"), ("rnd", "control"), ("thumbtop", "thumbrnd")]
RET = "retain0.111111.jsonl"


def outcomes(path: Path, S: dict):
    if not path.exists():
        return None
    out = {}
    for p in read_jsonl(path):
        s = S.get(p["bench_id"])
        if s is None or p.get("error"):
            continue
        fa, iou = fate(p, s)
        bx = (p.get("boxes") or [None])[0] if p.get("format_ok", True) else None
        W, H, g = float(s.widths[0]), float(s.heights[0]), s.answers[0]
        o = dict(right=float(fa == "right"), dy=np.nan, dx=np.nan, lw=np.nan)
        if bx is not None and len(bx) == 4 and bx[2] > bx[0] and bx[3] > bx[1]:
            o.update(dy=((bx[1] + bx[3]) - (g[1] + g[3])) / 2 / H, dx=((bx[0] + bx[2]) - (g[0] + g[2])) / 2 / W,
                     lw=float(np.log((bx[2] - bx[0]) / max(g[2] - g[0], 1e-6))))
        out[p["bench_id"]] = o
    return out or None


def lines(sets: Path, name: str):
    f = sets / f"{name}.jsonl"
    if not f.exists():
        return {}
    out = {}
    with open(f, encoding="utf-8") as fh:
        for ln in fh:
            d = json.loads(ln)
            if "_meta" not in d:
                out[d["bench_id"]] = d
    return out


def boot(v, n=1000, seed=0):
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    m = np.array([v[r.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def ci(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def nm(v):
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--roles-preds", "--split", "--sets", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    root, sets = Path(a.roles_preds), Path(a.sets)
    L = ["# Cross-architecture position-reference test (H1-H3)", "",
         "dy / dx: mean signed centre shift prediction − GT (< 0 = up / left), image-height / width units; lw = mean log "
         "width ratio prediction / GT.  'matched' = samples where neither before nor after is short (their k extras all "
         "found).  Contrasts paired, bootstrap 95% CI.", ""]
    for model, cells in CELLS.items():
        bl, al = lines(sets, cells["before"]), lines(sets, cells["after"])
        matched = {b for b in bl if bl[b]["n_short"] == 0 and al.get(b, {}).get("n_short", 1) == 0}
        for pol in ("gather", "reindex"):
            O = {k: outcomes(root / model / (f"given-{v}_kpid" if pol == "gather" else f"given-{v}") / RET, S)
                 for k, v in cells.items()}
            L += [f"## {model} — {pol}", "", f"matched samples: {len(matched)}", "",
                  "| cell | set | n | Acc | dy | dx | lw | Acc (matched) |", "|---|---|---|---|---|---|---|---|"]
            for k, v in cells.items():
                o = O[k]
                if not o:
                    L.append(f"| {k} | {v} | not available | | | | | |")
                    continue
                mm = [o[b]["right"] for b in o if b in matched]
                L.append(f"| {k} | {v} | {len(o)} | {np.mean([x['right'] for x in o.values()]):.3f} | "
                         f"{nm([x['dy'] for x in o.values()]):+.3f} | {nm([x['dx'] for x in o.values()]):+.3f} | "
                         f"{nm([x['lw'] for x in o.values()]):+.3f} | {np.mean(mm):.3f} |" if mm else
                         f"| {k} | {v} | {len(o)} | {np.mean([x['right'] for x in o.values()]):.3f} | | | | — |")
            L += ["", "| contrast | subset | n | Δ Acc [95% CI] | dy A / B | dx A / B |", "|---|---|---|---|---|---|"]
            for A, B in CONTRASTS:
                if A not in cells or B not in cells or not O[A] or not O[B]:
                    continue
                for sub, ids in (("all", None), ("matched", matched)):
                    c = sorted(set(O[A]) & set(O[B]) & (ids if ids is not None else set(O[A])))
                    if not c:
                        continue
                    d = np.array([O[A][b]["right"] - O[B][b]["right"] for b in c])
                    L.append(f"| {A} − {B} | {sub} | {len(c)} | {ci(boot(d))} | "
                             f"{nm([O[A][b]['dy'] for b in c]):+.3f} / {nm([O[B][b]['dy'] for b in c]):+.3f} | "
                             f"{nm([O[A][b]['dx'] for b in c]):+.3f} / {nm([O[B][b]['dx'] for b in c]):+.3f} |")
            pooled = []
            for k in ("before", "after", "head"):
                if k in cells and O[k]:
                    ln = lines(sets, cells[k])
                    pooled += [(ln[b]["n_pre"], O[k][b]["dy"], O[k][b]["dx"], O[k][b]["right"]) for b in O[k] if b in ln]
            if pooled:
                P = np.array(pooled, float)
                edges = np.unique(np.percentile(P[:, 0], [0, 20, 40, 60, 80, 100]))
                L += ["", "Dose (before / after / head lines pooled): kept tokens before the target (n_pre) vs the shift.", "",
                      "| n_pre bin | lines | dy | dx | Acc |", "|---|---|---|---|---|"]
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = (P[:, 0] >= lo) & ((P[:, 0] < hi) if hi < edges[-1] else (P[:, 0] <= hi))
                    if m.sum():
                        L.append(f"| {lo:.0f}–{hi:.0f} | {int(m.sum())} | {nm(P[m, 1]):+.3f} | {nm(P[m, 2]):+.3f} | {P[m, 3].mean():.3f} |")
            L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
