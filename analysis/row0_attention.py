"""A1: where does the scoring attention of FRAME put row 0 of the token grid?

Input: scripts/dump_row_maps.py --answer-prefix dumps ($E/heads/rows_ans_<model>.npz, v2_tune, the uncompressed model):
per sample the per-query-row attention over the image tokens at the dumped layers.  The last 12 rows are the answer
prefix (Qwen '```json\\n[\\n\\t{"bbox_2d": ['), its last row = the POINTER (the token about to write the first
coordinate); the rows before = the instruction rows (FRAME's -ea rows without the prefix).  Scores at layer K-1 (the
scoring layer of FRAME-P: Qwen2.5 15, Qwen3 21), each normalized over the image:
    ins = mean of the instruction rows;  ptr = the pointer row;  mix = 0.75 ptr + 0.25 ins (FRAME-P's -qd75 score).
Single-image single-box samples with a single (1, h, w) grid.  Reported per score:
  1. relative attention per token of row 0, of the last row, of column 0, of the other rows (row deciles), and of
     token 0 alone (1 = the image mean per token);
  2. along row 0, by column decile (token 0 and the last token reported apart): is it high at both ends and sparse in
     the middle?  Also on the samples whose GT box does not touch row 0;
  3. the top-B tokens of the score (B = ceil(n r), r = 1/9, 1/18, no frame -- FRAME-P with -r0): mean number of row-0
     tokens kept, share of samples keeping token 0, how the kept row-0 tokens spread (left 10% / middle 80% / right
     10% of the row; spread = max - min column / (w - 1)), and the target precision (share of top-B on the GT box).
python -m analysis.row0_attention --rows $E/heads/rows_ans_qwen2.5-vl-7b.npz --layer 15 --out a1_q25.md [--json a1.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

N_PREFIX = 12
RATIOS = (1 / 9, 1 / 18)


def load(path, layer: int):
    d = np.load(path, allow_pickle=False)
    li = list(int(x) for x in d["layers"]).index(layer)
    Lr = len(d["layers"])
    for i in range(len(d["bid"])):
        n, R = int(d["n"][i]), int(d["R"][i])
        g = tuple(int(x) for x in d["grid"][i])
        if bool(d["multi"][i]) or g[0] != 1 or g[1] * g[2] != n or R <= N_PREFIX:
            continue
        maps = d["maps"][d["offs"][i]:d["offs"][i + 1]].reshape(Lr, R, n)[li].astype(np.float64)
        yield dict(bid=str(d["bid"][i]), n=n, h=g[1], w=g[2], maps=maps,
                   gt=np.asarray(d["gt"][d["gt_offs"][i]:d["gt_offs"][i + 1]], dtype=np.int64))


def norm(v):
    s = v.sum()
    return v / s if s > 0 else v


def scores(maps):
    ins = norm(maps[:-N_PREFIX].mean(0))
    ptr = norm(maps[-1])
    return dict(ins=ins, ptr=ptr, mix=norm(0.75 * ptr + 0.25 * ins))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    acc = {k: dict(rel=[], col=[], col_clean=[], top={r: [] for r in RATIOS}) for k in ("ins", "ptr", "mix")}
    n_s = 0
    for s in load(a.rows, a.layer):
        n_s += 1
        n, h, w = s["n"], s["h"], s["w"]
        gt = set(s["gt"].tolist())
        touches = any(i < w for i in gt)
        rows = np.arange(n) // w
        cols = np.arange(n) % w
        for k, v in scores(s["maps"]).items():
            rel = v * n                                       # 1 = the image mean per token
            dec = np.minimum((rows[w:] - 1) * 10 // max(1, h - 1), 9)
            acc[k]["rel"].append(dict(
                tok0=rel[0], row0=rel[1:w].mean(), last_row=rel[(h - 1) * w:].mean(), col0=rel[w::w].mean(),
                inner=rel[w:(h - 1) * w].mean(),
                **{f"r{d}": rel[w:][dec == d].mean() for d in range(10) if (dec == d).any()}))
            r0 = rel[:w]
            prof = dict(first=r0[0], last=r0[-1])
            cd = ((np.arange(1, w - 1) - 1) * 10) // max(1, w - 2)
            prof.update({f"c{d}": r0[1:w - 1][cd == d].mean() for d in range(10) if (cd == d).any()})
            acc[k]["col"].append(prof)
            if not touches:
                acc[k]["col_clean"].append(prof)
            for r in RATIOS:
                B = max(1, math.ceil(n * r))
                top = np.argsort(-v, kind="stable")[:B]
                r0k = np.sort(top[top < w])
                acc[k]["top"][r].append(dict(
                    n_r0=len(r0k), tok0=float(0 in r0k), left=float(np.sum(r0k < 0.1 * w)),
                    right=float(np.sum(r0k >= 0.9 * w)), mid=float(np.sum((r0k >= 0.1 * w) & (r0k < 0.9 * w))),
                    spread=(r0k[-1] - r0k[0]) / (w - 1) if len(r0k) > 1 else np.nan,
                    prec=len(gt & set(top.tolist())) / B, B=B, half_row=math.ceil(0.5 * w),
                    frame=min(round(0.3 * B), math.ceil(0.5 * w), B - 1)))
    L = [f"# A1: scoring attention on row 0 -- {Path(a.rows).name}, layer {a.layer}", "",
         f"{n_s} single-image single-box tune samples.  ins = instruction rows, ptr = pointer row (last token of the "
         f"answer prefix), mix = 0.75 ptr + 0.25 ins (FRAME-P).  Relative attention: 1 = the image mean per token.", ""]
    dump = {}
    mean = lambda rows, key: float(np.nanmean([r[key] for r in rows if key in r]))   # noqa: E731
    L += ["## 1. Relative attention per token by region", "",
          "| score | token 0 | row 0 (w/o token 0) | last row | column 0 | inner rows | row deciles 0..9 (below row 0) |",
          "|---|---|---|---|---|---|---|"]
    for k in acc:
        R_ = acc[k]["rel"]
        decs = " ".join(f"{mean(R_, f'r{d}'):.2f}" for d in range(10))
        L.append(f"| {k} | {mean(R_, 'tok0'):.1f} | {mean(R_, 'row0'):.2f} | {mean(R_, 'last_row'):.2f} | "
                 f"{mean(R_, 'col0'):.2f} | {mean(R_, 'inner'):.2f} | {decs} |")
        dump[f"{k}_rel"] = {x: mean(R_, x) for x in ("tok0", "row0", "last_row", "col0", "inner")}
    for sub, title in (("col", "all samples"), ("col_clean", "GT box not touching row 0")):
        L += ["", f"## 2. Along row 0, by column ({title}; token 0 and the last token apart)", "",
              "| score | n | token 0 | dec 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | dec 9 | last token |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in acc:
            C = acc[k][sub]
            L.append(f"| {k} | {len(C)} | {mean(C, 'first'):.1f} | " + " | ".join(f"{mean(C, f'c{d}'):.2f}" for d in range(10))
                     + f" | {mean(C, 'last'):.2f} |")
            dump[f"{k}_{sub}"] = dict(first=mean(C, "first"), last=mean(C, "last"),
                                      dec=[mean(C, f"c{d}") for d in range(10)])
    L += ["", "## 3. Row 0 inside the top-B of each score (no frame)", "",
          "| score | ratio | B | half row | FRAME-P frame | row-0 tokens kept | keeps token 0 | left 10% / middle / right 10% | "
          "spread (max-min)/(w-1) | target precision |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in acc:
        for r in RATIOS:
            T = acc[k]["top"][r]
            L.append(f"| {k} | 1/{round(1 / r)} | {mean(T, 'B'):.1f} | {mean(T, 'half_row'):.1f} | {mean(T, 'frame'):.1f} | "
                     f"{mean(T, 'n_r0'):.2f} | {mean(T, 'tok0'):.0%} | {mean(T, 'left'):.2f} / {mean(T, 'mid'):.2f} / "
                     f"{mean(T, 'right'):.2f} | {mean(T, 'spread'):.2f} | {mean(T, 'prec'):.3f} |")
            dump[f"{k}_top_{round(1 / r)}"] = {x: mean(T, x) for x in ("B", "n_r0", "tok0", "left", "mid", "right",
                                                                        "spread", "prec", "frame")}
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(dump, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
