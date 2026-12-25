"""What do the FRAME / reference cells keep?  Per cell and ratio on single-image Qwen samples of a split: the GT
coverage of the kept set (|kept ∩ G| / min(|G|, B), G = tokens of every answer box, scripts.locate_heads.gt_offsets),
how many row-0 tokens it keeps and whether it keeps token 0, and Acc@0.5 by coverage tercile -- to see where adding the
frame helps (high coverage, like the GT oracles) and where it hurts.

  python -m analysis.frame_coverage --preds $E/preds/frame_tune --split $E/data/v2_tune.jsonl --model qwen2.5-vl-7b \
      --cells frame-k16-r0_kpid frame-k16_kpid ivcprune_kpid [--pair frame-k16_kpid frame-k16-r0_kpid]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis.aggregate import load_preds, per_sample_iou
from eval.schema import load_samples
from scripts.locate_heads import gt_offsets


def rows_of(p, s):
    g = p.get("visual_grids")
    if not g or len(g) != 1 or p.get("kept_indices") is None:
        return None
    t, h, w = g[0]
    G = gt_offsets(s, (t, h, w), None)
    K = np.asarray(p["kept_indices"], dtype=int)
    B = len(K)
    return dict(cov=len(np.intersect1d(K, G)) / max(1, min(len(G), B)), r0=int((K < w).sum()), t0=int(0 in set(K)),
                w=w, B=B, nG=len(G), ok=float(per_sample_iou(p, s)[0] >= 0.5))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--pair", nargs=2, default=None, help="A B: Acc(A) - Acc(B) by B's coverage tercile")
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split) if not s.is_no_target and len(s.image_paths) == 1}
    P = load_preds(Path(a.preds), a.model)
    stats = {}
    for c in a.cells:
        for r, pm in sorted(P.get(c, {}).items(), reverse=True):
            rows = {b: x for b, p in pm.items() if b in S and (x := rows_of(p, S[b])) is not None}
            stats[(c, r)] = rows
            v = list(rows.values())
            cov = np.array([x["cov"] for x in v]); ok = np.array([x["ok"] for x in v])
            q = np.quantile(cov, [1 / 3, 2 / 3])
            terc = [ok[cov <= q[0]].mean(), ok[(cov > q[0]) & (cov <= q[1])].mean(), ok[cov > q[1]].mean()]
            print(f"{c:28s} r={r:.4f} n={len(v)} Acc={ok.mean():.3f} cov={cov.mean():.3f} "
                  f"row0 kept={np.mean([x['r0'] for x in v]):.1f}/{np.mean([x['w'] for x in v]):.1f} "
                  f"token0={np.mean([x['t0'] for x in v]):.2f} B={np.mean([x['B'] for x in v]):.0f} "
                  f"|G|={np.mean([x['nG'] for x in v]):.0f}  Acc by cov tercile {np.round(terc, 3).tolist()} "
                  f"(cuts {np.round(q, 2).tolist()})")
    if a.pair:
        A, Bc = a.pair
        for (c, r), rows in stats.items():
            if c != Bc or (A, r) not in stats:
                continue
            ra = stats[(A, r)]
            ids = sorted(set(rows) & set(ra))
            cov = np.array([rows[i]["cov"] for i in ids])
            d = np.array([ra[i]["ok"] - rows[i]["ok"] for i in ids])
            q = np.quantile(cov, [1 / 3, 2 / 3])
            parts = [d[cov <= q[0]], d[(cov > q[0]) & (cov <= q[1])], d[cov > q[1]]]
            print(f"{A} - {Bc} r={r:.4f}: {d.mean():+.3f} overall; by {Bc} coverage tercile "
                  + ", ".join(f"{x.mean():+.3f} (n={len(x)})" for x in parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
