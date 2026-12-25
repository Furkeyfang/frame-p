"""Accuracy by GT size (share of the image area) for the unpruned model and each ratio of a cell; also the best
per-size ratio ('oracle size-adaptive budget': each size bin uses the ratio that is best for it).
python -m analysis.paper.acc_by_size <model> <root> <split> <cell>"""
import os
import sys
from pathlib import Path
import numpy as np
from analysis.aggregate import load_preds, per_sample_iou
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
model, root, split, cell = sys.argv[1:5]
S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl") if not s.is_no_target}
P = load_preds(E / "preds" / root, model)
none = P.get("none") or load_preds(E / "preds/v3", model).get("none")
full = next(iter(none.values()))


def gshare(s):
    a = s.answers
    x1, y1, x2, y2 = min(b[0] for b in a), min(b[1] for b in a), max(b[2] for b in a), max(b[3] for b in a)
    return (x2 - x1) * (y2 - y1) / (s.widths[0] * s.heights[0])


bins = ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 1.01))
ids = [b for b in full if b in S]
cols = [("none", {b: per_sample_iou(full[b], S[b])[0] >= 0.5 for b in ids})]
for r in sorted(P[cell], reverse=True):
    cols.append((f"1/{round(1 / r)}", {b: per_sample_iou(P[cell][r][b], S[b])[0] >= 0.5 for b in ids if b in P[cell][r]}))
print(f"{model} {split} {cell}: Acc@0.5 by GT box area share")
print("  size bin        n    " + "  ".join(f"{c:>6s}" for c, _ in cols))
for lo, hi in bins:
    bs = [b for b in ids if lo <= gshare(S[b]) < hi]
    vals = [np.mean([d[b] for b in bs if b in d]) for _, d in cols]
    print(f"  [{lo:.2f},{min(hi, 1):.2f})  {len(bs):4d}    " + "  ".join(f"{v:6.3f}" for v in vals))
