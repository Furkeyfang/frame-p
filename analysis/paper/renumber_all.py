"""Reindex without deleting a token (given-all_keep, retain 1) vs gather and vs uncompressed, v3 Qwen2.5 dev.
python -m analysis.paper.renumber_all"""
import os
import json
from pathlib import Path
import numpy as np
from analysis.aggregate import per_sample_iou
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
S = {s.bench_id: s for s in load_samples(E / "data/v2_dev.jsonl") if not s.is_no_target}
rng = np.random.default_rng(0)


def hits(p):
    out = {}
    for ln in open(p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        b = r.get("bench_id")
        if b in S and not r.get("error"):
            out[b] = float(per_sample_iou(r, S[b])[0] >= 0.5)
    return out


def ci(a, b):
    ids = sorted(set(a) & set(b)); d = np.array([a[i] - b[i] for i in ids])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (n {len(ids)})"


R = E / "preds/v3_roles/qwen2.5-vl-7b"
C = {"none": hits(E / "preds/v3/qwen2.5-vl-7b/none/retain1.jsonl")}
for pre in ("", "late2-", "late8-", "late16-"):
    for pol, suf in (("reindex", ""), ("gather", "_kpid")):
        C[f"{pre}{pol}"] = hits(R / f"{pre}given-all_keep{suf}" / "retain1.jsonl")
for k, v in C.items():
    print(f"{k:16s} n {len(v)} Acc {np.mean(list(v.values())):.3f}" + ("" if k == "none" else f"  - none {ci(v, C['none'])}"))
