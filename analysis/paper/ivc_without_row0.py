"""Share of the row-0 gain (top - rndgw) reproduced by k IVC reference tokens, with and without row 0 (v3, Qwen2.5,
1/9 keep-only, gather).  share = (Acc X - Acc rndgw) / (Acc top - Acc rndgw), paired bootstrap 95% CI (2000, seed 0)."""
import os
import json
from pathlib import Path
import numpy as np
from analysis.aggregate import per_sample_iou
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
S = {s.bench_id: s for s in load_samples(E / "data/v2_dev_singlebox.jsonl") if not s.is_no_target}
R = E / "preds/v3_roles/qwen2.5-vl-7b"
rng = np.random.default_rng(0)


def hits(tag):
    out = {}
    for ln in open(R / tag / "retain0.111111.jsonl", encoding="utf-8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if r.get("bench_id") in S and not r.get("error"):
            out[r["bench_id"]] = float(per_sample_iou(r, S[r["bench_id"]])[0] >= 0.5)
    return out


C = {k: hits(f"given-only_gall_{k}_kpid") for k in ("top", "rndgw", "ivcgw", "ivcgw_nor0", "divgw", "divgw_nor0")}
ids = sorted(set.intersection(*(set(v) for v in C.values())))
A = {k: np.array([v[i] for i in ids]) for k, v in C.items()}
print("n", len(ids), {k: round(v.mean(), 3) for k, v in A.items()})
for x in ("ivcgw", "ivcgw_nor0", "divgw", "divgw_nor0"):
    sh = []
    for _ in range(2000):
        j = rng.integers(0, len(ids), len(ids))
        sh.append((A[x][j].mean() - A["rndgw"][j].mean()) / (A["top"][j].mean() - A["rndgw"][j].mean()))
    s0 = (A[x].mean() - A["rndgw"].mean()) / (A["top"].mean() - A["rndgw"].mean())
    lo, hi = np.percentile(sh, [2.5, 97.5])
    print(f"{x}: share {s0:.1%} [{lo:.1%}, {hi:.1%}]")
d = A["ivcgw"] - A["ivcgw_nor0"]
bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
print("ivcgw - ivcgw_nor0 %+.3f [%+.3f, %+.3f]" % (d.mean(), *np.percentile(bs, [2.5, 97.5])))
