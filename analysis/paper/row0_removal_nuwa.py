"""Row-0 removal on Nüwa (Qwen2.5-VL, 1/9, single-box dev): (top - rnd) - (bot - rndb), paired per sample, bootstrap 95% CI
(2000, seed 0), as row0_removal.py.  k0 / kL = row-0 / last-row tokens of the official final set (preds/v3 nuwa_kpid).
python -m analysis.paper.row0_removal_nuwa [out.md]"""
import os
import json
import sys
from pathlib import Path
import numpy as np
from analysis.aggregate import per_sample_iou
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
S = {s.bench_id: s for s in load_samples(E / "data/v2_dev_singlebox.jsonl") if not s.is_no_target}
rng = np.random.default_rng(0)


def rows(p):
    out = {}
    if not p.exists():
        return out
    for ln in open(p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        b = r.get("bench_id")
        if b in S and not r.get("error") and len(r.get("visual_grids") or []) == 1:
            out[b] = r
    return out


def boot(d):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else "")


off = rows(E / "preds/v3/qwen2.5-vl-7b/nuwa_kpid/retain0.111111.jsonl")
C = {k: rows(E / f"preds/v3_roles/qwen2.5-vl-7b/nuwa-x{k}_kpid/retain0.111111.jsonl") for k in ("top", "rnd", "bot", "rndb")}
ids = sorted(set(off).intersection(*(set(v) for v in C.values())))
hit = lambda r: float(per_sample_iou(r, S[r["bench_id"]])[0] >= 0.5)  # noqa: E731
A = {k: np.array([hit(C[k][i]) for i in ids]) for k in C}
o = np.array([hit(off[i]) for i in ids])
k0, kL, same = [], [], 0
for i in ids:
    _, h, w = off[i]["visual_grids"][0]
    K = off[i]["kept_indices"]
    k0.append(sum(1 for t in K if t < w)); kL.append(sum(1 for t in K if t >= (h - 1) * w))
    same += C["top"][i]["stage_kept"][0] == off[i]["stage_kept"][0]
dd = (A["top"] - A["rnd"]) - (A["bot"] - A["rndb"])
L = [f"# E8 on Nüwa (Qwen2.5-VL, 1/9, single-box dev, n = {len(ids)} of {len(S)})", "",
     f"official Acc {o.mean():.3f}; arms top {A['top'].mean():.3f} rnd {A['rnd'].mean():.3f} bot {A['bot'].mean():.3f} "
     f"rndb {A['rndb'].mean():.3f}; k0 / kL (official final set) {np.mean(k0):.1f} / {np.mean(kL):.1f}; "
     f"stage-1 set identical to the official run in {same}/{len(ids)}", "",
     "| contrast | Δ Acc [95% CI] |", "|---|---|",
     f"| top − official | {boot(A['top'] - o)} |", f"| rnd − official | {boot(A['rnd'] - o)} |",
     f"| top − rnd | {boot(A['top'] - A['rnd'])} |", f"| bot − rndb | {boot(A['bot'] - A['rndb'])} |",
     f"| double difference | {boot(dd)} |", f"| DD / official Acc | {-dd.mean() / o.mean():.0%} |"]
txt = "\n".join(L)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(txt + "\n", encoding="utf-8")
print(txt)
