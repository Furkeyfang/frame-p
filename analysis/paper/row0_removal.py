"""E8 (v3, Qwen2.5, 1/9): remove the row-0 tokens an official keep set holds.  Per method: official gather Acc on the
single-box samples, mean k0 / kL (set files), top - rnd, bot - rndb and the double difference
(top - rnd) - (bot - rndb), paired per sample, bootstrap 95% CI (2000, seed 0).
python -m analysis.paper.row0_removal [out.md]"""
import os
import json
import sys
from pathlib import Path
import numpy as np
from analysis.aggregate import per_sample_iou
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
S = {s.bench_id: s for s in load_samples(E / "data/v2_dev_singlebox.jsonl") if not s.is_no_target}
PIPE = {"visionzip": "", "vispruner": "", "divprune": "", "cdpruner": "", "fastv": "late2-", "dart": "late2-",
        "s2prune": "late1-", "ivcprune": "late16-"}
rng = np.random.default_rng(0)


def hits(p):
    out = {}
    if not p.exists():
        return out
    for ln in open(p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        b = r.get("bench_id")
        if b in S and not r.get("error"):
            out[b] = float(per_sample_iou(r, S[b])[0] >= 0.5)
    return out


def mean_field(p, k):
    v = [json.loads(l).get(k) for l in open(p, encoding="utf-8")] if p.exists() else []
    v = [x for x in v if x is not None]
    return np.mean(v) if v else float("nan")


def boot(d):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else "")


L = ["| method | official Acc | k0 / kL | top − rnd | bot − rndb | double difference | DD / official Acc |", "|---|---|---|---|---|---|---|"]
for m, pre in PIPE.items():
    off = hits(E / f"preds/v3/qwen2.5-vl-7b/{m}_kpid/retain0.111111.jsonl")
    c = {k: hits(E / f"preds/v3_roles/qwen2.5-vl-7b/{pre}given-strip_{k}_{m}_1_9_kpid/retain0.111111.jsonl")
         for k in ("top", "rnd", "bot", "rndb")}
    ids = sorted(set.intersection(*(set(v) for v in c.values())))
    if len(ids) < 0.98 * len(S):
        L.append(f"| {m} | missing ({len(ids)} rows) |")
        continue
    a = {k: np.array([v[i] for i in ids]) for k, v in c.items()}
    k0 = mean_field(E / f"sets_v3/strip_top_{m}_1_9.jsonl", "k0")
    kl = mean_field(E / f"sets_v3/strip_bot_{m}_1_9.jsonl", "kL")
    dd = (a["top"] - a["rnd"]) - (a["bot"] - a["rndb"])
    oa = np.mean([off[i] for i in ids if i in off])
    L.append(f"| {m} | {oa:.3f} | {k0:.1f} / {kl:.1f} | {boot(a['top'] - a['rnd'])} | {boot(a['bot'] - a['rndb'])} | "
             f"{boot(dd)} | {-dd.mean() / oa:.0%} |")
txt = "\n".join(L)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text("# E8 v3 (Qwen2.5-VL, 1/9, single-box dev, n = %d)\n\n" % len(S) + txt + "\n", encoding="utf-8")
print(txt)
