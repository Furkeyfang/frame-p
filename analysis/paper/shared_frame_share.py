"""Shared-share selection (doc 7.26): for s in {0, 20, 25, 30}, each model's tune Acc of frame-r<s>-qd75 averaged over
1/9 and 1/18, score(s) = mean over the three models; pooled paired delta vs each model's v2 config with a bootstrap CI.
python -m analysis.paper.shared_frame_share [split root]  (default v2_tune frame_tune)"""
import os
import sys
from pathlib import Path
import numpy as np
from analysis.aggregate import load_preds, per_sample_iou
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
split, root = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("v2_tune", "frame_tune")
S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl") if not s.is_no_target}
V2 = {"qwen2.5-vl-7b": 30, "qwen3-vl-8b": 25, "internvl3.5-8b": 0}
SHARES, R = (0, 20, 25, 30), (1 / 9, 1 / 18)
rng = np.random.default_rng(0)
score = {s: [] for s in SHARES}
for model, v2 in V2.items():
    P = load_preds(E / "preds" / root, model)
    get = lambda c, r: next((v for k, v in P.get(c, {}).items() if abs(k - r) < 1e-4), None)  # noqa: E731
    hit = lambda d, b: float(per_sample_iou(d[b], S[b])[0] >= 0.5)  # noqa: E731
    base = [get(f"frame-r{v2}-qd75_kpid", r) for r in R]
    for s in SHARES:
        cur = [get(f"frame-r{s}-qd75_kpid", r) for r in R]
        if any(c is None for c in cur):
            print(f"{model} r{s}: missing ratio"); continue
        ids = [b for b in S if all(b in c for c in cur)]
        acc = [np.mean([hit(c, b) for b in ids]) for c in cur]
        line = f"{model} r{s}: n={len(ids)} Acc 1/9 {acc[0]:.3f} 1/18 {acc[1]:.3f} pooled {np.mean(acc):.3f}"
        if len(ids) == len(S):
            score[s].append(np.mean(acc))
        else:
            line += "  (partial, not scored)"
        if s != v2 and all(c is not None for c in base):
            jd = [b for b in ids if all(b in c for c in base)]
            d = np.array([np.mean([hit(c, b) - hit(bb, b) for c, bb in zip(cur, base)]) for b in jd])
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            line += f"  vs v2 r{v2}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        print(line)
print()
for s in SHARES:
    k = len(score[s])
    print(f"score(r{s}) = {np.mean(score[s]):.4f} over {k} models" if k else f"score(r{s}) = n/a")
full = [s for s in SHARES if len(score[s]) == len(V2)]
if full:
    best = max(full, key=lambda s: np.mean(score[s]))
    print(f"argmax over complete shares: r{best}")
