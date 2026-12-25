"""GLM-4.6V / MiMo-VL on GRIP dev at 2/9 and 1/3 (11-17): Acc@0.5 over the samples with a target, budget use,
FRAME-P (frame-r0-qd75) minus each cell, paired bootstrap.  Same helpers as analysis.newmodels_summary.
python -m analysis.paper.new_models_high_ratio $E/preds/v5_new $E/data/v2_dev.jsonl"""
import sys
from pathlib import Path

from analysis.frame_summary import budget_use, correct_by_cell, paired
from eval.schema import load_samples

root, split = Path(sys.argv[1]), sys.argv[2]
samples = {s.bench_id: s for s in load_samples(split)}
n_t = sum(not s.is_no_target for s in samples.values())
print(f"split rows {len(samples)}, with target {n_t}")
for model in ("glm-4.6v-flash", "mimo-vl-7b"):
    cells = correct_by_cell(root, model, samples, lambda t: True)
    use = budget_use(root, model, lambda t: True)
    for r in sorted({r for _, r in cells}):
        if not (0.2 < r < 0.35):
            continue
        ours = cells.get(("frame-r0-qd75_kpid", r))
        print(f"\n{model} r={r:.6f}")
        for (tag, rr), v in sorted(cells.items()):
            if rr != r:
                continue
            line = f"  {tag:24s} n={len(v):5d} acc={100 * sum(v.values()) / max(1, len(v)):6.2f} use={use.get((tag, rr), float('nan')):.3f}"
            if ours and tag != "frame-r0-qd75_kpid" and len(v) == n_t and len(ours) == n_t:
                p = paired(ours, v)
                line += f"  FRAME-P minus: {100 * p['d']:+.2f} [{100 * p['lo']:+.2f}, {100 * p['hi']:+.2f}]"
            print(line)
