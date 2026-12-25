"""Multiple-comparison check of the main SOTA claims: FRAME-P (a config per model) vs the best in-budget official
reference at each ratio, dev (4 ratios, refs from preds/v3, frame_summary --official rule) and held-out v2_test_rest
(1/9, 1/18, refs = the cells present under preds/frame_test, same in-budget rule).  Per comparison: paired Acc
difference, fixed / broken, exact two-sided McNemar p (binomial on the discordant pairs); then Holm-Bonferroni over
all comparisons in the family.  python -m analysis.paper.multiple_comparisons <q25 cell> <q3 cell> <ivl cell> [out.md]"""
import os
import math
import sys
from pathlib import Path
import numpy as np
from analysis.frame_summary import correct_by_cell, budget_use
from analysis.official import admissible
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
CELL = dict(zip(("qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b"), sys.argv[1:4]))
RN = {1 / 3: "1/3", 2 / 9: "2/9", 1 / 9: "1/9", 1 / 18: "1/18"}
SPLITS = (("dev", "v2_dev", "frame_dev", "v3", (1 / 3, 2 / 9, 1 / 9, 1 / 18)),
          ("held-out", "v2_test_rest", "frame_test", "frame_test", (1 / 9, 1 / 18)))


def mcnemar(f, b):
    n = f + b
    if n == 0:
        return 1.0
    k = min(f, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


rows = []
for name, split, ours_root, ref_root, ratios in SPLITS:
    S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl")}
    for model, cell in CELL.items():
        ours = correct_by_cell(E / "preds" / ours_root, model, S, lambda t: t == cell)
        is_ref = lambda t: admissible(t, model) and not t.startswith("frame")  # noqa: E731
        refs = correct_by_cell(E / "preds" / ref_root, model, S, is_ref)
        use = budget_use(E / "preds" / ref_root, model, is_ref)
        for r in ratios:
            o = next((c for (t, rr), c in ours.items() if abs(rr - r) < 1e-4), None)
            rc = {t: c for (t, rr), c in refs.items() if abs(rr - r) < 1e-4 and len(c) >= 0.98 * len(o or {})}
            u = {t: next((v for (tt, rr), v in use.items() if tt == t and abs(rr - r) < 1e-4), float("nan")) for t in rc}
            inb = [t for t in rc if not (u[t] > 1.02)]
            if o is None or not inb:
                rows.append((name, model, r, None)); continue
            best = max(inb, key=lambda t: np.mean(list(rc[t].values())))
            ids = sorted(set(o) & set(rc[best]))
            f = sum(o[i] > rc[best][i] for i in ids); b = sum(o[i] < rc[best][i] for i in ids)
            d = np.mean([o[i] - rc[best][i] for i in ids])
            rows.append((name, model, r, (best.replace("_kpid", ""), len(ids), d, f, b, mcnemar(f, b))))
ok = [i for i, x in enumerate(rows) if x[3] is not None]
m = len(ok)
order = sorted(ok, key=lambda i: rows[i][3][5])
holm, run = {}, 0.0
for j, i in enumerate(order):
    run = max(run, min(1.0, (m - j) * rows[i][3][5]))
    holm[i] = run
out = [f"# Main SOTA claims under multiple-comparison correction ({', '.join(f'{k} {v}' for k, v in CELL.items())})", "",
       f"Family = the {m} comparisons below (FRAME-P vs the best in-budget official reference at each ratio).  "
       "p = exact two-sided McNemar on the discordant pairs (fixed / broken); Holm = Holm-Bonferroni adjusted p over "
       "the family.  Bonferroni threshold 0.05 / m = %.2g." % (0.05 / m), "",
       "| split | model | ratio | best ref | n | Δ | fixed / broken | McNemar p | Holm p |", "|---|---|---|---|---|---|---|---|---|"]
for i, (name, model, r, x) in enumerate(rows):
    if x is None:
        out.append(f"| {name} | {model} | {RN[r]} | (missing) | | | | | |"); continue
    best, n, d, f, b, p = x
    out.append(f"| {name} | {model} | {RN[r]} | {best} | {n} | {d:+.3f} | {f} / {b} | {p:.1e} | "
               f"{'**' if holm[i] < 0.05 else ''}{holm[i]:.1e}{'**' if holm[i] < 0.05 else ''} |")
out += ["", f"Holm-significant at 0.05: {sum(holm[i] < 0.05 for i in ok)} / {m}."]
txt = "\n".join(out)
if len(sys.argv) > 4:
    Path(sys.argv[4]).write_text(txt + "\n", encoding="utf-8")
print(txt)
