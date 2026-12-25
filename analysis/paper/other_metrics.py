"""Does the SOTA margin hold beyond Acc@0.5?  FRAME-P (a config per model) vs the best in-budget official reference
(chosen by Acc@0.5 exactly as in frame_summary --official / multiple_comparisons.py) on Acc@0.5, Acc@0.75 and mIoU (the official
per-sample IoU of analysis.aggregate.per_sample_iou; failed rows score 0), paired bootstrap 95% CI over samples.
python -m analysis.paper.other_metrics <split> <ours root> <ref root> <q25 cell> <q3 cell> <ivl cell> [out.md]"""
import os
import sys
from pathlib import Path
import numpy as np
from analysis.aggregate import load_preds, per_sample_iou
from analysis.frame_summary import budget_use
from analysis.official import admissible
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
split, ours_root, ref_root = sys.argv[1:4]
CELL = dict(zip(("qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b"), sys.argv[4:7]))
RN = {1 / 3: "1/3", 2 / 9: "2/9", 1 / 9: "1/9", 1 / 18: "1/18"}
S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl") if not s.is_no_target}
rng = np.random.default_rng(0)
PER_METRIC = __import__("os").environ.get("PER_METRIC") == "1"  # best reference re-chosen per metric (name shown when it differs)


def ious(pm):
    return {b: per_sample_iou(p, S[b])[0] for b, p in pm.items() if b in S}


def ci(a, b, f):
    ids = sorted(set(a) & set(b)); d = np.array([f(a[i]) - f(b[i]) for i in ids])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    m = "**" if lo > 0 else ""
    return f"{m}{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{m}", lo > 0


F = {"Acc@0.5": lambda x: float(x >= 0.5), "Acc@0.75": lambda x: float(x >= 0.75), "mIoU": float}
out = [f"# SOTA margin on other box metrics ({split}; ours {ours_root}, refs {ref_root}{'; best ref per metric' if PER_METRIC else ''})", "",
       "Best reference = highest Acc@0.5 among admissible official cells with budget use <= 1.02 and >= 98% of our rows; "
       "Δ = ours - ref, paired bootstrap 95% CI (bold = CI above 0).", "",
       "| model | ratio | best ref | " + " | ".join(f"{k} ours / ref | Δ" for k in F) + " |", "|---|---|---|" + "---|---|" * len(F)]
wins = {k: 0 for k in F}; tot = 0
for model, cell in CELL.items():
    PO, PR = load_preds(E / "preds" / ours_root, model), load_preds(E / "preds" / ref_root, model)
    is_ref = lambda t: admissible(t, model) and not t.startswith("frame")  # noqa: E731
    use = budget_use(E / "preds" / ref_root, model, is_ref)
    for r in sorted({k for k in PO.get(cell, {})}, reverse=True):
        if not any(abs(r - x) < 1e-4 for x in RN):
            continue
        o = ious(PO[cell][r])
        cand = {}
        for t in PR:
            if not is_ref(t):
                continue
            pm = next((v for k, v in PR[t].items() if abs(k - r) < 1e-4), None)
            u = next((v for (tt, rr), v in use.items() if tt == t and abs(rr - r) < 1e-4), float("nan"))
            if pm is not None and len(pm) >= 0.98 * len(PO[cell][r]) and not (u > 1.02):
                cand[t] = ious(pm)
        if not cand:
            continue
        best = max(cand, key=lambda t: np.mean([F["Acc@0.5"](x) for x in cand[t].values()]))
        tot += 1
        row = f"| {model} | {RN[min(RN, key=lambda x: abs(x - r))]} | {best.replace('_kpid', '')} |"
        for k, f in F.items():
            bk = max(cand, key=lambda t: np.mean([f(x) for x in cand[t].values()])) if PER_METRIC else best
            rf = cand[bk]
            txt, w = ci(o, rf, f); wins[k] += w
            tag = "" if bk == best else f" ({bk.replace('_kpid', '')})"
            row += f" {np.mean([f(x) for x in o.values()]):.3f} / {np.mean([f(x) for x in rf.values()]):.3f}{tag} | {txt} |"
        out.append(row)
out += ["", "CI above 0: " + ", ".join(f"{k} {v} / {tot}" for k, v in wins.items())]
txt = "\n".join(out)
if len(sys.argv) > 7:
    Path(sys.argv[7]).write_text(txt + "\n", encoding="utf-8")
print(txt)
