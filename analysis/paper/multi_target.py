"""Set-level (multi-box) metrics for the G1 multi-target samples (>= 2 GT boxes), from the stored predictions.
The main metric (eval/metrics/failure.classify) scores only the FIRST predicted box against the best-matching GT box;
here every predicted box is matched one-to-one to the GT boxes at IoU >= 0.5 (maximum matching, ties by IoU), and per
sample: precision = TP / #pred, recall = TP / #GT, F1 = 2 TP / (#pred + #GT), all-found = (TP == #GT), exact =
(TP == #GT == #pred, gRefCOCO GREC-style "F1 = 1").  No box / unparsable output = 0 on all of them.
Comparisons as in by_capability.py: FRAME-P (a config per model) vs (a) the main-table reference (best Acc@0.5 on the whole
split among admissible in-budget cells with >= 98% of our rows) and (b) the strongest such cell on G1 by mean F1;
paired bootstrap 95% CI.  Held-out v2_test_rest (1/9, 1/18; refs under preds/frame_test) and dev (4 ratios; refs from
preds/v3, uncompressed = tag none).  python -m analysis.paper.multi_target <q25 cell> <q3 cell> <ivl cell> [out.md]"""
import os
import sys
from pathlib import Path
import numpy as np
from analysis.aggregate import load_preds
from analysis.frame_summary import budget_use, correct_by_cell
from analysis.official import admissible
from eval.metrics import iou
from eval.schema import load_samples
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:                                  # greedy by IoU (only used if scipy is missing)
    linear_sum_assignment = None
E = Path(os.environ.get("GRIP_ROOT", "."))
CELL = dict(zip(("qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b"), sys.argv[1:4]))
SHORT = {"qwen2.5-vl-7b": "Qwen2.5", "qwen3-vl-8b": "Qwen3", "internvl3.5-8b": "InternVL"}
RN = {1 / 3: "1/3", 2 / 9: "2/9", 1 / 9: "1/9", 1 / 18: "1/18"}
SPLITS = (("held-out", "v2_test_rest", "frame_test", "frame_test", (1 / 9, 1 / 18)),
          ("dev", "v2_dev", "frame_dev", "v3", (1 / 3, 2 / 9, 1 / 9, 1 / 18)))
rng = np.random.default_rng(0)


def n_match(pred, gts, t=0.5):
    if not pred or not gts:
        return 0
    m = np.array([[iou(p, g) for g in gts] for p in pred])
    if linear_sum_assignment is not None:
        r, c = linear_sum_assignment(-((m >= t) + 1e-3 * m))
        return int((m[r, c] >= t).sum())
    used_p, used_g, tp = set(), set(), 0
    for v, i, j in sorted(((m[i, j], i, j) for i in range(len(pred)) for j in range(len(gts))), reverse=True):
        if v < t:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); tp += 1
    return tp


def metrics(p, s):
    boxes = (p.get("boxes") or []) if p.get("format_ok", True) else []
    gts = s.answers
    tp = n_match(boxes, gts)
    first = float(bool(boxes) and max(iou(boxes[0], g) for g in gts) >= 0.5)
    return dict(first=first, prec=tp / len(boxes) if boxes else 0.0, rec=tp / len(gts),
                f1=2 * tp / (len(boxes) + len(gts)), allf=float(tp == len(gts)),
                exact=float(tp == len(gts) == len(boxes)), npred=len(boxes), ngt=len(gts))


def cell_metrics(pm, ids, S):
    return {b: metrics(pm[b], S[b]) for b in ids if b in pm}


def boot(a, b, key):
    ids = sorted(set(a) & set(b))
    d = np.array([a[i][key] - b[i][key] for i in ids])
    bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d.mean(), lo, hi


def mean(c, key):
    return float(np.mean([v[key] for v in c.values()])) if c else float("nan")


def short(t):
    return t.replace("_kpid", "").replace("ivcprune", "IVC-Prune").replace("fastv", "FastV")


def fmt(d, lo, hi):
    s = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    return f"**{s}**" if lo > 0 else s


out = [f"# G1 multi-target: set-level metrics ({', '.join(f'{SHORT[k]} {v}' for k, v in CELL.items())})", "",
       "G1 = expressions with >= 2 GT boxes (gRefCOCO).  first = the main Acc@0.5 (first box vs best GT); F1 / recall / "
       "all-found / exact = one-to-one matching of ALL predicted boxes at IoU >= 0.5 (exact = F1 = 1, the GREC rule).  "
       "boxes/GT = mean #pred / mean #GT.  Δ = FRAME-P − reference, paired bootstrap 95% CI, **bold** = CI above 0.", ""]
summary = []
for name, split, ours_root, ref_root, ratios in SPLITS:
    S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl")}
    g1 = {b for b, s in S.items() if "G1" in s.axes and not s.is_no_target and len(s.answers) >= 2}
    out += [f"## {name} ({split}), {len(g1)} G1 samples", ""]
    rows_main, rows_strict, rows_abs = [], [], []
    for model, cell in CELL.items():
        ours_all = load_preds(E / "preds" / ours_root, model).get(cell, {})
        is_ref = lambda t: admissible(t, model) and not t.startswith("frame")  # noqa: E731
        refs_all = load_preds(E / "preds" / ref_root, model)
        acc = correct_by_cell(E / "preds" / ref_root, model, S, is_ref)
        use = budget_use(E / "preds" / ref_root, model, is_ref)
        base = cell_metrics(refs_all.get("none", {}).get(1.0, {}), g1, S) if name == "dev" else {}
        for r in ratios:
            opm = next((pm for rr, pm in ours_all.items() if abs(rr - r) < 1e-4), None)
            if opm is None:
                continue
            n_ours = sum(1 for b in opm if b in S and not S[b].is_no_target)
            cand = [t for (t, rr), c in acc.items() if abs(rr - r) < 1e-4 and len(c) >= 0.98 * n_ours
                    and not (next((v for (tt, r2), v in use.items() if tt == t and abs(r2 - r) < 1e-4), float("nan")) > 1.02)]
            if not cand:
                continue
            o = cell_metrics(opm, g1, S)
            rc = {t: cell_metrics(next(pm for rr, pm in refs_all[t].items() if abs(rr - r) < 1e-4), g1, S) for t in cand}
            main = max(cand, key=lambda t: np.mean(list(next(c for (tt, rr), c in acc.items()
                                                              if tt == t and abs(rr - r) < 1e-4).values())))
            strict = max(cand, key=lambda t: mean(rc[t], "f1"))
            lab = f"{SHORT[model]} {RN[r]}"
            for rows, t in ((rows_main, main), (rows_strict, strict)):
                ref = rc[t]
                rows.append(f"| {lab} | {short(t)} | {mean(o, 'npred') / mean(o, 'ngt'):.2f} / {mean(ref, 'npred') / mean(ref, 'ngt'):.2f} | "
                            f"{fmt(*boot(o, ref, 'first'))} | {mean(o, 'f1'):.3f} / {mean(ref, 'f1'):.3f} | {fmt(*boot(o, ref, 'f1'))} | "
                            f"{mean(o, 'rec'):.3f} / {mean(ref, 'rec'):.3f} | {mean(o, 'allf'):.3f} / {mean(ref, 'allf'):.3f} | "
                            f"{fmt(*boot(o, ref, 'allf'))} | {mean(o, 'exact'):.3f} / {mean(ref, 'exact'):.3f} |")
                if rows is rows_strict:
                    d, lo, hi = boot(o, ref, "f1")
                    summary.append((name, lab, d, lo, hi))
            if base:
                rows_abs.append(f"| {lab} | {mean(base, 'npred') / mean(base, 'ngt'):.2f} | {mean(base, 'first'):.3f} | "
                                f"{mean(base, 'f1'):.3f} | {mean(base, 'allf'):.3f} | {mean(base, 'exact'):.3f} | "
                                f"{mean(o, 'f1') / max(1e-9, mean(base, 'f1')):.0%} |")
    head = ("| model ratio | reference | boxes/GT ours / ref | Δ first-box Acc | F1 ours / ref | Δ F1 | recall ours / ref | "
            "all-found ours / ref | Δ all-found | exact ours / ref |")
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    out += ["### against the main-table reference", "", head, sep] + rows_main + [""]
    out += ["### against the strongest official cell on G1 by F1 (stricter)", "", head, sep] + rows_strict + [""]
    if rows_abs:
        out += ["### uncompressed model on the same samples (dev)", "",
                "| model ratio | boxes/GT | first-box Acc | F1 | all-found | exact | FRAME-P F1 / uncompressed F1 |",
                "|---|---|---|---|---|---|---|"] + rows_abs + [""]
out += ["## Summary (Δ F1 against the strongest official cell on G1)", ""]
for name in ("held-out", "dev"):
    x = [s for s in summary if s[0] == name]
    out.append(f"- {name}: CI above 0 in {sum(lo > 0 for *_, lo, hi in x)} / {len(x)}, below 0 in "
               f"{sum(hi < 0 for *_, lo, hi in x)}; " + ", ".join(f"{lab} {d:+.3f}" for _, lab, d, lo, hi in x))
txt = "\n".join(out)
if len(sys.argv) > 4:
    Path(sys.argv[4]).write_text(txt + "\n", encoding="utf-8")
print(txt)
