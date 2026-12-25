"""SOTA by ability axis: FRAME-P (a config per model) vs official methods on the samples of each GRIP axis, held-out
v2_test_rest (1/9, 1/18; refs = cells under preds/frame_test) and dev (4 ratios; refs from preds/v3).
Two references per (model, ratio, axis), both restricted to admissible in-budget cells (use <= 1.02) with >= 98% of
our rows, as in multiple_comparisons.py:
  * global: the best cell on the whole split (the main-table reference), re-read on the axis's samples;
  * per-axis (stricter): the best cell on that axis's samples, i.e. the strongest official method for that ability.
Per comparison: paired Acc@0.5 difference, bootstrap 95% CI, exact McNemar p; Holm-Bonferroni over each split's
per-axis family.  L2 (no target) has no box to score and is reported as N-acc in no_target.py, not here.
python -m analysis.paper.by_capability <q25 cell> <q3 cell> <ivl cell> [out.md]"""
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
SHORT = {"qwen2.5-vl-7b": "Qwen2.5", "qwen3-vl-8b": "Qwen3", "internvl3.5-8b": "InternVL"}
AXES = ["S1", "S2", "S3", "S4", "L1", "G1", "D1", "P1"]
NAME = {"S1": "scale", "S2": "dense / distractors", "S3": "attribute / part", "S4": "relation",
        "L1": "long expression", "G1": "multi-target", "D1": "cross-domain", "P1": "all single-target"}
RN = {1 / 3: "1/3", 2 / 9: "2/9", 1 / 9: "1/9", 1 / 18: "1/18"}
SPLITS = (("held-out", "v2_test_rest", "frame_test", "frame_test", (1 / 9, 1 / 18)),
          ("dev", "v2_dev", "frame_dev", "v3", (1 / 3, 2 / 9, 1 / 9, 1 / 18)))
SHORTREF = {"ivcprune": "IVC", "fastv": "FastV", "resize": "resize", "dart": "DART", "visionzip": "VisionZip",
            "cdpruner": "CDPruner", "s2prune": "S2Prune", "divprune": "DivPrune", "sparsevlm": "SparseVLM",
            "vispruner": "VisPruner", "pdrop": "PDrop", "random": "random", "grid": "grid"}
rng = np.random.default_rng(0)


def mcnemar(f, b):
    n = f + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(f, b) + 1)) / 2 ** n)


def compare(o, ref, ids):
    ids = sorted(ids & set(o) & set(ref))
    d = np.array([o[i] - ref[i] for i in ids], float)
    bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    f, b = int((d > 0).sum()), int((d < 0).sum())
    return dict(n=len(ids), d=d.mean(), lo=lo, hi=hi, p=mcnemar(f, b), acc=np.mean([o[i] for i in ids]),
                racc=np.mean([ref[i] for i in ids]))


def short(t):
    t = t.replace("_kpid", "")
    base = t.split("_")[0].split("-")[0]
    return SHORTREF.get(base, t)


res, refs_used = {}, {}
for name, split, ours_root, ref_root, ratios in SPLITS:
    S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl")}
    ax_ids = {ax: {b for b, s in S.items() if ax in s.axes and not s.is_no_target} for ax in AXES}
    for model, cell in CELL.items():
        ours = correct_by_cell(E / "preds" / ours_root, model, S, lambda t: t == cell)
        is_ref = lambda t: admissible(t, model) and not t.startswith("frame")  # noqa: E731
        refs = correct_by_cell(E / "preds" / ref_root, model, S, is_ref)
        use = budget_use(E / "preds" / ref_root, model, is_ref)
        for r in ratios:
            o = next((c for (t, rr), c in ours.items() if abs(rr - r) < 1e-4), None)
            if o is None:
                continue
            rc = {t: c for (t, rr), c in refs.items() if abs(rr - r) < 1e-4 and len(c) >= 0.98 * len(o)}
            inb = [t for t in rc if not (next((v for (tt, rr), v in use.items() if tt == t and abs(rr - r) < 1e-4),
                                              float("nan")) > 1.02)]
            if not inb:
                continue
            g = max(inb, key=lambda t: np.mean(list(rc[t].values())))
            refs_used[(name, model, r)] = (short(g), len(inb))
            for ax in AXES:
                ids = ax_ids[ax]
                pa = max(inb, key=lambda t: np.mean([rc[t][i] for i in ids if i in rc[t]]))
                res[(name, model, r, ax, "global")] = dict(compare(o, rc[g], ids), ref=short(g))
                res[(name, model, r, ax, "axis")] = dict(compare(o, rc[pa], ids), ref=short(pa))

holm = {}
for name, *_ in SPLITS:
    for kind in ("global", "axis"):
        keys = sorted((k for k in res if k[0] == name and k[4] == kind and k[3] != "P1"), key=lambda k: res[k]["p"])
        run = 0.0
        for j, k in enumerate(keys):
            run = max(run, min(1.0, (len(keys) - j) * res[k]["p"]))
            holm[k] = run


def cell_txt(k, with_ref):
    x = res.get(k)
    if x is None:
        return "—"
    s = f"{x['d']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    if x["lo"] > 0:
        s = f"**{s}**" + ("" if holm.get(k, 0) < 0.05 or k[3] == "P1" else "°")
    return s + (f" {x['ref']}" if with_ref else "")


out = [f"# SOTA by ability axis ({', '.join(f'{SHORT[k]} {v}' for k, v in CELL.items())})", "",
       "Acc@0.5, samples with a target.  Δ = FRAME-P − official reference, paired bootstrap 95% CI; **bold** = CI above 0; "
       "° = bold but not significant after Holm-Bonferroni (exact McNemar) over that split's 7 axes x models x ratios "
       "(P1 = all single-target samples, left out of the family as it overlaps the others).  "
       "An axis can share samples with another (a sample carries every axis it qualifies for).", ""]
summary = []
for name, split, _, _, ratios in SPLITS:
    S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl")}
    n_ax = {ax: sum(1 for s in S.values() if ax in s.axes and not s.is_no_target) for ax in AXES}
    cols = [(m, r) for m in CELL for r in ratios if (name, m, r) in refs_used]
    out += [f"## {name} ({split})", "",
            "Main-table reference per column (best in-budget official cell on the whole split, out of n admissible): "
            + "; ".join(f"{SHORT[m]} {RN[r]} {refs_used[(name, m, r)][0]} ({refs_used[(name, m, r)][1]})" for m, r in cols), ""]
    for kind, title in (("global", "against the main-table reference"),
                        ("axis", "against the strongest official method on that axis (stricter; reference named)")):
        out += [f"### Δ {title}", "",
                "| axis | n | " + " | ".join(f"{SHORT[m]} {RN[r]}" for m, r in cols) + " |", "|---|---|" + "---|" * len(cols)]
        for ax in AXES:
            out.append(f"| {ax} {NAME[ax]} | {n_ax[ax]} | "
                       + " | ".join(cell_txt((name, m, r, ax, kind), kind == "axis") for m, r in cols) + " |")
        win = sum(res[(name, m, r, ax, kind)]["lo"] > 0 for m, r in cols for ax in AXES[:-1])
        hw = sum(res[(name, m, r, ax, kind)]["lo"] > 0 and holm[(name, m, r, ax, kind)] < 0.05 for m, r in cols for ax in AXES[:-1])
        neg = sum(res[(name, m, r, ax, kind)]["hi"] < 0 for m, r in cols for ax in AXES[:-1])
        tot = len(cols) * (len(AXES) - 1)
        line = f"{name}, {title.split(' (')[0]}: CI above 0 in {win} / {tot} (Holm {hw} / {tot}), CI below 0 in {neg}"
        out += ["", line, ""]
        summary.append(line)
    out += ["### Accuracy on each axis (FRAME-P / strongest official method on that axis)", "",
            "| axis | " + " | ".join(f"{SHORT[m]} {RN[r]}" for m, r in cols) + " |", "|---|" + "---|" * len(cols)]
    for ax in AXES:
        out.append(f"| {ax} | " + " | ".join(
            f"{res[(name, m, r, ax, 'axis')]['acc']:.3f} / {res[(name, m, r, ax, 'axis')]['racc']:.3f}" for m, r in cols) + " |")
    out.append("")
out += ["## Summary", ""] + [f"- {s}" for s in summary]
txt = "\n".join(out)
if len(sys.argv) > 4:
    Path(sys.argv[4]).write_text(txt + "\n", encoding="utf-8")
print(txt)
