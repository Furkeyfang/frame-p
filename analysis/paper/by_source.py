"""SOTA by source dataset family (appendix): FRAME-P vs the best in-budget official reference at 1/9 and 1/18, dev and
held-out pooled (each split keeps its own best reference, chosen on the whole split exactly as in multiple_comparisons.py; the
samples of the two splits are disjoint).  Per family: paired difference with bootstrap 95% CI.
python -m analysis.paper.by_source <q25 cell> <q3 cell> <ivl cell> [out.md]"""
import os
import re
import sys
from pathlib import Path
import numpy as np
from analysis.frame_summary import correct_by_cell, budget_use
from analysis.official import admissible
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
CELL = dict(zip(("qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b"), sys.argv[1:4]))
SHORT = {"qwen2.5-vl-7b": "Qwen2.5", "qwen3-vl-8b": "Qwen3", "internvl3.5-8b": "InternVL"}
RATIOS = {1 / 9: "1/9", 1 / 18: "1/18"}
SPLITS = (("v2_dev", "frame_dev", "v3"), ("v2_test_rest", "frame_test", "frame_test"))
FAM = [("refcocoplus", "RefCOCO+"), ("refcocog", "RefCOCOg"), ("grefcoco", "gRefCOCO"), ("refcoco", "RefCOCO"),
       ("paco", "PACO"), ("crowdhuman", "CrowdHuman"), ("visdrone", "VisDrone"), ("dior_rsvg", "DIOR-RSVG"),
       ("refl4", "Ref-L4"), ("flickr30k", "Flickr30k")]
rng = np.random.default_rng(0)


def family(ds):
    return next(name for p, name in FAM if ds.startswith(p))


pairs = {}                                         # (model, r) -> list of (family, ours, ref)
refname = {}
for split, ours_root, ref_root in SPLITS:
    S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl")}
    for model, cell in CELL.items():
        ours = correct_by_cell(E / "preds" / ours_root, model, S, lambda t: t == cell)
        is_ref = lambda t: admissible(t, model) and not t.startswith("frame")  # noqa: E731
        refs = correct_by_cell(E / "preds" / ref_root, model, S, is_ref)
        use = budget_use(E / "preds" / ref_root, model, is_ref)
        for r in RATIOS:
            o = next((c for (t, rr), c in ours.items() if abs(rr - r) < 1e-4), None)
            if o is None:
                continue
            rc = {t: c for (t, rr), c in refs.items() if abs(rr - r) < 1e-4 and len(c) >= 0.98 * len(o)}
            inb = [t for t in rc if not (next((v for (tt, rr), v in use.items() if tt == t and abs(rr - r) < 1e-4), float("nan")) > 1.02)]
            best = max(inb, key=lambda t: np.mean(list(rc[t].values())))
            refname.setdefault((model, r), []).append(best.replace("_kpid", ""))
            pairs.setdefault((model, r), []).extend((family(S[i].dataset), o[i], rc[best][i]) for i in sorted(set(o) & set(rc[best])))

cols = [(m, r) for m in CELL for r in RATIOS]
out = [f"# SOTA by source dataset family, dev + held-out pooled ({', '.join(f'{k} {v}' for k, v in CELL.items())})", "",
       "Δ = FRAME-P − best in-budget official reference of that split and ratio (references: "
       + "; ".join(f"{SHORT[m]} {RATIOS[r]} {'/'.join(refname[(m, r)])}" for m, r in cols)
       + "), paired bootstrap 95% CI; bold = CI above 0.  n = samples with a target (dev + held-out).", "",
       "| family | n | " + " | ".join(f"{SHORT[m]} {RATIOS[r]}" for m, r in cols) + " |", "|---|---|" + "---|" * len(cols)]
wins = {c: 0 for c in cols}
neg = {c: 0 for c in cols}
for _, fam in FAM:
    row, n = [], None
    for c in cols:
        x = [(o, rf) for f, o, rf in pairs[c] if f == fam]
        n = len(x)
        d = np.array([o - rf for o, rf in x])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        wins[c] += lo > 0
        neg[c] += hi < 0
        s = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        row.append(f"**{s}**" if lo > 0 else s)
    out.append(f"| {fam} | {n} | " + " | ".join(row) + " |")
out += ["", "CI above 0 (of 10 families): " + ", ".join(f"{SHORT[m]} {RATIOS[r]} {wins[(m, r)]}" for m, r in cols),
        "CI below 0: " + ", ".join(f"{SHORT[m]} {RATIOS[r]} {neg[(m, r)]}" for m, r in cols)]
txt = "\n".join(out)
if len(sys.argv) > 4:
    Path(sys.argv[4]).write_text(txt + "\n", encoding="utf-8")
print(txt)
