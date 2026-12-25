"""New models on GRIP-v2 dev: GLM-4.6V-Flash and MiMo-VL-7B-RL-2508.

python -m analysis.newmodels_summary --preds $E/preds/v5_new --split $E/data/v2_dev.jsonl [--out f.md]

Same metric as the main table (analysis/frame_summary.correct_by_cell: Acc@0.5 over the samples with a target, per-sample
IoU of eval.metrics) and the same paired bootstrap (frame_summary.paired).  Per model:
  N1  the uncompressed accuracy;
  N2  the controlled keep sets at 1/9 (make_role_sets 'only' / 'frame' / 'dissect'): the whole target + random fill to
      ceil(N / 9); the target + row 0 / + the last row (kept entirely, then the same fill); the target + as many random
      non-row-0 tokens as row 0 adds (only_gall_rndgw, |keep| = only_gall_top's sample for sample: the placebo of the
      paper's row-0 claim).  Kept and re-indexed ids; paired differences of row 0 / last row against that placebo;
  N3  every method cell at 1/9 and 1/18 with its budget use; FRAME-P (frame-r30-qd75) and FRAME r0 against the best
      in-budget baseline of the same ratio (budget use <= 1.02, >= 98% of the rows), paired bootstrap 95% CI;
      with the pointer-only cell (frame-r0-qd75) also the frame / pointer ablation (ABL).
      Every method cell of these two models runs with the original position ids kept (tag <m>_kpid), also
      PyramidDrop, whose official code re-indexes (analysis/official.py); its row is labelled accordingly.
Cells still running are shown with their row count (n); a comparison needs both cells complete."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from analysis.frame_summary import budget_use, correct_by_cell, paired
from eval.schema import load_samples

MODELS = ["glm-4.6v-flash", "mimo-vl-7b"]
# frame-r0-qd75 = pointer only, no frame (the InternVL FRAME-P setting).  It is one of
# ours, never a baseline: it must stay out of the best-baseline pool below.
OURS = ["frame-r30-qd75_kpid", "frame-r0-qd75_kpid", "frame-r0_kpid"]
NAMES = {"none": "Uncompressed", "random_kpid": "Random", "resize": "Resize", "visionzip_kpid": "VisionZip",
         "divprune_kpid": "DivPrune", "fastv_kpid": "FastV", "fastv_rows_kpid": "FastV (row recomputed)",
         "pdrop_kpid": "PyramidDrop (ids kept)", "ivcprune_kpid": "IVC-Prune", "frame-r0_kpid": "FRAME r0",
         "frame-r0-qd75_kpid": "FRAME pointer only", "frame-r30-qd75_kpid": "FRAME-P (ours)"}
# ablation: what the frame adds on top of the pointer, and what the pointer adds on top of neither (paired, same rows)
ABL = [("frame-r30-qd75_kpid", "frame-r0-qd75_kpid", "frame (FRAME-P minus pointer only)"),
       ("frame-r0-qd75_kpid", "frame-r0_kpid", "pointer (pointer only minus FRAME r0)")]
SETS = [("given-only_gall", "target + random fill"), ("given-only_gall_rndgw", "target + matched random"),
        ("given-only_gall_top", "target + row 0"), ("given-only_gall_bottom", "target + last row")]
REF, DIFFS = "target + matched random", ["target + row 0", "target + last row"]     # the paper's placebo


def base(tag: str) -> str:
    return re.sub(r"_s\d+$", "", tag)


def at(cells: dict, tag: str, r: float):
    """The cell (tag, r): ratios come from file names (retain0.111111), so match within 1e-4, never exactly."""
    return next((v for (t, rr), v in cells.items() if t == tag and abs(rr - r) < 1e-4), None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None, help="the same numbers for the paper (figures/make_newmodels_table.py)")
    a = ap.parse_args(argv)
    samples = {s.bench_id: s for s in load_samples(a.split)}
    n_t = sum(not s.is_no_target for s in samples.values())
    L = [f"# New models on GRIP-v2 dev ({n_t} samples with a target, Acc@0.5)", ""]
    res = {"n_target": n_t, "models": {}}
    acc = lambda v: float(np.mean(list(v.values())))                                     # noqa: E731
    for model in MODELS:
        if not (Path(a.preds) / model).exists():
            L += [f"## {model}: no predictions yet", ""]
            continue
        J = res["models"][model] = {"n1": None, "n2": [], "n3": [], "comps": []}
        cells = correct_by_cell(Path(a.preds), model, samples, lambda t: True)
        use = budget_use(Path(a.preds), model, lambda t: True)
        cells = {(base(t), r): v for (t, r), v in cells.items()}
        use = {(base(t), r): v for (t, r), v in use.items()}
        L += [f"## {model}", ""]
        unc = cells.get(("none", 1.0))
        if unc:
            L += [f"N1 uncompressed: **{100 * np.mean(list(unc.values())):.1f}** (n={len(unc)})", ""]
            J["n1"] = {"acc": acc(unc), "n": len(unc)}
        # N2
        rows = []
        for pol, suf in (("kept ids", "_kpid"), ("re-indexed ids", "")):
            got = {nm: at(cells, t + suf, 1 / 9) for t, nm in SETS}
            if not any(got.values()):
                continue
            rows.append(f"| {pol} | " + " | ".join(f"{100 * np.mean(list(v.values())):.1f} (n={len(v)})" if v else "--"
                                                   for v in got.values()) + " |")
            for (t, nm) in SETS:
                if got[nm]:
                    J["n2"].append({"policy": pol, "set": t + suf, "name": nm, "acc": acc(got[nm]), "n": len(got[nm])})
            for t, nm in SETS:
                if nm not in DIFFS:
                    continue
                p = paired(got[nm], got[REF]) if got[nm] and got[REF] else None
                if p:
                    J["n2"].append({"policy": pol, "set": t + suf, "name": nm + " minus matched random",
                                    **{k: float(v) for k, v in p.items()}})
                    rows.append(f"| {pol}: {nm} minus matched random | {100 * p['d']:+.1f} [{100 * p['lo']:+.1f}, "
                                f"{100 * p['hi']:+.1f}] (n={p['n']}) |" + " |" * (len(SETS) - 1))
        if rows:
            L += ["N2 controlled keep sets at 1/9 (single-image, single-box samples):", "",
                  "| | " + " | ".join(nm for _, nm in SETS) + " |", "|---" * (len(SETS) + 1) + "|"] + rows + [""]
        # N3
        tags = sorted({t for t, r in cells if r < 1 and not t.startswith("given")},
                      key=lambda t: list(NAMES).index(t) if t in NAMES else 99)
        if tags:
            L += ["N3 methods (Acc@0.5; budget use = kept / ceil(N r)):", "", "| Method | 1/9 | 1/18 |", "|---|---|---|"]
            for t in tags:
                c = []
                for r in (1 / 9, 1 / 18):
                    v = at(cells, t, r)
                    u = at(use, t, r)
                    u = float("nan") if u is None else u
                    c.append("--" if v is None else f"{100 * np.mean(list(v.values())):.1f} (n={len(v)}, use {u:.2f})")
                    if v is not None:
                        J["n3"].append({"tag": t, "name": NAMES.get(t, t), "ratio": r, "acc": acc(v), "n": len(v),
                                        "use": None if np.isnan(u) else float(u)})
                L.append(f"| {NAMES.get(t, t)} | " + " | ".join(c) + " |")
            L.append("")
            n_full = len(unc) if unc else 0
            for r, rn in ((1 / 9, "1/9"), (1 / 18, "1/18")):
                refs = {t: v for (t, rr), v in cells.items() if abs(rr - r) < 1e-4 and t not in OURS
                        and not t.startswith("given") and t != "none" and use.get((t, rr), 1) <= 1.02
                        and len(v) >= 0.98 * n_full}
                if not refs:
                    continue
                best = max(refs, key=lambda t: np.mean(list(refs[t].values())))
                for o in OURS:
                    ov = at(cells, o, r)
                    if ov and len(ov) >= 0.98 * n_full:
                        p = paired(ov, refs[best])
                        J["comps"].append({"ratio": r, "ours": o, "best": best,
                                           **{k: float(v) for k, v in p.items()}})
                        L.append(f"- {rn}: {NAMES[o]} {100 * p['a']:.1f} vs best baseline {NAMES.get(best, best)} "
                                 f"{100 * p['b']:.1f}: {100 * p['d']:+.1f} [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] "
                                 f"(fixed {p['fixed']}, broken {p['broken']})")
            L.append("")
            for r, rn in ((1 / 9, "1/9"), (1 / 18, "1/18")):
                for x, y, what in ABL:
                    xv, yv = at(cells, x, r), at(cells, y, r)
                    if xv and yv and len(xv) >= 0.98 * n_full and len(yv) >= 0.98 * n_full:
                        p = paired(xv, yv)
                        J.setdefault("ablation", []).append({"ratio": r, "a_tag": x, "b_tag": y, "what": what,
                                                             **{k: float(v) for k, v in p.items()}})
                        L.append(f"- {rn} {what}: {100 * p['a']:.1f} vs {100 * p['b']:.1f}: {100 * p['d']:+.1f} "
                                 f"[{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] (fixed {p['fixed']}, broken {p['broken']})")
            if J.get("ablation"):
                L.append("")
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
