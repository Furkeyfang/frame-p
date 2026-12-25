"""Component ladder of FRAME-P from cells that already exist (no new GPU run): Acc@0.5 per ratio on dev (preds/frame_dev,
4 ratios) and held-out (preds/frame_test, 1/9 and 1/18), each step's paired difference to the previous step with a
bootstrap 95% CI.  The steps differ per model because the probes differed (only cells that were run are used):
  FRAME r0     mid-layer pruning at IVC-Prune's layer, instruction-row attention, no frame   (frame-r0)
  + frame      row-0 frame, instruction rows                                                   (Qwen3 frame-r25)
  + pointer    answer prefix forced, score = 0.75 pointer + 0.25 instruction rows             (frame-r*-qm75)
  dropped probe  the same prefix as a probe removed at layer K (answer unconstrained)         (frame-r*-qd75)
  main (c)     the main configuration                                                         (r30 / r30 / r0 -qd75)
plus two single-ratio contrasts on Qwen2.5 dev 1/9 (FastV's query row; pruning at layer 8).
python -m analysis.paper.component_ladder [out.md]"""
import os
import sys
from pathlib import Path
import numpy as np
from analysis.frame_summary import correct_by_cell
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
RN = {1 / 3: "1/3", 2 / 9: "2/9", 1 / 9: "1/9", 1 / 18: "1/18"}
LADDER = {
    "qwen2.5-vl-7b": [("FRAME r0", "frame-r0_kpid"), ("+ pointer (forced prefix)", "frame-r0-qm75_kpid"),
                      ("main: dropped probe + frame 30%", "frame-r30-qd75_kpid")],
    "qwen3-vl-8b": [("FRAME r0", "frame-r0_kpid"), ("+ frame 25%", "frame-r25_kpid"),
                    ("+ pointer (forced prefix)", "frame-r25-qm75_kpid"), ("dropped probe", "frame-r25-qd75_kpid"),
                    ("main: frame 30%", "frame-r30-qd75_kpid")],
    "internvl3.5-8b": [("FRAME r0", "frame-r0_kpid"), ("+ pointer (forced prefix)", "frame-r0-qm75_kpid"),
                       ("main: dropped probe", "frame-r0-qd75_kpid"), ("(+ thumbnail frame 30%)", "frame-r30-qd75_kpid")],
}
CONTRAST = [("FastV's query row (last token)", "frame-r0-qlast_kpid"), ("prune at layer 8", "frame-k8-r0_kpid")]
SPLITS = (("dev", "v2_dev", "frame_dev", (1 / 3, 2 / 9, 1 / 9, 1 / 18)), ("held-out", "v2_test_rest", "frame_test", (1 / 9, 1 / 18)))
rng = np.random.default_rng(0)


def paired(a, b):
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids])
    bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d.mean(), lo, hi


out = ["# FRAME-P component ladder (Acc@0.5; Δ = paired difference to the previous row, bootstrap 95% CI)", ""]
for name, split, root, ratios in SPLITS:
    S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl")}
    out += [f"## {name} ({split})", ""]
    for model, steps in LADDER.items():
        cells = correct_by_cell(E / "preds" / root, model, S, lambda t: True)
        get = lambda tag, r: next((c for (t, rr), c in cells.items() if t == tag and abs(rr - r) < 1e-4), None)  # noqa: E731
        out += [f"### {model}", "", "| step | cell | " + " | ".join(RN[r] for r in ratios) + " |",
                "|---|---|" + "---|" * len(ratios)]
        prev = None
        for lab, tag in steps:
            row = []
            for r in ratios:
                c = get(tag, r)
                if c is None:
                    row.append("—"); continue
                s = f"{np.mean(list(c.values())):.3f}"
                p = get(prev, r) if prev and not lab.startswith("(") else None
                if p is not None:
                    d, lo, hi = paired(c, p)
                    s += f" ({d:+.3f} [{lo:+.3f}, {hi:+.3f}])"
                row.append(s)
            out.append(f"| {lab} | {tag} | " + " | ".join(row) + " |")
            if not lab.startswith("("):
                prev = tag
        if model == "qwen2.5-vl-7b" and name == "dev":
            base = get("frame-r0_kpid", 1 / 9)
            for lab, tag in CONTRAST:
                c = get(tag, 1 / 9)
                if c is not None and base is not None:
                    d, lo, hi = paired(c, base)
                    out.append(f"| contrast: {lab} | {tag} | 1/9 only: {np.mean(list(c.values())):.3f} "
                               f"({d:+.3f} [{lo:+.3f}, {hi:+.3f}] vs FRAME r0) | | | |")
        out.append("")
txt = "\n".join(out)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(txt + "\n", encoding="utf-8")
print(txt)
