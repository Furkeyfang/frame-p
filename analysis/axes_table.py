"""Ability-axis table (paper Tab. 2) from aggregate.py's axes.csv.

python -m analysis.axes_table --report reports/v2dev_qwen2.5-vl-7b [--report ...] [--md out.md]

Per axis: n, uncompressed mIoU, AUC_abs of resize and of the mean over pruning methods (one position-id policy
each, the better one per method so the table is not driven by the re-index collapse), and the retained fraction
AUC_abs / uncompressed.  Only methods with all four ratios on every axis enter the mean.  L2 (no target) has no
IoU and is reported in the main table as N-acc.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval.metrics.iou import auc_log_ratio

AXES = ["S1", "S2", "S3", "S4", "L1", "G1", "D1", "P1"]
NAME = {"S1": "scale", "S2": "dense / distractors", "S3": "attribute / part", "S4": "relation",
        "L1": "long expression", "G1": "multi-target", "D1": "cross-domain", "P1": "all single-target"}
RATIOS = (1 / 18, 1 / 9, 2 / 9, 1 / 3)


def load(report: Path):
    cell = defaultdict(dict)                          # (method, axis) -> {ratio: miou}
    n = {}
    for r in csv.DictReader(open(report / "axes.csv", encoding="utf-8")):
        cell[(r["method"], r["axis"])][float(r["retain"])] = float(r["miou"])
        if r["method"] == "none":
            n[r["axis"]] = int(r["n"])
    return cell, n


def _auc(d):
    vals = {}
    for r in RATIOS:
        k = next((x for x in d if abs(x - r) < 1e-3), None)
        if k is None:
            return float("nan")
        vals[r] = d[k]
    return auc_log_ratio(vals)


def build(report: Path):
    cell, n = load(report)
    methods = sorted({m for m, _ in cell} - {"none", "resize"})
    bases = sorted({m.replace("_kpid", "").replace("_s0", "") for m in methods if not m.endswith(("_s1", "_s2"))})
    rows = []
    for ax in AXES:
        if ax not in n:
            continue
        base = cell[("none", ax)].get(1.0, float("nan"))
        rz = _auc(cell[("resize", ax)])
        per = []
        for b in bases:
            cands = [t for t in (b, f"{b}_kpid", f"{b}_s0", f"{b}_kpid_s0") if (t, ax) in cell]
            aucs = [_auc(cell[(t, ax)]) for t in cands]
            aucs = [a for a in aucs if not np.isnan(a)]
            if aucs:
                per.append(max(aucs))
        rows.append(dict(axis=ax, name=NAME[ax], n=n[ax], base=base, resize=rz, prune=float(np.mean(per)) if per else float("nan"),
                         n_methods=len(per)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="append", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    lines = []
    for rep in a.report:
        rows = build(Path(rep))
        lines += [f"### {Path(rep).name}", "",
                  "| axis | n | no compression | resize AUC_abs (kept) | pruning mean AUC_abs (kept) | methods |",
                  "|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: r["prune"] / r["base"] if r["base"] else 0):
            lines.append(f"| {r['axis']} {r['name']} | {r['n']} | {r['base']:.3f} | {r['resize']:.3f} ({r['resize'] / r['base']:.0%}) | "
                         f"{r['prune']:.3f} ({r['prune'] / r['base']:.0%}) | {r['n_methods']} |")
        lines.append("")
    out = "\n".join(lines)
    print(out)
    if a.md:
        Path(a.md).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
