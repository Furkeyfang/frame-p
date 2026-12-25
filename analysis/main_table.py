"""Compact main table from aggregate.py's main.csv (+ multibox.csv / failure.csv when present).

python -m analysis.main_table --report reports/v2dev_q25 [--metric acc50|miou] [--md out.md] [--model qwen2.5-vl-7b]

Rows: one per method tag (re-index and _kpid separate), sorted by AUC_abs.  Columns: AUC_abs, the metric at
each ratio, collapse at 1/9, and (if available) no-target N-acc and multi-box F1 at 2/9.  With --model, a "setting"
column says which of a method's two cells is its official configuration (analysis/official.py).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from analysis.official import cell_label

RATIOS = ["0.333333", "0.222222", "0.111111", "0.0555556"]
LABEL = {"0.333333": "1/3", "0.222222": "2/9", "0.111111": "1/9", "0.0555556": "1/18"}


def _f(x, fmt="{:.3f}"):
    try:
        return fmt.format(float(x))
    except (TypeError, ValueError):
        return ""


def build(report: Path, metric: str = "acc50", model: str = None):
    main = list(csv.DictReader(open(report / "main.csv", encoding="utf-8")))
    by = {}
    for r in main:
        by.setdefault(r["method"], {})[r["retain"]] = r
    mb = {}
    if (report / "multibox.csv").exists() and (report / "multibox.csv").stat().st_size:
        for r in csv.DictReader(open(report / "multibox.csv", encoding="utf-8")):
            mb[(r["method"], r["retain"])] = r
    base = by.get("none", {}).get("1.0", {})
    head = ["method", "AUC_abs"] + [f"{metric}@{LABEL[r]}" for r in RATIOS] + ["collapse@1/9", "N-acc@2/9", "F1@2/9"]
    rows = []
    for m, d in by.items():
        if m == "none":
            continue
        auc = d.get("AUC", {}).get("auc_abs")
        nb = mb.get((m, "0.222222"), {})
        # a cell with > 5% failed predictions (e.g. CUDA OOM rows awaiting --retry-errors) is not a result: show it as
        # "err N%" and keep the method out of the AUC ranking
        bad = {r: d[r] for r in RATIOS if r in d and float(d[r].get("n_error") or 0) > 0.05 * max(1.0, float(d[r].get("n_pred") or 1))}
        if bad:
            auc = None
        rows.append([m, _f(auc)] + [(f"err {float(d[r]['n_error']) / max(1.0, float(d[r]['n_pred'])):.0%}" if r in bad
                                     else _f(d.get(r, {}).get(metric))) for r in RATIOS]
                    + [_f(d.get("0.111111", {}).get("collapse")), _f(nb.get("n_acc")), _f(nb.get("f1"))])
    rows.sort(key=lambda r: -(float(r[1]) if r[1] else -1))
    nb0 = mb.get(("none", "1.0"), {})
    rows.insert(0, ["none (100%)", ""] + [_f(base.get(metric))] + [""] * 3 + [_f(base.get("collapse")), _f(nb0.get("n_acc")), _f(nb0.get("f1"))])
    if model:
        head.insert(1, "setting")
        for r in rows:
            r.insert(1, "baseline" if r[0] == "none (100%)" else cell_label(r[0], model))
    return head, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--metric", default="acc50", choices=["acc50", "acc75", "miou"])
    ap.add_argument("--md", default=None)
    ap.add_argument("--model", default=None, help="label each cell official / variant / ... for this model")
    a = ap.parse_args(argv)
    head, rows = build(Path(a.report), a.metric, a.model)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    print("\n".join(md))
    if a.md:
        Path(a.md).write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
