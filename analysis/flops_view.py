"""Compute-matched view of the main table: relative LLM prefill FLOPs vs accuracy.

Comparing methods at the same keep RATIO is unfair across stages: a method that prunes at LLM layer k
lets the first k layers process every token (IVC-Prune k=16, PyramidDrop-single k=8, FastV/SparseVLM k=2,
S2Prune k=1), while encoder-stage methods and resize shrink the sequence for all layers.  This script
puts every (method, ratio) cell on a common x-axis:

    rel_flops = prefill_flops(method) / prefill_flops(no compression)      (LLM decoder only)

using the measured visual token counts and an estimated text length.  The vision tower is identical for
all pruning methods; resize ALSO shrinks the vision tower, so a second, end-to-end view adds tower + merger FLOPs.
Outputs a per-cell table and, per method family, mIoU interpolated at fixed FLOPs budgets.

python -m analysis.flops_view --report reports/v2dev_qwen2.5-vl-7b --preds preds/v2 --model qwen2.5-vl-7b
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from eval.schema import read_jsonl
from eval.metrics.efficiency import (prefill_flops, vit_flops, QWEN25_VL_7B, QWEN25_VL_3B, QWEN3_VL_8B, INTERNVL35_8B,
                                     QWEN25_VL_7B_VIT, QWEN25_VL_3B_VIT, QWEN3_VL_8B_VIT, INTERNVL35_8B_VIT)
from eval.methods import get_method

CFG = {"qwen2.5-vl-7b": QWEN25_VL_7B, "qwen2.5-vl-3b": QWEN25_VL_3B, "qwen3-vl-8b": QWEN3_VL_8B, "internvl3.5-8b": INTERNVL35_8B}
VIT = {"qwen2.5-vl-7b": QWEN25_VL_7B_VIT, "qwen2.5-vl-3b": QWEN25_VL_3B_VIT, "qwen3-vl-8b": QWEN3_VL_8B_VIT,
       "internvl3.5-8b": INTERNVL35_8B_VIT}
TEXT_TOKENS = 70          # prompt + template, measured order of magnitude for the grounding prompts
TAG = re.compile(r"^(?P<base>.+?)(?P<pol>_kpid|_coarsen)?(_s\d+)?$")


def cell_flops(base: str, ratio: float, n_vis: float, cfg, vit=None, eff_ratio=None) -> float:
    """Relative prefill FLOPs of one (method, ratio) cell.  LLM decoder only, or end-to-end
    (vision tower + merger + LLM) when `vit` is given: pruning methods pay the full tower, resize and the
    resize half of hyb- shrink it.  eff_ratio: measured tokens-kept fraction of an input-stage cell
    (InternVL tiles quantise resize, so its nominal ratio is not what it spends)."""
    m = get_method(base, ratio)
    if eff_ratio is not None and m.stage == "input":
        m.ratio = eff_ratio
    pre = getattr(m, "pre_resize", None)
    if vit is None:
        return _llm_rel(m, pre, n_vis, cfg)
    n_tower = n_vis * (m.ratio if m.stage == "input" else (pre or 1.0))
    full = prefill_flops(int(n_vis + TEXT_TOKENS), cfg) + vit_flops(n_vis, vit)
    llm = _llm_rel(m, pre, n_vis, cfg) * prefill_flops(int(n_vis + TEXT_TOKENS), cfg)
    return (llm + vit_flops(n_tower, vit)) / full


def _llm_rel(m, pre, n_vis: float, cfg) -> float:
    full = prefill_flops(int(n_vis + TEXT_TOKENS), cfg)
    if hasattr(m, "stages_for"):                 # multi-stage (PyramidDrop): sum the per-stage segments
        per_layer = lambda n: prefill_flops(int(n), cfg) / cfg.n_layers
        bounds = [0] + list(m.stages_for(cfg.n_layers)) + [cfg.n_layers]
        tot = sum((bounds[i + 1] - bounds[i]) * per_layer(n_vis * m.ratio_list[i] + TEXT_TOKENS) for i in range(len(bounds) - 1))
        return tot / full
    n_after = int(np.ceil(n_vis * m.ratio) + TEXT_TOKENS)
    if m.stage == "input":                       # resize: fewer tokens everywhere
        return prefill_flops(n_after, cfg) / full
    if pre is not None:                          # hyb-: resize to pre, then select ratio-of-resized
        n_after = int(np.ceil(n_vis * pre * m.ratio) + TEXT_TOKENS)
    if m.stage == "encoder":
        return prefill_flops(n_after, cfg) / full
    k = (m.layer_for(cfg.n_layers, getattr(cfg, "name", "")) if hasattr(m, "layer_for") else m.layer) or 0
    n0 = int((n_vis * pre if pre else n_vis) + TEXT_TOKENS)
    return prefill_flops(n0, cfg, prune_layer=k, n_tokens_after=n_after) / full


def _measured_ratio(cell_dir: Path, ratio: float, none_full: dict):
    """Mean kept visual tokens of a cell / mean uncompressed tokens on the same samples (None if no preds)."""
    f = next((p for p in cell_dir.glob("retain*.jsonl") if abs(float(p.stem[6:]) - ratio) < 1e-3), None)
    if f is None:
        return None
    kept, full = [], []
    for r in read_jsonl(f):
        if r.get("n_visual_tokens_kept") and r["bench_id"] in none_full:
            kept.append(r["n_visual_tokens_kept"]); full.append(none_full[r["bench_id"]])
    return float(np.sum(kept) / np.sum(full)) if kept else None


def _section(title, cells, budgets, base_miou):
    lines = [f"### {title}", "",
             "| method | " + " | ".join(f"mIoU@{b:.0%} FLOPs" for b in budgets) + " | min rel FLOPs reached |",
             "|---|" + "---|" * (len(budgets) + 1)]
    summary = []
    for tag, pts in cells.items():
        pts = sorted(pts)
        fx = np.array([p[0] for p in pts]); my = np.array([p[2] for p in pts])
        vals = [float(np.interp(b, fx, my)) if fx.min() <= b <= fx.max() else float("nan") for b in budgets]
        summary.append((tag, vals, fx.min()))
    summary.sort(key=lambda t: -np.nan_to_num(t[1][1], nan=-1))
    for tag, vals, fmin in summary:
        lines.append(f"| {tag} | " + " | ".join("—" if np.isnan(v) else f"{v:.3f}" for v in vals) + f" | {fmin:.3f} |")
    # Pareto front over every (method, ratio) cell plus the uncompressed model (rel FLOPs 1.0)
    allpts = [(f, mi, tag, ratio) for tag, pts in cells.items() for (f, ratio, mi, ac) in pts] + [(1.0, base_miou, "none", 1.0)]
    front, best = [], -1.0
    for f, mi, tag, ratio in sorted(allpts, key=lambda p: (round(p[0], 6), -p[1])):
        if mi > best:
            front.append((f, mi, tag, ratio)); best = mi
    lines += ["", "Pareto front (lowest compute first; each point beats every cheaper one):",
              "| rel FLOPs | mIoU | method | ratio |", "|---|---|---|---|"]
    lines += [f"| {f:.3f} | {mi:.3f} | {tag} | {ratio:.3g} |" for f, mi, tag, ratio in front]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True); ap.add_argument("--preds", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--budgets", type=float, nargs="*", default=[0.2, 0.25, 0.3, 0.4])
    ap.add_argument("--budgets-e2e", type=float, nargs="*", default=[0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    cfg, vit = CFG[a.model], VIT[a.model]
    base_rows = list(read_jsonl(Path(a.preds) / a.model / "none" / "retain1.jsonl"))
    n_vis = float(np.mean([r["n_visual_tokens_full"] for r in base_rows if r.get("n_visual_tokens_full")]))
    main_rows = list(csv.DictReader(open(Path(a.report) / "main.csv", encoding="utf-8")))
    base_miou = float(next(r["miou"] for r in main_rows if r["method"] == "none" and r["retain"] == "1.0"))
    none_full = {r["bench_id"]: r["n_visual_tokens_full"] for r in base_rows if r.get("n_visual_tokens_full")}
    cells = {"llm": {}, "e2e": {}}
    for r in main_rows:
        if r["retain"] in ("AUC", "1.0"):
            continue
        tag, ratio = r["method"], float(r["retain"])
        base = TAG.match(tag)["base"]
        eff = _measured_ratio(Path(a.preds) / a.model / tag, ratio, none_full) if base == "resize" else None
        try:
            fl, fe = cell_flops(base, ratio, n_vis, cfg, eff_ratio=eff), cell_flops(base, ratio, n_vis, cfg, vit, eff)
        except Exception:
            continue
        cells["llm"].setdefault(tag, []).append((fl, ratio, float(r["miou"]), float(r["acc50"])))
        cells["e2e"].setdefault(tag, []).append((fe, ratio, float(r["miou"]), float(r["acc50"])))
    vit_share = vit_flops(n_vis, vit) / (vit_flops(n_vis, vit) + prefill_flops(int(n_vis + TEXT_TOKENS), cfg))
    lines = [f"mean visual tokens (no compression) = {n_vis:.0f}; text tokens assumed = {TEXT_TOKENS}; "
             f"vision tower share of uncompressed prefill = {vit_share:.1%}", ""]
    lines += _section("LLM prefill FLOPs only", cells["llm"], a.budgets, base_miou) + [""]
    lines += _section("End-to-end: vision tower + merger + LLM prefill", cells["e2e"], a.budgets_e2e, base_miou)
    lines += ["", "per-cell: | method | ratio | rel FLOPs (LLM) | rel FLOPs (end-to-end) | mIoU | Acc@0.5 |",
              "|---|---|---|---|---|---|"]
    for tag in sorted(cells["llm"]):
        for (fl, ratio, mi, ac), (fe, *_ ) in sorted(zip(cells["llm"][tag], cells["e2e"][tag]), key=lambda p: -p[0][1]):
            lines.append(f"| {tag} | {ratio:.3g} | {fl:.3f} | {fe:.3f} | {mi:.3f} | {ac:.3f} |")
    out = "\n".join(lines)
    print(out)
    if a.md:
        Path(a.md).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
