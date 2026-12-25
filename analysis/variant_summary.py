"""X2 / X3 / X4: FRAME-P variants against the main configuration on dev.

For each model and ratio: Acc@0.5 of every variant cell on the samples with a target, the paired difference to the
reference cell (the main configuration, e.g. frame-r30-qd75_kpid) with a bootstrap 95% CI over samples (2000, seed 0),
fixed / broken counts, and the mean number of kept tokens (budget check).  Cells that miss rows are reported with
their row count and compared on the common samples.

python -m analysis.variant_summary --preds $E/preds/frame_dev --split $E/data/v2_dev.jsonl --model qwen2.5-vl-7b \
    --ref frame-r30-qd75_kpid --cells frame-r30-qd75-fr0l_kpid ... --ratios 0.111111 0.0555556 --out x2_q25.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis.aggregate import per_sample_iou
from eval.schema import load_samples, read_jsonl


def hits(path: Path, S) -> dict:
    out = {}
    if not path.exists():
        return out
    for p in read_jsonl(path):
        b = p.get("bench_id")
        if b in S and not p.get("error"):
            out[b] = (float(per_sample_iou(p, S[b])[0] >= 0.5), len(p.get("kept_indices") or []) or np.nan)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--preds", "--split", "--model", "--ref", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None, help="display names, one per cell")
    ap.add_argument("--json", default=None, help="also write the numbers as JSON")
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split) if not s.is_no_target}
    rng = np.random.default_rng(0)
    labels = a.labels or a.cells
    dump = {"model": a.model, "ref": a.ref, "split": Path(a.split).name, "ratios": {}}
    L = [f"# Variants vs {a.ref} -- {a.model} ({Path(a.split).name}, samples with a target)", "",
         "Δ = variant − reference, paired on the common samples; [95% CI] bootstrap; f / b = fixed / broken; "
         "bold = CI excludes 0.", ""]
    for r in a.ratios:
        ref = hits(Path(a.preds) / a.model / a.ref / f"retain{r}.jsonl", S)
        L += [f"## ratio {r} (reference {a.ref}: n {len(ref)}, Acc "
              f"{np.mean([v[0] for v in ref.values()]) if ref else float('nan'):.3f})", "",
              "| variant | n | kept | Acc | ref Acc (same samples) | Δ [95% CI] | f / b |", "|---|---|---|---|---|---|---|"]
        D = dump["ratios"][r] = {"ref": {"n": len(ref), "acc": float(np.mean([v[0] for v in ref.values()])) if ref else None, "kept": float(np.nanmean([v[1] for v in ref.values()])) if ref else None}, "cells": {}}
        for c, lab in zip(a.cells, labels):
            h = hits(Path(a.preds) / a.model / c / f"retain{r}.jsonl", S)
            ids = sorted(set(h) & set(ref))
            if not ids:
                L.append(f"| {lab} | 0 | not available |  |  |  |  |")
                continue
            x = np.array([h[i][0] for i in ids]); y = np.array([ref[i][0] for i in ids]); d = x - y
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            s = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            if lo > 0 or hi < 0:
                s = f"**{s}**"
            D["cells"][c] = {"label": lab, "n": len(ids), "partial": len(ids) < 0.98 * len(ref), "kept": float(np.nanmean([h[i][1] for i in ids])), "acc": float(x.mean()), "ref_acc": float(y.mean()), "d": float(d.mean()), "lo": float(lo), "hi": float(hi), "fixed": int(((x == 1) & (y == 0)).sum()), "broken": int(((x == 0) & (y == 1)).sum())}
            L.append(f"| {lab} | {len(ids)}{'' if len(ids) >= 0.98 * len(ref) else ' (partial)'} | "
                     f"{np.nanmean([h[i][1] for i in ids]):.1f} | {x.mean():.3f} | {y.mean():.3f} | {s} | "
                     f"{int(((x == 1) & (y == 0)).sum())} / {int(((x == 0) & (y == 1)).sum())} |")
        L.append("")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.json:
        import json
        Path(a.json).write_text(json.dumps(dump, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
