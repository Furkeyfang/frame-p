"""Signed box-centre offset of FRAME-P frame variants (X2) and the horizontal centre of the kept row-0 tokens.

Tests the shift law on the frame shapes: if the model reads x relative to the kept row-0 tokens, a frame whose row-0
tokens sit left of the image centre (fr0l) should push the predicted box right, by about -slope x (centroid shift).

Per sample (single image, one GT box, a kept set with at least one row-0 token for the centroid):
  dx, dy = (predicted box centre - GT box centre) in token columns / rows;
  c0     = mean column of the kept row-0 tokens - (gw - 1) / 2, in token columns.
Per variant: mean dx, dy, c0 and the paired differences to the reference with bootstrap 95% CIs, plus the per-sample
regression slope of (dx_variant - dx_ref) on (c0_variant - c0_ref).

python -m analysis.frame_bias --preds $E/preds/frame_dev --split $E/data/v2_dev.jsonl --model qwen3-vl-8b \
    --ref frame-r30-qd75_kpid --cells frame-r30-qd75-fr0l_kpid ... --labels left_to_right ... \
    --ratios 0.111111 0.0555556 --out x.md --json x.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eval.schema import load_samples, read_jsonl


def boot(v, n_boot=2000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_sample(path, S):
    out = {}
    if not Path(path).exists():
        return out
    for p in read_jsonl(path):
        b = p.get("bench_id")
        if b not in S or p.get("error") or not p.get("boxes"):
            continue
        g = p.get("visual_grids")
        if not g or len(g) != 1:
            continue
        _, gh, gw = g[0]
        s = S[b]
        x1, y1, x2, y2 = p["boxes"][0][:4]
        a = s.answers[0]
        dx = ((x1 + x2) / 2 - (a[0] + a[2]) / 2) / s.widths[0] * gw
        dy = ((y1 + y2) / 2 - (a[1] + a[3]) / 2) / s.heights[0] * gh
        k = p.get("kept_indices") or []
        r0 = [i for i in k if 0 <= i < gw]
        c0 = (float(np.mean(r0)) - (gw - 1) / 2) if r0 else float("nan")
        W, H = s.widths[0], s.heights[0]
        iw = max(0.0, min(x2, a[2]) - max(x1, a[0]))
        ih = max(0.0, min(y2, a[3]) - max(y1, a[1]))
        inter = iw * ih
        union = (x2 - x1) * (y2 - y1) + (a[2] - a[0]) * (a[3] - a[1]) - inter
        hit = float(union > 0 and inter / union >= 0.5)
        gx = (a[0] + a[2]) / 2 / W               # GT centre, fraction of the image width
        gy = (a[1] + a[3]) / 2 / H
        out[b] = (dx, dy, c0, len(r0), gw, hit, gx, gy)
    return out


def bin_table(ref, var, lab, key, name):
    """ΔAcc and Δdx / Δdy by the GT centre's third of the image along x (key 6) or y (key 7)."""
    common = sorted(set(var) & set(ref))
    rows = []
    for lo, hi, tag in ((0, 1 / 3, "first third"), (1 / 3, 2 / 3, "middle third"), (2 / 3, 1.01, "last third")):
        bs = [b for b in common if lo <= ref[b][key] < hi]
        if not bs:
            continue
        acc_r = np.mean([ref[b][5] for b in bs]); acc_v = np.mean([var[b][5] for b in bs])
        d = np.array([var[b][5] - ref[b][5] for b in bs]); l, h = boot(d)
        ddx = np.mean([var[b][0] - ref[b][0] for b in bs]); ddy = np.mean([var[b][1] - ref[b][1] for b in bs])
        rows.append(f"| {lab} | {name} {tag} | {len(bs)} | {acc_r:.3f} | {acc_v:.3f} | {d.mean():+.3f} [{l:+.3f}, {h:+.3f}] | "
                    f"{ddx:+.2f} | {ddy:+.2f} |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--ratios", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    assert len(a.cells) == len(a.labels)
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.widths) == 1}
    root = Path(a.preds) / a.model
    lines = [f"# Frame variants: signed box offset and row-0 centre -- {a.model}", "",
             "dx / dy = predicted minus GT box centre (token columns / rows); c0 = mean column of the kept row-0 "
             "tokens minus the image centre (columns); Δ = variant minus reference on the common samples, "
             "[95% CI] bootstrap; slope = regression of Δdx on Δc0 over samples.", ""]
    dump = {"model": a.model, "ref": a.ref, "ratios": {}}
    for r in a.ratios:
        ref = per_sample(root / a.ref / f"retain{r}.jsonl", S)
        rv = np.array([v[:3] for v in ref.values()]) if ref else np.zeros((0, 3))
        lines += [f"## ratio {r} (reference {a.ref}: n {len(ref)}, dx {np.nanmean(rv[:, 0]) if len(rv) else float('nan'):+.2f}, "
                  f"dy {np.nanmean(rv[:, 1]) if len(rv) else float('nan'):+.2f}, c0 {np.nanmean(rv[:, 2]) if len(rv) else float('nan'):+.2f})", "",
                  "| variant | n | row-0 kept | c0 | Δc0 | dx | Δdx [95% CI] | dy | Δdy [95% CI] | slope Δdx/Δc0 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        dump["ratios"][r] = {"ref": {"n": len(ref)}, "cells": {}}
        for cell, lab in zip(a.cells, a.labels):
            var = per_sample(root / cell / f"retain{r}.jsonl", S)
            common = sorted(set(var) & set(ref))
            if not common:
                lines.append(f"| {lab} | 0 | not available |  |  |  |  |  |  |  |")
                continue
            V = np.array([var[b][:4] for b in common], float)
            R = np.array([ref[b][:4] for b in common], float)
            ddx, ddy = V[:, 0] - R[:, 0], V[:, 1] - R[:, 1]
            dc = V[:, 2] - R[:, 2]
            ok = np.isfinite(dc)
            slope = float(np.polyfit(dc[ok], ddx[ok], 1)[0]) if ok.sum() > 10 and np.std(dc[ok]) > 1e-6 else float("nan")
            lx, hx = boot(ddx)
            ly, hy = boot(ddy)
            row = {"label": lab, "n": len(common), "r0": float(V[:, 3].mean()), "c0": float(np.nanmean(V[:, 2])),
                   "dc0": float(np.nanmean(dc)), "dx": float(V[:, 0].mean()), "ddx": float(ddx.mean()), "ddx_ci": [lx, hx],
                   "dy": float(V[:, 1].mean()), "ddy": float(ddy.mean()), "ddy_ci": [ly, hy], "slope": slope,
                   "partial": len(common) < len(ref)}
            dump["ratios"][r]["cells"][cell] = row
            def b(v, lo, hi):
                s = f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                return f"**{s}**" if lo > 0 or hi < 0 else s
            lines.append(f"| {lab}{' (partial)' if row['partial'] else ''} | {len(common)} | {row['r0']:.1f} | "
                         f"{row['c0']:+.2f} | {row['dc0']:+.2f} | {row['dx']:+.2f} | {b(row['ddx'], lx, hx)} | "
                         f"{row['dy']:+.2f} | {b(row['ddy'], ly, hy)} | {slope:+.3f} |")
        lines += ["", f"### ratio {r}: by where the target is (GT centre in thirds of the image; ΔAcc paired, IoU ≥ 0.5)", "",
                  "| variant | target in | n | ref Acc | Acc | ΔAcc [95% CI] | Δdx | Δdy |", "|---|---|---|---|---|---|---|---|"]
        for cell, lab in zip(a.cells, a.labels):
            var = per_sample(root / cell / f"retain{r}.jsonl", S)
            if not set(var) & set(ref):
                continue
            lines += bin_table(ref, var, lab, 6, "x") + bin_table(ref, var, lab, 7, "y")
        lines.append("")
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(dump, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
