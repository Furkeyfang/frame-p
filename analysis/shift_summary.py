"""Experiment M1: how the predicted box moves when the M-RoPE ids of one
group of kept tokens are shifted (scripts/make_shift_sets.py: ref = row 0 outside the GT box, tgt = the GT box, plc =
as many random fill tokens, all = every kept token).

Per shift cell, against the zero-shift cell on the same samples (sparse: the base set's own gather cell, e.g.
given-only_gall_top_kpid; full image: the uncompressed baseline, which given keep-all with gather reproduces):
dy / dx = signed shift of the first box's centre in TOKEN units (dy = (cy - cy0) / H * gh, + = down; dx alike, + =
right), on the samples where both cells answered a box; mean with a bootstrap 95% CI over samples; Acc@0.5 of the cell
and its paired difference to the zero-shift cell.  Per (group, axis): the slope of the mean shift on the offset d
(least squares through the zero-shift point (0, 0), bootstrap over samples: resample, recompute every cell's mean,
refit).  Slope +1 on tgt = the box follows the target one for one (the ruler); slope -1 on ref = the box is read
relative to the reference (it moves the other way as far as the reference moves).

python -m analysis.shift_summary --preds $E/preds/v3 --roles $E/preds/v3_roles --split $E/data/v2_dev_singlebox.jsonl \
    --sets $E/sets_v3 --model qwen2.5-vl-7b --prefix sh_q25 --zero given-only_gall_top_kpid --ratio 0.111111 \
    [--prefix shf_q25 --zero none --ratio 1] --out report.md [--json cells.json]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from analysis.aggregate import per_sample_iou
from eval.schema import load_samples, read_jsonl

NAME = re.compile(r"^(?P<prefix>.+)_(?P<g>ref|tgt|plc|all|col|bot|vst|ftgt|fctl|fall|bd[0-7])_(?P<ax>[rc])(?P<s>[pm])(?P<d>\d+)$")
GROUP_TXT = {"ref": "reference (row 0)", "col": "column 0", "tgt": "target (GT box)", "plc": "placebo (random fill)",
             "all": "all kept", "bot": "last row",
             # 11-14 E2: the token before the image (seq_off) and feature shifts (feat_src; ids unchanged)
             "vst": "image-start token", "ftgt": "target features (top pad)", "fctl": "target features (bottom pad, control)",
             "fall": "all features (top pad)",
             # 11-14 E2b: horizontal band k of 8 by relative height (GT excluded)
             **{f"bd{k}": f"band {k + 1}/8 from the top" for k in range(8)}}


def rows_of(path: Path) -> dict:
    return {p["bench_id"]: p for p in read_jsonl(path)} if path.exists() else {}


def centre(p):
    if p.get("error") or not p.get("format_ok", True) or not p.get("boxes"):
        return None
    x1, y1, x2, y2 = p["boxes"][0][:4]
    return (x1 + x2) / 2, (y1 + y2) / 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--preds", "--roles", "--split", "--sets", "--model", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--prefix", nargs="+", required=True)
    ap.add_argument("--zero", nargs="+", required=True, help="zero-shift tag per prefix ('none' = the baseline)")
    ap.add_argument("--ratio", nargs="+", required=True, help="retain file per prefix, e.g. 0.111111 or 1")
    ap.add_argument("--json", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split) if not s.is_no_target and len(s.answers) == 1}
    rng = np.random.default_rng(0)
    L = [f"# Anchor shifts (M1) -- {a.model}", "",
         "dy / dx: shift of the first box's centre vs the zero-shift cell, in token rows / columns (+ = down / "
         "right), samples where both answered a box; [95% CI] bootstrap over samples.  Slope: mean shift per unit "
         "offset, fitted through (0, 0).", ""]
    dump = {}
    for prefix, zero, ratio in zip(a.prefix, a.zero, a.ratio):
        rfile = f"retain{ratio}.jsonl"
        zrows = rows_of(Path(a.preds) / a.model / "none" / "retain1.jsonl") if zero == "none" else \
            rows_of(Path(a.roles) / a.model / zero / rfile)
        cells = []
        for f in sorted(Path(a.sets).glob(f"{prefix}_*.jsonl")):
            m = NAME.match(f.stem)
            if not m or m["prefix"] != prefix:
                continue
            d = int(m["d"]) * (1 if m["s"] == "p" else -1)
            meta = {}
            geo = {}
            for r in read_jsonl(f):
                if "_meta" in r:
                    meta = r["_meta"]
                else:
                    geo[r["bench_id"]] = (r["gh"], r["gw"], r["k"])
            crows = rows_of(Path(a.roles) / a.model / f"given-{f.stem}_kpid" / rfile)
            if not crows:
                cells.append(dict(name=f.stem, g=m["g"], ax=m["ax"], d=d, missing=True))
                continue
            ids, dy, dx, acc_c, acc_z, kk = [], [], [], [], [], []
            for b, (gh, gw, k) in geo.items():
                pc, pz = crows.get(b), zrows.get(b)
                if pc is None or pz is None or b not in S or pc.get("error") or pz.get("error"):
                    continue
                s = S[b]
                acc_c.append(float(per_sample_iou(pc, s)[0] >= 0.5))
                acc_z.append(float(per_sample_iou(pz, s)[0] >= 0.5))
                cc, cz = centre(pc), centre(pz)
                kk.append(k)
                if cc is None or cz is None:
                    dy.append(np.nan); dx.append(np.nan)
                    continue
                dy.append((cc[1] - cz[1]) / s.heights[0] * gh)
                dx.append((cc[0] - cz[0]) / s.widths[0] * gw)
                ids.append(b)
            cells.append(dict(name=f.stem, g=m["g"], ax=m["ax"], d=d, n=len(acc_c), dy=np.array(dy),
                              dx=np.array(dx), acc_c=np.array(acc_c), acc_z=np.array(acc_z), k=float(np.mean(kk))))
        L += [f"## {prefix} (zero = {zero}, {rfile})", "",
              "| group | axis | offset | n | k moved | Acc | ΔAcc vs zero | dy [95% CI] | dx [95% CI] |",
              "|---|---|---|---|---|---|---|---|---|"]

        def mci(v):
            v = v[np.isfinite(v)]
            if not len(v):
                return "—"
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a.n_boot)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            return f"{v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"

        def ci(v):
            v = v[np.isfinite(v)]
            if not len(v):
                return [float("nan")] * 2
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(a.n_boot)]
            return [float(x) for x in np.percentile(bs, [2.5, 97.5])]

        for c in sorted(cells, key=lambda c: (list(GROUP_TXT).index(c["g"]), c["ax"], c["d"])):
            if c.get("missing"):
                L.append(f"| {c['g']} | {c['ax']} | {c['d']:+d} | not available |  |  |  |  |  |")
                continue
            dacc = c["acc_c"] - c["acc_z"]
            L.append(f"| {c['g']} | {c['ax']} | {c['d']:+d} | {c['n']} | {c['k']:.1f} | {c['acc_c'].mean():.3f} | "
                     f"{mci(dacc).replace('—', '')} | {mci(c['dy'])} | {mci(c['dx'])} |")
        L += ["", "| group | axis | slope of dy | slope of dx | cells |", "|---|---|---|---|---|"]
        for g in GROUP_TXT:
            for ax in ("r", "c"):
                cs = [c for c in cells if c["g"] == g and c["ax"] == ax and not c.get("missing")]
                if not cs:
                    continue
                d = np.array([c["d"] for c in cs], float)

                def slope(key, idx=None):
                    ys = [np.nanmean(c[key] if idx is None else c[key][idx]) for c in cs]
                    return float(np.dot(d, ys) / np.dot(d, d))
                n = min(c["n"] for c in cs)
                same = all(c["n"] == cs[0]["n"] for c in cs)
                out = []
                for key in ("dy", "dx"):
                    s0 = slope(key)
                    if same:
                        bs = []
                        for _ in range(a.n_boot):
                            idx = rng.integers(0, n, n)
                            bs.append(slope(key, idx))
                        lo, hi = np.percentile(bs, [2.5, 97.5])
                        out.append(f"{s0:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                    else:
                        out.append(f"{s0:+.3f}")
                L.append(f"| {GROUP_TXT[g]} | {ax} | {out[0]} | {out[1]} | {len(cs)} |")
                dump[f"{prefix}_{g}_{ax}"] = [dict(d=c["d"], dy=float(np.nanmean(c["dy"])), dx=float(np.nanmean(c["dx"])),
                                                   acc=float(c["acc_c"].mean()), n=c["n"], dy_ci=ci(c["dy"]),
                                                   dx_ci=ci(c["dx"]), dacc=float((c["acc_c"] - c["acc_z"]).mean()),
                                                   acc_zero=float(c["acc_z"].mean())) for c in cs]
                dump[f"{prefix}_{g}_{ax}_slope"] = out
        L.append("")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(dump, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
