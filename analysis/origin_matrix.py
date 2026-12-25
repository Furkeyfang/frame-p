"""E2 origin attribution matrix (11-14): one table, one protocol, for
every model.  Each cell is the slope of the predicted box centre (token rows per row of offset, + = down) when one
input channel is moved, against that base's zero-shift cell, on the samples where both answered a box (as
analysis/shift_summary.py, whose cells these are); [95% CI] = bootstrap over samples.

Channels (rows):
    tgt   target ids moved                      (the id-channel strength a; +1 = the box follows the ids one for one)
    ref   row-0 ids moved                       (G: a border group as origin; -a = the box is read against it)
    bot   last-row ids moved                    (G)
    plc   as many random context ids moved      (G: does any kept context serve as origin?)
    all   every visual id moved                 (O: = the text / special tokens moved the other way)
    vst   only the token before the image moved (O: is the out-of-grid origin this token?)
    F     target features moved 4 rows down minus the bottom-pad control (feature channel; ids unchanged)
    fall  every kept token's features moved 4 rows down (top pad), no control subtracted
Bases (columns per model): S = target + matched random, S+R = target + row 0, full = the uncompressed image;
scan (E2b) = the uncompressed image, one of eight horizontal bands moved (bd0 = top .. bd7 = bottom, GT excluded),
on a fixed 300-sample subset (data/v2_dev_singlebox_s300.jsonl).

python -m analysis.origin_matrix --out reports/v5/origin_matrix.md [--json ...]   (paths: the layout below, under $GRIP_ROOT)
"""
from __future__ import annotations

import os
import argparse
import json
import re
from pathlib import Path

import numpy as np

from analysis.shift_summary import NAME, centre, rows_of
from eval.schema import load_samples

E = os.environ.get("GRIP_ROOT", ".")
SPLIT = f"{E}/data/v2_dev_singlebox.jsonl"
# model -> (preds dir with none/retain1, roles dir with the given cells, sets dir, [(base tag, prefix, zero, ratio)])
MODELS = {
    "qwen2.5-vl-7b": (f"{E}/preds/v3", f"{E}/preds/v3_roles", f"{E}/sets_v3", [
        ("S", "shp_q25", "given-only_gall_rndgw_kpid", "0.111111"),
        ("S+R", "sh_q25", "given-only_gall_top_kpid", "0.111111"),
        ("full", "shf_q25", "none", "1"),
        ("scan", "sb_q25", "none", "1")]),
    "qwen3-vl-8b": (f"{E}/preds/v3", f"{E}/preds/v3_roles", f"{E}/sets_v3", [
        ("S", "shp_q3", "given-only_gall_q3_rndgw_kpid", "0.111111"),
        ("S+R", "sh_q3", "given-only_gall_q3_top_kpid", "0.111111"),
        ("full", "shf_q3", "none", "1"),
        ("scan", "sb_q3", "none", "1")]),
    "glm-4.6v-flash": (f"{E}/preds/v5_new", f"{E}/preds/v5_new", f"{E}/sets_glm", [
        ("S", "shn_glm", "given-only_gall_rndgw_kpid", "0.111111"),
        ("S+R", "shnt_glm", "given-only_gall_top_kpid", "0.111111"),
        ("full", "shnf_glm", "given-shnf_glm_base_kpid", "1"),
        ("scan", "sb_glm", "given-shnf_glm_base_kpid", "1")]),
    "mimo-vl-7b": (f"{E}/preds/v5_new", f"{E}/preds/v5_new", f"{E}/sets_mimo", [
        ("S", "shn_mimo", "given-only_gall_rndgw_kpid", "0.111111"),
        ("S+R", "shnt_mimo", "given-only_gall_top_kpid", "0.111111"),
        ("full", "shnf_mimo", "given-shnf_mimo_base_kpid", "1"),
        ("scan", "sb_mimo", "given-shnf_mimo_base_kpid", "1")]),
}
ROWS = ("tgt", "ref", "bot", "plc", "all", "vst", "F", "ftgt", "fctl", "fall") + tuple(f"bd{k}" for k in range(8))


def cell_dy(preds, roles, sets, model, prefix, zero, ratio, S):
    """{(group, d): {bench_id: dy}} for every row-axis cell of this prefix (dy in token rows, + = down)."""
    rfile = f"retain{ratio}.jsonl"
    z = rows_of(Path(preds) / model / "none" / "retain1.jsonl") if zero == "none" else \
        rows_of(Path(roles) / model / zero / rfile)
    out = {}
    for f in sorted(Path(sets).glob(f"{prefix}_*.jsonl")):
        m = NAME.match(f.stem)
        if not m or m["prefix"] != prefix or m["ax"] != "r":
            continue
        d = int(m["d"]) * (1 if m["s"] == "p" else -1)
        c = rows_of(Path(roles) / model / f"given-{f.stem}_kpid" / rfile)
        if not c:
            continue
        geo = {r["bench_id"]: r["gh"] for r in map(json.loads, open(f, encoding="utf-8")) if "_meta" not in r}
        dy = {}
        for b, gh in geo.items():
            pc, pz = c.get(b), z.get(b)
            if pc is None or pz is None or b not in S or pc.get("error") or pz.get("error"):
                continue
            cc, cz = centre(pc), centre(pz)
            if cc is None or cz is None:
                continue
            dy[b] = (cc[1] - cz[1]) / S[b].heights[0] * gh
        out[(m["g"], d)] = dy
    return out


def slopes(cells, rng, n_boot):
    """{row: (slope, lo, hi, n)}: least squares through (0, 0) over the group's offsets, on the samples every cell of
    the group answered; F = ftgt - fctl paired on their common samples.  Bootstrap over those samples."""
    groups = {}
    for (g, d), dy in cells.items():
        groups.setdefault(g, []).append((d, dy))
    out = {}
    if "ftgt" in groups and "fctl" in groups:          # F: paired difference of the two single-offset cells
        (d1, a), (d2, b) = groups["ftgt"][0], groups["fctl"][0]
        ids = sorted(set(a) & set(b))
        if ids:
            v = np.array([a[i] / d1 - b[i] / d2 for i in ids])
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
            out["F"] = (float(v.mean()), *map(float, np.percentile(bs, [2.5, 97.5])), len(ids))
    for g, cs in groups.items():
        ids = sorted(set.intersection(*[set(dy) for _, dy in cs]))
        if not ids:
            continue
        D = np.array([d for d, _ in cs], float)
        Y = np.array([[dy[i] for i in ids] for _, dy in cs])          # (cells, samples)
        fit = lambda y: float(np.dot(D, y.mean(1)) / np.dot(D, D))    # noqa: E731
        bs = [fit(Y[:, rng.integers(0, len(ids), len(ids))]) for _ in range(n_boot)]
        out[g] = (fit(Y), *map(float, np.percentile(bs, [2.5, 97.5])), len(ids))
    return out


def closure(scan, full, rng, n_boot):
    """Sum-rule check on the full image: the scan cells (tgt and bd0..bd7, all at +4) and the full-image all-visual
    cell (+4), paired on the samples every one of them answered.  None if a cell is missing."""
    need = [("tgt", 4)] + [(f"bd{k}", 4) for k in range(8)]
    if any(c not in scan for c in need) or ("all", 4) not in full:
        return None
    cells = [scan[c] for c in need] + [full[("all", 4)]]
    ids = sorted(set.intersection(*[set(d) for d in cells]))
    if not ids:
        return None
    Y = np.array([[d[i] / 4.0 for i in ids] for d in cells])          # (10, n): per-sample slope estimates
    def stats(y):
        s = y.mean(1)
        return s[0], s[1:9], s[9]
    s_tgt, s_bd, s_all = stats(Y)
    res = Y[0] + Y[1:9].sum(0) - Y[9]
    bt, br = [], []
    for _ in range(n_boot):
        j = rng.integers(0, len(ids), len(ids))
        bt.append(Y[0, j].mean())
        br.append(res[j].mean())
    ci = lambda v, b: (float(v), *map(float, np.percentile(b, [2.5, 97.5])), len(ids))          # noqa: E731
    w = [float(-x / s_tgt) for x in s_bd]
    w_O = float(s_all / s_tgt)
    return {"n": len(ids), "s_tgt": ci(s_tgt, bt), "w": w, "w_O": w_O, "sum_w": float(sum(w) + w_O),
            "residual": ci(res.mean(), br), "s_bd": [float(x) for x in s_bd], "s_all": float(s_all)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(SPLIT) if not s.is_no_target and len(s.answers) == 1}
    rng = np.random.default_rng(0)
    res, clos = {}, {}
    for model in a.models:
        preds, roles, sets, bases = MODELS[model]
        dys = {tag: cell_dy(preds, roles, sets, model, p, z, r, S) for tag, p, z, r in bases}
        res[model] = {tag: slopes(dys[tag], rng, a.n_boot) for tag in dys}
        clos[model] = closure(dys.get("scan", {}), dys.get("full", {}), rng, a.n_boot)
    fmt = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]" if t else "—"          # noqa: E731
    L = ["# Origin attribution matrix (E2)", "",
         "Slope of the box centre (token rows per row of offset, + = down) when one channel moves; [95% CI] bootstrap "
         "over samples.  F = target features 4 rows down minus the bottom-pad control.  — = not run.", ""]
    for model in a.models:
        L += [f"## {model}", "", "| channel | S (target + random) | S+R (target + row 0) | full image | scan (full, 300) |",
              "|---|---|---|---|---|"]
        for row in ROWS:
            vals = [res[model].get(t, {}).get(row) for t in ("S", "S+R", "full", "scan")]
            if any(vals):
                L.append(f"| {row} | " + " | ".join(fmt(v) for v in vals) + " |")
        L.append("")
    L += ["## Sum rule (full image, E2b)", "",
          "Translation invariance of RoPE (Prop. 3): moving the target, every band "
          "and every non-visual token by the same offset changes nothing, so to first order s_tgt + sum_k s_bd_k = s_all "
          "(s_all = every visual id moved = the non-visual tokens moved the other way).  Origin shares: w_k = -s_bd_k / "
          "s_tgt, w_O = s_all / s_tgt; they sum to 1 when the rule holds.  Residual = s_tgt + sum_k s_bd_k - s_all, "
          "paired over the samples every cell answered; [95% CI] bootstrap.", "",
          "| model | n | s_tgt | " + " | ".join(f"w_bd{k}" for k in range(8)) + " | w_O | sum w | residual |",
          "|---|---|---|" + "---|" * 8 + "---|---|---|"]
    for model in a.models:
        c = clos.get(model)
        if not c:
            L.append(f"| {model} | — | not run |" + " |" * 11)
            continue
        L.append(f"| {model} | {c['n']} | {fmt(c['s_tgt'])} | " + " | ".join(f"{c['w'][k]:+.2f}" for k in range(8))
                 + f" | {c['w_O']:+.2f} | {c['sum_w']:.2f} | {fmt(c['residual'])} |")
    L.append("")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps({"slopes": res, "closure": clos}, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
