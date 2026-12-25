"""Origin probe, phase 2 (2026-11-18): how InternVL3.5's box moves when the 1-D ids or the features of one group of
kept tokens are shifted (scripts/make_shift_sets_ivl.py).  analysis.shift_summary for the tiled layout.

Per cell, against the zero-shift cell of its prefix on the same samples (both answered a box): dy = shift of the first
box's centre along the height in rows of the moved group's own grid, (cy - cy0) / H * unit_rows (+ = down; unit_rows
is on every set line: 16 * tile_rows for tile groups, all and vst; 16 for thumbnail groups), mean with a bootstrap
95% CI over samples; Acc@0.5 and its paired difference to the zero cell (bootstrap CI).  Per group: slope = rows the
box moves per row of offset, least squares through (0, 0) over the group's cells, with a CI when the cells share
their samples.  Feature groups: slope = dy / d of the cell, and F = ftgt - fctl (fthm - fthc) paired on the shared
samples.  Reading: +1 on tgt = the box follows the target's ids; -1 on thm = the box is read relative to the
thumbnail's ids; a slope near 0 everywhere on the id groups with F > 0 = the position is read from the features.

python -m analysis.shift_ivl --roles $E/preds/v6_ivl_probe --split $E/data/v2_dev_singlebox.jsonl --sets $E/sets_ivl \
    --prefix shi_t shi_s shif --zero shi_t_zero shi_s_zero shif_zero --ratio 0.111111 0.111111 1 \
    --out reports/v6/shift_ivl.md --json reports/v6/shift_ivl.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from analysis.aggregate import per_sample_iou
from eval.schema import load_samples, read_jsonl

MODEL = "internvl3.5-8b"
NAME = re.compile(r"^(?P<prefix>.+)_(?P<g>tgt|tgh|thm|plc|all|vst|ftgt|fctl|fthm|fthc)_r(?P<s>[pm])(?P<d>\d+)$")
GROUP_TXT = {"tgt": "target, tile tokens (ids)", "tgh": "target, thumbnail tokens (ids)", "thm": "thumbnail (ids)",
             "plc": "placebo: random tile tokens (ids)", "all": "all kept visual tokens (ids)",
             "vst": "image-start token (id)", "ftgt": "target tile features (content moved down)",
             "fctl": "target tile features (control: bottom blanked)", "fthm": "thumbnail features (content moved down)",
             "fthc": "thumbnail features (control: bottom blanked)"}
PAIRS = (("ftgt", "fctl"), ("fthm", "fthc"))


def rows_of(path: Path) -> dict:
    return {p["bench_id"]: p for p in read_jsonl(path)} if path.exists() else {}


def centre(p):
    if p.get("error") or not p.get("format_ok", True) or not p.get("boxes"):
        return None
    x1, y1, x2, y2 = p["boxes"][0][:4]
    return (x1 + x2) / 2, (y1 + y2) / 2


def boot(v, rng, n_boot):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    bs = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def fmt(t, k=2):
    return "—" if not np.isfinite(t[0]) else f"{t[0]:+.{k}f} [{t[1]:+.{k}f}, {t[2]:+.{k}f}]"


def load_cell(set_file: Path, roles: Path, rfile: str, zrows: dict, S: dict):
    """-> dict(ids, dy (per id, nan when a box is missing), acc_c, acc_z, k, d, g) or None when the cell has no rows."""
    m = NAME.match(set_file.stem)
    geo = {r["bench_id"]: (r["unit_rows"], r["k"]) for r in read_jsonl(set_file) if "_meta" not in r}
    crows = rows_of(roles / MODEL / f"given-{set_file.stem}_kpid" / rfile)
    d = int(m["d"]) * (1 if m["s"] == "p" else -1)
    if not crows:
        return dict(name=set_file.stem, g=m["g"], d=d, missing=True, n_set=len(geo))
    ids, dy, ac, az, kk = [], [], [], [], []
    for b, (unit, k) in geo.items():
        pc, pz = crows.get(b), zrows.get(b)
        if pc is None or pz is None or b not in S or pc.get("error") or pz.get("error"):
            continue
        s = S[b]
        ids.append(b); kk.append(k)
        ac.append(float(per_sample_iou(pc, s)[0] >= 0.5)); az.append(float(per_sample_iou(pz, s)[0] >= 0.5))
        cc, cz = centre(pc), centre(pz)
        dy.append(np.nan if cc is None or cz is None else (cc[1] - cz[1]) / s.heights[0] * unit)
    return dict(name=set_file.stem, g=m["g"], d=d, ids=ids, dy=np.array(dy), acc_c=np.array(ac), acc_z=np.array(az),
                k=float(np.mean(kk)) if kk else float("nan"), n=len(ids), n_set=len(geo))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--roles", "--split", "--sets", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--prefix", nargs="+", required=True)
    ap.add_argument("--zero", nargs="+", required=True, help="zero-shift set per prefix")
    ap.add_argument("--ratio", nargs="+", required=True, help="retain file per prefix, e.g. 0.111111 or 1")
    ap.add_argument("--json", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    assert len(a.prefix) == len(a.zero) == len(a.ratio)
    S = {s.bench_id: s for s in load_samples(a.split) if not s.is_no_target and len(s.answers) == 1}
    rng = np.random.default_rng(0)
    roles = Path(a.roles)
    L = [f"# Origin probe, phase 2 -- {MODEL} (1-D ids, tiles + thumbnail)", "",
         "dy: shift of the box centre vs the zero-shift cell in rows of the moved group's grid (+ = down), samples "
         "where both cells answered a box; [95% CI] bootstrap over samples.  Slope: rows moved per row of offset, "
         "through (0, 0).", ""]
    dump = {}
    for prefix, zero, ratio in zip(a.prefix, a.zero, a.ratio):
        rfile = f"retain{ratio}.jsonl"
        zrows = rows_of(roles / MODEL / f"given-{zero}_kpid" / rfile)
        cells = []
        for f in sorted(Path(a.sets).glob(f"{prefix}_*.jsonl")):
            m = NAME.match(f.stem)
            if m and m["prefix"] == prefix:
                cells.append(load_cell(f, roles, rfile, zrows, S))
        zacc = [float(per_sample_iou(p, S[b])[0] >= 0.5) for b, p in zrows.items() if b in S and not p.get("error")]
        L += [f"## {prefix} (zero = {zero}, {rfile}; zero cell n = {len(zacc)}, Acc "
              f"{np.mean(zacc) if zacc else float('nan'):.3f})", "",
              "| group | offset (rows) | n | tokens moved | Acc | ΔAcc vs zero | dy [95% CI] | dy / offset |",
              "|---|---|---|---|---|---|---|---|"]
        order = list(GROUP_TXT)
        for c in sorted(cells, key=lambda c: (order.index(c["g"]), c["d"])):
            if c.get("missing"):
                L.append(f"| {c['g']} | {c['d']:+d} | not available ({c['n_set']} set lines) |  |  |  |  |  |")
                continue
            t = boot(c["dy"], rng, a.n_boot)
            L.append(f"| {c['g']} | {c['d']:+d} | {c['n']} | {c['k']:.1f} | {c['acc_c'].mean():.3f} | "
                     f"{fmt(boot(c['acc_c'] - c['acc_z'], rng, a.n_boot), 3)} | {fmt(t)} | "
                     f"{fmt(tuple(v / c['d'] for v in (t if c['d'] > 0 else (t[0], t[2], t[1]))), 3)} |")
            dump[c["name"]] = dict(g=c["g"], d=c["d"], n=c["n"], k=c["k"], acc=float(c["acc_c"].mean()),
                                   acc_zero=float(c["acc_z"].mean()), dy=t, n_box=int(np.isfinite(c["dy"]).sum()))
        L += ["", "| group | slope (rows per row of offset) [95% CI] | cells |", "|---|---|---|"]
        for g in order:
            cs = [c for c in cells if c["g"] == g and not c.get("missing") and c["n"]]
            if not cs:
                continue
            d = np.array([c["d"] for c in cs], float)
            common = sorted(set.intersection(*[set(c["ids"]) for c in cs]))
            Y = np.array([[c["dy"][c["ids"].index(b)] for b in common] for c in cs]) if common else np.zeros((len(cs), 0))

            def slope(idx=None):
                ys = np.nanmean(Y if idx is None else Y[:, idx], axis=1)
                return float(np.dot(d, ys) / np.dot(d, d))
            if len(common):
                bs = [slope(rng.integers(0, len(common), len(common))) for _ in range(a.n_boot)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                txt = f"{slope():+.3f} [{lo:+.3f}, {hi:+.3f}] (n = {len(common)})"
                dump[f"{prefix}_{g}_slope"] = dict(slope=slope(), lo=float(lo), hi=float(hi), n=len(common), cells=len(cs))
            else:
                txt = "no shared samples"
            L.append(f"| {GROUP_TXT[g]} | {txt} | {len(cs)} |")
        for gs, gc in PAIRS:                                  # feature channel = shifted cell minus its control
            for cs_ in (c for c in cells if c["g"] == gs and not c.get("missing")):
                cc = next((c for c in cells if c["g"] == gc and c["d"] == cs_["d"] and not c.get("missing")), None)
                if cc is None:
                    continue
                common = [b for b in cs_["ids"] if b in set(cc["ids"])]
                diff = np.array([cs_["dy"][cs_["ids"].index(b)] - cc["dy"][cc["ids"].index(b)] for b in common]) / cs_["d"]
                t = boot(diff, rng, a.n_boot)
                L.append(f"| F = {gs} - {gc}, offset {cs_['d']:+d} | {fmt(t, 3)} (n = {len(common)}) | 2 |")
                dump[f"{prefix}_F_{gs}_{cs_['d']}"] = dict(F=t, n=len(common))
        L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(dump, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
