"""Origin probe, phase 2 (2026-11-18): the shift sets of scripts/make_shift_sets.py for InternVL3.5 (1-D position ids,
tokens = [tile_1 .. tile_k, thumbnail], each block 16 x 16).  Every set keeps the tokens of a base set (or the whole
image, --full) and applies one op to one group of kept tokens (eval/methods/given.py; the 1-D forms of
eval/models/internvl.py).  Multi-tile samples only (a single-tile image has no thumbnail).

Id shifts (pos_off / seq_off; 16 ids = one token row of a tile or of the thumbnail, written in the dh slot):
    tgt   the target's TILE tokens (kept GT-box tokens of the mosaic), d tile rows
    tgh   the target's THUMBNAIL tokens (kept GT-box tokens of the thumbnail), d thumbnail rows
    thm   every kept thumbnail token, d thumbnail rows -- is the thumbnail the frame the box is read from?
    plc   placebo of tgt: as many kept non-GT tile tokens, drawn per sample, d tile rows
    all   every kept visual token, d tile rows (by the translation invariance of RoPE = the text moved the other way:
          the out-of-grid channel)
    vst   the token right before the image (<img>), d tile rows
Feature shifts (feat_src; ids unchanged; the image is encoded again with its content moved down, see
internvl_preprocess.load_image_shifted):
    ftgt  the target's tile tokens take the features of their own content d tile rows lower (pad [d, 0]: the cell
          (R + d, C) of the shifted mosaic).  Samples whose target reaches into the last d mosaic rows are left out.
    fctl  its control: the last d mosaic rows blanked instead (pad [0, d]); every target tile token takes its own cell
          of that encoding (same blank strip and re-encoding, the target keeps its place).  Same samples as ftgt.
    fthm  every kept thumbnail token of rows 0 .. 15 - d takes the features of the cell d thumbnail rows lower in the
          encoding shifted by d thumbnail rows (pad [d * tile_rows, 0]: exactly d rows of the thumbnail); the tile
          tokens keep their own features.
    fthc  its control: pad [0, d * tile_rows], the same thumbnail tokens take their own cell.
Each line records unit_rows = the number of rows of the moved group's grid along the image height (16 * tile_rows for
tile groups, all and vst; 16 for thumbnail groups), so analysis.shift_ivl reports every slope as rows moved by the box
per row of offset in the SAME grid.  Set name: <prefix>_<group>_r<p|m><|d|>; --zero-set writes the same keep with no op
(the zero-shift cell, run with the same code).  Random draws: default_rng(seed * 1_000_003 + crc32(bench_id) %
1_000_003), as scripts/make_shift_sets.

python -m scripts.make_shift_sets_ivl --preds $E/preds/v3 --split $E/data/v2_dev_singlebox.jsonl --sets $E/sets_ivl \
    --base-dir $E/sets --base only_gall_ivl_thumbfull --prefix shi_t --zero-set shi_t_zero \
    --spec tgt:-4,4,8 thm:-1,1,4 plc:4 all:4 vst:4 ftgt:4 fctl:4 fthm:1 fthc:1
python -m scripts.make_shift_sets_ivl ... --full --prefix shif --zero-set shif_zero --spec ...
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from analysis.token_roles import TILE_SIDE
from scripts.make_xarch_sets import ivl_population, load_baseline

MODEL = "internvl3.5-8b"
ID_GROUPS = ("tgt", "tgh", "thm", "plc", "all", "vst")
FEAT_GROUPS = ("ftgt", "fctl", "fthm", "fthc")
GROUPS = ID_GROUPS + FEAT_GROUPS
THUMB_GROUPS = ("tgh", "thm", "fthm", "fthc")
PER = TILE_SIDE * TILE_SIDE


def parse_spec(items):
    """['tgt:-4,4', ...] -> [(group, d), ...] in the given order."""
    out = []
    for it in items:
        g, ds = it.split(":")
        assert g in GROUPS, it
        out += [(g, int(d)) for d in ds.split(",") if int(d) != 0]
    for g, d in out:
        assert g not in FEAT_GROUPS or 0 < d < TILE_SIDE, f"feature groups take 0 < d < {TILE_SIDE}: {g}:{d}"
    return out


def set_name(prefix: str, g: str, d: int) -> str:
    return f"{prefix}_{g}_r{'p' if d > 0 else 'm'}{abs(d)}"


def rng_for(bid: str, seed: int):
    return np.random.default_rng(seed * 1_000_003 + zlib.crc32(bid.encode()) % 1_000_003)


def mosaic_rc(i: int, tc: int):
    """Flat tile-token index -> (row, column) of the stitched mosaic."""
    t, r = divmod(int(i), PER)
    return (t // tc) * TILE_SIDE + r // TILE_SIDE, (t % tc) * TILE_SIDE + r % TILE_SIDE


def mosaic_flat(R: int, C: int, tc: int) -> int:
    return ((R // TILE_SIDE) * tc + C // TILE_SIDE) * PER + (R % TILE_SIDE) * TILE_SIDE + C % TILE_SIDE


def groups_of(keep, it, seed: int) -> dict:
    """The kept tokens of each group for one multi-tile sample."""
    t0 = it.tc * it.tr * PER
    ks, Gs = sorted(int(i) for i in keep), set(int(i) for i in it.G)
    tgt = [i for i in ks if i in Gs and i < t0]
    tgh = [i for i in ks if i in Gs and i >= t0]
    thm = [i for i in ks if i >= t0]
    fill = [i for i in ks if i < t0 and i not in Gs]
    k = min(len(tgt), len(fill))
    plc = sorted(int(i) for i in rng_for(it.bid, seed).choice(fill, size=k, replace=False)) if k else []
    return dict(tgt=tgt, tgh=tgh, thm=thm, plc=plc, all=ks, n_short=len(tgt) - k)


def line_ops(g: str, d: int, grp: dict, it):
    """The op field(s) of one set line, or None when the sample cannot carry this cell (see the module docstring)."""
    t0, H = it.tc * it.tr * PER, it.tr * TILE_SIDE
    if g == "vst":
        return dict(seq_off=[[-1, 0, TILE_SIDE * d, 0]], k=1)
    if g in ("tgt", "tgh", "thm", "plc", "all"):
        if not grp[g]:
            return None
        return dict(pos_off=[[i, 0, TILE_SIDE * d, 0] for i in grp[g]], k=len(grp[g]))
    if g in ("ftgt", "fctl"):
        rc = [mosaic_rc(i, it.tc) for i in grp["tgt"]]
        if not rc or max(R for R, _ in rc) + d >= H:
            return None
        if g == "fctl":
            return dict(feat_src=dict(pad=[0, d], pairs=[[i, i] for i in grp["tgt"]]), k=len(rc))
        return dict(feat_src=dict(pad=[d, 0], pairs=[[i, mosaic_flat(R + d, C, it.tc)] for i, (R, C) in zip(grp["tgt"], rc)]),
                    k=len(rc))
    idx = [i for i in grp["thm"] if (i - t0) // TILE_SIDE + d < TILE_SIDE]          # fthm / fthc
    if not idx:
        return None
    if g == "fthc":
        return dict(feat_src=dict(pad=[0, d * it.tr], pairs=[[i, i] for i in idx]), k=len(idx))
    return dict(feat_src=dict(pad=[d * it.tr, 0], pairs=[[i, i + d * TILE_SIDE] for i in idx]), k=len(idx))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="root holding <model>/none/retain1.jsonl (the baseline)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets", required=True, help="output directory")
    ap.add_argument("--base-dir", default=None, help="directory of the base set (default: --sets)")
    ap.add_argument("--base", default=None, help="base set (sparse); omit with --full")
    ap.add_argument("--full", action="store_true", help="keep every token of the image (ratio 1)")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--spec", nargs="+", required=True)
    ap.add_argument("--zero-set", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    assert bool(a.base) != a.full, "give --base (sparse) or --full"
    items, skipped = ivl_population(a.split, load_baseline(Path(a.preds), MODEL), {})
    items = {it.bid: it for it in items if it.th}
    out_dir = Path(a.sets); out_dir.mkdir(parents=True, exist_ok=True)
    if a.full:
        lines = [dict(bench_id=b, keep=list(range(it.N)), n_full=it.N) for b, it in items.items()]
        nominal = 1.0
    else:
        rows = [json.loads(l) for l in open(Path(a.base_dir or a.sets) / f"{a.base}.jsonl", encoding="utf-8")]
        lines = [r for r in rows if "_meta" not in r and r["bench_id"] in items]
        nominal = next((r["_meta"].get("nominal_ratio") for r in rows if "_meta" in r), 1 / 9)
    spec = parse_spec(a.spec)
    out = {set_name(a.prefix, g, d): [] for g, d in spec}
    names = list(out) + ([a.zero_set] if a.zero_set else [])
    clash = [n for n in names if (out_dir / f"{n}.jsonl").exists()]
    if clash and not a.overwrite:
        raise SystemExit(f"refusing to overwrite existing sets (pass --overwrite): {clash}")
    zero_rows, bad_n = [], 0
    left_out = {n: 0 for n in out}
    for r in lines:
        it = items[r["bench_id"]]
        if int(r["n_full"]) != it.N:
            bad_n += 1
            continue
        common = dict(bench_id=it.bid, keep=sorted(int(i) for i in r["keep"]), n_full=it.N, nominal_ratio=nominal,
                      tile_cols=it.tc, tile_rows=it.tr)
        grp = groups_of(r["keep"], it, a.seed)
        if a.zero_set:
            zero_rows.append(dict(common, k=0))
        for g, d in spec:
            name = set_name(a.prefix, g, d)
            ops = line_ops(g, d, grp, it)
            if ops is None:
                left_out[name] += 1
                continue
            out[name].append(dict(common, unit_rows=TILE_SIDE if g in THUMB_GROUPS else TILE_SIDE * it.tr, **ops,
                                  **({"n_short": grp["n_short"]} if g == "plc" else {})))

    def write(name, rows, **meta):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"_meta": dict(set=name, n=len(rows), seed=a.seed, family="shift_ivl", model=MODEL,
                                              nominal_ratio=nominal, policy_hint="gather", base=a.base or "keep-all",
                                              population="single_image_single_box_multi_tile", skipped=skipped,
                                              n_full_mismatch=bad_n, **meta)}) + "\n")
            for row in rows:
                f.write(json.dumps(row) + "\n")

    if a.zero_set:
        write(a.zero_set, zero_rows, group="zero")
        print(f"{a.zero_set}: {len(zero_rows)} lines (zero-shift cell, no op)")
    for (g, d), (name, rows) in zip(spec, out.items()):
        write(name, rows, group=g, offset=d, left_out=left_out[name])
        print(f"{name}: {len(rows)} lines, left out {left_out[name]}, "
              f"mean k {np.mean([r['k'] for r in rows]) if rows else float('nan'):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
