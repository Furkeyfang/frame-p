"""Anchor-shift sets for experiment M1: is the global reference the origin the
model reads box coordinates from?  Every set keeps the tokens of a base set and moves the M-RoPE ids of one group of
kept tokens by a fixed offset with the given-set op pos_off (eval/methods/given.py; gather only):

    ref   the reference: kept row-0 tokens outside the GT box (row 0 of the token grid)
    tgt   the target: every kept GT-box token (analysis.token_roles: g_edge + g_core)
    plc   placebo: as many kept fill tokens (neither GT nor row 0) as ref moves, drawn per sample; with --k-from <set>
          (e.g. base only_gall_rndgw = GT + as many random tokens as row 0, --k-from only_gall_top) the count is the
          number of row-0 tokens outside the GT box in that set's line, drawn from every non-GT kept token: a
          count-matched placebo, whose zero-shift cell is the base set's own (given-only_gall_rndgw_kpid)
    all   every kept token (relative geometry unchanged)
    col   column 0: kept column-0 tokens outside the GT box (11-07 follow-up: row 0 moves only y; is column 0 the x
          origin?  Sparse base only_gall_left = GT + column 0 + fill)
    bot   the last row: kept last-row tokens outside the GT box (11-07 follow-up: in Qwen3-VL's uncompressed image a row-0
          shift moves only the top edge; is the bottom of the image a second reference for relative coordinates?)

by (0, d, 0) (rows, "r") or (0, 0, d) (columns, "c").  (11-14, origin attribution probe E2) four more groups:
    vst   the token right before the image (<|vision_start|> / <|begin_of_image|>), op seq_off [[-1, 0, d, 0]]: is the
          out-of-grid origin this token?
    ftgt  feature shift of the target: the image re-encoded with d blank merge-rows on top, every GT-box token takes
          the features of its own cell d rows lower (op feat_src, pad [d, 0]); ids unchanged.  A model that reads the
          position from the features moves the box down; one that reads it from the ids does not.
    fctl  its control: d blank rows at the bottom, every GT-box token takes its own cell (pad [0, d]): same blank strip
          and re-encoding, but the target keeps its distance from the top edge.
    fall  feature shift of every kept token (pad [d, 0]).
Feature groups take d > 0 on the row axis only.  (11-14, E2b origin scan) bd0 .. bd7: the eight horizontal bands of the
token grid by relative height, rows [k gh / 8, (k + 1) gh / 8), GT-box tokens excluded; moving one band at a time on
the full image maps where along the height the model reads its origin.  Sparse sets copy the keep of --base (e.g. only_gall_top: GT box
+ row 0 + random fill, nominal 1/9); full-image sets (--full) keep every token of the image (ratio 1), whose zero-shift
reference is the uncompressed baseline (given keep-all with gather reproduces it).  Set name:
<prefix>_<group>_<axis><p|m><|d|>, e.g. sh_q25_ref_rp4 = reference moved 4 rows down, sh_q25_tgt_cm2 = target 2 columns
left.  Token grid: the baseline row's visual_grids (preds/<model>/none/retain1.jsonl).  Random draws:
default_rng(seed * 1_000_003 + crc32(bench_id) % 1_000_003) per (set, sample), as scripts/make_role_sets.

python -m scripts.make_shift_sets --preds $E/preds/v3 --model qwen2.5-vl-7b --split $E/data/v2_dev_singlebox.jsonl \
    --sets $E/sets_v3 --base only_gall_top --prefix sh_q25 --spec ref:r:-8,-4,-2,-1,1,2,4,8 ref:c:-8,-4,-2,2,4,8 \
    tgt:r:-4,-2,2,4 tgt:c:-4,4 plc:r:-4,4 all:r:4
python -m scripts.make_shift_sets ... --full --prefix shf_q25 --spec ref:r:-4,4,8 ref:c:4 all:r:4
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from analysis.token_roles import role_indices, role_map
from eval.schema import load_samples

NBAND = 8
BANDS = tuple(f"bd{k}" for k in range(NBAND))   # (11-14 E2b origin scan) bd<k>: rows [k gh / 8, (k + 1) gh / 8) minus GT
GROUPS = ("ref", "tgt", "plc", "all", "col", "bot", "vst", "ftgt", "fctl", "fall") + BANDS
FEAT = ("ftgt", "fctl", "fall")


def parse_spec(items):
    """['ref:r:-4,4', ...] -> [(group, axis, d), ...] in the given order."""
    out = []
    for it in items:
        g, ax, ds = it.split(":")
        assert g in GROUPS and ax in ("r", "c"), it
        out += [(g, ax, int(d)) for d in ds.split(",") if int(d) != 0]
    for g, ax, d in out:
        assert g not in FEAT or (ax == "r" and d > 0), f"feature groups take d > 0 on the row axis: {g}:{ax}:{d}"
    return out


def line_ops(g: str, ax: str, d: int, grp: dict, w: int) -> dict:
    """The mechanism field(s) of one set line for group g shifted by d on axis ax."""
    off = [0, d, 0] if ax == "r" else [0, 0, d]
    if g == "vst":
        return dict(seq_off=[[-1, *off]], k=1)
    if g in FEAT:
        idx = grp["all"] if g == "fall" else grp["tgt"]
        if g == "fctl":         # blank rows at the bottom: every token keeps its own cell (same row, same width)
            pairs, pad = [[i, i] for i in idx], [0, d]
        else:                   # blank rows on top: the cell d rows lower in the (gh + d) x gw re-encoding
            pairs, pad = [[i, (i // w + d) * w + i % w] for i in idx], [d, 0]
        return dict(feat_src=dict(pad=pad, pairs=pairs), k=len(idx))
    return dict(pos_off=[[i, *off] for i in grp[g]], k=len(grp[g]))


def set_name(prefix: str, g: str, ax: str, d: int) -> str:
    return f"{prefix}_{g}_{ax}{'p' if d > 0 else 'm'}{abs(d)}"


def rng_for(bid: str, seed: int):
    return np.random.default_rng(seed * 1_000_003 + zlib.crc32(bid.encode()) % 1_000_003)


def groups_of(keep, G, gw: int, bid: str, seed: int, k_plc=None, gh=None) -> dict:
    """The kept tokens of each group for one sample (k_plc: placebo count, else |ref|)."""
    ks, Gs = set(keep), set(int(i) for i in G)
    ref = sorted(i for i in ks if i < gw and i not in Gs)
    tgt = sorted(i for i in ks if i in Gs)
    fill = sorted(i for i in ks if i >= gw and i not in Gs)
    want = len(ref) if k_plc is None else k_plc
    k = min(want, len(fill))
    plc = sorted(int(i) for i in rng_for(bid, seed).choice(fill, size=k, replace=False)) if k else []
    col = sorted(i for i in ks if i % gw == 0 and i not in Gs)
    bot = sorted(i for i in ks if gh is not None and i >= (gh - 1) * gw and i not in Gs)
    bands = {}
    for b in range(NBAND):          # E2b: horizontal bands by relative height, GT excluded (as ref / bot)
        lo, hi = (b * gh) // NBAND if gh else 0, ((b + 1) * gh) // NBAND if gh else 0
        bands[f"bd{b}"] = sorted(i for i in ks if lo <= i // gw < hi and i not in Gs)
    return dict(ref=ref, tgt=tgt, plc=plc, all=sorted(ks), col=col, bot=bot, n_short=want - k, **bands)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets", required=True, help="directory of the base set and of the output sets")
    ap.add_argument("--base", default=None, help="base set (sparse); omit with --full")
    ap.add_argument("--full", action="store_true", help="keep every token of the image (ratio 1)")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--spec", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-from", default=None, help="placebo count = |row 0 minus GT| in this set's line")
    ap.add_argument("--zero-set", default=None,
                    help="also write this set: the same keep with no op (the zero-shift cell of a --full prefix whose "
                         "model has no validated keep-all == baseline equivalence)")
    ap.add_argument("--overwrite", action="store_true", help="replace set files that already exist (default: refuse)")
    a = ap.parse_args(argv)
    assert bool(a.base) != a.full, "give --base (sparse) or --full"
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    grids = {}
    for ln in open(Path(a.preds) / a.model / "none" / "retain1.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if r.get("bench_id") in S and not r.get("error") and r.get("visual_grids"):
            t, h, w = r["visual_grids"][0]
            if t == 1 and r.get("n_visual_tokens_full") == h * w:
                grids[r["bench_id"]] = (h, w)
    sets_dir = Path(a.sets)
    if a.full:
        lines = [dict(bench_id=b, keep=list(range(h * w)), n_full=h * w) for b, (h, w) in grids.items()]
        nominal = 1.0
    else:
        rows = [json.loads(l) for l in open(sets_dir / f"{a.base}.jsonl", encoding="utf-8")]
        lines = [r for r in rows if "_meta" not in r and r["bench_id"] in grids]
        nominal = next((r["_meta"].get("nominal_ratio") for r in rows if "_meta" in r), 1 / 9)
    spec = parse_spec(a.spec)
    kref = {}
    if a.k_from:
        for r in (json.loads(l) for l in open(sets_dir / f"{a.k_from}.jsonl", encoding="utf-8")):
            if "_meta" not in r and r["bench_id"] in grids:
                h, w = grids[r["bench_id"]]
                Gs = set(int(i) for i in role_indices(role_map(S[r["bench_id"]], h, w), ["g_edge", "g_core"]))
                kref[r["bench_id"]] = sum(1 for i in r["keep"] if i < w and i not in Gs)
    out = {set_name(a.prefix, g, ax, d): [] for g, ax, d in spec}
    names = list(out) + ([a.zero_set] if a.zero_set else [])
    clash = [n for n in names if (sets_dir / f"{n}.jsonl").exists()]
    if clash and not a.overwrite:
        raise SystemExit(f"refusing to overwrite existing sets (pass --overwrite): {clash}")
    zero_rows = []
    skipped = 0
    for r in lines:
        b = r["bench_id"]
        h, w = grids[b]
        if r["n_full"] != h * w:
            skipped += 1
            continue
        G = role_indices(role_map(S[b], h, w), ["g_edge", "g_core"])
        grp = groups_of(r["keep"], G, w, b, a.seed, kref.get(b) if a.k_from else None, gh=h)
        if a.zero_set:
            zero_rows.append(dict(bench_id=b, keep=r["keep"], n_full=r["n_full"], nominal_ratio=nominal, k=0, gh=h, gw=w))
        for g, ax, d in spec:
            out[set_name(a.prefix, g, ax, d)].append(dict(
                bench_id=b, keep=r["keep"], n_full=r["n_full"], nominal_ratio=nominal, gh=h, gw=w,
                **line_ops(g, ax, d, grp, w),
                **({"n_short": grp["n_short"]} if g == "plc" else {})))
    if a.zero_set:
        meta = dict(set=a.zero_set, n=len(zero_rows), family="shift", model=a.model, nominal_ratio=nominal,
                    policy_hint="gather", base=a.base or "keep-all", group="zero", skipped_grid=skipped)
        with open(sets_dir / f"{a.zero_set}.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"_meta": meta}) + "\n")
            for row in zero_rows:
                f.write(json.dumps(row) + "\n")
        print(f"{a.zero_set}: {len(zero_rows)} lines (zero-shift cell, no op)")
    for name, rows in out.items():
        g, rest = name[len(a.prefix) + 1:].split("_")
        meta = dict(set=name, n=len(rows), seed=a.seed, family="shift", model=a.model, nominal_ratio=nominal,
                    policy_hint="gather", base=a.base or "keep-all", group=g, axis=rest[0],
                    offset=(1 if rest[1] == "p" else -1) * int(rest[2:]), skipped_grid=skipped)
        with open(sets_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"_meta": meta}) + "\n")
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{name}: {len(rows)} lines, mean k {np.mean([r['k'] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
