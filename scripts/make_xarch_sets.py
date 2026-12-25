"""E7 cross-architecture keep-sets: is the row-0 effect of Qwen2.5-VL-7B
(keep-only 1/9 with the original position ids: GT box + random background 0.297 Acc, GT box + row 0 + background 0.506)
specific to that model?  Per model a "GT only" control, "GT + top row" variants and, per variant, a count-matched
placebo "GT + as many random tokens outside the top rows" (decision D5), gather only.

python -m scripts.make_xarch_sets --preds $E/preds/v2 --split $E/data/v2_dev_singlebox.jsonl --sets-out $E/sets \
    [--models qwen3-vl-8b internvl3.5-8b] [--seed 0] [--plans-out slurm/plans]
python -m scripts.make_xarch_sets --plans-only --sets-out $E/sets [--plans-out slurm/plans]   (plan from the set
                                                                                               headers, else estimates)
CPU only, numpy.  Each set is <sets-out>/<set>.jsonl in the given-set format of scripts/make_role_sets.py (line 1
{"_meta": {...}}, then {"bench_id", "keep": sorted flat indices into the model's N visual tokens, "n_full": N,
"nominal_ratio", bookkeeping}), run as method "given-<set>" (eval/methods/given.py) on THAT model only.

Population (per model): the single-image, single-box samples of the split (make_role_sets.population's filter) with an
error-free uncompressed prediction of the model (<preds>/<model>/none/retain1.jsonl) whose token count equals the
layout below (else skipped, _meta.skipped grid_mismatch); also skipped (grid_conflict): a sample for which another cell
of the model recorded a visual_grids[0] (the uncompressed input's grid; every tag but none and resize*, whose rows
record the reduced input) different from the layout used here.
Rule = make_role_sets fam_only / fam_frame: budget B = max(1, ceil(N / 9)); the named tokens are kept entirely
(over_budget = 1 when they alone exceed B: no fill), then random tokens of the rest up to B, tier by tier
ONLY_FILL_TIERS (bg first; fill_short = fill tokens outside bg), rng_for(bench_id, seed) fresh per (set, sample).
G = the g_edge U g_core tokens of analysis/token_roles.py.  (gt_plus on Qwen2.5-VL-7B's Items reproduces $E/sets/only_gall
and only_gall_top token for token, 1019 / 1019 samples, checked 2026-10-28.)  About half of the samples are over budget
(the GT box alone exceeds B), as for Qwen2.5-VL-7B's only_gall: those lines keep the named tokens only.
Count-matched placebo of a top variant V (rnd_plus; the Qwen2.5-VL-7B dissect only_gall_rndgw rule of
make_role_sets dissect_extra / fam_dissect_frame, applied with the model's top rows T): k = |X_V minus G| for V's extra
tokens X_V (= V's n_added); P = the first k of ONE random permutation of the tokens outside T and outside G (all of
them when fewer: n_short = k - |P| > 0, _meta n_short = lines with n_short > 0); named = G U P kept entirely, then the
random fill to B (ONLY_FILL_TIERS, bg first, as above) from a pool that excludes T and the named tokens, so the placebo
keeps no token of T outside G.  One generator rng_for(bench_id, seed) per (set, sample): the permutation first, then
the fill.  Count match: |named| = |G| + k = V's |named| unless n_short > 0, hence both keep exactly max(B, |G| + k)
tokens and are over budget on the same samples (every non-GT role is a fill tier, so the fill pool outside T U named
holds >= N - |T| - |named| >= B - |named| tokens whenever |T| <= N - B: gh >= 2 on Qwen3-VL, |T| = N / 16 on InternVL).
V's own fill (gt_plus, unchanged) is not barred from T, so on InternVL V may keep a few T tokens beyond X_V by chance
(real build 2026-10-28, mean T tokens outside G per line minus k: imgtop 1.85, thumbtop 2.35, tiletop 0.00; q3_top 0).

Qwen3-VL (qwen3-vl-8b: one M-RoPE grid in raster order, 32-px cells): grid = the baseline row's visual_grids, else
analysis.token_anatomy.token_grid (the adapter's two-step resize, 28 then 32 px; the v2 baseline rows predate
visual_grids, and token_grid equals the grid the llm_layer cells recorded on all 1019 samples); roles = role_map;
T = row 0.
  only_gall_q3         named = G              (token for token make_role_sets' only_gall on this grid)
  only_gall_q3_top     named = G U row 0      (token for token make_role_sets' only_gall_top)
  only_gall_q3_rndgw   placebo of _top        (token for token make_role_sets' only_gall_rndgw; k = its n_match)
InternVL3.5 (internvl3.5-8b: tiled, 1-D RoPE): layout (tile_cols, tile_rows, thumbnail) = token_roles.tile_grid(W, H)
(<= 12 tiles of 448 px, plus a 448-px thumbnail of the whole image when there is more than one tile), N = 256 (n_t +
thumbnail) for n_t = tile_cols tile_rows; token order [tile_1 .. tile_n_t (row-major over the tiles), thumbnail], each a
16 x 16 block in raster order.  The adapter tiles the image file's own size: equal to the split's W x H on every v2 dev
single-box sample (checked 2026-10-28), and the tile counts agree with every recorded visual_grids.
Roles = role_map_tiled: tile tokens on the (16 tile_rows) x (16 tile_cols) mosaic grid, thumbnail tokens on their own
16 x 16 grid; G = the GT tokens of every tile AND of the thumbnail.  T = TOPROWS = row 0 of every tile and of the
thumbnail (the first 16 tokens of every 256-token block: 16 (n_t + thumbnail) tokens), the union of every variant's
extras, so no placebo token lies in any variant's top row.
  only_gall_ivl                named = G
  only_gall_ivl_imgtop         named = G U row 0 of the top row of tiles (16 tile_cols tokens = mosaic row 0: the
                               image's top edge)
  only_gall_ivl_imgtop_rnd     placebo of _imgtop
  only_gall_ivl_thumbtop       named = G U row 0 of the thumbnail (16 tokens)
  only_gall_ivl_thumbtop_rnd   placebo of _thumbtop
  only_gall_ivl_tiletop        named = G U row 0 of every tile (16 n_t tokens; the thumbnail is not a tile here)
  only_gall_ivl_tiletop_rnd    placebo of _tiletop
  Single-tile images (1 x 1, no thumbnail, N = 256): that tile is the whole image at 448 px, so all three variants take
  its row 0 (thumbtop / thumbtop_rnd lines carry thumb_fallback = 1; _meta n_single_tile) and T = that row 0.
  The three placebos of a sample draw the same permutation (one seed, one pool), so their P are nested prefixes of it
  (common random numbers: imgtop_rnd's P lies inside tiletop_rnd's); the fills that follow differ.
Lines carry budget, over_budget, fill_short, n_added = |named| - |G| (row-0 tokens inside the GT box are not counted),
and gh, gw (Qwen3-VL) or tile_cols, tile_rows, thumbnail, n_g_thumb = |G in the thumbnail| (InternVL); placebo lines
also k (= k_V) and n_short (n_added = k - n_short), plus n_added_thumb = |P in the thumbnail| (InternVL).  Placebo
_meta: placebo_of = V's set, n_short.  The six non-placebo sets are byte for byte those of the first E7 build.
Plan slurm/plans/e7_xarch.plan (--plans-out '' = none): ONE job, two lanes on its GPU -- Qwen3-VL in its own lane,
every InternVL cell in ONE lane (several InternVL processes on one GPU each grow their caching allocator to tens of GB
and OOM, any single one fits: official_xarch_ivl_retry2.plan), cells in the SETS order (control, then each variant
followed by its placebo); specs "given-<set>:--ratios 0.1111111111 --kpid on" (gather only) on
$E/data/v2_dev_singlebox.jsonl -> $E/preds/v2_roles/<model>/given-<set>_kpid/retain0.111111.jsonl, paired with the
baseline $E/preds/v2/<model>/none/retain1.jsonl; sets read from GRIP_SETS=$E/sets.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from analysis.token_roles import (ROLES, TARGET_ROLES, TILE_SIDE, mosaic_seq_index, n_tiled_tokens, role_map_tiled,
                                  tile_grid)
from eval.schema import load_samples, read_jsonl
from scripts.make_role_sets import ONLY_FILL_TIERS, population, ratio_str, read_header, rng_for, row, take_tiers

MODELS = ["qwen3-vl-8b", "internvl3.5-8b"]
# set -> extras kind (extra_tokens; a placebo: the kind of the variant whose k it matches), in the D5 lane order
SETS = {"qwen3-vl-8b": {"only_gall_q3": None, "only_gall_q3_top": "top", "only_gall_q3_rndgw": "top"},
        "internvl3.5-8b": {"only_gall_ivl": None,
                           "only_gall_ivl_imgtop": "imgtop", "only_gall_ivl_imgtop_rnd": "imgtop",
                           "only_gall_ivl_thumbtop": "thumbtop", "only_gall_ivl_thumbtop_rnd": "thumbtop",
                           "only_gall_ivl_tiletop": "tiletop", "only_gall_ivl_tiletop_rnd": "tiletop"}}
PLACEBO = {"only_gall_q3_rndgw": "only_gall_q3_top",                  # count-matched placebo -> its top variant
           "only_gall_ivl_imgtop_rnd": "only_gall_ivl_imgtop", "only_gall_ivl_thumbtop_rnd": "only_gall_ivl_thumbtop",
           "only_gall_ivl_tiletop_rnd": "only_gall_ivl_tiletop"}
MODEL_PATH = {"qwen3-vl-8b": "$E/models/Qwen3-VL-8B-Instruct", "internvl3.5-8b": "$E/models/InternVL3_5-8B"}
LANE_TAG = {"qwen3-vl-8b": "r_e7q3", "internvl3.5-8b": "r_e7ivl"}
LANE_ENV = "GRIP_SETS=$E/sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
CHAIN = "scripts/chain_slurm4.sh"
PLAN_SPLIT, PLAN_OUT, PLAN_NAME = "$E/data/v2_dev_singlebox.jsonl", "$E/preds/v2_roles", "e7_xarch"
RATIO = 1 / 9
N_POP_EST = 1019                       # plan comment when a set file is not there yet (--plans-only)


class TiledItem:
    """One InternVL sample: tile layout, flat role codes over [tile_1 .. tile_k, thumbnail] (role_map_tiled) and the
    role index sets -- the attributes make_role_sets.take_tiers / row read (bid, N, idx)."""

    def __init__(self, s, tile_cols: int, tile_rows: int, thumbnail: bool):
        self.s, self.bid = s, s.bench_id
        self.tc, self.tr, self.th = int(tile_cols), int(tile_rows), bool(thumbnail)
        self.N = n_tiled_tokens(self.tc, self.tr, self.th)
        self.Rf, self.part = role_map_tiled(s, self.tc, self.tr, self.th)
        self.idx = {name: np.flatnonzero(self.Rf == code) for name, code in ROLES.items()}
        self.G = np.flatnonzero(np.isin(self.Rf, [ROLES[r] for r in TARGET_ROLES]))


def extra_tokens(it, kind: Optional[str]):
    """-> (flat indices kept entirely besides G, thumb_fallback) for the set kind (module docstring)."""
    none = np.array([], dtype=int)
    if kind is None:
        return none, False
    if kind == "top":                                              # Qwen3-VL grid row 0
        return np.arange(it.gw), False
    per, k = TILE_SIDE * TILE_SIDE, it.tc * it.tr
    if kind == "thumbtop":
        return (k * per + np.arange(TILE_SIDE), False) if it.th else (np.arange(TILE_SIDE), True)
    if kind == "tiletop":
        return (np.arange(k)[:, None] * per + np.arange(TILE_SIDE)[None]).reshape(-1), False
    if kind == "imgtop":
        return mosaic_seq_index(it.tc, it.tr)[0].astype(int), False
    raise ValueError(kind)


def top_rows(it) -> np.ndarray:
    """T: the flat indices no placebo token may take outside G -- Qwen3-VL grid row 0; InternVL TOPROWS = row 0 of
    every 256-token block (each tile, then the thumbnail), i.e. the union of every variant's extras."""
    if not isinstance(it, TiledItem):
        return np.arange(it.gw)
    n_blocks = it.tc * it.tr + int(it.th)
    return (np.arange(n_blocks)[:, None] * TILE_SIDE * TILE_SIDE + np.arange(TILE_SIDE)[None]).reshape(-1)


def rnd_plus(it, extra: np.ndarray, top: np.ndarray, seed: int):
    """Count-matched placebo of the variant with extras `extra` (module docstring; make_role_sets' only_gall_rndgw
    rule with T = top): G U P kept entirely, P = k = |extra minus G| random tokens outside T and G, then the random
    fill to B outside T and the named tokens; one generator, permutation first.  -> (keep, P, line fields)."""
    B = max(1, math.ceil(it.N / 9))
    rng = rng_for(it.bid, seed)
    k = len(np.setdiff1d(np.asarray(extra, dtype=int), it.G))
    ok = np.ones(it.N, dtype=bool); ok[top] = False; ok[it.G] = False          # outside T and the GT box
    P = np.sort(rng.permutation(np.flatnonzero(ok))[:k]).astype(int)
    named = np.union1d(it.G, P).astype(int)
    fill, short = np.array([], dtype=int), 0
    if len(named) < B:
        pool = np.ones(it.N, dtype=bool); pool[top] = False; pool[named] = False   # no fill from T
        fill, short = take_tiers(it, pool, B - len(named), rng, tiers=ONLY_FILL_TIERS, exclude=set(TARGET_ROLES))
    return np.concatenate([named, fill]), P, dict(budget=B, over_budget=int(len(named) > B), fill_short=short,
                                                  n_added=len(named) - len(it.G), k=k, n_short=k - len(P))


def gt_plus(it, extra: np.ndarray, seed: int):
    """make_role_sets' only_gall / only_gall_<frame> rule: G U extra kept entirely, random fill to B = ceil(N / 9).
    -> (keep, line fields)."""
    B = max(1, math.ceil(it.N / 9))
    named = np.union1d(it.G, np.asarray(extra, dtype=int)).astype(int)
    fill, short = np.array([], dtype=int), 0
    if len(named) < B:
        pool = np.ones(it.N, dtype=bool); pool[named] = False
        fill, short = take_tiers(it, pool, B - len(named), rng_for(it.bid, seed), tiers=ONLY_FILL_TIERS,
                                 exclude=set(TARGET_ROLES))
    return np.concatenate([named, fill]), dict(budget=B, over_budget=int(len(named) > B), fill_short=short,
                                               n_added=len(named) - len(it.G))


def build_sets(model: str, items, seed: int) -> Dict[str, List[dict]]:
    out = {}
    for name, kind in SETS[model].items():
        rows = []
        for it in items:
            extra, fb = extra_tokens(it, kind)
            if name in PLACEBO:
                keep, P, f = rnd_plus(it, extra, top_rows(it), seed)
            else:
                keep, f = gt_plus(it, extra, seed)
            if isinstance(it, TiledItem):
                f.update(tile_cols=it.tc, tile_rows=it.tr, thumbnail=int(it.th),
                         n_g_thumb=int((it.part[it.G] == 1).sum()))
                if name in PLACEBO:
                    f["n_added_thumb"] = int((it.part[P] == 1).sum())
                if kind == "thumbtop":
                    f["thumb_fallback"] = int(fb)
            else:
                f.update(gh=it.gh, gw=it.gw)
            rows.append(row(it, keep, RATIO, **f))
        out[name] = rows
    return out


# ----------------------------------------------------------------------------- populations

def load_baseline(preds: Path, model: str) -> Dict[str, dict]:
    path = preds / model / "none" / "retain1.jsonl"
    if not path.exists():
        raise SystemExit(f"baseline (tag none, ratio 1) missing: {path}")
    return {p["bench_id"]: p for p in read_jsonl(path)}


def recorded_grids(preds: Path, model: str) -> Dict[str, set]:
    """bench_id -> the visual_grids[0] recorded by any prediction row of the model except the baseline and resize*
    (input-stage resize records its reduced input); every other cell records the uncompressed input's grid.  Rows are
    streamed (only lines mentioning visual_grids are parsed), so InternVL's long kept_indices lists are never held."""
    out = defaultdict(set)
    for f in sorted((preds / model).glob("*/retain*.jsonl")):
        tag = f.parent.name
        if tag == "none" or tag.startswith("resize"):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if '"visual_grids"' not in line:
                    continue
                try:
                    p = json.loads(line)
                except json.JSONDecodeError:              # a lane killed mid-write leaves a torn line
                    continue
                vg = p.get("visual_grids")
                if vg:
                    out[p["bench_id"]].add(tuple(int(v) for v in vg[0]))
    return out


def q3_population(split: str, base: Dict[str, dict], rec: Dict[str, set], model: str):
    """make_role_sets.population on the model's baseline, minus grid conflicts.  -> (Items, skipped)."""
    items, _, mismatch = population(split, {"none": {1.0: base}}, model)
    ok = [it for it in items if rec.get(it.bid, {(1, it.gh, it.gw)}) == {(1, it.gh, it.gw)}]
    return ok, dict(grid_mismatch=mismatch, grid_conflict=len(items) - len(ok))


def ivl_population(split: str, base: Dict[str, dict], rec: Dict[str, set]):
    """make_role_sets.population's filter with the tiled layout.  -> (TiledItems sorted by bench_id, skipped)."""
    S = {s.bench_id: s for s in load_samples(split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    items, skipped = [], dict(grid_mismatch=0, grid_conflict=0)
    for bid, p in base.items():
        s = S.get(bid)
        if s is None or p.get("error"):
            continue
        tc, tr, th = tile_grid(s.widths[0], s.heights[0])
        grid = (tc * tr + int(th), TILE_SIDE, TILE_SIDE)
        vg = p.get("visual_grids")
        if p.get("n_visual_tokens_full") not in (None, n_tiled_tokens(tc, tr, th)) or (vg and tuple(vg[0]) != grid):
            skipped["grid_mismatch"] += 1
            continue
        if rec.get(bid, {grid}) != {grid}:
            skipped["grid_conflict"] += 1
            continue
        items.append(TiledItem(s, tc, tr, th))
    items.sort(key=lambda it: it.bid)
    return items, skipped


# ----------------------------------------------------------------------------- plan

def write_plan(n_of: Dict[str, int], plans_out: Path) -> Path:
    """slurm/plans/e7_xarch.plan: one lane per model (module docstring); n_of = set -> number of samples."""
    lanes, info = [], []
    for model in MODELS:
        specs = [f"given-{name}:--ratios {ratio_str(RATIO)} --kpid on" for name in SETS[model]]
        load = sum(n_of.get(name, N_POP_EST) for name in SETS[model])
        info.append(f"{LANE_TAG[model]} {model} {len(specs)} cells ({load} sample-runs)")
        lanes.append(f"{LANE_ENV} {CHAIN} {model} {MODEL_PATH[model]} {PLAN_SPLIT} {PLAN_OUT} {LANE_TAG[model]} "
                     + " ".join(f'"{x}"' for x in specs))
    lines = ["# E7 cross-architecture row-0 test (decision D5): GT box + random "
             "background fill to ceil(N/9) vs the same + the image's top row vs the same + as many random tokens "
             "outside the top rows (count-matched placebo), keep-only nominal 1/9, gather only (--kpid on), "
             "single-box split; given keep-sets from $E/sets (scripts/make_xarch_sets.py); "
             f"{sum(len(SETS[m]) for m in MODELS)} cells, one GPU job",
             "# Qwen3-VL-8B: only_gall_q3 / _q3_top / _q3_rndgw (placebo of _top: k = |row 0 minus G| random tokens "
             "outside row 0); InternVL3.5-8B: only_gall_ivl / _imgtop (row 0 of the top tile row) / _thumbtop "
             "(thumbnail row 0) / _tiletop (row 0 of every tile), each followed by its _rnd placebo (k_V random tokens "
             "outside every tile's and the thumbnail's row 0).  Baselines: $E/preds/v2/<model>/none",
             "# InternVL in ONE lane (several InternVL processes on one GPU each grow their caching allocator to tens of GB "
             "and OOM; official_xarch_ivl_retry2.plan), Qwen3-VL in its own lane; expandable_segments on both (two "
             "models share the GPU)",
             "# lanes: " + ", ".join(info)] + lanes
    plans_out.mkdir(parents=True, exist_ok=True)
    path = plans_out / f"{PLAN_NAME}.plan"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------------- main

def stats_line(name: str, rows: List[dict]) -> str:
    k = np.array([len(r["keep"]) for r in rows]) if rows else np.zeros(1)
    frac = np.mean([len(r["keep"]) / r["n_full"] for r in rows]) if rows else float("nan")
    add = np.mean([r["n_added"] for r in rows]) if rows else float("nan")
    s = (f"{name:28s} {len(rows):5d} {k.mean():8.1f} {np.median(k):7.0f} {k.min():5d} {k.max():5d} {frac:7.3f} "
         f"{sum(r['over_budget'] for r in rows):5d} {sum(r['fill_short'] > 0 for r in rows):6d} {add:8.1f}")
    if rows and "k" in rows[0]:                                       # placebo: mean k_V, lines with n_short > 0
        s += f" {np.mean([r['k'] for r in rows]):6.1f} {sum(r['n_short'] > 0 for r in rows):7d}"
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds"); ap.add_argument("--split")
    ap.add_argument("--sets-out", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plans-out", default="slurm/plans", help="'' = do not write the plan file")
    ap.add_argument("--plans-only", action="store_true", help="only (re)write the plan")
    a = ap.parse_args(argv)
    sets_out = Path(a.sets_out)
    if not a.plans_only:
        if not (a.preds and a.split):
            ap.error("--preds and --split are required unless --plans-only")
        sets_out.mkdir(parents=True, exist_ok=True)
        preds = Path(a.preds)
        print(f"{'set':28s} {'n':>5s} {'keep':>8s} {'median':>7s} {'min':>5s} {'max':>5s} {'kept_fr':>7s} "
              f"{'over':>5s} {'short':>6s} {'n_added':>8s} {'k':>6s} {'n_short':>7s}")
        for model in a.models:
            base, rec = load_baseline(preds, model), recorded_grids(preds, model)
            tiled = model.startswith("internvl")
            items, skipped = (ivl_population(a.split, base, rec) if tiled
                              else q3_population(a.split, base, rec, model))
            print(f"[sets] {model}: population {len(items)} single-image single-box samples with a baseline; "
                  f"skipped {skipped}" + (f"; single-tile {sum(not it.th for it in items)}" if tiled else ""))
            for name, rows in build_sets(model, items, a.seed).items():
                meta = dict(set=name, n=len(rows), seed=a.seed, family="xarch", model=model, nominal_ratio=RATIO,
                            policy_hint="gather", population="single_image_single_box", skipped=dict(skipped),
                            control=next(iter(SETS[model])))
                if tiled:
                    meta["n_single_tile"] = sum(not it.th for it in items)
                if name in PLACEBO:
                    meta.update(placebo_of=PLACEBO[name], n_short=sum(r["n_short"] > 0 for r in rows))
                with open(sets_out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({"_meta": meta}) + "\n")
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(stats_line(name, rows))
    if a.plans_out:
        n_of = {}
        for model in MODELS:
            for name in SETS[model]:
                h = read_header(sets_out / f"{name}.jsonl")
                if h:
                    n_of[name] = h["n"]
        print(f"[plans] {write_plan(n_of, Path(a.plans_out))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
