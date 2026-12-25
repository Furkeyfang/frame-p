"""Sequence-position cue keep-sets: does a pruned VLM read a target's position
from how many visual tokens precede it in the sequence?  Same keep-only 1/9 rule as the E7 / P8 sets (GT box kept
entirely + k extra tokens + random fill to B = ceil(N / 9)), with the k extras restricted by sequence position:

  before   k random non-GT tokens that precede the target's first token in the sequence
  after    k random non-GT tokens that follow the target's last token
  head     the first k non-GT tokens of the sequence (InternVL only; the dense sequence start)

k = |top row minus G| of the sample, the k of the first-row variant (Qwen2.5-VL-7B: grid row 0, = only_gall_rndgw's
n_match; InternVL3.5-8B: mosaic row 0 = row 0 of the top row of tiles, = only_gall_ivl_imgtop_rnd's k).  before / after
follow the count-matched placebo rule of those sets (make_xarch_sets.rnd_plus / make_role_sets only_gall_rndgw): the
extras P and the fill avoid T (Qwen2.5-VL: grid row 0; InternVL: row 0 of every 256-token block), so they differ from
only_gall_rndgw / only_gall_ivl_imgtop_rnd only in WHERE the k extras may lie; head is a variant (gt_plus rule, its
extras may include T).  InternVL pools exclude the thumbnail (it follows every tile in the sequence): "before" /
"after" refer to the target's tile tokens (G minus the thumbnail).  A pool with fewer than k candidates takes them all
(n_short = k - |P| > 0); the comparisons are read on the samples where both before and after are not short.
Lines also carry n_pre = kept tokens preceding the target's first token (the target's sequence index under reindex).

  python -m scripts.make_seqcue_sets --preds $E/preds/v2 --split $E/data/v2_dev_singlebox.jsonl --sets-out $E/sets
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analysis.aggregate import load_preds
from analysis.token_roles import TARGET_ROLES, TILE_SIDE, mosaic_seq_index
from scripts.make_role_sets import ONLY_FILL_TIERS, population, rng_for, row, take_tiers
from scripts.make_xarch_sets import ivl_population, load_baseline, recorded_grids

RATIO = 1 / 9
SETS = {"qwen2.5-vl-7b": ["only_gall_before", "only_gall_after"],
        "internvl3.5-8b": ["only_gall_ivl_before", "only_gall_ivl_after", "only_gall_ivl_head"]}


def layout(it, tiled: bool):
    """-> (T, k, Gseq, seq_end): no-go row(s) for P and the fill, the first-row k, the target's sequence tokens,
    the end of the tile part of the sequence (exclusive)."""
    if tiled:                                   # make_xarch_sets.top_rows: row 0 of every 256-token block
        n_blocks = it.tc * it.tr + int(it.th)
        T = (np.arange(n_blocks)[:, None] * TILE_SIDE * TILE_SIDE + np.arange(TILE_SIDE)[None]).reshape(-1)
        R0 = mosaic_seq_index(it.tc, it.tr)[0].astype(int)
        seq_end = it.tc * it.tr * TILE_SIDE * TILE_SIDE
    else:
        T = R0 = np.arange(it.gw)
        seq_end = it.N
    G = np.asarray(it.G, dtype=int)
    Gseq = G[G < seq_end]
    return T, len(np.setdiff1d(R0, G)), Gseq, seq_end


def build(it, kind: str, tiled: bool, seed: int):
    B = max(1, math.ceil(it.N / 9))
    T, k, Gseq, seq_end = layout(it, tiled)
    rng = rng_for(it.bid, seed)
    lo, hi = int(Gseq.min()), int(Gseq.max())
    cand = np.zeros(it.N, dtype=bool); cand[:seq_end] = True; cand[it.G] = False
    if kind == "head":
        P = np.flatnonzero(cand)[:k]
        avoid = np.zeros(it.N, dtype=bool)
    else:
        cand[T] = False
        if kind == "before":
            cand[lo:] = False
        else:
            cand[:hi + 1] = False
        P = np.sort(rng.permutation(np.flatnonzero(cand))[:k]).astype(int)
        avoid = np.zeros(it.N, dtype=bool); avoid[T] = True
    named = np.union1d(it.G, P).astype(int)
    fill, short = np.array([], dtype=int), 0
    if len(named) < B:
        pool = ~avoid; pool[named] = False
        fill, short = take_tiers(it, pool, B - len(named), rng, tiers=ONLY_FILL_TIERS, exclude=set(TARGET_ROLES))
    keep = np.concatenate([named, fill]).astype(int)
    f = dict(budget=B, over_budget=int(len(named) > B), fill_short=short, n_added=len(named) - len(it.G), k=k,
             n_short=k - len(P), n_pre=int((keep < lo).sum()), first_gt=lo)
    if tiled:
        f.update(tile_cols=it.tc, tile_rows=it.tr, thumbnail=int(it.th))
    else:
        f.update(gh=it.gh, gw=it.gw)
    return row(it, keep, RATIO, **f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets-out", required=True)
    ap.add_argument("--models", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.sets_out); out.mkdir(parents=True, exist_ok=True)
    for model in a.models:
        tiled = model.startswith("internvl")
        if tiled:
            items, skipped = ivl_population(a.split, load_baseline(Path(a.preds), model), recorded_grids(Path(a.preds), model))
        else:
            P = {"none": {1.0: load_baseline(Path(a.preds), model)}}
            items, _, skipped = population(a.split, P, model)
        for name in SETS[model]:
            kind = name.rsplit("_", 1)[1]
            rows = [build(it, kind, tiled, a.seed) for it in items]
            meta = dict(set=name, n=len(rows), seed=a.seed, family="seqcue", model=model, nominal_ratio=RATIO,
                        population="single_image_single_box", skipped=skipped, kind=kind,
                        n_short=sum(r["n_short"] > 0 for r in rows))
            path = out / f"{name}.jsonl"
            if path.exists():
                raise SystemExit(f"{path} exists")
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"_meta": meta}) + "\n")
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            ks = np.array([r["k"] for r in rows]); sh = np.array([r["n_short"] for r in rows])
            print(f"[seqcue] {name}: {len(rows)} lines, k mean {ks.mean():.1f}, short lines {int((sh > 0).sum())}, "
                  f"n_pre mean {np.mean([r['n_pre'] for r in rows]):.1f}, keep mean {np.mean([len(r['keep']) for r in rows]):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
