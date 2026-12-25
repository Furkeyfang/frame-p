"""InternVL3.5-8B global-view keep-sets: is the thumbnail InternVL's "first row" (the tokens the coordinate read-out
needs besides the target)?  Keep-only 1/9 like the E7 sets (scripts/make_xarch_sets.py; B = ceil(N / 9), random fill
tier by tier ONLY_FILL_TIERS, rng_for(bench_id, seed)), gather.  G = the target's tile tokens Gt plus its thumbnail
tokens Gh (make_xarch_sets' G); th = the thumbnail's 256 tokens (multi-tile images only).

  only_gall_ivl_nothumb       Gt kept entirely, fill from the tiles only: no thumbnail token at all
  only_gall_ivl_thumbfull     G U th kept entirely, fill from the tiles
  only_gall_ivl_thumbfull_rnd G U k random non-GT TILE tokens, k = |th minus G| (count-matched placebo of thumbfull),
                              fill from the tiles (never the thumbnail), so it keeps exactly the thumbfull count
Single-tile images have no thumbnail: their lines are only_gall_ivl's rule on the tile (nothumb = thumbfull = rnd = G U
fill, k = 0) and the comparisons are read on the multi-tile samples.

  python -m scripts.make_thumb_sets --preds $E/preds/v2 --split $E/data/v2_dev_singlebox.jsonl --sets-out $E/sets
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analysis.token_roles import TARGET_ROLES, TILE_SIDE
from scripts.make_role_sets import ONLY_FILL_TIERS, rng_for, row, take_tiers
from scripts.make_xarch_sets import ivl_population, load_baseline

RATIO = 1 / 9
SETS = ["only_gall_ivl_nothumb", "only_gall_ivl_thumbfull", "only_gall_ivl_thumbfull_rnd"]


def build(it, kind: str, seed: int):
    B = max(1, math.ceil(it.N / 9))
    t0 = it.tc * it.tr * TILE_SIDE * TILE_SIDE
    th = np.arange(t0, it.N) if it.th else np.array([], dtype=int)
    G = np.asarray(it.G, dtype=int)
    Gt = G[G < t0]
    rng = rng_for(it.bid, seed)
    k = len(np.setdiff1d(th, G))
    if kind == "nothumb":
        named = Gt
    elif kind == "thumbfull":
        named = np.union1d(G, th)
    else:
        ok = np.zeros(it.N, dtype=bool); ok[:t0] = True; ok[G] = False
        P = rng.permutation(np.flatnonzero(ok))[:k]
        named = np.union1d(G, P)
    named = named.astype(int)
    fill, short = np.array([], dtype=int), 0
    if len(named) < B:
        pool = np.zeros(it.N, dtype=bool); pool[:t0] = True; pool[named] = False      # fill from the tiles only
        fill, short = take_tiers(it, pool, B - len(named), rng, tiers=ONLY_FILL_TIERS, exclude=set(TARGET_ROLES))
    keep = np.concatenate([named, fill]).astype(int)
    return row(it, keep, RATIO, budget=B, over_budget=int(len(named) > B), fill_short=short,
               n_added=len(named) - len(G), k=k, n_thumb_kept=int((keep >= t0).sum()),
               tile_cols=it.tc, tile_rows=it.tr, thumbnail=int(it.th))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets-out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.sets_out); out.mkdir(parents=True, exist_ok=True)
    items, skipped = ivl_population(a.split, load_baseline(Path(a.preds), "internvl3.5-8b"), {})
    for name in SETS:
        kind = name.rsplit("ivl_", 1)[1].replace("thumbfull_rnd", "rnd")
        rows = [build(it, kind, a.seed) for it in items]
        meta = dict(set=name, n=len(rows), seed=a.seed, family="thumb", model="internvl3.5-8b", nominal_ratio=RATIO,
                    population="single_image_single_box", skipped=skipped, kind=kind,
                    n_multi_tile=sum(r["thumbnail"] for r in rows))
        path = out / f"{name}.jsonl"
        if path.exists():
            raise SystemExit(f"{path} exists")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"_meta": meta}) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[thumb] {name}: {len(rows)} lines, keep mean {np.mean([len(r['keep']) for r in rows]):.1f}, "
              f"thumb kept mean {np.mean([r['n_thumb_kept'] for r in rows]):.1f}, k mean {np.mean([r['k'] for r in rows]):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
