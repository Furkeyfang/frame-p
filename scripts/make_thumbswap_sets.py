"""InternVL3.5-8B thumbnail-protection keep-sets: does a GT-free "keep the global view" rule fix the official pruning
methods?  From the official gather run of each encoder-stage method at 2/9 and 1/9 (<preds>/internvl3.5-8b/<m>_kpid,
random: random_kpid_s0; kept_indices = K), budget unchanged (sets thsw_<arm>_<m>_<2_9 | 1_9>):

  thsw_base_<m>_1_9    K itself (given-K must reproduce the official cell: the methods prune at the encoder stage)
  thsw_thumb_<m>_1_9   K minus k random tile tokens of K, plus the k thumbnail tokens missing from K
                       (k = min(|thumbnail minus K|, |K in the tiles|)): the whole thumbnail is kept when K holds
                       enough tile tokens to give up
  thsw_rnd_<m>_1_9     placebo: the same k tile tokens removed (the same draw), k random tile tokens outside K added
No ground truth is used (the removed tile tokens are random, not "non-target").  Single-tile images have no thumbnail:
their three lines are K.  Lines carry k, n_thumb_K (thumbnail tokens in K), tile_cols, tile_rows, thumbnail.

  python -m scripts.make_thumbswap_sets --preds $E/preds/v2 --split $E/data/v2_dev_singlebox.jsonl --sets-out $E/sets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.token_roles import TILE_SIDE
from eval.schema import read_jsonl
from scripts.make_role_sets import rng_for, row
from scripts.make_xarch_sets import ivl_population, load_baseline

RATIOS = {"2_9": (2 / 9, "retain0.222222.jsonl"), "1_9": (1 / 9, "retain0.111111.jsonl")}
METHODS = ["vispruner", "divprune"]
M = "internvl3.5-8b"


def tag(m: str) -> str:
    return "random_kpid_s0" if m == "random" else f"{m}_kpid"


def build(it, K, seed: int):
    """-> {arm: (keep, fields)} for arm in base / thumb / rnd."""
    K = np.unique(np.asarray(K, dtype=int))
    t0 = it.tc * it.tr * TILE_SIDE * TILE_SIDE
    f = dict(tile_cols=it.tc, tile_rows=it.tr, thumbnail=int(it.th), n_thumb_K=int((K >= t0).sum()))
    if not it.th:
        return {a: (K, dict(f, k=0)) for a in ("base", "thumb", "rnd")}
    Kt = K[K < t0]
    miss = np.setdiff1d(np.arange(t0, it.N), K)
    k = int(min(len(miss), len(Kt)))
    rng = rng_for(it.bid, seed)
    drop = rng.permutation(Kt)[:k]
    kept = np.setdiff1d(K, drop)
    outside = np.setdiff1d(np.arange(t0), K)
    add_rnd = rng.permutation(outside)[:k]
    return {"base": (K, dict(f, k=0)),
            "thumb": (np.union1d(kept, miss[:k]), dict(f, k=k)),
            "rnd": (np.union1d(kept, add_rnd), dict(f, k=k, n_short=k - len(add_rnd)))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets-out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.sets_out); out.mkdir(parents=True, exist_ok=True)
    items, skipped = ivl_population(a.split, load_baseline(Path(a.preds), M), {})
    I = {it.bid: it for it in items}
    for (m, (rl, (ratio, fname))) in [(m, x) for m in METHODS for x in RATIOS.items()]:
        P = {p["bench_id"]: p for p in read_jsonl(Path(a.preds) / M / tag(m) / fname)}
        rows = {arm: [] for arm in ("base", "thumb", "rnd")}
        for b, it in I.items():
            p = P.get(b)
            if p is None or p.get("error") or not p.get("kept_indices") or p.get("n_visual_tokens_full") != it.N:
                continue
            for arm, (keep, f) in build(it, p["kept_indices"], a.seed).items():
                rows[arm].append(row(it, keep, ratio, **f))
        for arm, rs in rows.items():
            name = f"thsw_{arm}_{m}_{rl}"
            path = out / f"{name}.jsonl"
            if path.exists():
                raise SystemExit(f"{path} exists")
            meta = dict(set=name, n=len(rs), seed=a.seed, family="thumbswap", model=M, method=m, arm=arm,
                        nominal_ratio=ratio, source=tag(m), skipped=skipped)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps({"_meta": meta}) + "\n")
                for r in rs:
                    fh.write(json.dumps(r) + "\n")
            print(f"[thumbswap] {name}: {len(rs)} lines, keep mean {np.mean([len(r['keep']) for r in rs]):.1f}, "
                  f"k mean {np.mean([r['k'] for r in rs]):.1f}, thumb in K mean {np.mean([r['n_thumb_K'] for r in rs]):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
