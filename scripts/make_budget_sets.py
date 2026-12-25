"""Fixed-budget factorial: target completeness x global reference.

Keep-only 1/9, gather.  Per sample one random order of the target's tokens (common random numbers): the target kept
is its first ceil(f |T|) tokens, f in {1, 0.5, 0.25} (nested subsets, the same in both arms).  The total kept equals the
f = 1 reference arm's count on every line (= max(B, |T| + k)), so a smaller target frees tokens for the random fill.

  Qwen2.5-VL-7B   T = the GT box tokens G; reference R = row 0 minus G (k tokens).
                  bud_q25_f<100|50|25>_ref    T_f U R + fill
                  bud_q25_f<100|50|25>_noref  T_f U P + fill, P = k random tokens outside row 0 and G
  InternVL3.5-8B  T = the target's TILE tokens Gt; reference R = the whole thumbnail (256 tokens, multi-tile images).
                  bud_ivl_f<..>_ref    T_f U thumbnail + fill
                  bud_ivl_f<..>_noref  T_f U P + fill, P = 256 random tile tokens outside Gt (no thumbnail token)
The fill is random, tier by tier (ONLY_FILL_TIERS, bg first), from outside R's region (Qwen: row 0; InternVL: the
thumbnail) and outside the whole target, so dropped target tokens never come back.  Single-tile InternVL images (no
thumbnail) get the same lines in both arms; read the InternVL arms on multi-tile samples.

  python -m scripts.make_budget_sets --preds $E/preds/v2 --split $E/data/v2_dev_singlebox.jsonl --sets-out $E/sets
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analysis.token_roles import TARGET_ROLES, TILE_SIDE
from scripts.make_role_sets import ONLY_FILL_TIERS, population, rng_for, row, take_tiers
from scripts.make_xarch_sets import ivl_population, load_baseline

RATIO = 1 / 9
FRACS = {"100": 1.0, "50": 0.5, "25": 0.25}


def regions(it, tiled: bool):
    """-> (T target tokens, R reference tokens, no-go mask for P and the fill: R's region U the whole target)."""
    G = np.asarray(it.G, dtype=int)
    nogo = np.zeros(it.N, dtype=bool)
    if tiled:
        t0 = it.tc * it.tr * TILE_SIDE * TILE_SIDE
        T = G[G < t0]
        R = np.arange(t0, it.N) if it.th else np.array([], dtype=int)
        nogo[t0:] = True
    else:
        T = G
        R = np.setdiff1d(np.arange(it.gw), G)
        nogo[:it.gw] = True
    nogo[G] = True
    return T, R, nogo


def build(it, tiled: bool, seed: int):
    """-> {set suffix: line} for the six cells of one sample."""
    B = max(1, math.ceil(it.N / 9))
    T, R, nogo = regions(it, tiled)
    order = rng_for(it.bid, seed).permutation(T)
    total = max(B, len(T) + len(R)) if not tiled or it.th else max(B, len(T))
    out = {}
    for fs, f in FRACS.items():
        Tf = np.sort(order[:max(1, math.ceil(f * len(T)))]).astype(int)
        for arm in ("ref", "noref"):
            rng = rng_for(it.bid, seed + 1 + (arm == "noref"))
            if arm == "ref":
                X = R
            else:
                X = np.sort(rng.permutation(np.flatnonzero(~nogo))[:len(R)]).astype(int)
            named = np.union1d(Tf, X).astype(int)
            fill, short = np.array([], dtype=int), 0
            if len(named) < total:
                pool = ~nogo
                pool[named] = False
                fill, short = take_tiers(it, pool, total - len(named), rng, tiers=ONLY_FILL_TIERS,
                                         exclude=set(TARGET_ROLES))
            keep = np.concatenate([named, fill]).astype(int)
            f_ = dict(f=f, n_target=len(Tf), n_target_full=len(T), k=len(R), n_extra=len(X), total=total,
                      fill_short=short, budget=B)
            f_.update(dict(tile_cols=it.tc, tile_rows=it.tr, thumbnail=int(it.th)) if tiled else dict(gh=it.gh, gw=it.gw))
            out[f"f{fs}_{arm}"] = row(it, keep, RATIO, **f_)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets-out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.sets_out); out.mkdir(parents=True, exist_ok=True)
    for model, prefix, tiled in (("qwen2.5-vl-7b", "bud_q25", False), ("internvl3.5-8b", "bud_ivl", True)):
        base = load_baseline(Path(a.preds), model)
        if tiled:
            items, _ = ivl_population(a.split, base, {})
        else:
            items, _, _ = population(a.split, {"none": {1.0: base}}, model)
        cells = {}
        for it in items:
            for suf, line in build(it, tiled, a.seed).items():
                cells.setdefault(suf, []).append(line)
        for suf, rows in cells.items():
            name = f"{prefix}_{suf}"
            path = out / f"{name}.jsonl"
            if path.exists():
                raise SystemExit(f"{path} exists")
            meta = dict(set=name, n=len(rows), seed=a.seed, family="budget", model=model, nominal_ratio=RATIO)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps({"_meta": meta}) + "\n")
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            print(f"[budget] {name}: {len(rows)} lines, keep mean {np.mean([len(r['keep']) for r in rows]):.1f}, "
                  f"target {np.mean([r['n_target'] for r in rows]):.1f}/{np.mean([r['n_target_full'] for r in rows]):.1f}, "
                  f"short {sum(r['fill_short'] > 0 for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
