"""Oracle ("god's-eye") keep-sets at the EXACT official budget: with the GT box, how far do the findings take a plain
priority rule?  Each line keeps exactly n_keep = max(1, ceil(N r)) tokens (eval/methods/base.Compressor.n_keep, the
official methods' count), filled from a priority list; r = 1/9 and 1/18.

Qwen2.5-VL-7B (grid gh x gw; G = GT box tokens; R0 = row 0 minus G, in a spread order: the two corners, then the
column midpoints coarse to fine, so any prefix is spread over the row):
  orc_q25_T_<r>     G (random order) -> every other token (random)
  orc_q25_P_<r>     G perimeter-first (the box's corner tokens, its edge tokens, then the interior) -> the rest
  orc_q25_RT_<r>    R0 -> G -> the rest
  orc_q25_RhT_<r>   the first half of R0 (spread order) -> G -> the rest
  orc_q25_RhP_<r>   the first half of R0 -> G perimeter-first -> the rest
InternVL3.5-8B (tiles + thumbnail; Gh = GT tokens of the thumbnail, Gt = of the tiles, TH = the other thumbnail tokens
in a coarse-to-fine lattice order over its 16 x 16 grid):
  orc_ivl_T_<r>     G (random order) -> the rest
  orc_ivl_TH_<r>    Gh -> TH -> Gt -> the rest            (global view first)
  orc_ivl_TtH_<r>   Gh -> Gt -> TH -> the rest            (target first)
  orc_ivl_THhP_<r>  Gh -> the first ceil((n - |Gh|) / 2) of TH -> Gt perimeter-first (on the tile mosaic) -> the rest
Random orders use make_role_sets.rng_for(bench_id, seed).  Single-tile InternVL images have no thumbnail: TH and TtH
reduce to T there.  "Perimeter-first" ranks the target tokens by the bounding rectangle of their (row, col): its four
corners, then the tokens on its edges, then the interior, each group in G's random order; when G exceeds the budget this
keeps the box's extent instead of a random patch of it.  The perimeter rules add no rng draws, so a re-run reproduces
the other rules' files byte for byte (an existing file is checked, not rewritten).

  python -m scripts.make_oracle_sets --preds $E/preds/v2 --split $E/data/v2_dev_singlebox.jsonl --sets-out $E/sets
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analysis.token_roles import TILE_SIDE
from scripts.make_role_sets import population, rng_for, row
from scripts.make_xarch_sets import ivl_population, load_baseline

RATIOS = {"1_9": 1 / 9, "1_18": 1 / 18}


def tz(i: int, cap: int) -> int:
    """trailing zeros of i (0 counts as cap): the coarse-to-fine level of a lattice index."""
    if i == 0:
        return cap
    n = 0
    while i % 2 == 0 and n < cap:
        i //= 2
        n += 1
    return n


def spread_1d(n: int) -> list:
    """0, n-1, then the midpoints coarse to fine (ties left to right)."""
    cap = max(1, int(math.ceil(math.log2(max(n, 2)))))
    rest = sorted(range(1, n - 1), key=lambda c: (-tz(c, cap), c))
    return ([0] + ([n - 1] if n > 1 else []) + rest)[:n]


def spread_2d(side: int) -> list:
    """flat indices of a side x side grid, coarse lattice first (both coordinates divisible by large powers of 2)."""
    cap = int(math.ceil(math.log2(side)))
    cells = [(r, c) for r in range(side) for c in range(side)]
    cells.sort(key=lambda rc: (-min(tz(rc[0], cap), tz(rc[1], cap)), rc[0], rc[1]))
    return [r * side + c for r, c in cells]


def take(order, n: int) -> np.ndarray:
    seen, out = set(), []
    for i in order:
        i = int(i)
        if i not in seen:
            seen.add(i); out.append(i)
            if len(out) == n:
                break
    return np.array(sorted(out), dtype=int)


def perimeter_first(order, rc) -> list:
    """order (token ids) re-ranked corners -> edges -> interior of the bounding rectangle of rc (token -> (row, col)),
    stable within each group."""
    if not len(order):
        return []
    R = np.array([rc[int(t)][0] for t in order]); C = np.array([rc[int(t)][1] for t in order])
    er, ec = np.isin(R, (R.min(), R.max())), np.isin(C, (C.min(), C.max()))
    rank = np.where(er & ec, 0, np.where(er | ec, 1, 2))
    return [int(order[i]) for i in np.argsort(rank, kind="stable")]


def q25_lines(it, r: float, seed: int):
    n = max(1, int(math.ceil(it.N * r)))
    rng = rng_for(it.bid, seed)
    G = rng.permutation(np.asarray(it.G, dtype=int))
    rest = rng.permutation(np.setdiff1d(np.arange(it.N), it.G))
    gset = set(int(g) for g in it.G)
    R0 = [c for c in spread_1d(it.gw) if c not in gset]
    half = R0[:int(math.ceil(len(R0) / 2))]
    P = perimeter_first(G, {int(g): divmod(int(g), it.gw) for g in G})
    f = dict(budget=n, gh=it.gh, gw=it.gw, n_gt=len(G), n_r0=len(R0))
    return {"T": (take(list(G) + list(rest), n), f),
            "P": (take(P + list(rest), n), f),
            "RT": (take(R0 + list(G) + list(rest), n), f),
            "RhT": (take(half + list(G) + list(rest), n), f),
            "RhP": (take(half + P + list(rest), n), f)}


def ivl_lines(it, r: float, seed: int):
    n = max(1, int(math.ceil(it.N * r)))
    rng = rng_for(it.bid, seed)
    t0 = it.tc * it.tr * TILE_SIDE * TILE_SIDE
    G = np.asarray(it.G, dtype=int)
    Gt, Gh = rng.permutation(G[G < t0]), rng.permutation(G[G >= t0])
    rest = rng.permutation(np.setdiff1d(np.arange(it.N), G))
    gset = set(int(g) for g in G)
    TH = [t0 + i for i in spread_2d(TILE_SIDE) if t0 + i not in gset] if it.th else []
    f = dict(budget=n, tile_cols=it.tc, tile_rows=it.tr, thumbnail=int(it.th), n_gt=len(G), n_gt_thumb=len(Gh))
    Gr = list(rng_for(it.bid, seed + 7).permutation(G))
    per = TILE_SIDE * TILE_SIDE
    Pt = perimeter_first(Gt, {int(t): ((t // per // it.tc) * TILE_SIDE + t % per // TILE_SIDE,
                                       (t // per % it.tc) * TILE_SIDE + t % TILE_SIDE) for t in Gt})
    hth = TH[:max(0, int(math.ceil((n - len(Gh)) / 2)))]
    return {"T": (take(Gr + list(rest), n), f),
            "TH": (take(list(Gh) + TH + list(Gt) + list(rest), n), f),
            "TtH": (take(list(Gh) + list(Gt) + TH + list(rest), n), f),
            "THhP": (take(list(Gh) + hth + Pt + list(rest), n), f)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets-out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.sets_out); out.mkdir(parents=True, exist_ok=True)
    for model, pre, tiled in (("qwen2.5-vl-7b", "orc_q25", False), ("internvl3.5-8b", "orc_ivl", True)):
        base = load_baseline(Path(a.preds), model)
        items = ivl_population(a.split, base, {})[0] if tiled else population(a.split, {"none": {1.0: base}}, model)[0]
        for rl, r in RATIOS.items():
            cells = {}
            for it in items:
                for rule, (keep, f) in (ivl_lines if tiled else q25_lines)(it, r, a.seed).items():
                    cells.setdefault(rule, []).append(row(it, keep, r, **f))
            for rule, rows in cells.items():
                name = f"{pre}_{rule}_{rl}"
                path = out / f"{name}.jsonl"
                meta = dict(set=name, n=len(rows), seed=a.seed, family="oracle", model=model, rule=rule, nominal_ratio=r)
                text = "".join(json.dumps(x) + "\n" for x in [{"_meta": meta}] + rows)
                if path.exists():
                    if path.read_text(encoding="utf-8") != text:
                        raise SystemExit(f"{path} exists and differs")
                    print(f"[oracle] {name}: unchanged")
                    continue
                with open(path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(text)
                print(f"[oracle] {name}: {len(rows)} lines, keep mean {np.mean([len(x['keep']) for x in rows]):.1f}, "
                      f"budget mean {np.mean([x['budget'] for x in rows]):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
