"""E8 for Nüwa (11-08): remove the row-0 tokens that official Nüwa's FINAL keep set holds, as E8 does for the
single-stage official methods (scripts/make_role_sets.py fam_strip; paper sec:inv-accident, fig:selection a).

  nuwa-xtop   the official final set K minus its row-0 tokens (k0 of them)
  nuwa-xbot   K minus its last-row tokens (kL)
  nuwa-xrnd   K minus min(k0, |K_inner|) random tokens of K off both rows (K_inner)
  nuwa-xrndb  K minus min(kL, |K_inner|) random tokens of K_inner
each refilled with as many random tokens of the pool = stage-1 survivors outside K, row 0 and the last row (Nüwa's
stage 2 can only keep what stage 1 kept), so the count stays that of K.  Stage 1 and the stage-2 scores are the
official ones (eval/methods/nuwa.py, unchanged); only the stage-2 keep list is edited, at the official layer.

Randomness exactly as fam_strip: one generator per sample, rng_for(bench_id, seed); the pool permutation first (the
four arms add prefixes of one permutation), then rnd / rndb's removal permutation of K_inner (nested).  An image with
fewer than two token rows is left unchanged (row 0 = last row; fam_strip skips such samples).
Summary: (top - rnd) - (bot - rndb), paired per sample (e8_dd.py).  Not an official configuration: these cells are
interventions on the official method, never competitors."""
from __future__ import annotations

import zlib
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .nuwa import Nuwa

ARMS = ("top", "bot", "rnd", "rndb")


def rng_for(bench_id: str, seed: int) -> np.random.Generator:
    """scripts/make_role_sets.py rng_for (same stream per sample and seed)."""
    return np.random.default_rng(seed * 1_000_003 + zlib.crc32(bench_id.encode()) % 1_000_003)


def bands_of(keep1: Sequence[int], spans: Sequence[Tuple[int, int]], grids: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    """Per stage-1 survivor (original visual index, sorted): 1 = row 0 of its image, 2 = last row, 0 = neither;
    -1 = an image with < 2 rows (left alone)."""
    out = np.zeros(len(keep1), dtype=int)
    for j, o in enumerate(keep1):
        img = next(i for i, (s, e) in enumerate(spans) if s <= o < e)
        s, _ = spans[img]
        _, h, w = grids[img]
        q = o - s
        out[j] = -1 if h < 2 else (1 if q < w else (2 if q >= (h - 1) * w else 0))
    return out


def strip_keep(local_keep: Sequence[int], bands: np.ndarray, arm: str, rng: np.random.Generator) -> Tuple[List[int], Dict]:
    """local_keep: the official stage-2 keep list (indices into the stage-1 survivors); bands: bands_of(...).
    Returns the edited sorted list and the counts (k0, kL, n_removed, n_added)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
    n = len(bands)
    kept = np.zeros(n, dtype=bool)
    kept[list(local_keep)] = True
    pool = np.flatnonzero(~kept & (bands == 0))
    inner = np.flatnonzero(kept & (bands == 0))
    k_top, k_bot = np.flatnonzero(kept & (bands == 1)), np.flatnonzero(kept & (bands == 2))
    k0, kL = len(k_top), len(k_bot)
    perm = rng.permutation(pool)
    if arm in ("top", "bot"):
        rem = k_top if arm == "top" else k_bot
    else:
        rem = rng.permutation(inner)[:min(k0 if arm == "rnd" else kL, len(inner))]
    add = perm[:len(rem)]
    new = kept.copy()
    new[rem] = False
    new[add] = True
    info = dict(k0=k0, kL=kL, n_removed=int(len(rem)), n_added=int(len(add)))
    if not new.any():                      # nothing left (only with an empty pool): keep the official set
        return sorted(int(i) for i in local_keep), dict(info, unchanged=True)
    return [int(i) for i in np.flatnonzero(new)], info


class NuwaStrip(Nuwa):
    """Official Nüwa (our budget grid) with the E8 edit of its stage-2 keep list; `arm` per subclass."""
    arm: str = ""

    def __init__(self, ratio: float, **kw):
        super().__init__(ratio, **kw)
        self._s1 = None
        self.last_strip: Dict = {}

    def select(self, ctx) -> List[int]:
        keep = super().select(ctx)
        self._s1 = dict(bid=ctx.sample.bench_id, keep=list(keep),
                        spans=list(ctx.image_spans or [(0, ctx.n_visual)]), grids=[tuple(g) for g in ctx.grids])
        return keep

    def select_stage(self, ctx, stage_idx: int) -> List[int]:
        local = super().select_stage(ctx, stage_idx)
        s1 = self._s1
        if s1 is None or s1["bid"] != ctx.sample.bench_id:
            raise RuntimeError(f"{self.name}: stage 2 of {ctx.sample.bench_id} without its stage 1")
        bands = bands_of(s1["keep"], s1["spans"], s1["grids"])
        out, self.last_strip = strip_keep(local, bands, self.arm, rng_for(s1["bid"], self.seed))
        self._s1 = None
        return out


class NuwaStripTop(NuwaStrip):
    name, arm = "nuwa-xtop", "top"


class NuwaStripBot(NuwaStrip):
    name, arm = "nuwa-xbot", "bot"


class NuwaStripRnd(NuwaStrip):
    name, arm = "nuwa-xrnd", "rnd"


class NuwaStripRndb(NuwaStrip):
    name, arm = "nuwa-xrndb", "rndb"


NUWA_STRIP = {c.name: c for c in (NuwaStripTop, NuwaStripBot, NuwaStripRnd, NuwaStripRndb)}
