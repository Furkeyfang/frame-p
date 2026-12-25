"""Reference baselines every structured method must beat.

none        : no compression (ratio forced to 1.0)
random      : uniform random keep (run with >=3 seeds)
grid_pool   : spatially uniform keep -- the token nearest each cell of a coarser grid
resize_down : lower the input resolution so the model natively produces ~ratio tokens
"""
from __future__ import annotations

import math
import zlib
from typing import List, Sequence

import numpy as np

from .base import Compressor, CompressionContext, InputStageCompressor


class NoCompression(Compressor):
    name = "none"
    stage = "encoder"

    def __init__(self, ratio: float = 1.0, **kw):
        super().__init__(1.0, **kw)

    def _select_single(self, ctx, start, end):
        return list(range(start, end))


class RandomPrune(Compressor):
    name = "random"
    stage = "encoder"

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        n = end - start
        # stable across processes (Python's hash() of str is salted per process)
        rng = np.random.default_rng(self.seed * 1_000_003 + zlib.crc32(ctx.sample.bench_id.encode()) % 1_000_003)
        keep = rng.choice(n, size=self.n_keep(n), replace=False)
        return (keep + start).tolist()


class GridPool(Compressor):
    """Keep one token per cell of a uniform coarse grid (nearest to cell centre).  Needs grids."""
    name = "grid"
    stage = "encoder"

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        img = ctx.image_spans.index((start, end)) if ctx.image_spans else 0
        t, h, w = ctx.grids[img] if ctx.grids else (1, 1, end - start)
        n = end - start
        k = self.n_keep(n)
        return [start + i for i in uniform_grid_indices(h, w, k, t)]


def uniform_grid_indices(h: int, w: int, k: int, t: int = 1) -> List[int]:
    """Row-major indices of exactly min(k, t h w) tokens spread uniformly over a (t, h, w) grid.

    A gh x gw lattice with gh gw >= k per frame, thinned uniformly to k.  In an earlier version gw was rounded down and
    shortfalls were never filled, so 41-46% of grid sizes kept fewer than k tokens (up to 11% fewer at 1/18)."""
    k = min(k, t * h * w)
    per_frame = max(1, int(math.ceil(k / t)))
    ratio = per_frame / (h * w)
    gh = min(h, max(1, int(round(h * math.sqrt(ratio)))))
    gw = min(w, max(1, int(math.ceil(per_frame / gh))))
    while gh * gw < per_frame:
        gh, gw = (gh + 1, gw) if gh < h else (gh, gw + 1)
    out = []
    for f in range(t):
        rows = np.linspace(0, h - 1, gh)
        cols = np.linspace(0, w - 1, gw)
        for r in rows:
            for c in cols:
                out.append(f * h * w + int(round(r)) * w + int(round(c)))
    out = sorted(set(out))
    if len(out) < k:            # rounded lattice points collided: fill uniformly from the unselected tokens
        taken = set(out)
        rest = [i for i in range(t * h * w) if i not in taken]
        idx = np.linspace(0, len(rest) - 1, k - len(out)).round().astype(int)
        out = sorted(set(out) | {rest[i] for i in idx})
    if len(out) > k:            # thin uniformly
        idx = np.linspace(0, len(out) - 1, k).round().astype(int)
        out = [out[i] for i in idx]
    return out


class ResizeDown(InputStageCompressor):
    name = "resize"
