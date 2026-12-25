"""Position-aware selection (IVC-Prune style) and a generic "anchor quota" wrapper.

IVC tokens (Zhang et al., ICLR 2026): positions m whose M-RoPE rotation is close to the
identity (sum_k cos(m*theta_k) large) or to 90 degrees (sum_k sin(m*theta_k) large).
They depend only on position, so for Qwen-style 2-D grids we compute the score per
(row, col) using the model's rotary base and the image's position ids.

`AnchorQuota` wraps any Compressor: reserve a fixed fraction of the budget for a given
anchor set (IVC / GT boundary ring / GT interior), fill the rest with the wrapped method.
This is the mechanism behind M1 factorial and E4 ablation 2.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from .base import Compressor, CompressionContext


def rope_axis_scores(positions: np.ndarray, head_dim: int = 128, base: float = 1_000_000.0):
    """V(m)=sum_k cos(m*theta_k), U(m)=sum_k sin(m*theta_k) for integer positions m."""
    k = np.arange(head_dim // 2)
    theta = base ** (-2.0 * k / head_dim)
    ang = positions[:, None] * theta[None, :]
    return np.cos(ang).sum(1), np.sin(ang).sum(1)


def ivc_indices(grid_h: int, grid_w: int, frac: float = 0.10, head_dim: int = 128, base: float = 1e6,
                row_axis_dim: Optional[int] = None) -> List[int]:
    """Row-major token indices forming the implicit-coordinate set for one image.

    Qwen M-RoPE assigns (t, h, w) ids; the image tokens' h id = row, w id = col (plus a text
    offset that is identical for all tokens of the image and therefore ignored).  We score
    rows and cols separately and take the union of top-frac rows x all cols and top-frac
    cols x all rows -- i.e. the "ruler" lines of the grid.  This is our 2-D reading of the
    IVC criterion; the exact per-dimension split of the original paper is an E4 ablation.
    """
    n_rows, n_cols = max(1, int(round(grid_h * frac))), max(1, int(round(grid_w * frac)))
    vr, ur = rope_axis_scores(np.arange(grid_h), head_dim, base)
    vc, uc = rope_axis_scores(np.arange(grid_w), head_dim, base)
    rows = set(np.argsort(-vr)[:n_rows].tolist()) | set(np.argsort(-ur)[:n_rows].tolist())
    cols = set(np.argsort(-vc)[:n_cols].tolist()) | set(np.argsort(-uc)[:n_cols].tolist())
    out = set()
    for r in rows:
        out.update(r * grid_w + c for c in range(grid_w))
    for c in cols:
        out.update(r * grid_w + c for r in range(grid_h))
    return sorted(out)


class AnchorQuota(Compressor):
    """Reserve `quota` (fraction of the keep budget) for anchor tokens, delegate the rest."""
    name = "anchor"

    def __init__(self, ratio: float, inner: Compressor, anchor_fn: Callable[[CompressionContext, int, int], Sequence[int]],
                 quota: float = 0.2, anchor_name: str = "anchor", **kw):
        super().__init__(ratio, seed=inner.seed, pos_policy=inner.pos_policy, **kw)
        self.inner = inner
        self.anchor_fn = anchor_fn
        self.quota = quota
        self.stage = inner.stage
        self.layer = inner.layer
        self.requires = inner.requires
        self.needs_attention = inner.needs_attention
        if getattr(inner, "needs_prev_layer_query_rows", False):      # fastv_rows+<anchor>
            self.needs_prev_layer_query_rows = True
        self.name = f"{inner.name}+{anchor_name}{int(quota * 100)}"

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        n = end - start
        k = self.n_keep(n)
        # anchor_fn returns its set in PRIORITY order (score order for IVC, spatially spread order
        # for GT regions), so truncating to the quota keeps a representative subset -- never a
        # top-left strip.  (Fixed 2026-10-22: earlier versions truncated in index order.)
        anchors = [int(a) for a in self.anchor_fn(ctx, start, end)]
        k_anchor = min(len(anchors), int(round(k * self.quota)))
        anchors = anchors[:k_anchor]
        ctx.extra.setdefault("anchor_counts", []).append((len(anchors), k))
        anchor_set = set(anchors)
        needed = k - k_anchor
        # delegate with the remaining budget; the inner method may pick some anchors itself,
        # so grow its budget until enough NON-anchor tokens come back (at most a few rounds).
        saved = self.inner.ratio
        rest: List[int] = []
        budget = needed
        try:
            for _ in range(5):
                if needed <= 0:
                    break
                self.inner.ratio = min(1.0, max(1e-6, budget / n))
                rest = [int(i) for i in self.inner._select_single(ctx, start, end) if int(i) not in anchor_set]
                if len(rest) >= needed or self.inner.ratio >= 1.0:
                    break
                budget += needed - len(rest)
        finally:
            self.inner.ratio = saved
        if len(rest) > needed:  # over-selected: thin at random (seeded) so index order introduces no bias
            rng = np.random.default_rng(self.seed + 17)
            rest = sorted(rng.choice(rest, size=needed, replace=False).tolist())
        return sorted(anchor_set | set(rest))


# ---- anchor functions ------------------------------------------------------------
# Every anchor function returns its tokens in priority order (see AnchorQuota).

def spread_order(idx: Sequence[int]) -> List[int]:
    """Reorder a sorted (row-major) index list so that every prefix is spread over the whole
    list: bit-reversal permutation of positions.  Prefix of length m ~ evenly strided subsample."""
    idx = sorted(int(i) for i in idx)
    n = len(idx)
    if n <= 2:
        return idx
    bits = max(1, (n - 1).bit_length())
    order = sorted(range(n), key=lambda p: int(format(p, f"0{bits}b")[::-1], 2))
    return [idx[p] for p in order]


def ivc_anchor(frac: float = 0.10):
    """IVC token set.  If the adapter provides the exact per-token RoPE scores
    (`ctx.extra['ivc_cos'] / ['ivc_sin']`, mean cos / sin over M-RoPE axes and head dims at the
    token's real position -- what IVC-Prune's released code does), use top-frac of each and
    union them, interleaved in score order; otherwise fall back to the grid approximation."""
    def fn(ctx: CompressionContext, start: int, end: int):
        c, s = ctx.extra.get("ivc_cos"), ctx.extra.get("ivc_sin")
        if c is not None and s is not None:
            c, s = np.asarray(c)[start:end], np.asarray(s)[start:end]
            k = max(1, int(round((end - start) * frac)))
            oc, os_ = np.argsort(-c)[:k].tolist(), np.argsort(-s)[:k].tolist()
            seen, out = set(), []
            for a, b in zip(oc, os_):            # interleave: best cos, best sin, 2nd cos, ...
                for i in (a, b):
                    if i not in seen:
                        seen.add(i); out.append(start + i)
            ctx.extra["ivc_source"] = "rope_exact"
            return out
        img = ctx.image_spans.index((start, end)) if ctx.image_spans else 0
        t, h, w = ctx.grids[img]
        ctx.extra["ivc_source"] = "grid_approx"
        return [start + i for i in spread_order(ivc_indices(h, w, frac))]
    return fn


def gt_region_anchor(ring: int = 0):
    """Oracle: tokens overlapping the GT box (ring=0) or its boundary ring (ring>0). Needs grids."""
    from ..models.coords import box_to_token_mask

    def fn(ctx: CompressionContext, start: int, end: int):
        img = ctx.image_spans.index((start, end)) if ctx.image_spans else 0
        meta = ctx.metas[img]
        idx = set()
        for b, bi in zip(ctx.sample.answers, ctx.sample.answer_image_idx or [0] * len(ctx.sample.answers)):
            if bi == img:
                idx.update(box_to_token_mask(b, meta, ring=ring))
        return [start + i for i in spread_order(idx)]
    return fn
