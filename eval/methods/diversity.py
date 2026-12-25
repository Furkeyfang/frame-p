"""Diversity / redundancy based selection on encoder-side features.

DivPrune (Alvar et al. CVPR 2025): max-min diversity (farthest-point) selection on
cosine distance of visual features.
DART-lite: keep tokens with the lowest max-similarity to a set of pivots (duplication-aware).

Both run on the GPU when ctx.visual is a torch tensor (the real-model path) and on numpy
otherwise (unit tests).  The greedy loops are identical; the first DivPrune index is drawn from
the same numpy RNG in both paths so selections agree up to float ties.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import Compressor, CompressionContext


def _is_torch(x) -> bool:
    try:
        import torch
        return isinstance(x, torch.Tensor)
    except Exception:
        return False


def _normed(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def _normed_t(x):
    import torch
    x = x.float()
    return x / (x.norm(dim=1, keepdim=True) + 1e-6)


def farthest_point_select(feats, k: int, seed: int = 0) -> np.ndarray:
    """Greedy max-min selection under cosine distance.  O(N k).  feats: numpy (N, D) or torch (N, D)."""
    n = feats.shape[0]
    if k >= n:
        return np.arange(n)
    first = int(np.random.default_rng(seed).integers(n))
    if _is_torch(feats):
        import torch
        f = _normed_t(feats)
        chosen = torch.empty(k, dtype=torch.long, device=f.device)
        chosen[0] = first
        mind = 1.0 - f @ f[first]
        mind[first] = -1.0
        for t in range(1, k):
            nxt = torch.argmax(mind)
            chosen[t] = nxt
            mind = torch.minimum(mind, 1.0 - f @ f[nxt])
            mind[nxt] = -1.0
        return np.sort(chosen.cpu().numpy())
    f = _normed(feats)
    chosen = [first]
    mind = 1.0 - f @ f[first]
    mind[first] = -1.0
    for _ in range(k - 1):
        nxt = int(np.argmax(mind))
        chosen.append(nxt)
        mind = np.minimum(mind, 1.0 - f @ f[nxt])
        mind[nxt] = -1.0
    return np.array(sorted(chosen))


def divprune_official(visual_feature_vectors, threshold_terms: int):
    """DivPrune of github.com/vbdi/divprune @799e2d9, LLaVA/llava/model/llava_arch.py lines 147-170, in the features'
    own dtype: cosine distance matrix; the first token maximises the distance to its nearest neighbour (second-
    smallest entry of its column; the smallest is itself), every later one maximises the minimum distance to the
    tokens chosen so far.  The official loop re-takes the min over the chosen rows each step; the running min below
    is the same number (min is exact).  Returns the chosen indices in selection order."""
    import torch
    norm_matrix = visual_feature_vectors / visual_feature_vectors.norm(dim=1, keepdim=True)
    cosine_matrix = 1.0 - torch.mm(norm_matrix, norm_matrix.t())
    s = torch.empty(threshold_terms, dtype=torch.long, device=visual_feature_vectors.device)
    scores = None
    for i in range(threshold_terms):
        if i == 0:
            scores = torch.topk(cosine_matrix, 2, dim=0, largest=False).values[1, :]
            run_min = None
        else:
            row = cosine_matrix[s[i - 1]]
            run_min = row if run_min is None else torch.minimum(run_min, row)
            scores = run_min
        s[i] = torch.argmax(scores)
    return s


class DivPrune(Compressor):
    """DivPrune (Alvar et al., CVPR 2025), ported from the official code (divprune_official): at the LLM input
    (LAYER_INDEX=0), on the projected visual tokens, deterministic.  Budget n_keep(N) (official:
    int(round(SUBSET_RATIO * N)), default SUBSET_RATIO 0.098).  The official LLaVA path passes position_ids = None
    after pruning, i.e. contiguous ids (our re-index variant)."""
    name = "divprune"
    stage = "encoder"

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        k = self.n_keep(end - start)
        if not _is_torch(ctx.visual):
            import torch
            feats = torch.as_tensor(self._to_numpy(ctx.visual)[start:end])
        else:
            feats = ctx.visual[start:end]
        if k >= end - start:
            return list(range(start, end))
        return sorted(int(i) + start for i in divprune_official(feats, k).tolist())


class DivPruneRandomStart(Compressor):
    """Pre-2026-10-23 variant ("divprune_rand"): same max-min greedy in float32 with an eps in the norm, but the first
    token drawn at random (seeded) instead of the official most-isolated token."""
    name = "divprune_rand"
    stage = "encoder"

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        feats = ctx.visual[start:end] if _is_torch(ctx.visual) else self._to_numpy(ctx.visual)[start:end]
        k = self.n_keep(end - start)
        return (farthest_point_select(feats, k, self.seed) + start).tolist()


class DARTLite(Compressor):
    """Duplication-aware: pick P pivots (highest feature norm), drop tokens most similar to pivots."""
    name = "dart"
    stage = "encoder"

    def __init__(self, ratio: float, n_pivots: int = 8, **kw):
        super().__init__(ratio, **kw)
        self.n_pivots = n_pivots

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        if _is_torch(ctx.visual):
            import torch
            x = ctx.visual[start:end].float()
            n = x.shape[0]; k = self.n_keep(n)
            pivots = torch.argsort(-x.norm(dim=1))[: min(self.n_pivots, n)]
            f = _normed_t(x)
            s = (f @ f[pivots].T).max(1).values
            s[pivots] = -float("inf")
            keep = torch.argsort(s)[:k]
            return (np.sort(keep.cpu().numpy()) + start).tolist()
        feats = self._to_numpy(ctx.visual)[start:end]
        n = feats.shape[0]
        k = self.n_keep(n)
        norms = np.linalg.norm(feats, axis=1)
        pivots = np.argsort(-norms)[: min(self.n_pivots, n)]
        f = _normed(feats)
        sim_to_pivot = (f @ f[pivots].T).max(1)
        sim_to_pivot[pivots] = -np.inf          # pivots always kept
        keep = np.argsort(sim_to_pivot)[:k]      # least duplicated first
        return (np.sort(keep) + start).tolist()
