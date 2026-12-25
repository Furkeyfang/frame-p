"""Visual-cue guided selection at the encoder output (VisionZip, VisPruner).

Both rely on ViT [CLS]->patch attention.  Qwen2.5/3-VL's ViT has no [CLS] token, so the
adapter leaves `vit_cls_attn=None`; here we fall back to a documented proxy
(feature-norm saliency) and record which criterion was used in `ctx.extra` so the
"method portability" column of E0.2 is honest about the adaptation.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import Compressor, CompressionContext
from .diversity import _normed, _normed_t, _is_torch


def _saliency(ctx: CompressionContext, start: int, end: int) -> np.ndarray:
    if ctx.vit_cls_attn is not None:
        ctx.extra["criterion"] = "vit_cls_attn"
        return Compressor._to_numpy(ctx.vit_cls_attn)[start:end]
    ctx.extra["criterion"] = "feature_norm_proxy"
    if _is_torch(ctx.visual):
        return ctx.visual[start:end].detach().float().norm(dim=1).cpu().numpy()
    feats = Compressor._to_numpy(ctx.visual)[start:end]
    return np.linalg.norm(feats, axis=1)


class VisionZip(Compressor):
    """Yang et al. CVPR 2025: dominant tokens by [CLS] attention + contextual tokens by
    merging the rest.  Merging is not expressible as a keep-set; we implement the
    *dominant-only* variant (dominant quota = ratio) and flag it as such."""
    name = "visionzip"
    stage = "encoder"

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        s = _saliency(ctx, start, end)
        k = self.n_keep(end - start)
        top = np.argpartition(-s, k - 1)[:k]
        return (np.sort(top) + start).tolist()


class VisPruner(Compressor):
    """Pre-2026-10-23 variant ("vispruner_norm"; the official port is methods/vispruner.py): important tokens by the
    feature-norm proxy, then a max-min greedy (not the official iterative a / b matching) for the diverse set.
    alpha = share of budget for important.

    Greedy step: add the remaining token whose max similarity to the kept set is smallest.
    Implemented incrementally (running max over the kept set), which gives exactly the same
    sequence of choices as recomputing the full similarity block every step."""
    name = "vispruner_norm"
    stage = "encoder"

    def __init__(self, ratio: float, alpha: float = 0.5, **kw):
        super().__init__(ratio, **kw)
        self.alpha = alpha

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        n = end - start
        k = self.n_keep(n)
        k_imp = max(1, int(round(k * self.alpha)))
        s = _saliency(ctx, start, end)
        imp = np.argpartition(-s, k_imp - 1)[:k_imp]
        if _is_torch(ctx.visual):
            import torch
            f = _normed_t(ctx.visual[start:end])
            imp_t = torch.as_tensor(imp, device=f.device)
            maxsim = (f @ f[imp_t].T).max(1).values
            maxsim[imp_t] = float("inf")                  # already chosen
            chosen = list(imp.tolist())
            while len(chosen) < k:
                j = int(torch.argmin(maxsim))
                if not torch.isfinite(maxsim[j]):
                    break
                chosen.append(j)
                maxsim = torch.maximum(maxsim, f @ f[j])
                maxsim[j] = float("inf")
            return (np.sort(np.array(chosen)) + start).tolist()
        f = _normed(self._to_numpy(ctx.visual)[start:end])
        maxsim = (f @ f[imp].T).max(1)
        maxsim[imp] = np.inf
        chosen = list(imp.tolist())
        while len(chosen) < k:
            j = int(np.argmin(maxsim))
            if not np.isfinite(maxsim[j]):
                break
            chosen.append(j)
            maxsim = np.maximum(maxsim, f @ f[j])
            maxsim[j] = np.inf
        return (np.sort(np.array(chosen)) + start).tolist()
