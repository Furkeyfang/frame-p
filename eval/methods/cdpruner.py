"""CDPruner (Zhang et al., NeurIPS 2025: "Beyond Attention or Similarity: Maximizing Conditional Diversity for Token
Pruning in MLLMs"), ported from the official LLaVA code with the paper's / authors' Qwen2.5-VL protocol.

Source: github.com/Theia-4869/CDPruner @9541616 (2025-09-20), llava/model/llava_arch.py encode_images, lines 141-188:
  similarity  S_ij = cos(projected visual features), in float32
  relevance   min-max normalised as (r - min + 1e-6) / (max - min)
  kernel      L = diag(r) S diag(r)              (theta re-weighting commented out in the official code: unused)
  fast greedy MAP inference of the DPP, T steps, no clamping -- transcribed in cdpruner_select()
Qwen2.5-VL (no CLIP text tower; official Qwen code not released): the paper (Sec. "models with dedicated visual
  encoders") uses "the output of the multimodal projector as the visual embeddings" and "the average of all token
  embeddings corresponding to the instruction from the language model as the text embedding"; the authors confirm
  that both relevance and similarity use the features after the patch merger (CDPruner issue #7) and that survivors
  keep their original position ids (issue #10).  So r_i = cos(v_i, mean of the instruction tokens' input
  embeddings), without the minus sign the LLaVA code applies to its CLIP image-text cosine (the paper's Eq. 5 has
  none).  Instruction tokens: the user text after the last image, up to <|im_end|> (adapter:
  ctx.extra["instruction_embeds"]; all non-visual tokens if an adapter does not provide it).
Budget: T = n_keep(N) (paper: 512 / 256 / 128 of 1296 on Qwen2.5-VL).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import Compressor, CompressionContext
from .diversity import _normed, _is_torch


def cdpruner_select(image_features, text_embedding, visual_token_num: int):
    """Official conditional-DPP selection for one image.  image_features (N, D) projector output, text_embedding (D,).
    Returns the selected indices, sorted."""
    import torch
    N = image_features.shape[0]
    image_normalized = (image_features / image_features.norm(dim=-1, keepdim=True)).float()
    similarity = image_normalized @ image_normalized.T
    text = text_embedding.float()
    relevance = image_normalized @ (text / text.norm())
    relevance = (relevance - relevance.min() + 1e-6) / (relevance.max() - relevance.min())
    kernel = relevance.unsqueeze(1) * similarity * relevance.unsqueeze(0)
    cis = torch.zeros((visual_token_num, N), device=image_features.device)
    di2s = torch.diagonal(kernel).clone()
    select_idx = torch.empty(visual_token_num, dtype=torch.long, device=image_features.device)
    for i in range(visual_token_num):
        j = torch.argmax(di2s)
        select_idx[i] = j
        eis = (kernel[j] - torch.einsum("t,tn->n", cis[:i, j], cis[:i])) / torch.sqrt(di2s[j])
        cis[i, :] = eis
        di2s -= torch.square(eis)
        di2s[j] = -float("inf")
    return sorted(int(i) for i in select_idx.tolist())


def greedy_map_dpp(L, m: int) -> np.ndarray:
    """Greedy MAP inference for a DPP with kernel L (n x n PSD), numpy or torch, float64 with clamping.  O(n m^2).
    Used by CDPrunerLite (pre-2026-10-23)."""
    n = L.shape[0]
    if m >= n:
        return np.arange(n)
    if _is_torch(L):
        import torch
        L = L.double()
        c = torch.zeros(n, m, dtype=torch.float64, device=L.device)
        d2 = torch.diagonal(L).clone()
        j = int(torch.argmax(d2))
        S = [j]
        for t in range(m - 1):
            dj = torch.sqrt(torch.clamp(d2[j], min=1e-12))
            e = (L[j, :] - c[:, :t] @ c[j, :t]) / dj
            c[:, t] = e
            d2 = d2 - e ** 2
            d2[S] = -float("inf")
            j = int(torch.argmax(d2))
            if not torch.isfinite(d2[j]):
                break
            S.append(j)
        return np.array(sorted(S))
    c = np.zeros((n, m), dtype=np.float64)
    d2 = np.diag(L).astype(np.float64).copy()
    j = int(np.argmax(d2))
    S = [j]
    for t in range(m - 1):
        dj = np.sqrt(max(d2[j], 1e-12))
        e = (L[j, :] - c[:, :t] @ c[j, :t]) / dj
        c[:, t] = e
        d2 = d2 - e ** 2
        d2[S] = -np.inf
        j = int(np.argmax(d2))
        if not np.isfinite(d2[j]):
            break
        S.append(j)
    return np.array(sorted(S))


class CDPruner(Compressor):
    name = "cdpruner"
    stage = "encoder"
    requires = {"text"}

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        import torch
        k = self.n_keep(end - start)
        if k >= end - start:
            return list(range(start, end))
        v = ctx.visual[start:end] if _is_torch(ctx.visual) else torch.as_tensor(self._to_numpy(ctx.visual)[start:end])
        t = ctx.extra.get("instruction_embeds")
        if t is None:
            t = ctx.text
            ctx.extra["cdpruner_text"] = "all_non_visual_tokens"
        t = t if _is_torch(t) else torch.as_tensor(self._to_numpy(t))
        return [start + i for i in cdpruner_select(v, t.to(v.device).float().mean(0), k)]


class CDPrunerLite(Compressor):
    """Pre-2026-10-23 variant ("cdpruner_lite"): text = mean of ALL non-visual input embeddings (system prompt and
    template included), normalisation (r - min) / (max - min + 1e-6), float64 greedy with clamping."""
    name = "cdpruner_lite"
    stage = "encoder"
    requires = {"text"}

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        k = self.n_keep(end - start)
        if _is_torch(ctx.visual):
            import torch
            from .diversity import _normed_t
            f = _normed_t(ctx.visual[start:end])
            text = ctx.text if _is_torch(ctx.text) else torch.as_tensor(np.asarray(ctx.text), device=f.device)
            q = text.float().mean(0).to(f.device)
            r = f @ (q / (q.norm() + 1e-6))
            r = (r - r.min()) / (r.max() - r.min() + 1e-6)
            Lc = (r[:, None] * (f @ f.T)) * r[None, :]
            return (greedy_map_dpp(Lc, k) + start).tolist()
        feats = self._to_numpy(ctx.visual)[start:end]
        text = self._to_numpy(ctx.text)
        q = text.mean(0)
        f = _normed(feats)
        r = f @ (q / (np.linalg.norm(q) + 1e-6))
        r = (r - r.min()) / (r.max() - r.min() + 1e-6)
        L = f @ f.T
        Lc = (r[:, None] * L) * r[None, :]
        return (greedy_map_dpp(Lc, k) + start).tolist()
