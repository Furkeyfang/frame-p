"""VisPruner (Zhang et al., ICCV 2025: "Beyond Text-Visual Attention: Exploiting Visual Cues for Effective Token
Pruning in VLMs"), ported from the official LLaVA code to Qwen2.5-VL.  The earlier feature-norm variant is kept as
visual_cue.VisPruner ("vispruner_norm", results before 2026-10-23).

Source: github.com/Theia-4869/VisPruner @aefa01a (2025-07-01)
  llava/model/llava_arch.py encode_images, lines 141-185: important tokens = top T * r by visual attention
    (argsort descending); diverse tokens: the remaining tokens, in that order, are split alternately into a / b,
    the r' = min(8, R - T_div) tokens of a most similar (cosine, max over b) to b are removed, repeat until T_div are
    left -- transcribed in vispruner_select()
  llava/model/multimodal_encoder/siglip_encoder.py feature_select, lines 34-41: for a tower WITHOUT [CLS] (SigLIP)
    the visual attention is the last layer's attention averaged over queries, i.e. the attention every token
    RECEIVES (paper Sec. 4.1: "for models without a [CLS] token ... directly average the rows"); the features are
    the tower features handed to the projector
  README: (T, r) = (128, 0.5) and (64, 0.75) on 576-token LLaVA-1.5, (32, 0.5) per LLaVA-NeXT crop
Qwen2.5-VL (no [CLS]): attention = attention received in the last vision block, averaged over heads and the 4
  patches of a merge unit (adapter: _vit_last_attention, the same quantity the official VisionZip Qwen port uses);
  features = the input of the PatchMerger (the projector), the 4 patches of a merged token concatenated (adapter:
  _vit_merger_input).  T = n_keep(N); r = 0.5 for ratio >= 0.2 (official 128/576), 0.75 below (official 64/576).
Departure: the official batched indexing assumes an even residual count (true for 576 tokens); for one image the
  same step is written without the batch index, which also covers odd counts (a then has one token more than b).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .base import Compressor, CompressionContext


def vispruner_select(image_attentions, image_features, visual_token_num: int, important_ratio: float) -> List[int]:
    """Official selection for one image: image_attentions (N,), image_features (N, C).  Returns sorted indices."""
    import torch
    important_token_num = int(visual_token_num * important_ratio)
    diverse_token_num = visual_token_num - important_token_num
    token_indices = image_attentions.argsort(dim=-1, descending=True)
    important_indices = token_indices[:important_token_num]
    residual_indices = token_indices[important_token_num:]
    image_normalized = image_features / image_features.norm(dim=-1, keepdim=True)
    while diverse_token_num > 0:
        R = residual_indices.shape[0]
        r = min(8, R - diverse_token_num)
        if r <= 0:
            break
        residual_tokens = image_normalized[residual_indices]
        a, b = residual_tokens[::2, :], residual_tokens[1::2, :]
        scores = (a @ b.transpose(-1, -2)).max(dim=-1).values
        distinct_indices = scores.argsort(dim=-1, descending=True)[r:]
        residual_indices = torch.cat([residual_indices[::2][distinct_indices], residual_indices[1::2]], dim=-1)
    if diverse_token_num > 0:
        selected_indices = torch.cat([important_indices, residual_indices], dim=-1)
    else:
        selected_indices = important_indices
    return sorted(int(i) for i in selected_indices.tolist())


class VisPruner(Compressor):
    name = "vispruner"
    stage = "encoder"
    needs_vit_attention = True
    needs_vit_features = True

    def __init__(self, ratio: float, important_ratio: Optional[float] = None, **kw):
        super().__init__(ratio, **kw)
        self.important_ratio = float(important_ratio) if important_ratio is not None else (0.5 if ratio >= 0.2 else 0.75)

    def check_requirements(self, ctx: CompressionContext) -> None:
        if ctx.extra.get("vit_attn_received") is None or ctx.extra.get("vit_features") is None:
            raise RuntimeError("vispruner needs the last vision block's attention and the projector input (adapter)")

    per_tile = True                 # tiled adapters (InternVL): one selection per tile (official LLaVA-NeXT: per crop)

    def select(self, ctx: CompressionContext) -> List[int]:
        tq = ctx.extra.get("tile_quota_spans")
        if not tq:
            return super().select(ctx)
        keep: List[int] = []
        for (s, e, q) in tq:
            attn, feats = ctx.extra["vit_attn_received"][s:e], ctx.extra["vit_features"][s:e]
            keep += [s + i for i in vispruner_select(attn, feats, q, self.important_ratio)]
        return sorted(keep)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        attn, feats = ctx.extra["vit_attn_received"][start:end], ctx.extra["vit_features"][start:end]
        return [start + i for i in vispruner_select(attn, feats, self.n_keep(end - start), self.important_ratio)]
