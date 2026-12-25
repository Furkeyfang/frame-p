"""VisionZip (Yang et al., CVPR 2025), ported from the official Qwen2.5-VL code.

Source: github.com/dvlab-research/VisionZip @8f86b55 (2025-07-21), Qwen2_5_VL/qwen2_5vl_visionzip.py
  * criterion (vision tower forward, lines 595-613): attention each merged token receives in the LAST vision block,
    and that block's keys -- computed by the adapter (Qwen25VL._vit_last_attention) into ctx.extra
  * selection and merging (Qwen2_5_VLForConditionalGeneration.forward, lines 1916-1967), unchanged:
      dominant    = top-k of the received attention
      contextual  = among the rest, `contextual_num` targets at a uniform stride (arange(0, n_rest, step)); every
                    other remaining token is assigned to its most similar target (cosine of the averaged keys) and the
                    target's LLM-input embedding becomes  target + mean(assigned)   (counts clamped at 1)
      survivors keep their original M-RoPE position ids (position_ids[:, :, img_mask]); contextual tokens sit at
      their target's position
Budget: the official Qwen port only has two configurations, dominant = int(0.65 N) + contextual = int(0.05 N) (70% kept,
the code) and 45% + 5% (50%, README); neither covers our budgets and they do not share one dominant : contextual
proportion.  The official LLaVA settings do cover them: 576-token LLaVA-1.5 keeps 192 = 162 + 30, 128 = 108 + 20 and
64 = 54 + 10 (README), i.e. our 1/3, 2/9 and 1/9, all with contextual = 10/64 of the kept tokens.  From 2026-10-30 the
budget n_keep(N) is split with that official proportion (contextual = round(n_keep * 10 / 64), at least one; 1/18 ->
e.g. 27 + 5 of 32, the same proportion extended).  Before that the harness used 65 : 5 (our own scaling of the Qwen
code's 70% configuration).  Multi-image: per-image budgets (the official port handles one image).
Precision as in the official port (2026-10-30): softmax in float32 cast back to the attention dtype, head mean / query
sum / 2x2 mean and the key normalisation + similarity in that dtype (bf16), not in float32.
"""
from __future__ import annotations

from typing import List, Sequence

from .base import Compressor, CompressionContext

CONTEXTUAL_SHARE = 10 / 64          # official LLaVA settings 162 + 30, 108 + 20, 54 + 10


def visionzip_select(recv, keys, hidden, n_keep: int, members=None):
    """Official VisionZip-Qwen selection + merge for one image.  recv (N,), keys (N, d), hidden (N, D) torch tensors.
    Returns (keep indices sorted, {target index: merged embedding}); if `members` is a dict it receives
    {target index: [indices merged into it]}."""
    import torch
    N = recv.shape[0]
    n_keep = max(1, min(n_keep, N))
    contextual_num = min(n_keep - 1, max(1, int(round(CONTEXTUAL_SHARE * n_keep)))) if n_keep > 1 else 0
    dominant_num = n_keep - contextual_num
    topk_indices = torch.topk(recv, dominant_num).indices if dominant_num > 0 else recv.new_zeros(0, dtype=torch.long)
    mask = torch.zeros(N, dtype=torch.bool, device=recv.device)
    mask[topk_indices] = True
    contextual_mask = ~mask
    rest = torch.nonzero(contextual_mask).squeeze(-1)                     # false_pos in the official code
    if contextual_num == 0 or rest.numel() == 0:
        return sorted(int(i) for i in topk_indices.tolist()), {}
    metric = keys[contextual_mask]                                       # official: in the model dtype (bf16)
    metric = metric / metric.norm(dim=-1, keepdim=True)
    step = max(1, metric.shape[0] // contextual_num)
    target_indices = torch.arange(0, metric.shape[0], step, device=recv.device)[:contextual_num]
    others = ~torch.isin(torch.arange(metric.shape[0], device=recv.device), target_indices)
    similarity = metric[others] @ metric[target_indices].T
    assign = torch.zeros(int(others.sum()), target_indices.numel(), dtype=hidden.dtype, device=recv.device)
    assign.scatter_(1, similarity.argmax(dim=1).unsqueeze(-1), 1)
    counts = assign.sum(dim=0).clamp(min=1).unsqueeze(-1)
    h_rest = hidden[contextual_mask]
    aggregated = (assign.T @ h_rest[others]) / counts
    contextual_tokens = h_rest[target_indices] + aggregated
    targets = rest[target_indices]
    if members is not None:
        other_idx = rest[others]
        for j, t in enumerate(targets.tolist()):
            members[int(t)] = other_idx[assign[:, j] > 0].tolist()
    keep = sorted(int(i) for i in torch.cat([topk_indices, targets]).tolist())
    return keep, {int(t): contextual_tokens[j] for j, t in enumerate(targets.tolist())}


class VisionZip(Compressor):
    name = "visionzip"
    stage = "encoder"
    needs_vit_attention = True
    needs_vit_features = True       # tiled adapters (InternVL) merge in the projector-input space, as official LLaVA
    per_tile = True                 # tiled adapters: one selection per tile (official LLaVA-NeXT: per crop)

    def check_requirements(self, ctx: CompressionContext) -> None:
        if ctx.extra.get("vit_attn_received") is None:
            raise RuntimeError("visionzip needs the last vision block's attention (adapter: needs_vit_attention)")

    def select(self, ctx: CompressionContext) -> List[int]:
        # [CLS] towers (InternVL): the official LLaVA criterion sums the heads; Qwen: the official Qwen port's
        # received attention (vit_attn_received)
        recv = ctx.extra.get("vit_attn_received_sum")
        recv = ctx.extra["vit_attn_received"] if recv is None else recv
        keys = ctx.extra["vit_keys"]
        feats = ctx.extra.get("merge_features")
        feats = ctx.visual if feats is None else feats
        proj = ctx.extra.get("projector")
        spans = ctx.extra.get("tile_quota_spans") or [(s, e, self.n_keep(e - s))
                                                      for (s, e) in (ctx.image_spans or [(0, ctx.n_visual)])]
        keep, override, members = [], {}, {}
        for (s, e, q) in spans:
            mem = {}
            k, ov = visionzip_select(recv[s:e], keys[s:e], feats[s:e], q, mem)
            if proj is not None:
                ov = {i: proj(v) for i, v in ov.items()}
            keep += [i + s for i in k]
            override.update({i + s: v for i, v in ov.items()})
            members.update({t + s: [i + s for i in m] for t, m in mem.items()})
        ctx.extra["embed_override"] = override
        ctx.extra["embed_override_members"] = members
        return sorted(keep)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        raise RuntimeError("VisionZip selects per image in select()")
