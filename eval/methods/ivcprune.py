"""IVC-Prune (Sun et al., ICLR 2026), ported from the official Qwen2.5-VL code; the earlier simplification is kept as
IVCPruneLite ("ivcprune_lite", results before 2026-10-23).

Source: github.com/FireRedTeam/IVC-Prune @03afd9c (2026-02-27)
  transformers/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
    IVCP_forward_flashattention, lines 1393-1590: at layer ivcp_k the tokens ENTERING the layer are pruned, scored
      with the value states of layer ivcp_k - 1; survivors keep their original M-RoPE ids (position_ids, cos / sin and
      cache_position gathered) and the KV caches of all earlier layers are pruned to the same tokens
      (prune_past_key_values, lines 1317-1352) -- the adapter does this for compressors with prune_earlier_kv
    calculate_avg_similarity_for_subset_einsum, lines 1355-1390, and the selection block, lines 1486-1551,
      transcribed in ivcp_select() below
    get_image_token_length_single_pair, lines 2108-2122: image span = tokens between <|vision_start|> and
      <|vision_end|> of the first image
  VLMEvalKit/vlmeval/config.py: ivcp_k = 16 for Qwen2.5-VL-7B (28 layers), 22 for Qwen2.5-VL-3B (36 layers)
Selection (official): text queries = sequence positions vision_end + 2 .. end of the prompt; value similarity
  softmax(v_q . v_img / sqrt(d)) over the image tokens, averaged over heads; seeds = top max(1, round(1% N)) by the
  mean over text queries; foreground score = mean over text queries AND seeds; IVC tokens = top round(10% N) by the
  mean cos and top round(10% N) by the mean sin of the M-RoPE rotation (mean over the 3 axes and head dims);
  keep = IVC U seeds, filled to the budget by foreground score.
Budget: the official Qwen code keeps round(50% N).  Other budgets have no official setting (the paper's other
  setting, LLaVA at ~28%, uses 5% per IVC set), so the IVC share is scaled with the budget: round(0.2 * ratio * N)
  per set, which is the official 10% at ratio 0.5; the budget is n_keep(N) as for every other method.
Departures forced by the harness: several images are pruned per image (the official code prunes the first image
  only), with text queries = non-visual positions after that image; when teacher-forced answers are scored, only the
  prompt is used (the official selection runs at prefill).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .base import Compressor, CompressionContext
from .diversity import _normed
from .position import ivc_anchor

# official ivcp_k by decoder depth: Qwen2.5-VL-7B (28 layers) 16, Qwen2.5-VL-3B (36 layers) 22; InternVL2.5-8B
# (InternLM2.5, 32 layers) 16.  Models without an official setting take the setting of the same depth.
OFFICIAL_LAYER = {28: 16, 32: 16, 36: 22}


def ivcp_select(value_states, cos, sin, img_start: int, img_len: int, text_query_indices, target: int,
                n_ivc: int, seed_frac: float = 0.01) -> List[int]:
    """The official selection block.  value_states (1, H, L, d) of layer ivcp_k - 1 (KV heads repeated; the official
    function's input after its transpose); cos / sin (3, 1, L, hd) as passed to the layers (or (1, L, hd) when
    the rotary embedding is already merged over axes); text_query_indices
    (Q,) long tensor of sequence positions.  Returns the kept image tokens as sorted sequence positions."""
    import math
    import torch
    from torch import nn

    def avg_sim(query_idx):                      # calculate_avg_similarity_for_subset_einsum
        q = value_states[:, :, query_idx, :]
        t = value_states[:, :, img_start:img_start + img_len, :].transpose(2, 3)
        sim = torch.einsum("bhqd,bhdk->bhqk", q, t) / math.sqrt(value_states.shape[-1])
        w = nn.functional.softmax(sim, dim=-1, dtype=torch.float32).to(value_states.dtype)
        return torch.mean(w, dim=(0, 1))

    text_to_img = avg_sim(text_query_indices)
    seeds = torch.mean(text_to_img, dim=0).topk(max(1, round(img_len * seed_frac))).indices + img_start
    seeds_to_img = avg_sim(seeds)
    score = torch.mean(torch.cat((text_to_img, seeds_to_img), dim=0), dim=0)
    if cos.dim() == 4:                           # Qwen2.5-VL: (3, B, L, hd), the official case
        cos_mean = cos[:, 0, img_start:img_start + img_len].mean(dim=(0, 2))
        sin_mean = sin[:, 0, img_start:img_start + img_len].mean(dim=(0, 2))
    else:                                        # (B, L, hd): Qwen3-VL's interleaved M-RoPE, 1-D RoPE (InternVL)
        cos_mean = cos[0, img_start:img_start + img_len].mean(dim=-1)
        sin_mean = sin[0, img_start:img_start + img_len].mean(dim=-1)
    pe_index = torch.cat((cos_mean.topk(n_ivc).indices + img_start, sin_mean.topk(n_ivc).indices + img_start))
    priority = torch.unique(torch.cat((pe_index, seeds)))
    remaining = target - len(priority)
    if remaining > 0:
        ranked = score.topk(img_len).indices + img_start
        selected = torch.cat((priority, ranked[~torch.isin(ranked, priority)][:remaining]))
    else:
        selected = priority
    return sorted(int(i) for i in torch.unique(selected).tolist())


def map_thumbnail_token_indices_to_blocks(thumbnail_token_indices, target_aspect_ratio, tokens_per_side: int = 16):
    """modelling_internlm2.py (InternVL2.5 IVC-Prune) lines 924-990: every thumbnail token -> the tile tokens it
    covers; target_aspect_ratio = (columns, rows) of the tile grid.  Returns token offsets from the image start."""
    import torch
    token_indices = torch.as_tensor(thumbnail_token_indices, dtype=torch.long)
    device = token_indices.device
    scale_x, scale_y = target_aspect_ratio
    thumb_rows = token_indices // tokens_per_side
    thumb_cols = token_indices % tokens_per_side
    dy_grid, dx_grid = torch.meshgrid(torch.arange(scale_y, device=device), torch.arange(scale_x, device=device),
                                      indexing="ij")
    expanded_rows = thumb_rows.unsqueeze(1) * scale_y + dy_grid.flatten().unsqueeze(0)
    expanded_cols = thumb_cols.unsqueeze(1) * scale_x + dx_grid.flatten().unsqueeze(0)
    block_rows = expanded_rows // tokens_per_side
    block_cols = expanded_cols // tokens_per_side
    valid = (block_rows < target_aspect_ratio[1]) & (block_cols < target_aspect_ratio[0])
    block_ids = block_rows[valid] * target_aspect_ratio[0] + block_cols[valid]
    tokens_in_block = (expanded_rows[valid] % tokens_per_side) * tokens_per_side + expanded_cols[valid] % tokens_per_side
    return tokens_in_block + block_ids * tokens_per_side * tokens_per_side


def ivcp_select_tiled(value_states, cos, sin, img_start: int, img_len: int, text_rows, target: int, aspect_ratio,
                      n_ivc: int, thumb_target: int, seed_frac: float = 0.01, block: int = 256) -> List[int]:
    """The official InternVL2.5 selection (modelling_internlm2.py lines 1281-1384, compute_attention_weights lines
    1450-1490) for one tiled image [tile_1 .. tile_k, thumbnail]: value similarity softmax(v v^T / sqrt(d)) over ALL
    tokens (no mask), mean over heads; seeds = top round(1% of 256) THUMBNAIL tokens by the mean over the question
    rows; foreground = thumbnail tokens ranked by the mean over seeds + question rows, filled up to the thumbnail
    target after the thumbnail's IVC tokens, and mapped onto the tiles; IVC tokens = top n_ivc by mean cos and by mean
    sin inside every 256-token block; keep = all of these, filled to the budget from the thumbnail ranking (truncated
    if over budget).  value_states (1, H, L, d), cos / sin (1, L, hd), text_rows (Q,) the question rows.
    Returns sorted sequence positions."""
    import math
    import torch
    from torch import nn
    device = value_states.device
    vs = value_states[0]
    w = nn.functional.softmax(vs @ vs.transpose(1, 2) / math.sqrt(vs.shape[-1]), dim=-1, dtype=torch.float32)
    value_similarity_avg = w.to(vs.dtype).mean(0)                                   # (L, L)
    end = img_start + img_len
    tail = end - block                                                              # thumbnail (or the only tile)
    value_attn_all_question = value_similarity_avg[text_rows].mean(0)
    seeds = value_attn_all_question[tail:end].topk(max(1, round(block * seed_frac))).indices + tail
    value_related = value_similarity_avg[torch.cat((seeds, text_rows))].mean(0)[tail:end]
    all_value_scores_indices = value_related.topk(value_related.shape[0]).indices + tail
    cos_mean = cos[0, img_start:end].mean(dim=-1)
    sin_mean = sin[0, img_start:end].mean(dim=-1)
    n_blocks = img_len // block
    offs = (torch.arange(n_blocks, device=device) * block + img_start).unsqueeze(1)
    cos_top = (torch.topk(cos_mean.view(n_blocks, block), k=n_ivc, dim=-1).indices + offs).view(-1)
    sin_top = (torch.topk(sin_mean.view(n_blocks, block), k=n_ivc, dim=-1).indices + offs).view(-1)
    thumb_cos_sin = torch.unique(torch.cat([cos_top[cos_top >= tail], sin_top[sin_top >= tail]]), sorted=True)
    remaining_thumb = max(0, thumb_target - thumb_cos_sin.numel())
    if remaining_thumb > 0:
        top_value_abs = all_value_scores_indices[~torch.isin(all_value_scores_indices, thumb_cos_sin)][:remaining_thumb]
    else:
        top_value_abs = torch.empty(0, device=device, dtype=torch.long)
    if img_len != block:
        block_foreground = map_thumbnail_token_indices_to_blocks(top_value_abs - tail, aspect_ratio).to(device) + img_start
    else:
        block_foreground = torch.empty(0, device=device, dtype=torch.long)
    selected_thumbnail = torch.unique(torch.cat([thumb_cos_sin, top_value_abs]), sorted=True)
    priority = torch.unique(torch.cat((selected_thumbnail, cos_top[cos_top < tail], sin_top[sin_top < tail],
                                       block_foreground, seeds)), sorted=True)
    remaining = target - priority.numel()
    if remaining > 0:
        additional = all_value_scores_indices[~torch.isin(all_value_scores_indices, priority)][:remaining]
        selected = torch.cat((priority, additional))
    else:
        selected = priority[:target]
    return sorted(int(i) for i in torch.unique(selected).tolist())


class IVCPrune(Compressor):
    name = "ivcprune"
    stage = "llm_layer"
    needs_attention = False
    needs_prev_layer_values = True
    prune_earlier_kv = True

    def __init__(self, ratio: float, layer: Optional[int] = None, ivc_frac: Optional[float] = None,
                 seed_frac: float = 0.01, **kw):
        super().__init__(ratio, **kw)
        self.layer = layer                       # None: OFFICIAL_LAYER for the model's depth (layer_for)
        self.ivc_frac = float(ivc_frac) if ivc_frac is not None else 0.2 * float(ratio)
        self.seed_frac = seed_frac

    def layer_for(self, n_layers: int, family: str = "") -> int:
        if self.layer is not None:
            return self.layer
        if family.startswith("internvl"):        # official InternVL2.5-8B: 16 of 32 layers -> half the depth
            return n_layers // 2
        return OFFICIAL_LAYER.get(n_layers, round(n_layers * 16 / 28))

    def check_requirements(self, ctx: CompressionContext) -> None:
        if ctx.extra.get("prev_layer_values") is None or ctx.extra.get("seq_position_embeddings") is None:
            raise RuntimeError("ivcprune needs layer K-1 value states and the M-RoPE cos / sin (adapter hooks)")

    def select_stage(self, ctx: CompressionContext, stage_idx: int) -> List[int]:
        import torch
        q = int(ctx.extra["seq_query_pos"])
        values = ctx.extra["prev_layer_values"][:, :, :q + 1]
        cos, sin = ctx.extra["seq_position_embeddings"]
        vis = ctx.extra["seq_vis_pos"]
        is_vis = torch.zeros(q + 1, dtype=torch.bool, device=vis.device)
        is_vis[vis[vis <= q]] = True
        tiles = ctx.extra.get("tile_layouts")                  # InternVL: per image (columns, rows, has_thumbnail)
        keep: List[int] = []
        for img, (s, e) in enumerate(ctx.image_spans or [(0, ctx.n_visual)]):
            start, length = int(vis[s]), e - s
            assert int(vis[e - 1]) == start + length - 1, "IVC-Prune expects a contiguous image span"
            after = torch.arange(start + length + 2, q + 1, device=vis.device)      # vision_end + 2 .. prompt end
            queries = after[~is_vis[after]]
            if tiles is not None:                             # official InternVL2.5 variant (tiles + thumbnail)
                cols, rows, _ = tiles[img]
                seq_idx = ivcp_select_tiled(values, cos, sin, start, length, queries, self.n_keep(length), (cols, rows),
                                            round(256 * self.ivc_frac), max(1, round(256 * self.ratio)), self.seed_frac)
            else:
                seq_idx = ivcp_select(values, cos, sin, start, length, queries, self.n_keep(length),
                                      round(length * self.ivc_frac), self.seed_frac)
            keep += [s + (i - start) for i in seq_idx]
        return sorted(keep)

    def select(self, ctx: CompressionContext) -> List[int]:
        return self.select_stage(ctx, 0)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        raise RuntimeError("IVC-Prune selects in select_stage()")


class IVCPruneLite(Compressor):
    """Pre-2026-10-23 simplification, pruning at LLM layer 16:
    keep = IVC tokens U foreground tokens
      IVC        : top k_c (10%) visual positions by mean cos and by mean sin of the actual RoPE rotation
                   (ctx.extra["ivc_cos"/"ivc_sin"]; grid approximation otherwise)
      foreground : seeds = top 1% visual tokens by max cosine similarity of HIDDEN STATES to any instruction token
                   (the official code uses value similarity); score = mean cosine to instruction tokens + seeds.
    Earlier KV caches are not pruned (the official code prunes them)."""
    name = "ivcprune_lite"
    stage = "llm_layer"
    requires = {"text"}

    def __init__(self, ratio: float, layer: int = 16, ivc_frac: float = 0.10, seed_frac: float = 0.01, **kw):
        super().__init__(ratio, **kw)
        self.layer = layer
        self.ivc_frac = ivc_frac
        self.seed_frac = seed_frac
        self._ivc = ivc_anchor(ivc_frac)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        n = end - start
        k = self.n_keep(n)
        ivc = [int(i) - start for i in self._ivc(ctx, start, end)]
        ivc = ivc[: max(0, k - 1)]
        v = _normed(self._to_numpy(ctx.visual)[start:end])
        t = _normed(self._to_numpy(ctx.text))
        sim_vt = v @ t.T                                    # (n, T)
        n_seed = max(1, int(round(n * self.seed_frac)))
        seeds = np.argsort(-sim_vt.max(1))[:n_seed]
        queries = np.concatenate([t, v[seeds]], 0)
        score = (v @ queries.T).mean(1)
        chosen = set(ivc)
        for i in np.argsort(-score):
            if len(chosen) >= k:
                break
            chosen.add(int(i))
        ctx.extra["ivcprune_n_ivc"] = len(ivc)
        return sorted(start + i for i in chosen)
