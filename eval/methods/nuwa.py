"""Nüwa (Huang et al., arXiv 2602.02951, "Mending the Spatial Integrity Torn by VLM Token Pruning"), ported from the
official Qwen2.5-VL code.  Every citation and deviation is listed below.

Source: github.com/Man-PaperRejected/Nuwa (branch master, as of 2026-11-07)
  Vscan/qwen/model/qwen2_5vl_nuwa.py                 the modified HF Qwen2.5-VL (identical, apart from how keep_ratio
                                                     is set, to lmms-eval/lmms_eval/models/qwen2_5vl_nuwa.py)
  Vscan/qwen/eval/test_refcoco_nuwa_s2_{025,050,075}.py   the official RefCOCO runs: model.keep_ratio = 0.25 / 0.5 / 0.75
Algorithm (official code; line numbers of qwen2_5vl_nuwa.py):
  stage 1, before the LLM (2085-2275), per image on the post-merge grid (H, W), padded with zeros to even sizes:
    saliency  = attention every merged token RECEIVES in the LAST vision block (eager; heads averaged, summed over
                queries, 2x2 merge unit averaged, window order -> raster order; 609-614) -- the VisionZip-Qwen
                criterion, adapter Qwen25VL._vit_last_attention
    anchors   = in every 2x2 region the top_n tokens by saliency (2171-2184), then the global top ceil(N * s1) of these
                candidates (2185-2190), sorted; anchors on padding are dropped (2192-2200)
    aggregation (2207-2239): w_ij = relu(cos(f_i, f_j)) * max(0, 1 - d_ij / (0.8 * d_max)) on the padded grid
                (d = grid distance, d_max = padded grid diagonal); f = PatchMerger(mean of the outputs of vision blocks
                7..23) (601-603); anchors whose saliency is >= the 10% quantile of the anchors' saliency keep only their
                own weight, the others (bottom 10%) collect from every token; rows normalised; new anchor embedding =
                W @ (merger output).  Only the anchors enter the LLM, with their ORIGINAL M-RoPE ids (2255-2273)
    official quirk kept: f is NOT put back from the vision blocks' window order into raster order (603 vs 605-606)
                but reshaped as if it were raster (2151), so cos(f_i, f_j) pairs features of other tokens (see notes)
  stage 2, inside the LLM (1260-1405): decoder layer 14 runs the EAGER attention class (1087-1088) and, in the prefill,
    returns s = attn[:, :, -3:, :].mean(dim=2).max(dim=1).values (846): the last three prompt tokens'
    attention rows averaged, max over heads.  The visual tokens keep the top max(1, int(K1 * s2)) by s (1341, 1349);
    layers 15.. see only those (hidden states, position ids, cos / sin, mask gathered: original ids kept, 1368-1398);
    layers 0..14 keep the K1 stage-1 tokens in their KV cache.  Under the official default attention (sdpa;
    flash-attention-2 likewise) _update_causal_mask returns None for an unpadded batch (1446-1448, 1458-1470), so this
    eager layer runs WITHOUT a causal mask in the prefill (830-832): adapter hook, Qwen25VL._eager_unmasked_layer_hooks
Official configuration (Qwen2.5-VL, RefCOCO scripts; paper Table 10 "Average Token" 25 / 50 / 75 %):
  keep_ratio -> (s1, s2, top_n) = 0.25 -> (0.35, 0.42, 3), 0.5 -> (0.6, 0.66, 3), 0.75 -> (0.85, 0.7, 4) (2091-2099);
  the label is the layer-averaged retention, (15 s1 + 13 s1 s2) / 28 = 0.256 / 0.505 / 0.732.  Registered here as
  "nuwa_cfg" (ratio = the label; other ratios raise ValueError, run.py skips them) -- the official anchor cells.
Budget on our grid ("nuwa"): as for every multi-stage method in this harness (PyramidDrop: `ratio` = last stage; IVC-Prune:
  the tokens after the pruning layer), the tokens left after the LAST stage are what is counted against
  B = ceil(N r): r is the final share f.  The three official configurations all set s1 = f + 0.20 (comment of
  2092-2094: "s1: 0.35 s2: 0.15", "s1: 0.6 s2: 0.4", "s1: 0.85 s2: 0.65") and s2 = f / s1 (the code writes
  0.42 / 0.66 for 0.43 / 0.67 and 0.7 for 0.76); top_n = 3, 4 when s1 > 0.75.  We use exactly that rule:
  s1 = min(1, r + 0.2), s2 = r / s1, top_n = 3 (4 if s1 > 0.75) -> 1/3: (0.533, 0.625), 2/9: (0.422, 0.526),
  1/9: (0.311, 0.357), 1/18: (0.256, 0.217); stage 2 keeps max(1, int(K1 * s2 + 1e-6)), which is B or B - 1
  (never more: K1 < N s1 + 1 and s2 < 1).  Compare by FLOPs (analysis.flops_view reads stages_for / ratio_list).
Departures forced by the harness: several images are pruned per image in both stages
  (the official code handles the first image only and asserts one image); the visual tokens of stage 2 are taken
  from the adapter (official: the first run of equal temporal position ids, which is the same set under the official
  kept ids); the harness-wide grounding prompt / pixel range / repetition penalty; transformers 4.57.1 kernels.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from .base import Compressor, CompressionContext

STAGE2_LAYER = 14                   # TARGET_LAYER (line 1262): scores from layer 14, layers 15.. pruned
N_QUERY_ROWS = 3                    # attn_weights[:, :, -3:, :] (line 846)
MID_BLOCKS = tuple(range(7, 24))    # vision blocks 7..23 (line 601: layer_num <= 23 and layer_num >= 7)
PENALTY_THRESHOLD_PERCENTILE = 0.1  # line 2101 (the LLaVA code uses 0.55)
DIST_FRACTION = 0.8                 # line 2212: dynamic_distance_threshold = max_dist * 0.8
S1_OFFSET = 0.20                    # s1 = final share + 0.20 in all three official configurations (2092-2094)
OFFICIAL_QWEN_CONFIG = {            # line 2091-2095: keep_ratio -> [s1, s2, TOP_N_PER_REGION]
    0.25: (0.35, 0.42, 3),
    0.5: (0.6, 0.66, 3),
    0.75: (0.85, 0.7, 4),
}


def grid_config(ratio: float) -> Tuple[float, float, int]:
    """(s1, s2, top_n) for a final share `ratio` (our budget grid), by the rule of the official configurations."""
    s1 = min(1.0, float(ratio) + S1_OFFSET)
    s2 = float(ratio) / s1
    return s1, s2, (3 if s1 <= 0.75 else 4)


def official_config(keep_ratio: float) -> Tuple[float, float, int]:
    for k, v in OFFICIAL_QWEN_CONFIG.items():
        if abs(float(keep_ratio) - k) < 1e-6:
            return v
    raise ValueError(f"Nüwa's official Qwen2.5-VL configurations are keep_ratio {sorted(OFFICIAL_QWEN_CONFIG)} "
                     f"(qwen2_5vl_nuwa.py 2091-2095); {keep_ratio:g} has none")


def distance_penalty_matrix(grid_size, distance_threshold: float, device="cpu"):
    """_create_distance_penalty_matrix (lines 1695-1725): 1 - min(1, d_ij / threshold) on an H x W grid."""
    import torch
    H, W = grid_size
    coords = torch.stack(
        torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij"), dim=-1
    ).float()
    coords_flat = coords.view(-1, 2)
    dist_matrix = torch.cdist(coords_flat, coords_flat, p=2.0)
    normalized_dist = dist_matrix / distance_threshold
    clipped_dist = torch.clamp(normalized_dist, max=1.0)
    return 1.0 - clipped_dist


def nuwa_stage1(attn_logits, middle_embeds, image_embeds, H_post_merge: int, W_post_merge: int, keep_ratio: float,
                top_n: int, pct: float = PENALTY_THRESHOLD_PERCENTILE):
    """Official stage 1 for ONE image (qwen2_5vl_nuwa.py lines 2104-2252, same operations in the same order and
    dtypes).  attn_logits (N,) saliency in raster order; middle_embeds (N, D) the similarity features exactly as the
    official vision tower returns them (window order, see the module docstring); image_embeds (N, D) the merger output
    (raster order).  Returns (anchors: sorted raster indices, aggregated (K, D) new embeddings of the anchors in that
    order, dtype of image_embeds)."""
    import torch
    import torch.nn.functional as F
    num_original_tokens = image_embeds.shape[0]
    assert num_original_tokens == H_post_merge * W_post_merge, (num_original_tokens, H_post_merge, W_post_merge)
    B = 1
    device = image_embeds.device
    pad_h = (2 - H_post_merge % 2) % 2
    pad_w = (2 - W_post_merge % 2) % 2
    padded_H, padded_W = H_post_merge + pad_h, W_post_merge + pad_w

    metric_2d = attn_logits.view(H_post_merge, W_post_merge)
    patch_tokens_for_sim = middle_embeds.clone().view(H_post_merge, W_post_merge, -1)
    patch_tokens_for_agg = image_embeds.clone().view(H_post_merge, W_post_merge, -1)
    if pad_h > 0 or pad_w > 0:
        metric_2d = F.pad(metric_2d, (0, pad_w, 0, pad_h), mode="constant", value=0)
        padding_3d = (0, 0, 0, pad_w, 0, pad_h)
        patch_tokens_for_sim = F.pad(patch_tokens_for_sim, padding_3d, mode="constant", value=0)
        patch_tokens_for_agg = F.pad(patch_tokens_for_agg, padding_3d, mode="constant", value=0)
    padded_metric_map = metric_2d.flatten().unsqueeze(0)
    padded_sim_embeds = patch_tokens_for_sim.view(B, padded_H * padded_W, -1)
    padded_agg_embeds = patch_tokens_for_agg.view(B, padded_H * padded_W, -1)

    # anchors ("benchmark tokens"): top_n per 2x2 region, then the global top ceil(N * s1) of those candidates
    regions_H, regions_W = padded_H // 2, padded_W // 2
    num_regions = regions_H * regions_W
    unfolded_attn = metric_2d.unfold(0, 2, 2).unfold(1, 2, 2)
    regions = unfolded_attn.reshape(num_regions, 4)
    _, local_topk_indices = regions.topk(k=top_n, dim=-1)
    local_y, local_x = local_topk_indices // 2, local_topk_indices % 2
    region_ids = torch.arange(num_regions, device=device)
    region_y, region_x = (region_ids // regions_W) * 2, (region_ids % regions_W) * 2
    global_y, global_x = region_y.unsqueeze(-1) + local_y, region_x.unsqueeze(-1) + local_x
    candidate_indices = (global_y * padded_W + global_x).view(B, -1)
    NUM_TOKENS_TO_KEEP = math.ceil(num_original_tokens * keep_ratio)
    candidate_scores = torch.gather(padded_metric_map, 1, candidate_indices)
    num_tokens_to_keep_per_image = min(NUM_TOKENS_TO_KEEP, candidate_indices.shape[1])
    _, top_candidate_indices = torch.topk(candidate_scores, num_tokens_to_keep_per_image, dim=1)
    benchmark_indices = torch.gather(candidate_indices, 1, top_candidate_indices).sort().values
    coords_y = benchmark_indices // padded_W
    coords_x = benchmark_indices % padded_W
    valid_mask = (coords_y < H_post_merge) & (coords_x < W_post_merge)
    benchmark_indices = benchmark_indices[valid_mask].unsqueeze(0)

    # aggregation: relu(cos) x distance penalty; the top 90% anchors by saliency keep only themselves
    max_dist_sq = (padded_H - 1) ** 2 + (padded_W - 1) ** 2
    max_dist = math.sqrt(max_dist_sq)
    dynamic_distance_threshold = max_dist * DIST_FRACTION if max_dist > 0 else 1.0
    dist_penalty = distance_penalty_matrix((padded_H, padded_W), dynamic_distance_threshold, device)
    patch_tokens_norm = F.normalize(padded_sim_embeds, p=2, dim=-1)
    sim_matrix = torch.bmm(patch_tokens_norm, patch_tokens_norm.transpose(1, 2))
    aggregation_weights = F.relu(sim_matrix) * dist_penalty

    benchmark_scores = torch.gather(padded_metric_map, 1, benchmark_indices)
    score_threshold = torch.quantile(benchmark_scores.to(torch.float), pct, dim=1, keepdim=True)
    is_high_attention_token = (benchmark_scores >= score_threshold).squeeze(0)
    benchmark_weights_expanded = torch.gather(
        aggregation_weights, 1, benchmark_indices.unsqueeze(-1).expand(-1, -1, padded_H * padded_W))
    selective_penalty = torch.ones_like(benchmark_weights_expanded)
    high_attn_indices_in_benchmark = torch.where(is_high_attention_token)[0]
    if high_attn_indices_in_benchmark.numel() > 0:
        selective_penalty[:, high_attn_indices_in_benchmark, :] = 0.0
    selective_penalty.scatter_(2, benchmark_indices.unsqueeze(-1), 1.0)
    benchmark_weights = benchmark_weights_expanded * selective_penalty
    benchmark_weights_norm = (benchmark_weights / (benchmark_weights.sum(dim=-1, keepdim=True) + 1e-8)).to(
        padded_agg_embeds.dtype)
    aggregated_tokens = torch.bmm(benchmark_weights_norm, padded_agg_embeds)

    # padded index -> raster index of the unpadded grid (the official unpads a mask; same order: sorted by (y, x))
    b = benchmark_indices.squeeze(0)
    raster = (b // padded_W) * W_post_merge + (b % padded_W)
    return [int(i) for i in raster.tolist()], aggregated_tokens.squeeze(0)


def nuwa_stage2_scores(attn_weights):
    """Line 846: (B, H, L, L) eager attention weights of layer 14 -> (B, L): the last three query rows averaged, then
    the max over heads (in the weights' dtype)."""
    return attn_weights[:, :, -N_QUERY_ROWS:, :].mean(dim=2).max(dim=1).values


def nuwa_stage2_keep(vision_scores, s2_keep_ratio: float, tol: float = 0.0) -> List[int]:
    """Lines 1341-1357 for one image: keep the top max(1, int(n * s2)) visual tokens (all of them if that is >= n).
    `tol` (our grid only, 1e-6) keeps a float product such as 63.99999 from losing a token.  Returns sorted indices."""
    import torch
    num_vision_tokens = vision_scores.numel()
    num_keep = max(1, int(num_vision_tokens * s2_keep_ratio + tol))
    if num_keep >= num_vision_tokens:
        return list(range(num_vision_tokens))
    _, topk_local_indices = torch.topk(vision_scores, k=num_keep, sorted=False)
    return sorted(int(i) for i in topk_local_indices.tolist())


class Nuwa(Compressor):
    """Two-stage Nüwa on our budget grid: `ratio` = the final share r (tokens after stage 2, counted against B).
    The adapter (Qwen25VL._generate_two_stage_pruned) calls select() at the encoder stage and select_stage() at the
    pruning layer.  Qwen2.5-VL only (the only official Qwen code)."""
    name = "nuwa"
    stage = "encoder+llm_layer"
    model_families = ("qwen2.5-vl",)
    # stage 1 (adapter: _encoder_prune)
    needs_vit_attention = True               # saliency = last block's received attention (_vit_last_attention)
    needs_vit_mid_features = True            # merger(mean of the outputs of vision blocks 7..23), window order
    vit_attn_impl = "eager"                  # official: every vision block uses the eager attention class (line 365)
    # stage 2 (adapter: _install_layer_hooks + _eager_unmasked_layer_hooks)
    needs_attention = False
    needs_prev_layer_attention_map = True    # the (B, H, L, L) weights of layer 14
    prev_layer_eager_unmasked = True         # layer 14: eager attention, attention_mask None (official default path)
    s2_tol = 1e-6

    def __init__(self, ratio: float, **kw):
        super().__init__(ratio, **kw)
        self.s1, self.s2, self.top_n = self.config_for(ratio)
        self.ratio_list = [self.s1, self.s1 * self.s2]   # token share before / after the stage-2 layer (flops_view)
        self.layer = None

    @classmethod
    def config_for(cls, ratio: float) -> Tuple[float, float, int]:
        return grid_config(ratio)

    def stages_for(self, n_layers: int) -> List[int]:
        """TARGET_LAYER = 14 is hard-coded in the official model (any Qwen2.5-VL depth): prune entering layer 15."""
        if n_layers <= STAGE2_LAYER + 1:
            raise ValueError(f"Nüwa prunes after decoder layer {STAGE2_LAYER}; the model has only {n_layers} layers")
        return [STAGE2_LAYER + 1]

    def vit_mid_blocks(self, depth: int) -> List[int]:
        if depth <= MID_BLOCKS[-1]:
            raise ValueError(f"Nüwa averages vision blocks {MID_BLOCKS[0]}..{MID_BLOCKS[-1]}; the tower has {depth}")
        return list(MID_BLOCKS)

    def check_requirements(self, ctx: CompressionContext) -> None:
        need = ("vit_attn_received", "vit_mid_merged") if ctx.stage == "encoder" else \
            ("prev_layer_attention_map", "seq_vis_pos")
        missing = [k for k in need if ctx.extra.get(k) is None]
        if missing:
            raise RuntimeError(f"{self.name} ({ctx.stage} stage) needs {missing} from the adapter "
                               f"(Qwen25VL._generate_two_stage_pruned)")

    # -- stage 1 ---------------------------------------------------------------------------------------------------
    def select(self, ctx: CompressionContext) -> List[int]:
        recv = ctx.extra["vit_attn_received"]
        mid = ctx.extra["vit_mid_merged"]
        feats = ctx.visual
        keep, override = [], {}
        for img, (s, e) in enumerate(ctx.image_spans or [(0, ctx.n_visual)]):
            t, h, w = ctx.grids[img]
            if t != 1 or h * w != e - s:
                raise ValueError(f"Nüwa stage 1 needs one 2-D image grid per span, got (t, h, w) = {(t, h, w)} for "
                                 f"{e - s} tokens")
            anchors, agg = nuwa_stage1(recv[s:e], mid[s:e], feats[s:e], h, w, self.s1, self.top_n)
            keep += [s + i for i in anchors]
            override.update({s + i: agg[j] for j, i in enumerate(anchors)})
        ctx.extra["embed_override"] = override       # every anchor gets its aggregated embedding (line 2252)
        return sorted(keep)

    # -- stage 2 ---------------------------------------------------------------------------------------------------
    def select_stage(self, ctx: CompressionContext, stage_idx: int) -> List[int]:
        scores = nuwa_stage2_scores(ctx.extra["prev_layer_attention_map"])[0]
        vis = ctx.extra["seq_vis_pos"]
        keep: List[int] = []
        for (s, e) in ctx.image_spans or [(0, ctx.n_visual)]:
            keep += [s + i for i in nuwa_stage2_keep(scores[vis[s:e]], self.s2, self.s2_tol)]
        return sorted(keep)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        raise RuntimeError("Nüwa selects in select() (stage 1) and select_stage() (stage 2)")


class NuwaOfficialConfig(Nuwa):
    """The official RefCOCO configurations verbatim ("nuwa_cfg"): `ratio` is the official keep_ratio label 0.25 / 0.5 /
    0.75 (layer-averaged retention, paper Table 10), (s1, s2, top_n) from the official table, stage 2 int() without
    tolerance.  Final share s1 * s2 = 0.147 / 0.396 / 0.595, so these cells are NOT on our budget grid: they are the
    official anchor cells (reproduce the paper's Qwen2.5-VL RefCOCO numbers), not budget-matched comparisons."""
    name = "nuwa_cfg"
    s2_tol = 0.0

    @classmethod
    def config_for(cls, ratio: float) -> Tuple[float, float, int]:
        return official_config(ratio)
