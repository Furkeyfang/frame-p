"""Nüwa (eval/methods/nuwa.py).  Skipped where torch / transformers are missing.

(a) official-code equivalence: stage 1 (qwen2_5vl_nuwa.py lines 2085-2252) and stage 2 (lines 846, 1313-1365) are
    transcribed below and compared with the port on random inputs (float32 and bf16, odd grids, ties);
(b) budget: the final (stage-2) count is B or B - 1 for B = ceil(N r) on our grid, per image; the official
    configurations give the official counts; the registry, position-cell labels and FLOPs view see the method;
(c) tiny random Qwen2.5-VL (CPU, float32; 32-block vision tower, 18 decoder layers): the adapter path
    (_generate_two_stage_pruned) runs the vision tower eager, captures the window-ordered block features, runs
    layer 14 eager without a mask, restores every attention setting, and its prefill logits equal a transcription of
    the official LLM forward (lines 1253-1405) applied to the same stage-1 output; other models refuse the method;
"""
import math

import pytest

torch = pytest.importorskip("torch")

from eval.methods.base import CompressionContext          # noqa: E402
from eval.schema import Sample                            # noqa: E402

IMG, VSTART, VEND, IM_END = 310, 312, 313, 299
PIX_GRID, GRID = (1, 10, 14), (1, 5, 7)                   # 140 ViT patches -> 35 merged tokens (odd grid: padding)
N_VIS = 35
GRID_RATIOS = [1 / 3, 2 / 9, 1 / 9, 1 / 18]
DECIMAL_RATIOS = [0.3333333333, 0.2222222222, 0.1111111111, 0.0555555556]


# ============================================================================ official code, transcribed

def _official_create_distance_penalty_matrix(grid_size=(24, 24), distance_threshold=math.sqrt(280), device='cpu'):
    """qwen2_5vl_nuwa.py lines 1695-1725."""
    H, W = grid_size
    coords = torch.stack(
        torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij'),
        dim=-1
    ).float()
    coords_flat = coords.view(-1, 2)
    dist_matrix = torch.cdist(coords_flat, coords_flat, p=2.0)
    normalized_dist = dist_matrix / distance_threshold
    clipped_dist = torch.clamp(normalized_dist, max=1.0)
    dist_penalty = 1.0 - clipped_dist
    return dist_penalty


def _official_stage1(attn_logits, middle_embeds, image_embeds, image_grid_thw, KEEP_RATIO, config):
    """qwen2_5vl_nuwa.py lines 2085-2252 (Qwen2_5_VLForConditionalGeneration.forward, `if select_pixel:` block up to
    the updated image embeddings), transcribed; the configuration table is an argument (the official one is
    {0.25: [0.35, 0.42, 3], 0.5: [0.6, 0.66, 3], 0.75: [0.85, 0.7, 4]}).  Returns (select_mask, updated_image_embeds,
    s2_keep_ratio)."""
    import torch.nn.functional as F
    TOP_N_PER_REGION = config[KEEP_RATIO][-1]
    keep_ratio = config[KEEP_RATIO][0]
    s2_keep_ratio = config[KEEP_RATIO][1]
    PENALTY_THRESHOLD_PERCENTILE = 0.1
    _, H_pre_merge, W_pre_merge = image_grid_thw[0]
    H_post_merge, W_post_merge = H_pre_merge.item() // 2, W_pre_merge.item() // 2
    num_original_tokens = image_embeds.shape[0]
    assert num_original_tokens == H_post_merge * W_post_merge, \
        f"Token count mismatch! Expected {H_post_merge * W_post_merge} but got {num_original_tokens}."
    B = 1
    pad_h = (2 - H_post_merge % 2) % 2
    pad_w = (2 - W_post_merge % 2) % 2
    padded_H, padded_W = H_post_merge + pad_h, W_post_merge + pad_w
    metric_2d = attn_logits.view(H_post_merge, W_post_merge)
    patch_tokens_for_sim = middle_embeds.clone().view(H_post_merge, W_post_merge, -1)
    patch_tokens_for_agg = image_embeds.clone().view(H_post_merge, W_post_merge, -1)
    if pad_h > 0 or pad_w > 0:
        metric_2d = F.pad(metric_2d, (0, pad_w, 0, pad_h), mode='constant', value=0)
        padding_3d = (0, 0, 0, pad_w, 0, pad_h)
        patch_tokens_for_sim = F.pad(patch_tokens_for_sim, padding_3d, mode='constant', value=0)
        patch_tokens_for_agg = F.pad(patch_tokens_for_agg, padding_3d, mode='constant', value=0)
    padded_metric_map = metric_2d.flatten().unsqueeze(0)
    padded_sim_embeds = patch_tokens_for_sim.view(B, padded_H * padded_W, -1)
    padded_agg_embeds = patch_tokens_for_agg.view(B, padded_H * padded_W, -1)
    regions_H, regions_W = padded_H // 2, padded_W // 2
    num_regions = regions_H * regions_W
    unfolded_attn = metric_2d.unfold(0, 2, 2).unfold(1, 2, 2)
    regions = unfolded_attn.reshape(num_regions, 4)
    _, local_topk_indices = regions.topk(k=TOP_N_PER_REGION, dim=-1)
    local_y, local_x = local_topk_indices // 2, local_topk_indices % 2
    region_ids = torch.arange(num_regions, device=image_embeds.device)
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
    max_dist_sq = (padded_H - 1)**2 + (padded_W - 1)**2
    max_dist = math.sqrt(max_dist_sq)
    dynamic_distance_threshold = max_dist * 0.8 if max_dist > 0 else 1.0
    dist_penalty = _official_create_distance_penalty_matrix(
        grid_size=(padded_H, padded_W),
        distance_threshold=dynamic_distance_threshold,
        device=image_embeds.device
    )
    patch_tokens_norm = torch.nn.functional.normalize(padded_sim_embeds, p=2, dim=-1)
    sim_matrix = torch.bmm(patch_tokens_norm, patch_tokens_norm.transpose(1, 2))
    aggregation_weights = torch.nn.functional.relu(sim_matrix) * dist_penalty
    benchmark_scores = torch.gather(padded_metric_map, 1, benchmark_indices)
    score_threshold = torch.quantile(benchmark_scores.to(torch.float), PENALTY_THRESHOLD_PERCENTILE, dim=1, keepdim=True)
    is_high_attention_token = (benchmark_scores >= score_threshold).squeeze(0)
    benchmark_weights_expanded = torch.gather(aggregation_weights, 1, benchmark_indices.unsqueeze(-1).expand(-1, -1, padded_H*padded_W))
    selective_penalty = torch.ones_like(benchmark_weights_expanded)
    high_attn_indices_in_benchmark = torch.where(is_high_attention_token)[0]
    if high_attn_indices_in_benchmark.numel() > 0:
        selective_penalty[:, high_attn_indices_in_benchmark, :] = 0.0
    selective_penalty.scatter_(2, benchmark_indices.unsqueeze(-1), 1.0)
    benchmark_weights = benchmark_weights_expanded * selective_penalty
    benchmark_weights_norm = (benchmark_weights / (benchmark_weights.sum(dim=-1, keepdim=True) + 1e-8)).to(padded_agg_embeds.dtype)
    aggregated_tokens = torch.bmm(benchmark_weights_norm, padded_agg_embeds)
    padded_mask = torch.zeros(padded_H * padded_W, dtype=torch.bool, device=image_embeds.device)
    padded_mask[benchmark_indices.squeeze(0)] = True
    select_mask = padded_mask.view(padded_H, padded_W)[:H_post_merge, :W_post_merge].flatten()
    assert select_mask.sum() == aggregated_tokens.shape[1], \
        f"Mismatch: {select_mask.sum()} selected vs {aggregated_tokens.shape[1]} aggregated"
    updated_image_embeds = image_embeds.clone()
    updated_image_embeds[select_mask] = aggregated_tokens.squeeze(0)
    return select_mask, updated_image_embeds, s2_keep_ratio


def _official_stage2(attn_weights, position_ids, s2_keep_ratio, seq_len):
    """qwen2_5vl_nuwa.py line 846 (Qwen2_5_VLAttention.forward, return_vision_attn_scores) and lines 1313-1365
    (Qwen2_5_VLModel.forward after layer 14), transcribed; batch 1.  Returns (keep_mask over the sequence,
    vision_indices)."""
    last_token_attn = attn_weights[:, :, -3:, :].mean(dim=2).max(dim=1).values
    vision_attn_scores = last_token_attn
    target_device = attn_weights.device
    first_dim_pos = position_ids[0, 0, :]
    vision_mask = torch.zeros(first_dim_pos.shape[0], dtype=torch.bool, device=target_device)
    for i in range(1, len(first_dim_pos)):
        if first_dim_pos[i] == first_dim_pos[i-1]:
            vision_mask[i-1:i+1] = True
        elif vision_mask[i-1]:
            break
    keep_mask = torch.ones(seq_len, dtype=torch.bool, device=target_device)
    vision_indices = torch.where(vision_mask)[0].to(target_device)
    if vision_mask.any():
        num_vision_tokens = vision_indices.numel()
        vision_scores = vision_attn_scores[0, vision_indices]
        if s2_keep_ratio is None:
            s2_keep_ratio = 1.0
        num_keep = max(1, int(num_vision_tokens * s2_keep_ratio))
        if num_keep < num_vision_tokens:
            _, topk_local_indices = torch.topk(vision_scores, k=num_keep, sorted=False)
            vision_keep_mask = torch.zeros(num_vision_tokens, dtype=torch.bool, device=target_device)
            vision_keep_mask[topk_local_indices] = True
            vision_remove_local_indices = torch.where(~vision_keep_mask)[0]
            if vision_remove_local_indices.numel() > 0:
                vision_indices_to_remove = vision_indices[vision_remove_local_indices].long()
                keep_mask[vision_indices_to_remove] = False
    return keep_mask, vision_indices


# ============================================================================ (a) equivalence

def _configs():
    from eval.methods.nuwa import OFFICIAL_QWEN_CONFIG, grid_config
    out = [("official", k, {k: list(v)}) for k, v in OFFICIAL_QWEN_CONFIG.items()]
    out += [("grid", r, {r: list(grid_config(r))}) for r in GRID_RATIOS]
    return out


@pytest.mark.parametrize("h,w", [(24, 24), (17, 23), (16, 31), (5, 7), (40, 33), (1, 9)])
@pytest.mark.parametrize("kind,key,table", _configs())
@pytest.mark.parametrize("dtype,ties", [(torch.float32, False), (torch.bfloat16, False), (torch.bfloat16, True)])
def test_stage1_matches_official_code(h, w, kind, key, table, dtype, ties):
    from eval.methods.nuwa import nuwa_stage1
    g = torch.Generator().manual_seed(h * 100 + w)
    N = h * w
    if ties:                                                   # few distinct saliency values: top-k tie-breaking
        metric = (torch.randint(0, 6, (N,), generator=g).float() / 6 + 0.05).to(dtype)
    else:
        metric = (torch.rand(N, generator=g) + 0.01).to(dtype)
    mid, agg = torch.randn(N, 16, generator=g).to(dtype), torch.randn(N, 24, generator=g).to(dtype)
    s1, s2, top_n = table[key]
    keep, aggregated = nuwa_stage1(metric, mid, agg, h, w, s1, top_n)
    sel, updated, ref_s2 = _official_stage1(metric, mid, agg, torch.tensor([[1, 2 * h, 2 * w]]), key, table)
    assert keep == torch.nonzero(sel).squeeze(-1).tolist()
    assert aggregated.dtype == dtype and torch.equal(aggregated, updated[sel])
    assert ref_s2 == s2


def test_distance_penalty_matrix_is_the_official_one():
    from eval.methods.nuwa import distance_penalty_matrix
    for grid, thr in (((24, 24), math.sqrt(280)), ((6, 8), 0.8 * math.sqrt(5 ** 2 + 7 ** 2)), ((1, 1), 1.0)):
        assert torch.equal(distance_penalty_matrix(grid, thr), _official_create_distance_penalty_matrix(grid, thr))


def test_high_attention_anchors_keep_their_own_embedding():
    """Official rule: anchors at or above the 10% quantile of the anchors' saliency only weight themselves (selective
    penalty 0, self 1); only the bottom anchors become weighted averages."""
    from eval.methods.nuwa import nuwa_stage1
    g = torch.Generator().manual_seed(3)
    h, w = 12, 14
    N = h * w
    metric = torch.rand(N, generator=g) + 0.01
    mid, agg = torch.randn(N, 8, generator=g), torch.randn(N, 8, generator=g)
    keep, aggregated = nuwa_stage1(metric, mid, agg, h, w, 0.6, 3)
    scores = metric[keep]
    high = scores >= torch.quantile(scores, 0.1)
    assert torch.allclose(aggregated[high], agg[keep][high], atol=1e-6)
    assert not torch.allclose(aggregated[~high], agg[keep][~high], atol=1e-3)


def _stage2_positions(k1, pre=6, post=11, H=24, W=30, seed=0):
    """M-RoPE ids of a stage-1 sequence under the official kept ids: text 0..pre-1, k1 image tokens (t = pre, h / w from
    their grid cells), text after the image from pre + max(H, W) (get_rope_index's rule)."""
    g = torch.Generator().manual_seed(seed)
    cells = torch.randperm(H * W, generator=g)[:k1].sort().values
    after = torch.arange(post) + pre + max(H, W)
    t = torch.cat([torch.arange(pre), torch.full((k1,), pre), after])
    hh = torch.cat([torch.arange(pre), pre + cells // W, after])
    ww = torch.cat([torch.arange(pre), pre + cells % W, after])
    return torch.stack([t, hh, ww]).view(3, 1, -1)


@pytest.mark.parametrize("k1,label", [(202, 0.25), (346, 0.5), (490, 0.75), (13, 0.25), (2, 0.25), (57, 0.5)])
@pytest.mark.parametrize("ties", [False, True])
def test_stage2_matches_official_code(k1, label, ties):
    from eval.methods import get_method
    comp = get_method("nuwa_cfg", label, pos_policy="gather")
    pre, heads = 6, 4
    pos = _stage2_positions(k1, pre=pre, seed=k1)
    L = pos.shape[-1]
    g = torch.Generator().manual_seed(k1 + 1)
    logits = torch.randn(1, heads, L, L, generator=g)
    if ties:
        logits = logits.round()
    attn = torch.softmax(logits, dim=-1, dtype=torch.float32).to(torch.bfloat16)     # eager: float32 softmax -> bf16
    keep_mask, vision_indices = _official_stage2(attn, pos, comp.s2, L)
    assert vision_indices.tolist() == list(range(pre, pre + k1))     # official run detection = the adapter's positions
    ctx = CompressionContext(stage="llm_layer", ratio=label, sample=None, metas=[], visual=torch.zeros(k1, 4),
                             image_spans=[(0, k1)], grids=[])
    ctx.extra.update(prev_layer_attention_map=attn, seq_vis_pos=torch.arange(pre, pre + k1))
    comp.check_requirements(ctx)
    mine = comp.select_stage(ctx, 0)
    assert mine == [j for j, p in enumerate(vision_indices.tolist()) if keep_mask[p]]
    n_keep = max(1, int(k1 * comp.s2))
    assert len(mine) == (k1 if n_keep >= k1 else n_keep)


# ============================================================================ (b) budget, registry, labels

def test_grid_config_follows_the_official_rule():
    """s1 = r + 0.2, s2 = r / s1, top_n = 3 (4 if s1 > 0.75): the rule all three official configurations follow."""
    from eval.methods.nuwa import OFFICIAL_QWEN_CONFIG, grid_config
    want = {1 / 3: (0.5333, 0.625), 2 / 9: (0.4222, 0.5263), 1 / 9: (0.3111, 0.3571), 1 / 18: (0.2556, 0.2174)}
    for r, (s1, s2) in want.items():
        g1, g2, top_n = grid_config(r)
        assert (round(g1, 4), round(g2, 4), top_n) == (s1, s2, 3)
    for label, (s1, s2, top_n) in OFFICIAL_QWEN_CONFIG.items():
        f = s1 * s2                                               # the code's final share: 0.147 / 0.396 / 0.595
        assert abs(s1 - (f + 0.2)) < 0.06 and top_n == (3 if s1 <= 0.75 else 4)
    assert grid_config(0.6)[2] == 4 and grid_config(1.0) == (1.0, 1.0, 4)


@pytest.mark.parametrize("ratio", GRID_RATIOS + DECIMAL_RATIOS)
def test_final_count_is_within_budget(ratio):
    """Counted as for every multi-stage method (PyramidDrop, IVC-Prune): the tokens left after the LAST stage against
    B = n_keep(N) = ceil(N r).  Stage 1 keeps ceil(N s1) anchors."""
    from eval.methods import get_method
    from eval.methods.nuwa import nuwa_stage1, nuwa_stage2_keep
    comp = get_method("nuwa", ratio, pos_policy="gather")
    g = torch.Generator().manual_seed(int(ratio * 1e4))
    kept, budget = 0, 0
    for (h, w) in [(h, w) for h in range(16, 41, 6) for w in range(16, 41, 7)] + [(5, 7), (24, 24), (36, 36)]:
        N = h * w
        metric = torch.rand(N, generator=g) + 0.01
        anchors, _ = nuwa_stage1(metric, torch.randn(N, 8, generator=g), torch.randn(N, 8, generator=g), h, w,
                                 comp.s1, comp.top_n)
        assert len(anchors) == math.ceil(N * comp.s1)
        k2 = len(nuwa_stage2_keep(torch.rand(len(anchors), generator=g), comp.s2, comp.s2_tol))
        B = comp.n_keep(N)
        assert B - 1 <= k2 <= B, (h, w, k2, B)
        kept, budget = kept + k2, budget + B
    assert 0.95 <= kept / budget <= 1.0                     # budget use (analysis.frame_summary): in budget (<= 1.02)


@pytest.mark.parametrize("label,k1,k2", [(0.25, 202, 84), (0.5, 346, 228), (0.75, 490, 343)])
def test_official_configuration_counts_on_576_tokens(label, k1, k2):
    """nuwa_cfg reproduces the official counts (24 x 24 grid, i.e. LLaVA's 576); its label is the layer-averaged
    retention on 28 layers (15 layers see the stage-1 tokens, 13 the stage-2 tokens): paper Table 10 'Average Token'."""
    from eval.methods import get_method
    from eval.methods.nuwa import nuwa_stage1, nuwa_stage2_keep
    comp = get_method("nuwa_cfg", label, pos_policy="gather")
    g = torch.Generator().manual_seed(1)
    anchors, _ = nuwa_stage1(torch.rand(576, generator=g) + 0.01, torch.randn(576, 8, generator=g),
                             torch.randn(576, 8, generator=g), 24, 24, comp.s1, comp.top_n)
    assert len(anchors) == k1
    assert len(nuwa_stage2_keep(torch.rand(k1, generator=g), comp.s2, comp.s2_tol)) == k2
    assert abs((15 * k1 + 13 * k2) / 28 / 576 - label) < 0.02


def test_two_images_are_budgeted_per_image():
    from eval.methods import get_method
    comp = get_method("nuwa", 1 / 9, pos_policy="gather")
    grids = [(1, 16, 20), (1, 23, 17)]
    ns = [h * w for (_, h, w) in grids]
    spans = [(0, ns[0]), (ns[0], ns[0] + ns[1])]
    g = torch.Generator().manual_seed(9)
    N = sum(ns)
    ctx = CompressionContext(stage="encoder", ratio=1 / 9, sample=None, metas=[], visual=torch.randn(N, 8, generator=g),
                             image_spans=spans, grids=grids)
    ctx.extra.update(vit_attn_received=torch.rand(N, generator=g) + 0.01, vit_mid_merged=torch.randn(N, 8, generator=g))
    comp.check_requirements(ctx)
    keep1 = comp.select(ctx)
    k1 = [sum(1 for i in keep1 if s <= i < e) for (s, e) in spans]
    assert k1 == [math.ceil(n * comp.s1) for n in ns]
    assert sorted(ctx.extra["embed_override"]) == keep1
    pre, L = 4, 4 + sum(k1) + 9
    vis_pos = torch.arange(pre, pre + sum(k1))
    ctx2 = CompressionContext(stage="llm_layer", ratio=1 / 9, sample=None, metas=[], visual=torch.zeros(sum(k1), 4),
                              image_spans=[(0, k1[0]), (k1[0], k1[0] + k1[1])], grids=grids)
    ctx2.extra.update(prev_layer_attention_map=torch.softmax(torch.randn(1, 2, L, L, generator=g), -1),
                      seq_vis_pos=vis_pos)
    keep2 = comp.select_stage(ctx2, 0)
    k2 = [sum(1 for i in keep2 if s <= i < e) for (s, e) in ctx2.image_spans]
    assert k2 == [max(1, int(k * comp.s2 + 1e-6)) for k in k1]
    assert all(comp.n_keep(n) - 1 <= k <= comp.n_keep(n) for k, n in zip(k2, ns))
    with pytest.raises(RuntimeError, match="needs"):
        comp.check_requirements(CompressionContext(stage="llm_layer", ratio=1 / 9, sample=None, metas=[]))


def test_registry_labels_and_flops_view():
    from eval.methods import REGISTRY, TWO_STAGE, get_method
    from analysis.official import OFFICIAL, OTHER, VARIANT, cell_label
    from analysis.flops_view import cell_flops, TEXT_TOKENS
    from eval.metrics.efficiency import QWEN25_VL_7B, prefill_flops
    assert "nuwa" not in REGISTRY and set(TWO_STAGE) == {"nuwa", "nuwa_cfg"}    # test_methods.py iterates REGISTRY
    m = get_method("nuwa", 1 / 9, pos_policy="gather")
    assert m.tag == "nuwa_kpid" and get_method("nuwa", 1 / 9).tag == "nuwa" and m.stage == "encoder+llm_layer"
    assert m.stages_for(28) == [15] and m.stages_for(36) == [15] and m.vit_mid_blocks(32) == list(range(7, 24))
    with pytest.raises(ValueError):
        m.stages_for(15)
    for r in GRID_RATIOS:
        with pytest.raises(ValueError):
            get_method("nuwa_cfg", r)                     # run.py skips ratios without an official configuration
    with pytest.raises(ValueError):
        get_method("late16-nuwa", 1 / 9)                  # late-drop wraps encoder-stage methods only
    assert get_method("nuwa_cfg", 0.5, pos_policy="gather").tag == "nuwa_cfg_kpid"
    assert cell_label("nuwa_kpid", "qwen2.5-vl-7b") == OFFICIAL and cell_label("nuwa", "qwen2.5-vl-7b") == VARIANT
    assert cell_label("nuwa_cfg_kpid", "qwen2.5-vl-7b") == OTHER
    n = 1000
    per_layer = lambda k: prefill_flops(int(k), QWEN25_VL_7B) / QWEN25_VL_7B.n_layers      # noqa: E731
    want = (15 * per_layer(n * m.s1 + TEXT_TOKENS) + 13 * per_layer(n * m.s1 * m.s2 + TEXT_TOKENS)) \
        / prefill_flops(int(n + TEXT_TOKENS), QWEN25_VL_7B)
    assert abs(cell_flops("nuwa", 1 / 9, n, QWEN25_VL_7B) - want) < 1e-9


# ============================================================================ (c) tiny Qwen2.5-VL

def _tiny(attn="sdpa", n_layers=18, vit_depth=32):
    pytest.importorskip("transformers")
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=320, max_position_embeddings=512, rope_theta=10000.0,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=vit_depth, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           fullatt_block_indexes=[7, 15, 23, 31]),
        vocab_size=320, image_token_id=IMG, video_token_id=311, vision_start_token_id=VSTART, vision_end_token_id=VEND)
    cfg._attn_implementation = attn
    return Qwen2_5_VLForConditionalGeneration(cfg).eval()


class _Proc:
    @staticmethod
    def batch_decode(seqs, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in seqs[0])]


def _inputs():
    g = torch.Generator().manual_seed(5)
    pre = torch.randint(0, 290, (5,), generator=g).tolist()
    post = torch.randint(0, 290, (8,), generator=g).tolist()
    ids = pre + [VSTART] + [IMG] * N_VIS + [VEND] + post + [IM_END] + [7, 8]
    return {"input_ids": torch.tensor([ids]),
            "pixel_values": torch.randn(PIX_GRID[1] * PIX_GRID[2], 3 * 2 * 14 * 14, generator=g),
            "image_grid_thw": torch.tensor([list(PIX_GRID)]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}


def _adapter(model, klass=None, max_new=3):
    if klass is None:
        from eval.models.qwen25vl import Qwen25VL as klass
    ad = klass.__new__(klass)
    ad.model, ad.image_token_id, ad.merge, ad.patch, ad.im_end_id = model, IMG, 2, 14, IM_END
    ad.max_new_tokens, ad.name, ad.processor = max_new, "qwen2.5-vl-tiny", _Proc()
    inputs = _inputs()
    ad._prepare = lambda sample, multi_box, **kw: (inputs, [], [GRID])
    return ad, inputs


def _sample():
    return Sample(bench_id="tiny", dataset="d", image_paths=["im.png"], prompt="x", answers=[[30, 20, 90, 70]],
                  answer_image_idx=[0], widths=[196], heights=[140])


def _official_llm_prefill(model, embeds, pos, s2_keep_ratio):
    """qwen2_5vl_nuwa.py Qwen2_5_VLModel.forward lines 1253-1405 for the prefill, transcribed on the tiny model's own
    modules, under the official default attention (sdpa: _update_causal_mask returns None, so every layer gets
    attention_mask None; the sdpa layers then use is_causal): layer 14 is the eager class (1087-1088) without a mask,
    its weights give the stage-2 scores, and after it hidden states and cos / sin are gathered with the official keep
    mask.  Returns (last-position logits, keep_mask, vision_indices)."""
    lm = model.model.language_model
    cos, sin = lm.rotary_emb(embeds, pos)
    position_embeddings, position_ids = (cos, sin), pos
    hidden_states = embeds
    seq_len = hidden_states.size(1)
    cap = {}

    def grab(mod, args, kwargs, output):
        cap["w"] = output[1]
    h_attn = lm.layers[14].self_attn.register_forward_hook(grab, with_kwargs=True)
    cfg = lm.layers[14].self_attn.config
    old = cfg._attn_implementation
    try:
        for layer_idx, decoder_layer in enumerate(lm.layers):
            if layer_idx == 14:
                cfg._attn_implementation = "eager"
            try:
                out = decoder_layer(hidden_states, attention_mask=None, position_embeddings=position_embeddings)
            finally:
                cfg._attn_implementation = old
            hidden_states = out[0] if isinstance(out, tuple) else out
            if layer_idx == 14:
                keep_mask, vision_indices = _official_stage2(cap["w"], position_ids, s2_keep_ratio, seq_len)
                hidden_states = hidden_states[:, keep_mask, :]
                position_ids = position_ids[:, :, keep_mask]
                cos, sin = position_embeddings
                position_embeddings = (cos[:, :, keep_mask, :], sin[:, :, keep_mask, :])
    finally:
        h_attn.remove()
    return model.lm_head(lm.norm(hidden_states)[:, -1]), keep_mask, vision_indices


def _vit_mid_reference(model, inputs):
    """Outputs of vision blocks 7..23 of an eager vision forward, averaged and passed through the merger, in the blocks'
    own (window) order -- the official sim_metric (lines 601-603); also the window -> raster permutation."""
    vis = model.model.visual
    outs = []

    def grab(mod, args, output):
        outs.append(output[0] if isinstance(output, tuple) else output)
    hs = [vis.blocks[i].register_forward_hook(grab) for i in range(7, 24)]
    cfg = vis.blocks[0].attn.config
    old = cfg._attn_implementation
    cfg._attn_implementation = "eager"
    try:
        with torch.inference_mode():
            vis(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"])
            mid = vis.merger(torch.stack(outs, 0).mean(0))
    finally:
        cfg._attn_implementation = old
        for h in hs:
            h.remove()
    return mid, torch.argsort(vis.get_window_index(inputs["image_grid_thw"])[0])


@pytest.mark.parametrize("spec,ratio", [("nuwa", 1 / 3), ("nuwa", 1 / 9), ("nuwa_cfg", 0.25)])
def test_tiny_two_stage_matches_the_official_forward(spec, ratio):
    from eval.methods import get_method
    from eval.models import pruning_utils as pu
    model = _tiny()
    ad, inputs = _adapter(model)
    comp = get_method(spec, ratio, pos_policy="gather")
    layers = ad._decoder_layers()
    vis = model.model.visual
    impl_llm, impl_vit = layers[14].self_attn.config._attn_implementation, vis.blocks[0].attn.config._attn_implementation
    assert impl_llm == "sdpa"
    seen, enc, logits = {}, {}, []

    def rec_vit(mod, args, kwargs):
        seen.setdefault("vit", mod.config._attn_implementation)

    def rec_l14(mod, args, kwargs):
        seen.setdefault("l14", (mod.config._attn_implementation, kwargs.get("attention_mask")))

    def rec_l13(mod, args, kwargs):
        seen.setdefault("l13", mod.config._attn_implementation)

    def rec_logits(mod, args, out):
        logits.append(out[:, -1].detach().clone())
    orig_select = comp.select

    def spy_select(ctx):
        enc.update(recv=ctx.extra["vit_attn_received"].clone(), mid=ctx.extra["vit_mid_merged"].clone(),
                   visual=ctx.visual.clone())
        return orig_select(ctx)
    comp.select = spy_select
    hooks = [vis.blocks[0].attn.register_forward_pre_hook(rec_vit, with_kwargs=True),
             layers[14].self_attn.register_forward_pre_hook(rec_l14, with_kwargs=True),
             layers[13].self_attn.register_forward_pre_hook(rec_l13, with_kwargs=True),
             model.lm_head.register_forward_hook(rec_logits)]
    try:
        out = ad.generate_compressed(_sample(), False, comp)
    finally:
        for h in hooks:
            h.remove()
    # attention settings: eager vision tower and eager, unmasked layer 14 during the run; all restored afterwards
    assert seen["vit"] == "eager" and seen["l14"] == ("eager", None) and seen["l13"] == "sdpa"
    assert layers[14].self_attn.config._attn_implementation == impl_llm
    assert vis.blocks[0].attn.config._attn_implementation == impl_vit
    assert len(logits) == ad.max_new_tokens and out.text
    # stage 1 = the official stage-1 code on the adapter's own captures; the similarity features are the official
    # window-ordered ones (not reordered to raster)
    mid_ref, raster = _vit_mid_reference(model, inputs)
    with torch.inference_mode():
        assert torch.equal(enc["mid"], mid_ref) and not torch.allclose(mid_ref, mid_ref[raster])
        sel, updated, _ = _official_stage1(enc["recv"], enc["mid"], enc["visual"], inputs["image_grid_thw"], ratio,
                                           {ratio: [comp.s1, comp.s2, comp.top_n]})
        emb, pos, keep1, n_full = ad._encoder_prune(_sample(), inputs, [], [GRID],
                                                    get_method(spec, ratio, pos_policy="gather"))
        vis_full = torch.nonzero(inputs["input_ids"][0] == IMG).squeeze(-1)
        keep_seq = pu.sequence_keep_index(inputs["input_ids"].shape[1], vis_full.tolist(), keep1)
        vis1 = torch.nonzero(torch.isin(keep_seq, vis_full[torch.as_tensor(keep1)])).squeeze(-1)
        assert keep1 == torch.nonzero(sel).squeeze(-1).tolist() == out.extra["stage_kept"][0]
        assert torch.equal(emb[0, vis1], updated[sel])                    # every anchor carries its aggregated token
        assert torch.equal(pos, inputs_pos_gathered(ad, inputs, keep_seq))  # original M-RoPE ids kept
        ref_logits, keep_mask, vision_indices = _official_llm_prefill(model, emb, pos, comp.s2)
    assert vision_indices.tolist() == vis1.tolist()
    official_final = [keep1[j] for j, p in enumerate(vision_indices.tolist()) if keep_mask[p]]
    assert out.kept_indices == official_final == out.extra["stage_kept"][1]
    assert out.n_visual_full == N_VIS and out.n_visual_kept == len(official_final) <= comp.n_keep(N_VIS)
    assert len(keep1) == math.ceil(N_VIS * comp.s1)
    assert torch.allclose(logits[0], ref_logits, atol=1e-5), (logits[0] - ref_logits).abs().max()


def inputs_pos_gathered(ad, inputs, keep_seq):
    """The uncompressed M-RoPE ids of the prompt (the model's own get_rope_index), gathered at keep_seq."""
    _, _, _, pos = ad._prefill_embeds(inputs)
    return pos[:, :, keep_seq.to(pos.device)]


def test_tiny_two_stage_reindex_variant_runs():
    from eval.methods import get_method
    model = _tiny()
    ad, _ = _adapter(model)
    out = ad.generate_compressed(_sample(), False, get_method("nuwa", 2 / 9, pos_policy="reindex"))
    s1, s2 = out.extra["stage_kept"]
    assert len(s1) == math.ceil(N_VIS * get_method("nuwa", 2 / 9).s1) and set(s2) <= set(s1)
    assert out.n_visual_kept == len(s2) == len(out.kept_indices) and out.extra["pos_policy"] == "reindex"
    assert ad._decoder_layers()[14].self_attn.config._attn_implementation == "sdpa"


def test_unsupported_models_and_paths_refuse_nuwa():
    from types import SimpleNamespace
    from eval.methods import get_method
    from eval.models.internvl import InternVL
    from eval.models.qwen3vl import Qwen3VL
    comp = get_method("nuwa", 1 / 9, pos_policy="gather")
    q3 = Qwen3VL.__new__(Qwen3VL)
    q3.model, q3.name = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_vl")), "qwen3-vl-8b"
    with pytest.raises(NotImplementedError, match="Qwen2.5-VL only"):
        q3.generate_compressed(_sample(), False, comp)
    pred = q3.predict(_sample(), method=comp.tag, retain=1 / 9, keep_position_ids=True, compressor=comp)
    assert pred.error and "Qwen2.5-VL only" in pred.error                    # the driver records it per row
    ivl = InternVL.__new__(InternVL)
    ivl.name = "internvl3.5-8b"
    with pytest.raises(NotImplementedError, match="Qwen2.5-VL only"):
        ivl.generate_compressed(_sample(), False, comp)
    from eval.models.qwen25vl import Qwen25VL
    q25 = Qwen25VL.__new__(Qwen25VL)
    with pytest.raises(NotImplementedError, match="two-stage"):
        q25.score_sequence(_sample(), [[[0, 0, 1, 1]]], compressor=comp)
    with pytest.raises(NotImplementedError, match="two-stage"):
        q25.generate_with_attention(_sample(), compressor=comp)
