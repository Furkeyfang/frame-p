"""InternVL ports that can be checked without the remote-code model: IVC-Prune's official InternVL2.5 selection
(tiles + thumbnail) against its transcription, and the tile-aware context the adapter hands to the selection."""
import pytest

torch = pytest.importorskip("torch")


def _official_map_thumbnail(thumbnail_token_indices, target_aspect_ratio):
    """IVC-Prune @03afd9c transformers/.../internvl/modeling_internlm2.py lines 924-990, transcribed."""
    tokens_per_side = 16
    token_indices = torch.tensor(thumbnail_token_indices, dtype=torch.long) if not isinstance(
        thumbnail_token_indices, torch.Tensor) else thumbnail_token_indices
    device = token_indices.device
    scale_x, scale_y = target_aspect_ratio
    thumb_rows = token_indices // tokens_per_side
    thumb_cols = token_indices % tokens_per_side
    dy = torch.arange(scale_y, device=device)
    dx = torch.arange(scale_x, device=device)
    dy_grid, dx_grid = torch.meshgrid(dy, dx, indexing='ij')
    dy_flat = dy_grid.flatten()
    dx_flat = dx_grid.flatten()
    thumb_rows_exp = thumb_rows.unsqueeze(1)
    thumb_cols_exp = thumb_cols.unsqueeze(1)
    dy_exp = dy_flat.unsqueeze(0)
    dx_exp = dx_flat.unsqueeze(0)
    expanded_rows = thumb_rows_exp * scale_y + dy_exp
    expanded_cols = thumb_cols_exp * scale_x + dx_exp
    block_rows = expanded_rows // tokens_per_side
    block_cols = expanded_cols // tokens_per_side
    valid_mask = (block_rows < target_aspect_ratio[1]) & (block_cols < target_aspect_ratio[0])
    valid_expanded_rows = expanded_rows[valid_mask]
    valid_expanded_cols = expanded_cols[valid_mask]
    valid_block_rows = block_rows[valid_mask]
    valid_block_cols = block_cols[valid_mask]
    block_ids = valid_block_rows * target_aspect_ratio[0] + valid_block_cols
    local_rows = valid_expanded_rows % tokens_per_side
    local_cols = valid_expanded_cols % tokens_per_side
    tokens_in_block = local_rows * tokens_per_side + local_cols
    token_positions = tokens_in_block + block_ids * 256
    return token_positions


def _official_tiled_reference(value_states_kv, pe_cos, pe_sin, IVCP_image_token_start_index, IVCP_image_token_length,
                              seq_length_with_past, aspect_ratio):
    """modeling_internlm2.py lines 1475-1490 (value weights of compute_attention_weights, on the KV heads) and
    lines 1281-1384 (selection, 50% target, 10% IVC per block), transcribed; value_states_kv (1, kv_heads, L, d)."""
    import math
    from torch import nn
    device = value_states_kv.device
    value_weights = torch.matmul(value_states_kv, value_states_kv.transpose(2, 3)) / math.sqrt(value_states_kv.shape[-1])
    value_weights = nn.functional.softmax(value_weights, dim=-1, dtype=torch.float32).to(value_states_kv.dtype)
    value_similarity = value_weights
    value_similarity_avg = torch.mean(value_similarity, dim=1)[0]
    value_attn_all_question = torch.mean(
        value_similarity_avg[IVCP_image_token_start_index + IVCP_image_token_length + 2:], dim=0)
    value_attn_all_question_tok_image = value_attn_all_question[
        IVCP_image_token_start_index + IVCP_image_token_length - 256:
        IVCP_image_token_start_index + IVCP_image_token_length]
    image_tail_start = IVCP_image_token_start_index + IVCP_image_token_length - 256
    top_attention_rank_index = value_attn_all_question_tok_image.topk(max(1, round(256 * 0.01))).indices + image_tail_start
    new_dim = torch.cat((top_attention_rank_index,
                         torch.arange(IVCP_image_token_start_index + IVCP_image_token_length + 2, seq_length_with_past,
                                      device=device)))
    value_related_attention = torch.mean(value_similarity_avg[new_dim], dim=0)
    value_related_attention_tok_image = value_related_attention[
        IVCP_image_token_start_index + IVCP_image_token_length - 256:
        IVCP_image_token_start_index + IVCP_image_token_length]
    all_value_scores_indices = (value_related_attention_tok_image.topk(value_related_attention_tok_image.shape[0]).indices
                                + image_tail_start)
    cos_mean = pe_cos[IVCP_image_token_start_index:IVCP_image_token_start_index + IVCP_image_token_length].mean(dim=-1)
    sin_mean = pe_sin[IVCP_image_token_start_index:IVCP_image_token_start_index + IVCP_image_token_length].mean(dim=-1)
    n_blocks = IVCP_image_token_length // 256
    cos_mean_segments = cos_mean.view(n_blocks, 256)
    sin_mean_segments = sin_mean.view(n_blocks, 256)
    _, cos_top_indices = torch.topk(cos_mean_segments, k=max(1, round(256 * 0.1)), dim=-1)
    _, sin_top_indices = torch.topk(sin_mean_segments, k=max(1, round(256 * 0.1)), dim=-1)
    for i in range(0, n_blocks):
        cos_top_indices[i] = cos_top_indices[i] + i * 256 + IVCP_image_token_start_index
        sin_top_indices[i] = sin_top_indices[i] + i * 256 + IVCP_image_token_start_index
    cos_top_indices = cos_top_indices.view(-1)
    sin_top_indices = sin_top_indices.view(-1)
    thumbnail_cos_indices = cos_top_indices[cos_top_indices >= image_tail_start]
    thumbnail_sin_indices = sin_top_indices[sin_top_indices >= image_tail_start]
    thumbnail_cos_sin_unique = torch.unique(torch.cat([thumbnail_cos_indices, thumbnail_sin_indices]), sorted=True)
    thumbnail_target = max(1, round(256 * 0.5))
    remaining_thumb = max(0, thumbnail_target - thumbnail_cos_sin_unique.numel())
    if remaining_thumb > 0:
        thumb_mask = ~torch.isin(all_value_scores_indices, thumbnail_cos_sin_unique)
        top_value_related_attention_abs = all_value_scores_indices[thumb_mask][:remaining_thumb]
    else:
        top_value_related_attention_abs = torch.empty(0, device=device, dtype=torch.long)
    top_value_related_attention = top_value_related_attention_abs - image_tail_start
    if IVCP_image_token_length != 256:
        block_foreground = _official_map_thumbnail(top_value_related_attention, aspect_ratio).to(device=device, dtype=torch.long)
        block_foreground = block_foreground + IVCP_image_token_start_index
    else:
        block_foreground = torch.empty(0, device=device, dtype=torch.long)
    selected_thumbnail_indices = torch.unique(torch.cat([thumbnail_cos_sin_unique, top_value_related_attention_abs]), sorted=True)
    sub_block_cos = cos_top_indices[cos_top_indices < image_tail_start]
    sub_block_sin = sin_top_indices[sin_top_indices < image_tail_start]
    priority_indices = torch.cat((selected_thumbnail_indices, sub_block_cos, sub_block_sin, block_foreground,
                                  top_attention_rank_index))
    priority_indices_unique = torch.unique(priority_indices, sorted=True)
    target_image_token_count = max(1, round(IVCP_image_token_length * 0.5))
    remaining_count = target_image_token_count - priority_indices_unique.numel()
    if remaining_count > 0:
        mask = ~torch.isin(all_value_scores_indices, priority_indices_unique)
        additional_indices = all_value_scores_indices[mask][:remaining_count]
        selected_image_indices = torch.cat((priority_indices_unique, additional_indices))
    else:
        selected_image_indices = priority_indices_unique[:target_image_token_count]
    return sorted(torch.unique(selected_image_indices, sorted=True).tolist())


@pytest.mark.parametrize("cols,rows", [(1, 1), (2, 1), (2, 2), (3, 2)])
def test_ivcp_tiled_matches_official_internvl_code(cols, rows):
    from eval.methods.ivcprune import ivcp_select_tiled
    n_tiles = cols * rows + (1 if cols * rows > 1 else 0)
    start, n_text, kv, groups, d = 7, 23, 2, 3, 16
    n = n_tiles * 256
    L = start + n + 2 + n_text
    g = torch.Generator().manual_seed(cols * 10 + rows)
    v_kv = torch.randn(1, kv, L, d, generator=g)
    pos = torch.arange(L).float()
    freqs = pos[:, None] * torch.rand(d // 2, generator=g)
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = emb.cos(), emb.sin()                                       # (L, hd): 1-D RoPE
    ref = _official_tiled_reference(v_kv, cos, sin, start, n, L, (cols, rows))
    mine = ivcp_select_tiled(v_kv.repeat_interleave(groups, dim=1), cos[None], sin[None], start, n,
                             torch.arange(start + n + 2, L), round(n * 0.5), (cols, rows), round(256 * 0.1), 128)
    assert mine == ref


def test_ivcprune_internvl_layer_is_half_depth():
    from eval.methods import get_method
    m = get_method("ivcprune", 0.5)
    assert m.layer_for(36, "internvl") == 18 and m.layer_for(28, "qwen2.5-vl") == 16 and m.layer_for(36) == 22
