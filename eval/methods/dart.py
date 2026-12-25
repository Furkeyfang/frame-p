"""DART (Wen et al., 2025: "Stop Looking for Important Tokens ... Duplication Matters More"), ported from the official
Qwen2.5-VL code.

Source: github.com/ZichenWen1/DART @0c88867 (2025-10-12)
  Qwen2_5-VL/Qwen2_5VL_DART/modeling_qwen2_5_vl_self.py
    decoder loop, lines 1458-1509: prune before layer K, survivors keep their original M-RoPE ids
    get_retained_image_token, lines 1553-1597: the selection, transcribed below without change
  Qwen2_5-VL/eval_scripts/lmms_eval.sh: pruned_layer K = 2, pivot_image_token = 4, pivot_text_token = 4,
    reduction_ratio given per run (README example 0.778); image span = first image token .. vision end token
Inputs (from the adapter, Qwen25VL._install_layer_hooks with needs_prev_layer_keys):
  last_layer_state = final RMSNorm(output of layer K-1)       -> ctx.extra["final_norm"](ctx.extra["seq_hidden"])
  key states of layer K-1 after RoPE, KV heads flattened     -> ctx.extra["prev_layer_keys"]
Budget: reduction_ratio = 1 - ratio; TOKEN_TOPK = int(N * ratio / (4 + 4)) duplicates-least tokens per pivot, plus the
4 image pivots (official count, so the kept number is 4 + 8 * TOKEN_TOPK, within 8 of N * ratio).
`max_num_trunction` is passed to the config by the official wrapper but never read by the Qwen selection.
"""
from __future__ import annotations

from typing import List, Sequence

from .base import Compressor, CompressionContext


def dart_retained(last_layer_state, keys, image_token_start_index: int, image_token_length: int,
                  reduction_ratio: float, pivot_image_token: int = 4, pivot_text_token: int = 4) -> List[int]:
    """get_retained_image_token of the official code; last_layer_state (L, D), keys (L, d).  Returns sequence indices."""
    import torch
    # + 1e-9 only guards the float round trip retain -> 1 - retain -> 1 - (1 - retain), e.g. 24 * (1/3) / 8 -> 0.99..
    TOKEN_TOPK = int(image_token_length * (1 - reduction_ratio) / (pivot_image_token + pivot_text_token) + 1e-9)
    k_states_image_token = keys[image_token_start_index:image_token_start_index + image_token_length, :]
    k_states_query_token = keys[image_token_start_index + image_token_length:, :]
    k_states_image_token_L1_norm = torch.norm(k_states_image_token, p=1, dim=-1)
    k_states_query_token_L1_norm = torch.norm(k_states_query_token, p=1, dim=-1)
    image_indices = (k_states_image_token_L1_norm.topk(pivot_image_token).indices + image_token_start_index).tolist()
    query_indices = (k_states_query_token_L1_norm.topk(min(pivot_text_token, k_states_query_token.shape[0])).indices
                     + image_token_start_index + image_token_length).tolist()
    indices_set = set(image_indices + query_indices)
    valid_indices = set(range(image_token_start_index, image_token_start_index + image_token_length)) - set(image_indices)
    valid_indices_list = list(valid_indices)
    for item in list(indices_set):
        valid_vectors = last_layer_state[valid_indices_list, :]
        cos_sim = -torch.nn.functional.cosine_similarity(last_layer_state[item, :], valid_vectors, dim=-1)
        top_k_indices = cos_sim.topk(min(TOKEN_TOPK, len(valid_indices_list))).indices
        top_k_real_indices = [valid_indices_list[i] for i in top_k_indices]
        indices_set.update(top_k_real_indices)
        valid_indices.difference_update(top_k_real_indices)
        valid_indices_list = list(valid_indices)
    indices_set.difference_update(query_indices)
    return sorted(indices_set)


class DART(Compressor):
    name = "dart"
    stage = "llm_layer"
    needs_attention = False
    needs_prev_layer_keys = True
    pivot_image_token = 4
    pivot_text_token = 4

    def __init__(self, ratio: float, layer: int = 2, **kw):
        super().__init__(ratio, **kw)
        self.layer = layer

    def check_requirements(self, ctx: CompressionContext) -> None:
        if ctx.extra.get("prev_layer_keys") is None:
            raise RuntimeError("dart needs layer K-1 key states (adapter: needs_prev_layer_keys)")

    def select_stage(self, ctx: CompressionContext, stage_idx: int) -> List[int]:
        import torch
        # the prompt only: the official code selects during prefill, so answer tokens appended for teacher-forced
        # scoring must not become text pivots
        q = int(ctx.extra["seq_query_pos"]) + 1
        h = ctx.extra["final_norm"](ctx.extra["seq_hidden"][:q].unsqueeze(0))[0]
        keys = ctx.extra["prev_layer_keys"][:q]
        vis = ctx.extra["seq_vis_pos"]
        keep: List[int] = []
        for (s, e) in (ctx.image_spans or [(0, ctx.n_visual)]):  # one image in the official code; per image here
            start, length = int(vis[s]), e - s
            assert int(vis[e - 1]) == start + length - 1, "DART expects a contiguous image span"
            seq_idx = dart_retained(h, keys, start, length, 1 - self.ratio, self.pivot_image_token, self.pivot_text_token)
            keep += [s + (i - start) for i in seq_idx]
        return sorted(keep)

    def select(self, ctx: CompressionContext) -> List[int]:
        return self.select_stage(ctx, 0)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        raise RuntimeError("DART selects in select_stage()")
