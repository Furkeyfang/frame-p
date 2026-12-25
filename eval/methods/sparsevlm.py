"""SparseVLM (Zhang et al., ICML 2025), ported from the official code (default v1 mode); the earlier single-layer
simplification is kept as SparseVLMLite ("sparsevlm_lite", results before 2026-10-23).

Source: github.com/Gumpest/SparseVLMs @a9e7142 (2026-07-30; USE_VERSION unset = "1_0", the ICML method)
  llava/model/language_model/modelling_sparse_llama.py LlamaModel.forward, lines 195-320:
    raters (Sec. 3.2), once, on the LLM input: m = softmax_over_text(V T^T).mean over visual, raters = text tokens with
      m > mean(m); V = visual input embeddings, T = every token after the image
    at pruning_loc = [2, 6, 15]: layer l runs on the full current sequence, its attention (softmax, causal) averaged
      over heads, rows = raters, columns = current visual tokens, mean over raters = relevance; keep the top
      min(k_l, n_visual - 1) visual tokens; recycle: of the dropped visual tokens the top int(0.3 n_drop) + 1 by
      relevance are clustered (cluster_and_merge, DPC-kNN, int(n / 10) + 1 clusters, members averaged) and the
      cluster tokens are inserted right after the kept visual tokens; the OUTPUT of layer l is pruned, i.e. the
      tokens entering layer l + 1 (our stages 3, 7, 16, scored with layer l's own attention)
    position ids: contiguous after every stage (position_ids[:, :L']) and decoding at the cache length -- our re-index
      variant; the gather variant (our extension) gives a cluster token its centre's original id
  llava/model/language_model/score.py: kept counts (k_2, k_6, k_15) for 576 tokens by RETAIN_TOKN (the layer-averaged
    budget): 192 -> (300, 200, 110), 128 -> (303, 110, 36), 96 -> (238, 48, 26), 64 -> (66, 30, 17)
  llava/model/language_model/utils.py cluster_and_merge, lines 179-238: transcribed in cluster_and_merge() below
Qwen2.5-VL: the same absolute layers; counts scaled per image as round(N * k / 576); RETAIN_TOKN = ratio * 576, so
  only the four official budgets exist (ratios 1/3, 2/9, 1/6, 1/9); others raise.  The official noise that breaks
  density ties (torch.rand * 1e-6) is drawn from a generator seeded per stage, so reruns select identically.
  Several images: per image, raters = text after the last image.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .base import Compressor, CompressionContext

PRUNING_LOC = [2, 6, 15]
SPARSE_TOKEN_DICT = {192: [300, 200, 110], 128: [303, 110, 36], 96: [238, 48, 26], 64: [66, 30, 17]}


def official_budget(ratio: float) -> int:
    for b in SPARSE_TOKEN_DICT:
        if abs(ratio * 576 - b) < 0.5:
            return b
    raise ValueError(f"SparseVLM has official schedules for RETAIN_TOKN in {sorted(SPARSE_TOKEN_DICT)} "
                     f"(ratio x 576); ratio {ratio:.4f} has none")


def select_raters(v_t, t_t):
    """Official rater selection (modelling_sparse_llama.py lines 197-204), one sample: v_t (Nv, D), t_t (Nt, D).
    Returns indices into t_t."""
    import torch
    m_v_t = v_t @ t_t.transpose(0, 1)
    m_v_t = m_v_t.softmax(1).mean(0)
    return torch.where(m_v_t > m_v_t.mean())[0]


def cluster_and_merge(x, cluster_num: int, generator=None):
    """utils.py cluster_and_merge for one sample: x (N, C).  Returns (merged (cluster_num, C), centre indices,
    assignment of every token to a cluster)."""
    import torch
    x = x[None]
    B, N, C = x.shape
    x1 = x[:, :, None, :]
    x2 = x[:, None, :, :]
    distance = (x1 - x2).norm(dim=-1, p=2)
    dist_matrix = distance / (C ** 0.5)
    dist_nearest, index_nearest = torch.topk(dist_matrix, k=cluster_num, dim=-1, largest=False)
    density = (-(dist_nearest ** 2).mean(dim=-1)).exp()
    density = density + torch.rand(density.shape, generator=generator, dtype=density.dtype).to(density.device) * 1e-6
    mask = density[:, None, :] > density[:, :, None]
    mask = mask.type(x.dtype)
    dist_max = dist_matrix.flatten(1).max(dim=-1)[0][:, None, None]
    dist, index_parent = (dist_matrix * mask + dist_max * (1 - mask)).min(dim=-1)
    score = dist * density
    _, index_down = torch.topk(score, k=cluster_num, dim=-1)
    dist_matrix = dist_matrix[torch.arange(B)[:, None], index_down]          # index_points
    idx_cluster = dist_matrix.argmin(dim=1)
    idx_batch = torch.arange(B, device=x.device)[:, None].expand(B, cluster_num)
    idx_tmp = torch.arange(cluster_num, device=x.device)[None, :].expand(B, cluster_num)
    idx_cluster[idx_batch.reshape(-1), index_down.reshape(-1)] = idx_tmp.reshape(-1)
    token_weight = x.new_ones(B, N, 1)
    idx = idx_cluster + torch.arange(B, device=x.device)[:, None] * cluster_num
    all_weight = token_weight.new_zeros(B * cluster_num, 1)
    all_weight.index_add_(dim=0, index=idx.reshape(B * N), source=token_weight.reshape(B * N, 1))
    all_weight = all_weight + 1e-6
    norm_weight = token_weight / all_weight[idx]
    x_merged = x.new_zeros(B * cluster_num, C)
    source = x * norm_weight
    x_merged.index_add_(dim=0, index=idx.reshape(B * N), source=source.reshape(B * N, C).type(x.dtype))
    return x_merged.reshape(cluster_num, C), index_down[0], idx_cluster[0]


class SparseVLM(Compressor):
    name = "sparsevlm"
    stage = "llm_layer"
    needs_attention = False
    needs_prev_layer_attention = True             # rater rows of layer l's own attention (adapter hooks)
    needs_layer0_text = True

    def __init__(self, ratio: float, **kw):
        super().__init__(ratio, **kw)
        self.budget = official_budget(ratio)
        self.counts = SPARSE_TOKEN_DICT[self.budget]
        self.layer = None
        self.ratio_list = [1.0] + self._nominal_fractions()

    def stages_for(self, n_layers: int):
        return [l + 1 for l in PRUNING_LOC]

    def _nominal_fractions(self) -> List[float]:
        """Visual tokens alive after each stage on the official 576-token input, recycled tokens included (FLOPs)."""
        n, out = 576, []
        for k in self.counts:
            keep = min(k, n - 1)
            n_merge = int((n - keep) * 0.3) + 1
            n = keep + int(n_merge / 10) + 1
            out.append(n / 576)
        return out

    def check_requirements(self, ctx: CompressionContext) -> None:
        if ctx.extra.get("prev_layer_attention_rows") is None or ctx.extra.get("layer0_text_after_image") is None:
            raise RuntimeError("sparsevlm needs layer l's attention rows and the layer-0 text inputs (adapter hooks)")

    def select_stage(self, ctx: CompressionContext, stage_idx: int) -> List[int]:
        import torch
        if stage_idx == 0 or not hasattr(self, "_raters"):
            t_t, t_pos = ctx.extra["layer0_text_after_image"]          # (Nt, D), original sequence positions
            self._raters = t_pos[select_raters(ctx.extra["visual_layer0_input_all"], t_t)]
        shift = ctx.extra["seq_len_full"] - ctx.extra["seq_len"]      # every removed / added token precedes the text
        rows = self._raters - shift
        attn = ctx.extra["prev_layer_attention_rows"](rows)         # (n_raters, L_cur), heads averaged
        vis = ctx.extra["seq_vis_pos"]
        relation_all = attn[:, vis].mean(0)                          # relevance of every current visual token
        n_full_img = ctx.extra["n_visual_full_per_image"]
        gen = torch.Generator().manual_seed(int(self.seed) * 1000 + stage_idx)
        keep: List[int] = []
        merges = []
        for img, (s, e) in enumerate(ctx.image_spans or [(0, ctx.n_visual)]):
            n_cur = e - s
            if n_cur == 0:
                continue
            k = int(round(n_full_img[img] * self.counts[stage_idx] / 576))
            rel = relation_all[s:e]
            top = torch.topk(rel, max(1, min(k, n_cur - 1))).indices
            kept_mask = torch.zeros(n_cur, dtype=torch.bool, device=rel.device)
            kept_mask[top] = True
            keep += [s + int(i) for i in torch.nonzero(kept_mask).squeeze(-1).tolist()]
            dropped = torch.nonzero(~kept_mask).squeeze(-1)
            if dropped.numel() == 0:
                continue
            n_stage2 = int(dropped.numel() * 0.3) + 1
            stage2 = dropped[rel[dropped].topk(n_stage2).indices]                   # top 30% by relevance
            cluster_num = int(stage2.numel() / 10) + 1
            if cluster_num == 0:
                cluster_num = stage2.numel()
            merged, centres, assign = cluster_and_merge(ctx.visual[s:e][stage2], cluster_num, gen)
            for c in range(cluster_num):
                members = [s + int(i) for i in stage2[assign == c].tolist()]
                merges.append((img, members, s + int(stage2[centres[c]]), merged[c]))
        ctx.extra["merge_tokens"] = merges
        return sorted(keep)

    def select(self, ctx: CompressionContext) -> List[int]:
        return self.select_stage(ctx, 0)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        raise RuntimeError("SparseVLM selects in select_stage()")


class SparseVLMLite(Compressor):
    """Pre-2026-10-23 simplification: single pruning layer, raters = the instruction tokens with the largest
    attention mass, no recycling.  Requires ctx.extra["attn_text_to_visual"] (T x N, eager attention at layer k-1)."""
    name = "sparsevlm_lite"
    stage = "llm_layer"
    needs_attention = True

    def __init__(self, ratio: float, layer: int = 2, rater_frac: float = 0.5, **kw):
        super().__init__(ratio, **kw)
        self.layer = layer
        self.rater_frac = rater_frac

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        A = ctx.extra.get("attn_text_to_visual")
        if A is None:
            raise RuntimeError("sparsevlm needs ctx.extra['attn_text_to_visual'] (eager attention)")
        A = self._to_numpy(A)[:, start:end]                 # (T, n)
        mass = A.sum(1)
        n_r = max(1, int(round(len(mass) * self.rater_frac)))
        raters = np.argsort(-mass)[:n_r]
        score = A[raters].mean(0)
        k = self.n_keep(end - start)
        top = np.argpartition(-score, k - 1)[:k]
        return (np.sort(top) + start).tolist()
