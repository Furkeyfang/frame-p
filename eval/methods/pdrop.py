"""PyramidDrop (Xing et al., CVPR 2025), ported from the official code.

Source: github.com/Cooperx521/PyramidDrop @6444f30 (2025-03-06)
  llava/model/modeling_llama_pdrop.py   pdrop_forward (lines 1220-1268), pdrop_rank_drop (1291-1449)
  llava/eval/model_vqa_loader.py         layer_list / image_token_ratio_list parsing, ratio list gets 1.0 prepended
  scripts/v1_5/pdrop_eval/*.sh           --layer_list '[8,16,24]' --image_token_ratio_list "[0.5,0.25,0.125]"

Official algorithm (unchanged here):
  * the LLM is split into S = 4 equal stages; after the last layer of stage s the image tokens are ranked and only
    int(N_image * lambda^(s+1)) of the ORIGINAL image-token count are kept (image_token_ratio_list = [1, l, l^2, l^3])
  * ranking: with the input_layernorm, q_proj, k_proj and rotary embedding of the FIRST layer of the next stage
    (rank_layer), the query of the last instruction token attends to all tokens (causal mask, softmax in float32);
    heads averaged; image-token columns; top-k; survivors keep their order
  * only the prefill is pruned; position ids are renumbered after each drop and decoding positions are shifted by
    the dropped count (re-index policy; the adapter also runs the keep-original-ids policy, see _install_layer_hooks)
Ported (model-interface only):
  * stage boundaries for other depths follow the paper's rule "divide the LLM into four equal parts":
    28 layers (Qwen2.5-VL-7B) -> [7, 14, 21]; 36 (Qwen3-VL-8B, InternVL3.5-8B) -> [9, 18, 27]; 32 -> [8, 16, 24]
  * scoring uses the model's own attention module (GQA key repeat, Qwen3 q/k norms, M-RoPE) via
    adapter._self_layer_attention_row instead of re-typing LLaMA's projections
  * multi-image: the per-stage budget is applied per image with that image's original token count
Budget: the official default is lambda = 0.5.  In this harness the `ratio` of a cell is the fraction of image tokens
kept in the LAST stage, so lambda = ratio^(1/3): ratio 1/8 is exactly the official setting (0.5), and the grid
1/3, 2/9, 1/9, 1/18 corresponds to lambda = 0.69, 0.61, 0.48, 0.38 (the paper ablates 0.4-0.6).  Compare PyramidDrop by
FLOPs (analysis.flops_view), not by `ratio`, since earlier stages keep more tokens.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .base import Compressor, CompressionContext


class PyramidDrop(Compressor):
    name = "pdrop"
    stage = "llm_layer"
    score_source = "self_layer"     # rank with the next layer's own q / k (pdrop_rank_drop)
    needs_attention = False
    n_stages = 4

    def __init__(self, ratio: float, lam: float = None, **kw):
        super().__init__(ratio, **kw)
        self.lam = float(lam) if lam is not None else float(ratio) ** (1.0 / (self.n_stages - 1))
        self.ratio_list = [self.lam ** s for s in range(self.n_stages)]     # [1, l, l^2, l^3]
        if lam is None:
            # exact last stage: float lambda^3 is 0.333...26 for ratio 1/3, so int(N lambda^3) kept N r - 1 whenever N r
            # was an integer (fixed 2026-10-30; the official list [1, .5, .25, .125] has no such error)
            self.ratio_list[-1] = float(ratio)
        self.layer = None

    def stages_for(self, n_layers: int) -> List[int]:
        step = n_layers // self.n_stages
        return [step * s for s in range(1, self.n_stages)]

    def select_stage(self, ctx: CompressionContext, stage_idx: int) -> List[int]:
        # official pdrop_rank_drop (1397-1405): the head mean stays in the attention dtype (bf16) and the survivors are
        # torch.topk of it.  Before 2026-10-30 the mean was taken in float32 and ranked with a stable argsort, which
        # breaks the many bf16 ties at the boundary differently.
        import torch
        a = ctx.attn_to_visual
        a = a if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a))
        keep: List[int] = []
        full = ctx.extra.get("full_spans") or [(0, ctx.extra.get("n_visual_full", ctx.n_visual))]
        for (s, e), (fs, fe) in zip(ctx.image_spans, full):
            n_orig = fe - fs
            # official int() of the original count (+1e-6: decimal ratios such as 0.1111111111 must not lose a token)
            k = max(1, min(e - s, int(n_orig * self.ratio_list[stage_idx + 1] + 1e-6)))
            top = torch.topk(a[s:e], k).indices.tolist()
            keep.extend(sorted(int(i) + s for i in top))
        return keep

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        raise RuntimeError("PyramidDrop prunes in stages; the adapter calls select_stage()")
