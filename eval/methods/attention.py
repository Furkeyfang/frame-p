"""Attention-score pruning inside the LLM (FastV, PyramidDrop, SparseVLM-lite).

These need `attn_to_visual` from the adapter: mean-over-heads attention from the last
instruction token to each visual token at layer `layer-1`.  The adapter must run with
eager attention for that layer.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import Compressor, CompressionContext


class FastV(Compressor):
    """Chen et al. 2024: at layer K (default 2) keep the top-R visual tokens by text->visual attention.

    Checked against github.com/pkunlp-icler/FastV @d165972 (src/transformers/.../llama/modeling_llama.py lines
    729-761, inplace token drop; src/FastV/lmms-eval/fastv_kvcache.py lines 118-135, KV-cache version): attention
    of layer K-1, mean over heads, row of the LAST prompt token, image columns, torch topk; survivors keep their
    original position ids (position_ids = keep_indexs) -- our gather variant.  K = 2 (paper; the KV-cache script
    hard-codes K = 3, ratio 0.5).  The adapter supplies exactly that row as ctx.attn_to_visual (eager attention)."""
    name = "fastv"
    stage = "llm_layer"
    requires = {"attn_to_visual"}
    needs_attention = True

    def __init__(self, ratio: float, layer: int = 2, **kw):
        super().__init__(ratio, **kw)
        self.layer = layer

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        k = self.n_keep(end - start)
        a = ctx.attn_to_visual
        if hasattr(a, "topk"):                   # torch, in the attention's own dtype: official tie-breaking
            return sorted(int(i) + start for i in a[start:end].topk(k).indices.tolist())
        a = self._to_numpy(a)[start:end]
        top = np.argpartition(-a, k - 1)[:k]
        return (np.sort(top) + start).tolist()


class FastVRows(FastV):
    """FastV with the same criterion and selection, scored without eager attention (added 2026-10-24).

    Official FastV reads ONE row of layer K-1's attention map: the last prompt token's row, heads averaged, image
    columns.  The eager path ("fastv") gets it by running the model with eager attention, which materialises a
    (heads x L x L) map in every layer (at L = 3347, 32 heads: 0.68 GiB bf16, its fp32 softmax 1.34 GiB); on the Qwen
    adapters it also sets output_attentions, which keeps every layer's map.  InternVL's FastV path never requested
    output_attentions and its LLM is eager anyway (remote code, no flash-attn), so there fastv_rows saves memory only
    together with --attn-impl sdpa.  Here the adapter recomputes just that row from layer K-1's own input with the
    layer's own input_layernorm / q / k (q / k norms for Qwen3), RoPE (M-RoPE or 1-D), GQA key repeat, scaling,
    causal-mask row and softmax(float32) -> attention dtype, i.e. the eager_attention_forward arithmetic restricted to
    that query row (Qwen25VL._layer_query_attention_rows), so the model can run with sdpa and no attention maps.
    Same row, same layer, same head average and torch.topk as FastV; tests/test_fastv_rows.py checks scores and
    keep-sets against the eager path on tiny Qwen2.5-VL / Qwen3-VL / InternVL-like (Qwen3 LLM, 1-D RoPE) models.
    On the same attention implementation the row is the eager one bit for bit (real InternVL3.5-8B, bf16, CPU: max
    |d score| = 0, same keep-sets and decodes); with sdpa in the layers before K-1 the hidden states differ by bf16
    rounding, so near-ties can flip (369 / 370 kept tokens shared; tiny models in bf16: keep-sets / decodes differ
    in a few % of cases, and on Qwen the later layers' sdpa alone changes some decodes).  The bit-exactness above is
    a CPU check; on GPU the one-row q.k^T may use another GEMM kernel than the full map, so a bf16 top-k boundary tie
    can still flip.  scripts/chain_slurm4.sh runs it on each model's default attention (Qwen sdpa, InternVL eager),
    so Qwen fastv_rows cells are not bit-reproductions of the eager Qwen fastv cells ("fastv_rows:--attn-impl eager"
    is the opt-in for that).
    A separate method name (tags fastv_rows / fastv_rows_kpid) keeps its predictions apart from the eager cells."""
    name = "fastv_rows"
    needs_attention = False
    needs_prev_layer_query_rows = True       # adapter: capture layer K-1's input, recompute the query row


class PyramidDrop(Compressor):
    """Xing et al. 2025: progressive dropping at several layers with a ratio schedule.

    The harness currently supports a single pruning layer per forward; multi-stage
    schedules need the adapter to register one hook per stage.  We expose the schedule
    here and let the adapter iterate `stages`.  TODO(E0.2): multi-stage hooks in Qwen25VL.
    """
    name = "pdrop"
    stage = "llm_layer"
    requires = {"attn_to_visual"}
    needs_attention = True

    def __init__(self, ratio: float, layers: Sequence[int] = (8, 16, 24), lam: float = 0.5, **kw):
        super().__init__(ratio, **kw)
        self.stages = list(layers)
        self.lam = lam
        self.layer = self.stages[0]
        # per-stage keep fractions so the final ratio matches `ratio`
        n = len(self.stages)
        per = ratio ** (1.0 / n)
        self.stage_ratios = [per] * n

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        a = self._to_numpy(ctx.attn_to_visual)[start:end]
        if ctx.layer in self.stages:
            r = self.stage_ratios[self.stages.index(ctx.layer)]
        else:  # adapter only supports one pruning point: collapse the schedule to the final ratio
            r = self.ratio
        k = max(1, int(np.ceil((end - start) * r)))
        top = np.argpartition(-a, k - 1)[:k]
        return (np.sort(top) + start).tolist()
