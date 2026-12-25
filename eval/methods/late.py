"""Late drop: choose the keep-set like an encoder-stage method, drop the rest only at LLM layer k.

M9 (prune-depth intervention).  M8b showed that Qwen2.5-VL reads y partly from the causal ORDER of image tokens
(reversing the row order pulls predictions ~40% towards the flipped position), and sparse encoder-stage pruning
compresses y (slope 0.56-0.64 at 1/18) while pruning at layer 16 does not (0.94).  `late<k>-<method>` keeps the
selection fixed (same tokens as the encoder-stage <method>: random uses the same seeded draw, DivPrune etc. see the
same LLM-input embeddings) and only moves the drop point to layer k, so any change is due to depth alone.
Every token takes part in layers < k, which costs k / n_layers of the uncompressed prefill.

Spec: "late4-divprune", "late2-random" (encoder-stage inner methods that need only the visual embeddings),
"late2-given-<set>" (eval/methods/given.py: a keep-set read from a file; its "blank" requests are encoder-stage only
and are refused here, since the LLM input is already fixed when layer k selects).  The P9 mechanism fields of a given
set (add / pos_src / copy_src / order / block, given.EXT_FIELDS) are encoder-stage only as well: a set whose lines
carry any of them (even empty) is refused when the late-drop is built.
"""
from __future__ import annotations

from typing import Sequence

from .base import Compressor, CompressionContext


class LateDrop(Compressor):
    stage = "llm_layer"

    def __init__(self, ratio: float, inner: Compressor, layer: int, **kw):
        super().__init__(ratio, seed=inner.seed, pos_policy=inner.pos_policy, **kw)
        if inner.stage != "encoder":
            raise ValueError(f"late-drop wraps encoder-stage methods, got {inner.name} ({inner.stage})")
        ext = sorted(getattr(inner, "ext_fields", None) or ())
        if ext:
            raise NotImplementedError(f"late-drop cannot apply the given-set fields {ext} of {inner.name} (encoder-stage "
                                      f"only): run the set without the late<k>- prefix")
        if layer < 1:
            raise ValueError("late-drop needs layer >= 1 (layer 0 is the encoder-stage method itself)")
        self.inner, self.layer = inner, layer
        self.requires = set()                  # the inner method's needs are met from the layer-0 input below
        self.needs_attention = False
        self.name = f"late{layer}-{inner.name}"
        self.always_apply = bool(getattr(inner, "always_apply", False))      # given sets: apply even at ratio 1
        if hasattr(inner, "bench_ids"):
            self.bench_ids = inner.bench_ids

    def _encoder_ctx(self, ctx: CompressionContext) -> CompressionContext:
        h0 = ctx.extra.get("visual_layer0_input")
        if h0 is None:
            raise RuntimeError("late-drop needs the LLM input embeddings (adapter extra 'visual_layer0_input')")
        return CompressionContext(stage="encoder", ratio=self.ratio, sample=ctx.sample, metas=ctx.metas, visual=h0,
                                  image_spans=ctx.image_spans, grids=ctx.grids, seed=ctx.seed)

    @staticmethod
    def _no_embedding_edits(ectx: CompressionContext) -> None:
        if ectx.extra.get("embed_blank"):
            raise NotImplementedError("late-drop cannot blank LLM-input embeddings (embed_blank is encoder-stage "
                                      "only): run the set without the late<k>- prefix")

    def select(self, ctx: CompressionContext):
        ectx = self._encoder_ctx(ctx)
        keep = self.inner.select(ectx)
        self._no_embedding_edits(ectx)
        return keep

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        ectx = self._encoder_ctx(ctx)
        keep = self.inner._select_single(ectx, start, end)
        self._no_embedding_edits(ectx)
        return keep
