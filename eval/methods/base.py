"""Token-compression plugin interface.

A Compressor answers one question: *given the visual tokens visible at some
stage, which of them survive?*  It never touches position ids itself; the
adapter applies the keep-set and then either

    keep_position_ids=True  -> gathers the ORIGINAL position ids of survivors
                               (GAP / IVC-Prune style),
    keep_position_ids=False -> re-indexes survivors contiguously.

Both variants are run for every method.  Which one is the OFFICIAL configuration depends on the method:
keep original ids (`<m>_kpid`) for FastV, DART, IVC-Prune, S2Prune, and for VisionZip /
CDPruner on Qwen; re-index (`<m>`) for PyramidDrop and SparseVLM v1; VisPruner / DivPrune have official LLaVA code
only (re-index there) and no official Qwen policy.

Stages
------
"input"      : changes preprocessing only (e.g. resize-down baseline); select() unused
"encoder"    : sees projected visual embeddings before the LLM (VisionZip, DivPrune, Random, Grid, oracles)
"llm_layer"  : sees hidden states + attention at LLM layer `layer` (FastV, PyramidDrop, SparseVLM)
"decode"     : add-on that re-selects during decoding (DSTP); wraps another Compressor

The context object is framework-agnostic: arrays may be numpy or torch tensors;
plugins should use `ctx.xp` for the matching array module.
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..schema import Sample
from ..models.coords import ImageMeta


@dataclass
class CompressionContext:
    stage: str
    ratio: float
    sample: Sample
    metas: List[ImageMeta]
    # visual tokens, concatenated over images, in sequence order: (N, D)
    visual: Any = None
    # per image: (start, end) span into the N visual tokens
    image_spans: List[Tuple[int, int]] = field(default_factory=list)
    # per image: (t, h, w) token grid (after any patch merging)
    grids: List[Tuple[int, int, int]] = field(default_factory=list)
    text: Any = None                     # (T, D) text embeddings/hidden states, optional
    attn_to_visual: Any = None           # (N,) attention from the last instruction token -> visual (llm_layer)
    vit_cls_attn: Any = None             # (N,) ViT [CLS]->patch attention (encoder); None if tower has no CLS
    layer: Optional[int] = None
    seed: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_visual(self) -> int:
        return sum(e - s for s, e in self.image_spans) if self.image_spans else (0 if self.visual is None else len(self.visual))

    @property
    def xp(self):
        """numpy or torch, whichever `visual` is."""
        try:
            import torch
            if isinstance(self.visual, torch.Tensor):
                return torch
        except Exception:
            pass
        import numpy as np
        return np


class Compressor(abc.ABC):
    name: str = "base"
    stage: str = "encoder"
    requires: Set[str] = set()           # subset of {"attn_to_visual", "vit_cls_attn", "text"}
    layer: Optional[int] = None          # for llm_layer methods
    per_image_quota: bool = True         # multi-image: allocate `ratio` per image (True) or globally (False)
    needs_attention: bool = False        # llm_layer methods that score tokens by attention weights (forces eager +
                                         # output_attentions); everything else runs without materialising them

    POS_POLICIES = ("reindex", "gather", "coarsen")

    def __init__(self, ratio: float, keep_position_ids: bool = False, seed: int = 0,
                 pos_policy: Optional[str] = None, **kw):
        """pos_policy: "reindex" (LLaVA-style contiguous ids), "gather" (Qwen-style original ids) or
        "coarsen" (original 2-D layout shrunk by 1/sqrt(ratio); see pruning_utils.coarsen_position_list).
        If omitted it follows keep_position_ids (True -> gather)."""
        assert 0.0 < ratio <= 1.0
        self.ratio = ratio
        self.pos_policy = pos_policy or ("gather" if keep_position_ids else "reindex")
        assert self.pos_policy in self.POS_POLICIES, self.pos_policy
        self.keep_position_ids = self.pos_policy == "gather"
        self.seed = seed
        self.kw = kw

    @property
    def tag(self) -> str:
        suffix = {"reindex": "", "gather": "_kpid", "coarsen": "_coarsen"}[self.pos_policy]
        return f"{self.name}{suffix}"

    def n_keep(self, n: int) -> int:
        # - 1e-6: the plans pass ratios as decimals (1/18 as 0.0555555556 > 1/18), and in an earlier version ceil() then kept
        # one extra token whenever N was a multiple of 18 (e.g. 1296 -> 73).  ceil itself is our rule (B: the official
        # codes round or floor their own counts); the tolerance makes the decimal plans give ceil(N r) of the fraction.
        return max(1, int(math.ceil(n * self.ratio - 1e-6)))

    # -- main entry ---------------------------------------------------------
    def select(self, ctx: CompressionContext) -> List[int]:
        """Return sorted indices (into the N concatenated visual tokens) to KEEP."""
        if self.per_image_quota and len(ctx.image_spans) > 1:
            keep: List[int] = []
            for (s, e) in ctx.image_spans:
                sub = self._select_single(ctx, s, e)
                keep.extend(sorted(int(i) for i in sub))
            return sorted(keep)
        return sorted(int(i) for i in self._select_single(ctx, 0, ctx.n_visual))

    def select_stage(self, ctx: CompressionContext, stage_idx: int) -> List[int]:
        """Multi-stage hook (llm_layer): indices into the CURRENT visual tokens to keep at pruning stage
        `stage_idx`.  Single-stage methods prune once, so this is just select()."""
        return self.select(ctx)

    @abc.abstractmethod
    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        """Select within one image span [start, end). Return absolute indices."""

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _to_numpy(a):
        try:
            import torch
            if isinstance(a, torch.Tensor):
                return a.detach().float().cpu().numpy()
        except Exception:
            pass
        import numpy as np
        return np.asarray(a)

    def check_requirements(self, ctx: CompressionContext) -> None:
        missing = [r for r in self.requires if getattr(ctx, r) is None]
        if missing:
            raise RuntimeError(f"{self.name} needs {missing} from the adapter at stage={self.stage}")


class InputStageCompressor(Compressor):
    """Changes preprocessing instead of selecting tokens (resize-down baseline, E0.4)."""
    stage = "input"

    def target_max_pixels(self, full_max_pixels: int) -> int:
        return int(full_max_pixels * self.ratio)

    def _select_single(self, ctx, start, end):  # never called
        return list(range(start, end))
