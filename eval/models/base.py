"""Base class for VLM adapters.

An adapter owns three things:
  1. prompt construction in the model's *official* grounding format (we do not force
     a single template across families; audit item A9),
  2. preprocessing + ImageMeta (so boxes can be mapped back to original pixels),
  3. the compression entry points: where a Compressor can see the visual tokens and
     return a keep-set, and how position ids are handled afterwards.

Only `generate_baseline` is mandatory for a new adapter.  `generate_compressed`
raises NotImplementedError until the family's hooks are wired (Qwen2.5-VL first).
"""
from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ..schema import Sample, Prediction
from .coords import CoordSpace, ImageMeta, parse_boxes, says_no_target, to_original


@dataclass
class GenOutput:
    text: str
    metas: List[ImageMeta]
    n_visual_full: Optional[int] = None
    n_visual_kept: Optional[int] = None
    kept_indices: Optional[List[int]] = None
    ttft_s: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoreResult:
    """Teacher-forced log-likelihood of one candidate answer (M3 / M4).

    tokens: (token_string, logprob) for every target token, so digit-level analysis
    (which coordinate / which digit degrades first) is possible downstream."""
    total_logprob: float
    n_tokens: int
    tokens: List[Any] = field(default_factory=list)
    target_text: str = ""
    n_visual_kept: Optional[int] = None


class BaseVLM(abc.ABC):
    name: str = "base"
    coord_space: CoordSpace = CoordSpace.ABS_ORIGINAL
    supports_multi_image: bool = False
    supports_multi_box: bool = True

    def __init__(self, model_path: str, device: str = "cuda", dtype: str = "bfloat16",
                 max_new_tokens: int = 128, attn_impl: Optional[str] = None, **kw):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.attn_impl = attn_impl
        self.model = None
        self.processor = None

    # ------------------------------------------------------------------ lifecycle
    @abc.abstractmethod
    def load(self) -> None: ...

    # ------------------------------------------------------------------ prompts
    @abc.abstractmethod
    def build_messages(self, sample: Sample, multi_box: bool) -> List[Dict[str, Any]]:
        """Chat-template messages in the family's official grounding format."""

    # ------------------------------------------------------------------ inference
    @abc.abstractmethod
    def generate_baseline(self, sample: Sample, multi_box: bool) -> GenOutput: ...

    def generate_compressed(self, sample: Sample, multi_box: bool, compressor) -> GenOutput:
        raise NotImplementedError(f"{self.name}: compression hooks not wired yet")

    def score_sequence(self, sample: Sample, candidates: Sequence[Sequence[Sequence[float]]],
                       compressor=None, multi_box: bool = False) -> List["ScoreResult"]:
        """log p(answer(candidate boxes) | image, prompt) under teacher forcing, one per candidate.
        Boxes are given in ORIGINAL pixels; the adapter renders them in its own output format.
        No generation involved, so this is cheap and decoding-independent (M3 / M4)."""
        raise NotImplementedError(f"{self.name}: score_sequence not implemented")

    # ------------------------------------------------------------------ parsing
    def parse(self, text: str, metas: Sequence[ImageMeta], max_boxes: Optional[int]) -> List[List[float]]:
        raw = parse_boxes(text, max_boxes=max_boxes)
        # single-image: all boxes map to image 0; multi-image adapters override `assign_image`
        out = []
        for b in raw:
            img_idx = self.assign_image(b, text, metas)
            out.append(to_original(b, self.coord_space, metas[img_idx]))
        return out

    def assign_image(self, box, text: str, metas: Sequence[ImageMeta]) -> int:
        return 0

    # ------------------------------------------------------------------ driver entry
    def predict(self, sample: Sample, method: str, retain: float, keep_position_ids: bool,
                compressor=None, multi_box: Optional[bool] = None) -> Prediction:
        if multi_box is None:
            multi_box = (sample.n_targets or len(sample.answers)) != 1 or sample.is_no_target
        t0 = time.perf_counter()
        self._t_first = None          # 11-08: set by the first-logit timer when GRIP_TTFT=1 (qwen25vl._decode)
        try:
            # given keep-sets (eval/methods/given.py) are applied even at nominal ratio 1 (loro / blank sets)
            if compressor is None or (retain >= 1.0 and not getattr(compressor, "always_apply", False)):
                out = self.generate_baseline(sample, multi_box)
            else:
                out = self.generate_compressed(sample, multi_box, compressor)
            latency = time.perf_counter() - t0
            ttft = out.ttft_s
            if ttft is None and getattr(self, "_t_first", None) is not None:
                ttft = self._t_first - t0          # preprocessing + vision tower + prefill, up to the first logits
            boxes = self.parse(out.text, out.metas, max_boxes=None if multi_box else 1)
            format_ok = bool(boxes) or (sample.is_no_target and says_no_target(out.text))
            return Prediction(
                bench_id=sample.bench_id, model=self.name, method=method, retain=retain,
                keep_position_ids=keep_position_ids, raw_text=out.text, boxes=boxes,
                box_image_idx=[0] * len(boxes), format_ok=format_ok,
                n_visual_tokens_full=out.n_visual_full, n_visual_tokens_kept=out.n_visual_kept,
                kept_indices=out.kept_indices, stage_kept=out.extra.get("stage_kept"),
                stage_merged=out.extra.get("stage_merged"), blank_indices=out.extra.get("blank_indices"),
                visual_grids=out.extra.get("grids"), latency_s=latency, ttft_s=ttft,
                peak_mem_gb=self._peak_mem_gb(),
            )
        except Exception as e:  # keep the run going; error is recorded
            return Prediction(
                bench_id=sample.bench_id, model=self.name, method=method, retain=retain,
                keep_position_ids=keep_position_ids, raw_text="", boxes=[], format_ok=False,
                latency_s=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}",
            )

    @staticmethod
    def _peak_mem_gb() -> Optional[float]:
        try:
            import torch
            if torch.cuda.is_available():
                v = torch.cuda.max_memory_allocated() / 1e9
                torch.cuda.reset_peak_memory_stats()
                return v
        except Exception:
            pass
        return None
