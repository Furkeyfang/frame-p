"""Dummy adapter for pipeline tests without GPUs.

Returns the GT box jittered by an amount that grows as `retain` shrinks, and with a
collapse probability that also grows -- enough to exercise parsing, metrics, resume and
aggregation end-to-end.  Coordinates are emitted in the Qwen2.5-VL JSON format but in
ABS_ORIGINAL space.
"""
from __future__ import annotations

import json
import random
import zlib
from typing import Any, Dict, List

from ..schema import Sample
from .base import BaseVLM, GenOutput
from .coords import CoordSpace, ImageMeta


class DummyVLM(BaseVLM):
    name = "dummy"
    coord_space = CoordSpace.ABS_ORIGINAL
    supports_multi_image = True

    def load(self) -> None:
        self.model = object()

    def build_messages(self, sample: Sample, multi_box: bool) -> List[Dict[str, Any]]:
        return [{"role": "user", "content": sample.prompt}]

    def _emit(self, sample: Sample, retain: float, seed_extra: int = 0) -> GenOutput:
        rng = random.Random(zlib.crc32(f"{sample.bench_id}|{retain}|{seed_extra}".encode()))
        metas = [ImageMeta(orig_w=w, orig_h=h, grid_h=max(1, h // 28), grid_w=max(1, w // 28))
                 for w, h in zip(sample.widths, sample.heights)]
        n_full = sum(m.n_tokens or 0 for m in metas)
        if rng.random() < 0.3 * (1 - retain):
            text = "I cannot find it."
        elif not sample.answers:
            text = "[]" if rng.random() < 0.7 else json.dumps([{"bbox_2d": [10, 10, 50, 50], "label": "x"}])
        else:
            jitter = 0.4 * (1 - retain)
            out = []
            for b in sample.answers:
                w, h = b[2] - b[0], b[3] - b[1]
                dx, dy = rng.uniform(-jitter, jitter) * w, rng.uniform(-jitter, jitter) * h
                out.append({"bbox_2d": [round(b[0] + dx), round(b[1] + dy), round(b[2] + dx), round(b[3] + dy)], "label": sample.prompt})
            text = "```json\n" + json.dumps(out) + "\n```"
        return GenOutput(text=text, metas=metas, n_visual_full=n_full, n_visual_kept=int(n_full * retain))

    def generate_baseline(self, sample: Sample, multi_box: bool) -> GenOutput:
        return self._emit(sample, 1.0)

    def generate_compressed(self, sample: Sample, multi_box: bool, compressor) -> GenOutput:
        return self._emit(sample, compressor.ratio, seed_extra=compressor.seed)
