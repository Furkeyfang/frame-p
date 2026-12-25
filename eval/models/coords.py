"""Coordinate spaces and box parsing.

Every model emits boxes in its own space; the harness converts them to
ORIGINAL image pixels before any metric is computed (audit item A9).

Spaces
------
ABS_PROCESSED : absolute pixels of the *processed* (smart-resized) image  (Qwen2.5-VL)
REL_1000      : integers in [0, 1000] relative to the image                (Qwen3-VL, InternVL)
REL_UNIT      : floats in [0, 1]                                           (LLaVA-OneVision)
ABS_ORIGINAL  : already original pixels                                     (identity)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

Box = List[float]


class CoordSpace(str, Enum):
    ABS_PROCESSED = "abs_processed"
    REL_1000 = "rel_1000"
    REL_UNIT = "rel_unit"
    ABS_ORIGINAL = "abs_original"


@dataclass
class ImageMeta:
    orig_w: int
    orig_h: int
    proc_w: Optional[int] = None   # processed size fed to the vision tower (needed for ABS_PROCESSED)
    proc_h: Optional[int] = None
    grid_h: Optional[int] = None   # visual-token grid after patch merging
    grid_w: Optional[int] = None

    @property
    def n_tokens(self) -> Optional[int]:
        if self.grid_h is None or self.grid_w is None:
            return None
        return self.grid_h * self.grid_w


def to_original(box: Sequence[float], space: CoordSpace, meta: ImageMeta) -> Box:
    x1, y1, x2, y2 = [float(v) for v in box]
    if space == CoordSpace.ABS_ORIGINAL:
        pass
    elif space == CoordSpace.ABS_PROCESSED:
        if meta.proc_w is None or meta.proc_h is None:
            raise ValueError("ABS_PROCESSED needs proc_w/proc_h in ImageMeta")
        sx, sy = meta.orig_w / meta.proc_w, meta.orig_h / meta.proc_h
        x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
    elif space == CoordSpace.REL_1000:
        x1, x2 = x1 / 1000.0 * meta.orig_w, x2 / 1000.0 * meta.orig_w
        y1, y2 = y1 / 1000.0 * meta.orig_h, y2 / 1000.0 * meta.orig_h
    elif space == CoordSpace.REL_UNIT:
        x1, x2 = x1 * meta.orig_w, x2 * meta.orig_w
        y1, y2 = y1 * meta.orig_h, y2 * meta.orig_h
    else:
        raise ValueError(space)
    # clip and fix ordering
    x1, x2 = sorted((min(max(x1, 0.0), meta.orig_w), min(max(x2, 0.0), meta.orig_w)))
    y1, y2 = sorted((min(max(y1, 0.0), meta.orig_h), min(max(y2, 0.0), meta.orig_h)))
    return [x1, y1, x2, y2]


def from_original(box: Sequence[float], space: CoordSpace, meta: ImageMeta) -> Box:
    """Inverse of to_original (used to inject GT priors / oracle prompts)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    if space == CoordSpace.ABS_ORIGINAL:
        return [x1, y1, x2, y2]
    if space == CoordSpace.ABS_PROCESSED:
        sx, sy = meta.proc_w / meta.orig_w, meta.proc_h / meta.orig_h
        return [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    if space == CoordSpace.REL_1000:
        return [x1 / meta.orig_w * 1000, y1 / meta.orig_h * 1000, x2 / meta.orig_w * 1000, y2 / meta.orig_h * 1000]
    if space == CoordSpace.REL_UNIT:
        return [x1 / meta.orig_w, y1 / meta.orig_h, x2 / meta.orig_w, y2 / meta.orig_h]
    raise ValueError(space)


# ----------------------------------------------------------------------------- parsing

_NUM = r"-?\d+(?:\.\d+)?"
_BOX4 = re.compile(r"\[\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*\]")
_BOX_TAG = re.compile(r"<box>\s*(.*?)\s*</box>", re.S)                       # InternVL
_BOX_START_END = re.compile(r"<\|box_start\|>\s*(.*?)\s*<\|box_end\|>", re.S)  # Qwen2-VL style
_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.S)

NO_TARGET_PATTERNS = re.compile(r"\b(no (such )?(object|target|match)|not (found|present|exist)|none|does not exist|cannot find)\b", re.I)


def parse_boxes(text: str, max_boxes: Optional[int] = None) -> List[Box]:
    """Extract all 4-number boxes from free text.

    Tries, in order: fenced JSON (list of dicts with 'bbox_2d' / 'bbox'), <box>/<|box_start|>
    tagged regions, then any bare [x1, y1, x2, y2] pattern.  Returns boxes in the
    model's native space (caller converts).
    """
    boxes: List[Box] = []
    # 1) JSON block (Qwen3-VL / Qwen2.5-VL official grounding format)
    for blk in _JSON_BLOCK.findall(text):
        boxes.extend(_boxes_from_json(blk))
    if not boxes:
        boxes.extend(_boxes_from_json(text))
    # 2) tagged
    if not boxes:
        for m in _BOX_TAG.findall(text) + _BOX_START_END.findall(text):
            boxes.extend([[float(v) for v in g] for g in _BOX4.findall(m)])
    # 3) bare
    if not boxes:
        boxes = [[float(v) for v in g] for g in _BOX4.findall(text)]
    if max_boxes is not None:
        boxes = boxes[:max_boxes]
    return boxes


def _boxes_from_json(s: str) -> List[Box]:
    s = s.strip()
    if not s or s[0] not in "[{":
        return []
    try:
        obj = json.loads(s)
    except Exception:
        return []
    items = obj if isinstance(obj, list) else [obj]
    out = []
    for it in items:
        if isinstance(it, dict):
            for key in ("bbox_2d", "bbox", "box"):
                if key in it and isinstance(it[key], (list, tuple)) and len(it[key]) == 4:
                    out.append([float(v) for v in it[key]])
                    break
        elif isinstance(it, (list, tuple)) and len(it) == 4 and all(isinstance(v, (int, float)) for v in it):
            out.append([float(v) for v in it])
    return out


def says_no_target(text: str) -> bool:
    return bool(NO_TARGET_PATTERNS.search(text)) and not _BOX4.search(text)


# ----------------------------------------------------------------------------- grid helpers

def box_to_token_mask(box: Sequence[float], meta: ImageMeta, ring: int = 0) -> List[int]:
    """Indices (row-major over grid_h x grid_w) of visual tokens overlapping `box` in
    original pixels.  ring>0 returns only the boundary ring of width `ring` tokens
    (inside+outside); ring=0 returns the interior+boundary.  Used by oracles and
    anchor-retention analysis (M1/M6)."""
    assert meta.grid_h and meta.grid_w
    cw, ch = meta.orig_w / meta.grid_w, meta.orig_h / meta.grid_h
    x1, y1, x2, y2 = box
    c1, c2 = int(x1 // cw), min(int(x2 // cw), meta.grid_w - 1)
    r1, r2 = int(y1 // ch), min(int(y2 // ch), meta.grid_h - 1)
    idx = []
    if ring <= 0:
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                idx.append(r * meta.grid_w + c)
        return idx
    rr1, rr2 = max(r1 - ring, 0), min(r2 + ring, meta.grid_h - 1)
    cc1, cc2 = max(c1 - ring, 0), min(c2 + ring, meta.grid_w - 1)
    inner_r1, inner_r2 = r1 + ring, r2 - ring
    inner_c1, inner_c2 = c1 + ring, c2 - ring
    for r in range(rr1, rr2 + 1):
        for c in range(cc1, cc2 + 1):
            inside_inner = inner_r1 <= r <= inner_r2 and inner_c1 <= c <= inner_c2
            if not inside_inner:
                idx.append(r * meta.grid_w + c)
    return idx


def smart_resize_qwen(h: int, w: int, factor: int = 28, min_pixels: int = 56 * 56,
                      max_pixels: int = 12845056) -> Tuple[int, int]:
    """Qwen2-VL / Qwen2.5-VL smart_resize (mirrors qwen_vl_utils).  Returns (h, w)."""
    import math
    if max(h, w) / min(h, w) > 200:
        raise ValueError("aspect ratio too extreme")
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = math.floor(h / beta / factor) * factor
        w_bar = math.floor(w / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar
