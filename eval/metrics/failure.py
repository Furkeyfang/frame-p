"""Failure taxonomy.  Each prediction gets exactly one class.

    collapse            no parsable box when one was expected
    wrong_image         (multi-image) box on the wrong image
    distractor          IoU>=0.5 with a same-class non-target instance
    wrong_location      IoU < 0.1 (and not a distractor hit)
    imprecise           0.1 <= IoU < 0.5
    partial_precise     0.5 <= IoU < 0.75
    success             IoU >= 0.75
    no_target_correct   no-target sample, model emitted no box
    no_target_halluc    no-target sample, model emitted a box
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .iou import iou, best_iou, center_error, scale_error

CLASSES = ["collapse", "wrong_image", "distractor", "wrong_location", "imprecise",
           "partial_precise", "success", "no_target_correct", "no_target_halluc"]


def classify(pred_boxes: Sequence[Sequence[float]], gts: Sequence[Sequence[float]],
             distractors: Sequence[Sequence[float]] = (), pred_image_idx: Optional[Sequence[int]] = None,
             gt_image_idx: Optional[Sequence[int]] = None, format_ok: bool = True) -> Dict[str, object]:
    """Single-target classification (uses the first predicted box).  Returns a dict with
    `cls`, `iou`, and for imprecise cases `center_err` / `scale_err`."""
    if not gts:
        if not pred_boxes:
            return {"cls": "no_target_correct", "iou": float("nan")}
        return {"cls": "no_target_halluc", "iou": 0.0}
    if not pred_boxes or not format_ok:
        return {"cls": "collapse", "iou": 0.0}
    pred = pred_boxes[0]
    if pred_image_idx and gt_image_idx and pred_image_idx[0] not in set(gt_image_idx):
        return {"cls": "wrong_image", "iou": 0.0}
    v = best_iou(pred, gts)
    out: Dict[str, object] = {"iou": v}
    if v >= 0.75:
        out["cls"] = "success"
    elif v >= 0.5:
        out["cls"] = "partial_precise"
    elif v >= 0.1:
        out["cls"] = "imprecise"
        g = max(gts, key=lambda g: iou(pred, g))
        out["center_err"], out["scale_err"] = center_error(pred, g), scale_error(pred, g)
    else:
        if distractors and max(iou(pred, d) for d in distractors) >= 0.5:
            out["cls"] = "distractor"
        else:
            out["cls"] = "wrong_location"
    return out


def histogram(classes: Sequence[str]) -> Dict[str, float]:
    n = max(1, len(classes))
    return {c: sum(1 for x in classes if x == c) / n for c in CLASSES}
