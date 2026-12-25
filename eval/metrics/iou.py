"""Single-box metrics: IoU, Acc@t, AUC over log retention (absolute and retention-normalised)."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

Box = Sequence[float]
RATIOS = (1 / 18, 1 / 9, 2 / 9, 1 / 3)          # paper protocol (LLaVA 32/64/128/192-equivalent)
RATIOS_V1 = (0.125, 0.25, 0.5, 0.75)


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def best_iou(pred: Optional[Box], gts: Sequence[Box]) -> float:
    """IoU of the (single) prediction against the best-matching GT; 0 if no pred or no GT."""
    if pred is None or not gts:
        return 0.0
    return max(iou(pred, g) for g in gts)


def acc_at(ious: Sequence[float], t: float) -> float:
    ious = np.asarray(ious, dtype=float)
    return float((ious >= t).mean()) if len(ious) else float("nan")


def auc_log_ratio(values_by_ratio: Dict[float, float], ratios: Optional[Sequence[float]] = None) -> float:
    """Trapezoidal integral of value(r) over ln r, normalised by ln(r_max/r_min).
    With absolute IoU in `values_by_ratio` this is AUC_abs (primary metric);
    with IoU_compressed / IoU_baseline it is AUC_ret (secondary; only on baseline-correct)."""
    rs = sorted(values_by_ratio) if ratios is None else sorted(r for r in ratios if r in values_by_ratio)
    if len(rs) < 2:
        return float("nan")
    x = np.log(rs)
    y = np.array([values_by_ratio[r] for r in rs])
    trap = getattr(np, "trapezoid", None) or np.trapz   # numpy 2.x renamed trapz
    return float(trap(y, x) / (x[-1] - x[0]))


def retention(iou_c: float, iou_b: float, eps: float = 1e-6) -> float:
    return float("nan") if iou_b < eps else iou_c / iou_b


def center_error(pred: Box, gt: Box) -> float:
    """Centre offset normalised by the GT diagonal (imprecision decomposition)."""
    pcx, pcy = (pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2
    gcx, gcy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
    diag = math.hypot(gt[2] - gt[0], gt[3] - gt[1]) + 1e-6
    return math.hypot(pcx - gcx, pcy - gcy) / diag


def scale_error(pred: Box, gt: Box) -> float:
    """log2(area_pred / area_gt); 0 = same size, +1 = twice as large."""
    ap = max(1e-6, (pred[2] - pred[0]) * (pred[3] - pred[1]))
    ag = max(1e-6, (gt[2] - gt[0]) * (gt[3] - gt[1]))
    return math.log2(ap / ag)


def size_bin(bbox_ratio: float) -> str:
    if bbox_ratio < 0.01:
        return "tiny"
    if bbox_ratio < 0.05:
        return "small"
    if bbox_ratio < 0.20:
        return "medium"
    return "large"
