"""Multi-target metrics (gRefCOCO / HumanRef / D3 / MIG-Bench).

match_boxes : one-to-one greedy (or Hungarian if scipy present) matching at IoU>=t
prf1        : precision / recall / F1 per sample (F1 = 1 for correct no-target, 0 for hallucinated)
n_acc       : no-target accuracy over no-target samples
hallucinated_box_rate : fraction of no-target samples with >=1 box
DensityF1 (HumanRef) : NOT implemented -- its exact weighting must be copied from the
                       HumanRef evaluation code (arXiv 2503.08507) rather than guessed.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .iou import iou


def match_boxes(preds: Sequence[Sequence[float]], gts: Sequence[Sequence[float]], t: float = 0.5) -> List[Tuple[int, int]]:
    if not preds or not gts:
        return []
    M = np.array([[iou(p, g) for g in gts] for p in preds])
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-M)
        return [(int(i), int(j)) for i, j in zip(r, c) if M[i, j] >= t]
    except Exception:  # greedy fallback
        pairs, used_p, used_g = [], set(), set()
        for i, j in sorted(((i, j) for i in range(len(preds)) for j in range(len(gts))), key=lambda ij: -M[ij]):
            if M[i, j] < t:
                break
            if i in used_p or j in used_g:
                continue
            pairs.append((i, j)); used_p.add(i); used_g.add(j)
        return pairs


def prf1(preds, gts, t: float = 0.5) -> Dict[str, float]:
    if not gts:
        ok = 1.0 if not preds else 0.0
        return {"precision": ok, "recall": ok, "f1": ok, "tp": 0, "n_pred": len(preds), "n_gt": 0}
    tp = len(match_boxes(preds, gts, t))
    p = tp / len(preds) if preds else 0.0
    r = tp / len(gts)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "n_pred": len(preds), "n_gt": len(gts)}


def n_acc(records: Sequence[Dict]) -> float:
    """records: dicts with keys n_gt, n_pred.  No-target accuracy."""
    nt = [r for r in records if r["n_gt"] == 0]
    return float(np.mean([r["n_pred"] == 0 for r in nt])) if nt else float("nan")


def hallucinated_box_rate(records: Sequence[Dict]) -> float:
    nt = [r for r in records if r["n_gt"] == 0]
    return float(np.mean([r["n_pred"] > 0 for r in nt])) if nt else float("nan")
