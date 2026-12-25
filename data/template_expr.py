"""Template referring expressions for detection-only datasets (CrowdHuman, VisDrone).

Given all instances of an image as (class_name, box) and a target index, produce an expression
that is UNIQUE by construction (checked against every other instance of the same class):

    "the leftmost person"            if the target is the extreme along an axis
    "the second person from the left"
    "the largest / smallest car"
    "the car closest to the top-left corner"   (fallback: ordinal by distance to a corner)

Uniqueness rule: the descriptor picks exactly one instance under the geometric ordering; ties
within `tol` (fraction of image size) are rejected and the next descriptor is tried.  Returns None
when no unique descriptor exists (sample is skipped).  n_distractor = same-class instances - 1.

This mirrors what GRIP v1 did (category name + positional template), made explicit and testable.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

Box = Sequence[float]

ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]


def _center(b: Box) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _unique_extreme(vals: List[float], idx: int, largest: bool, tol: float) -> Optional[int]:
    """Rank (0-based) of idx when sorting by vals; None if its value is within tol of a neighbour."""
    order = sorted(range(len(vals)), key=lambda i: -vals[i] if largest else vals[i])
    rank = order.index(idx)
    v = vals[idx]
    for j in order:
        if j != idx and abs(vals[j] - v) <= tol:
            return None
    return rank


def make_expression(instances: Sequence[Tuple[str, Box]], target: int, W: int, H: int,
                    tol_frac: float = 0.03, max_ordinal: int = 4) -> Optional[str]:
    cls, tb = instances[target]
    same = [i for i, (c, _) in enumerate(instances) if c == cls]
    if len(same) == 1:
        return f"the {cls}"
    boxes = [instances[i][1] for i in same]
    k = same.index(target)
    cx = [_center(b)[0] for b in boxes]
    cy = [_center(b)[1] for b in boxes]
    ar = [_area(b) for b in boxes]
    tol_x, tol_y = tol_frac * W, tol_frac * H
    tol_a = tol_frac * W * H * 0.25
    # 1) extremes
    for vals, tol, largest, word in ((cx, tol_x, False, "leftmost"), (cx, tol_x, True, "rightmost"),
                                     (cy, tol_y, False, "topmost"), (cy, tol_y, True, "bottommost"),
                                     (ar, tol_a, True, "largest"), (ar, tol_a, False, "smallest")):
        r = _unique_extreme(vals, k, largest, tol)
        if r == 0:
            return f"the {word} {cls}"
    # 2) ordinals along x (from the left) / y (from the top)
    for vals, tol, largest, side in ((cx, tol_x, False, "from the left"), (cx, tol_x, True, "from the right"),
                                     (cy, tol_y, False, "from the top"), (cy, tol_y, True, "from the bottom")):
        r = _unique_extreme(vals, k, largest, tol)
        if r is not None and 0 < r < max_ordinal:
            return f"the {ORDINALS[r]} {cls} {side}"
    # 3) ordinal by size
    for largest, word in ((True, "largest"), (False, "smallest")):
        r = _unique_extreme(ar, k, largest, tol_a)
        if r is not None and 0 < r < max_ordinal:
            return f"the {ORDINALS[r]} {word} {cls}"
    # 4) corner proximity
    corners = {"top-left": (0, 0), "top-right": (W, 0), "bottom-left": (0, H), "bottom-right": (W, H)}
    for name, (qx, qy) in corners.items():
        d = [((_center(b)[0] - qx) ** 2 + (_center(b)[1] - qy) ** 2) ** 0.5 for b in boxes]
        r = _unique_extreme(d, k, False, max(tol_x, tol_y))
        if r == 0:
            return f"the {cls} closest to the {name} corner"
    return None


def distractors_of(instances: Sequence[Tuple[str, Box]], target: int) -> List[List[float]]:
    cls = instances[target][0]
    return [list(map(float, b)) for i, (c, b) in enumerate(instances) if i != target and c == cls]
