"""Token ROLES relative to the target, on the uncompressed LLM token grid (one role per token).

Shared by the observational statistics (analysis/role_anatomy.py), the intervention-set generator
(scripts/make_role_sets.py) and the content features (mech/token_content.py).  Priority (highest first):

    g_edge  GT-box token on the box's first/last row or column   (box extent)
    g_core  other GT-box tokens                                   (target content)
    d       same-class distractor tokens outside the GT box       (confusers; keeping them should HURT)
    r1      the 1-token ring just outside the GT box              (context / boundary contrast)
    a_row   tokens sharing a row with the GT box (not above)      (row-id anchors for the y read-out)
    a_col   tokens sharing a column with the GT box (not above)   (column anchors)
    b_img   the image's outermost row/column (not above)          (scale reference)
    bg      everything else                                       (should be safely droppable)

Sequence-order quantities (for the re-index policy): tokens deleted BEFORE the first GT token in raster order shift
the target's position ids; tokens deleted after it do not.

InternVL3.5 tiled input (role_map_tiled / role_features_tiled): the image is stretched to tile_cols x tile_rows tiles
of 448 px (tile_grid reproduces the choice) and each tile gives a 16 x 16 token block; with more than one tile a 448 px
thumbnail of the whole image adds one more 16 x 16 block.  Sequence order: tile_1 ... tile_k (row-major over tiles),
each tile row-major, then the thumbnail.  Mosaic tokens get their roles on the (tile_rows*16) x (tile_cols*16) MOSAIC
grid over the resized image (one cell = W / (16 tile_cols) x H / (16 tile_rows) original pixels), the thumbnail on its
own 16 x 16 grid over the whole image.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from analysis.token_anatomy import box_cells

ROLES = {"bg": 0, "g_edge": 1, "g_core": 2, "d": 3, "r1": 4, "a_row": 5, "a_col": 6, "b_img": 7}
ROLE_NAMES = [k for k, _ in sorted(ROLES.items(), key=lambda t: t[1])]
TARGET_ROLES = ("g_edge", "g_core")


def role_map(s, gh: int, gw: int) -> np.ndarray:
    """(gh, gw) int8 array of role codes for a single-image, single-box sample (original-pixel boxes in s)."""
    W, H = s.widths[0], s.heights[0]
    r1, r2, c1, c2 = box_cells(s.answers[0], W, H, gh, gw)
    R = np.zeros((gh, gw), dtype=np.int8)
    R[0, :] = R[-1, :] = ROLES["b_img"]; R[:, 0] = R[:, -1] = ROLES["b_img"]       # lowest priority first
    R[:, c1:c2 + 1] = ROLES["a_col"]
    R[r1:r2 + 1, :] = ROLES["a_row"]
    R[max(0, r1 - 1):r2 + 2, max(0, c1 - 1):c2 + 2] = ROLES["r1"]
    for d in s.distractor_boxes or []:
        a1, a2, b1, b2 = box_cells(d, W, H, gh, gw)
        R[a1:a2 + 1, b1:b2 + 1] = ROLES["d"]
    R[r1:r2 + 1, c1:c2 + 1] = ROLES["g_core"]
    E = np.zeros_like(R, dtype=bool)
    E[r1, c1:c2 + 1] = E[r2, c1:c2 + 1] = True; E[r1:r2 + 1, c1] = E[r1:r2 + 1, c2] = True
    R[E] = ROLES["g_edge"]
    return R


def gt_cells(s, gh: int, gw: int):
    return box_cells(s.answers[0], s.widths[0], s.heights[0], gh, gw)


def role_features(kept: Sequence[int], R: np.ndarray, gt_rc=None) -> Dict[str, float]:
    """Per-role recall of a kept set plus sequence-order quantities.  recall_<role> is nan when the role is empty.
    gt_rc = (r1, r2, c1, c2) of the GT box (for rows_del_before); derived from R when omitted."""
    gh, gw = R.shape
    K = np.zeros(gh * gw, dtype=bool)
    K[np.asarray(list(kept), dtype=int)] = True
    Rf = R.reshape(-1)
    f: Dict[str, float] = {"n_full": float(gh * gw), "n_kept": float(K.sum()), "kept_frac": K.mean()}
    for name, code in ROLES.items():
        m = Rf == code
        f[f"n_{name}"] = float(m.sum())
        f[f"recall_{name}"] = (K & m).sum() / m.sum() if m.any() else np.nan
    g = (Rf == ROLES["g_edge"]) | (Rf == ROLES["g_core"])
    f["recall_g_all"] = (K & g).sum() / g.sum()
    gi = np.flatnonzero(g)
    first, last = int(gi[0]), int(gi[-1])
    f["n_del_before"] = float((~K[:first]).sum())            # deleted tokens that precede the target in raster order
    f["n_del_after"] = float((~K[last + 1:]).sum())
    f["n_del_inside_span"] = float((~K[first:last + 1]).sum())
    if gt_rc is None:
        rows = np.flatnonzero(g.reshape(gh, gw).any(1)); r1 = int(rows[0])
    else:
        r1 = gt_rc[0]
    Kg = K.reshape(gh, gw)
    f["rows_del_before"] = float((~Kg[:r1].any(1)).sum())   # rows above the target with no surviving token
    f["rows_alive"] = float(Kg.any(1).sum()); f["cols_alive"] = float(Kg.any(0).sum())
    return f


def role_indices(R: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Flat token indices of the union of the named roles."""
    codes = [ROLES[n] for n in names]
    return np.flatnonzero(np.isin(R.reshape(-1), codes))


# ----------------------------------------------------------------------------- InternVL tiled layout

TILE_PX = 448          # InternViT tile size (eval/models/internvl.py, tile=448)
TILE_SIDE = 16         # LLM tokens per tile side after pixel shuffle (256 per tile)


def tile_grid(W: int, H: int, max_tiles: int = 12, min_tiles: int = 1, image_size: int = TILE_PX,
              use_thumbnail: bool = True) -> Tuple[int, int, bool]:
    """(tile_cols, tile_rows, thumbnail) that InternVL's dynamic preprocessing picks for a W x H image
    (eval/models/internvl_preprocess.py tile_layout / find_closest_aspect_ratio, mirroring the official
    dynamic_preprocess).  Candidates: every (cols, rows) with min_tiles <= cols*rows <= max_tiles, visited in
    increasing cols*rows; the one whose cols/rows is closest to W/H wins (strictly smaller |W/H - cols/rows|);
    on an exact tie a later candidate replaces the current one when W*H > 0.5 * image_size^2 * cols*rows (larger
    images prefer more tiles).  Within one tile count the official code visits a Python set in hash order; here
    cols ascending -- equivalent, since two candidates with the same tile count never both attain the minimum
    distance (checked exhaustively in tests/test_role_tiled.py).  Thumbnail iff use_thumbnail and > 1 tile."""
    a = W / H
    cands = sorted(((i, j) for i in range(1, max_tiles + 1) for j in range(1, max_tiles + 1)
                    if min_tiles <= i * j <= max_tiles), key=lambda t: (t[0] * t[1], t[0]))
    best, best_d = (1, 1), float("inf")
    for i, j in cands:
        d = abs(a - i / j)
        if d < best_d:
            best, best_d = (i, j), d
        elif d == best_d and W * H > 0.5 * image_size * image_size * i * j:
            best = (i, j)
    return best[0], best[1], bool(use_thumbnail and best[0] * best[1] != 1)


def n_tiled_tokens(tile_cols: int, tile_rows: int, thumbnail: bool, side: int = TILE_SIDE) -> int:
    return side * side * (tile_cols * tile_rows + int(thumbnail))


def mosaic_seq_index(tile_cols: int, tile_rows: int, side: int = TILE_SIDE) -> np.ndarray:
    """(tile_rows*side, tile_cols*side) array: sequence position of each mosaic cell.  Mosaic cell (r, c) lies in
    tile (r // side, c // side) -> position ((r // side) * tile_cols + c // side) * side^2 + (r % side) * side + c % side."""
    r = np.arange(tile_rows * side)[:, None]
    c = np.arange(tile_cols * side)[None, :]
    return ((r // side) * tile_cols + c // side) * side * side + (r % side) * side + (c % side)


def role_map_tiled(s, tile_cols: int, tile_rows: int, thumbnail: bool,
                   side: int = TILE_SIDE) -> Tuple[np.ndarray, np.ndarray]:
    """Flat role codes over the full InternVL visual-token sequence [tile_1 ... tile_k, thumbnail] of a single-image,
    single-box sample, plus a parallel part array (0 = mosaic token, 1 = thumbnail token).  Mosaic tokens: role_map
    on the (tile_rows*side) x (tile_cols*side) mosaic grid (boxes mapped from original pixels by the same stretch
    as the resize); thumbnail tokens: role_map on their own side x side grid over the whole image."""
    n_mos = side * side * tile_cols * tile_rows
    n = n_tiled_tokens(tile_cols, tile_rows, thumbnail, side)
    R = np.zeros(n, dtype=np.int8)
    part = np.zeros(n, dtype=np.int8)
    R[mosaic_seq_index(tile_cols, tile_rows, side).reshape(-1)] = role_map(s, tile_rows * side, tile_cols * side).reshape(-1)
    if thumbnail:
        R[n_mos:] = role_map(s, side, side).reshape(-1)
        part[n_mos:] = 1
    return R, part


def role_features_tiled(kept: Sequence[int], R: np.ndarray, part: np.ndarray, tile_cols: int, tile_rows: int,
                        gt_rc=None, side: int = TILE_SIDE) -> Dict[str, float]:
    """role_features for the tiled layout.  Every role_features key is computed over the MOSAIC tokens on the mosaic
    grid (n_full / n_kept / kept_frac / n_<role> / recall_<role> / recall_g_all / rows_del_before / rows_alive /
    cols_alive), except the sequence-order counts, which follow the actual token order: n_del_before = deleted
    tokens before the first GT mosaic token in sequence order; n_del_after = deleted tokens after the last GT
    mosaic token (thumbnail included); n_del_inside_span = deleted tokens between them.  Plus the thumbnail:
    th_recall_g_all, th_recall_bg, th_kept_frac (nan without a thumbnail; th_recall_bg nan if it has no bg token).
    gt_rc = (r1, r2, c1, c2) of the GT box on the mosaic grid (for rows_del_before)."""
    R, part = np.asarray(R), np.asarray(part)
    K = np.zeros(len(R), dtype=bool)
    K[np.asarray(list(kept), dtype=int)] = True
    idx = mosaic_seq_index(tile_cols, tile_rows, side)
    f = role_features(np.flatnonzero(K[idx].reshape(-1)), R[idx], gt_rc=gt_rc)
    g = np.isin(R, [ROLES["g_edge"], ROLES["g_core"]])
    gi = np.flatnonzero(g & (part == 0))
    first, last = int(gi[0]), int(gi[-1])
    f["n_del_before"] = float((~K[:first]).sum())
    f["n_del_after"] = float((~K[last + 1:]).sum())
    f["n_del_inside_span"] = float((~K[first:last + 1]).sum())
    th = part == 1
    nan = float("nan")
    f["th_recall_g_all"] = (K & g & th).sum() / (g & th).sum() if (g & th).any() else nan
    bg = th & (R == ROLES["bg"])
    f["th_recall_bg"] = (K & bg).sum() / bg.sum() if bg.any() else nan
    f["th_kept_frac"] = K[th].mean() if th.any() else nan
    return f
