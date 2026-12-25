"""S2Prune (arXiv 2609.01224): structure-aware pruning after LLM decoder layer 0, ported from the official code.
The earlier re-implementation is kept as S2PruneLite ("s2prune_lite", results before 2026-10-23).

Source: github.com/yuanyuanjia71-spec/S2Prune @b0ac197 (2026-09-02)
  s2prune/allocation.py (model-agnostic, transcribed below with the official names): build_coarse_regions,
    laplacian_region_complexity, largest_remainder_allocation, recursive_region_cells, select_s2prune_tokens
  s2prune/qwen.py s2prune_prefill, lines 330-433: layer 0 runs on the full sequence; ERC_i = ||h^1_i - h^0_i||_2
    computed as (h^1 - h^0).float() on the visual tokens; the tokens ENTERING layer 1 are pruned, survivors keep their
    original M-RoPE ids, and the layer-0 KV cache is gathered to the same positions (_gather_cache) -- the adapter
    does this for compressors with prune_earlier_kv
  configs/qwen2_5_vl_7b.json: budgets B = 32 / 64 / 128 / 192 with coarse grids K = 4 / 5 / 8 / 9
Laplacian: on the UNRESIZED source image (grayscale of the RGB image), region crops scaled from the token grid to the
  source size with Python round -- as in the official code.
Departures: (1) the official protocol resizes every image to 672 x 672 (576 tokens) before the model; this harness
  evaluates every method at the native resolution, so B = n_keep(N) of the native grid; (2) K for other budgets:
  the official code defines K only for its four budgets (other B raise); K = floor(sqrt(B / 2)) reproduces all four
  and is used for every B (capped by the grid); (3) several images: per image, with the per-image budget.
Tiled input (InternVL, 2026-11-18; there is NO official InternVL code, this is our adaptation, select_s2prune_tiled):
  the image's tokens are [tile_1 .. tile_k, thumbnail], each a 16 x 16 block.  The tiles are stitched into one
  (16 rows) x (16 cols) grid of the whole image (the tiles are crops of the image resized to cols x rows tiles) and the
  thumbnail is a second 16 x 16 grid of the whole image.  The budget B = n_keep(N) is split over the two grids in
  proportion to their token counts (largest remainder, at least one token each), and the official selection runs on
  each grid with its own K = grid_size_for(B_grid) and the Laplacian of the source image.  A single-tile image (no
  thumbnail) is one 16 x 16 grid: the official selection unchanged.  ERC and the pruning layer (1) are as on Qwen2.5-VL.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from .base import Compressor, CompressionContext

# ---------------------------------------------------------------------------- official port (s2prune/allocation.py)
FP32_EPS = float(np.finfo(np.float32).eps)
FP64_EPS = float(np.finfo(np.float64).eps)
DEFAULT_GRIDS = {32: 4, 64: 5, 128: 8, 192: 9}
Region = Tuple[int, int, int, int]


def grid_size_for(budget: int, grid_h: int, grid_w: int) -> int:
    """Official K for the four released budgets; floor(sqrt(B / 2)) otherwise (equal to the official K at all four)."""
    k = DEFAULT_GRIDS.get(int(budget), int(math.floor(math.sqrt(int(budget) / 2))))
    return max(1, min(k, int(grid_h), int(grid_w)))


def build_coarse_regions(grid_h: int, grid_w: int, rows: int, cols: int) -> List[Region]:
    row_edges = [round(i * int(grid_h) / int(rows)) for i in range(int(rows) + 1)]
    col_edges = [round(i * int(grid_w) / int(cols)) for i in range(int(cols) + 1)]
    regions: List[Region] = []
    for row in range(int(rows)):
        for col in range(int(cols)):
            r0, r1 = row_edges[row], row_edges[row + 1]
            c0, c1 = col_edges[col], col_edges[col + 1]
            if r1 <= r0 or c1 <= c0:
                continue
            regions.append((r0, r1, c0, c1))
    return regions


def laplacian_region_complexity(image, regions: Sequence[Region], grid_h: int, grid_w: int):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.ndim != 2 or min(gray.shape) < 3:
        raise ValueError(f"Cannot compute Laplacian variance from image shape {gray.shape}")
    padded = np.pad(gray, 1, mode="edge")
    laplacian = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4.0 * gray
    height, width = gray.shape
    raw_values = []
    for r0, r1, c0, c1 in regions:
        y0, y1 = round(int(r0) * height / grid_h), round(int(r1) * height / grid_h)
        x0, x1 = round(int(c0) * width / grid_w), round(int(c1) * width / grid_w)
        crop = laplacian[y0:y1, x0:x1]
        if crop.size == 0:
            raise RuntimeError(f"Empty Laplacian crop for region {(r0, r1, c0, c1)}")
        raw_values.append(float(np.var(crop, dtype=np.float64)))
    raw = np.asarray(raw_values, dtype=np.float32)
    denominator = max(float(raw.max() - raw.min()), FP32_EPS)
    normalized = (raw - raw.min()) / denominator
    return raw, normalized


def largest_remainder_allocation(region_scores, region_sizes, budget: int, minimum: int = 1) -> List[int]:
    scores = np.asarray(region_scores, dtype=np.float64).reshape(-1)
    capacities = np.asarray(region_sizes, dtype=np.int64).reshape(-1)
    if scores.size == 0 or scores.size != capacities.size:
        raise ValueError("region_scores and region_sizes must be non-empty and aligned")
    if not np.isfinite(scores).all() or np.any(scores < 0.0):
        raise ValueError("region_scores must be finite and non-negative")
    if np.any(capacities < int(minimum)):
        raise ValueError("Every region must have capacity >= minimum")
    if budget < minimum * scores.size or budget > int(capacities.sum()):
        raise ValueError(f"budget={budget} is infeasible for {scores.size} regions with minimum={minimum}")
    allocated = np.full(scores.size, int(minimum), dtype=np.int64)
    remaining = int(budget - allocated.sum())
    while remaining:
        available = capacities - allocated
        eligible = np.flatnonzero(available > 0)
        eligible_before = eligible.copy()
        weights = scores[eligible].copy()
        if float(weights.sum()) <= FP64_EPS:
            weights.fill(1.0)
        quotas = weights / weights.sum() * remaining
        additions = np.minimum(np.floor(quotas).astype(np.int64), available[eligible])
        added = int(additions.sum())
        if added:
            allocated[eligible] += additions
            remaining -= added
            if remaining == 0:
                break
        available = capacities - allocated
        eligible = np.flatnonzero(available > 0)
        fractions = quotas - np.floor(quotas)
        fraction_by_region = {int(region): float(fraction) for region, fraction in zip(eligible_before, fractions)}
        order = sorted(eligible.tolist(), key=lambda idx: (fraction_by_region.get(int(idx), 0.0), scores[idx], -idx),
                       reverse=True)
        for region_idx in order:
            if remaining == 0:
                break
            if allocated[region_idx] < capacities[region_idx]:
                allocated[region_idx] += 1
                remaining -= 1
    if int(allocated.sum()) != int(budget):
        raise RuntimeError("Largest-remainder allocation did not preserve the budget")
    return allocated.tolist()


def recursive_region_cells(region: Region, budget: int) -> List[Region]:
    r0, r1, c0, c1 = (int(value) for value in region)
    target = int(budget)
    capacity = (r1 - r0) * (c1 - c0)
    if target < 1 or target > capacity:
        raise ValueError(f"Cannot form {target} non-empty cells for region={region}")
    cells: List[Region] = [(r0, r1, c0, c1)]
    while len(cells) < target:
        candidates = [(-(b - a) * (d - c), index, a, b, c, d) for index, (a, b, c, d) in enumerate(cells)
                      if (b - a) > 1 or (d - c) > 1]
        if not candidates:
            raise RuntimeError(f"Could not split region={region} into {target} cells")
        _negative_area, index, a, b, c, d = min(candidates)
        if (b - a) >= (d - c) and (b - a) > 1:
            midpoint = a + (b - a) // 2
            children = [(a, midpoint, c, d), (midpoint, b, c, d)]
        else:
            midpoint = c + (d - c) // 2
            children = [(a, b, c, midpoint), (a, b, midpoint, d)]
        cells[index: index + 1] = children
    return cells


def select_s2prune_tokens(erc_scores, image, grid_h: int, grid_w: int, budget: int, grid_size: int):
    """Official select_s2prune_tokens; returns (sorted selected indices as a long tensor, region budgets)."""
    import torch
    scores = erc_scores.reshape(-1)
    if int(scores.numel()) != int(grid_h) * int(grid_w):
        raise ValueError(f"ERC score count {scores.numel()} does not match grid {grid_h}x{grid_w}")
    regions = build_coarse_regions(grid_h, grid_w, grid_size, grid_size)
    if len(regions) != grid_size * grid_size:
        raise RuntimeError("Coarse grid contains an empty region")
    if int(budget) < len(regions):
        raise ValueError(f"B={budget} must cover all {len(regions)} coarse regions")
    _, normalized = laplacian_region_complexity(image, regions, grid_h, grid_w)
    region_sizes = [(int(r1) - int(r0)) * (int(c1) - int(c0)) for r0, r1, c0, c1 in regions]
    allocation = largest_remainder_allocation(normalized, region_sizes, int(budget), minimum=1)
    selected: List[int] = []
    for region, region_budget in zip(regions, allocation):
        for r0, r1, c0, c1 in recursive_region_cells(region, int(region_budget)):
            candidates = torch.tensor([row * grid_w + col for row in range(r0, r1) for col in range(c0, c1)],
                                      device=scores.device, dtype=torch.long)
            choice = int(torch.argmax(scores.index_select(0, candidates)).item())
            selected.append(int(candidates[choice].item()))
    selected_indices = torch.tensor(sorted(selected), device=scores.device, dtype=torch.long)
    if int(selected_indices.numel()) != int(budget) or int(torch.unique(selected_indices).numel()) != int(budget):
        raise RuntimeError(f"Selected {selected_indices.numel()} tokens, expected {budget} distinct")
    return selected_indices, allocation


def tiled_raster_index(cols: int, rows: int, side: int):
    """Flat token index (tile r * cols + c, row i, column j) of every cell of the stitched (rows * side) x (cols * side)
    grid, in raster order.  -> long tensor (rows * side * cols * side,)."""
    import torch
    flat = torch.arange(rows * cols * side * side, dtype=torch.long).view(rows, cols, side, side)
    return flat.permute(0, 2, 1, 3).reshape(-1)


def select_s2prune_tiled(erc_scores, image, cols: int, rows: int, has_thumb: bool, side: int, budget: int):
    """S2Prune on a tiled image (module docstring): -> (sorted flat indices into [tiles, thumbnail], per-grid budgets,
    per-grid region budgets)."""
    import torch
    scores = erc_scores.reshape(-1)
    n_mosaic = rows * cols * side * side
    n = n_mosaic + (side * side if has_thumb else 0)
    if int(scores.numel()) != n:
        raise ValueError(f"ERC score count {scores.numel()} does not match {cols} x {rows} tiles"
                         f"{' + thumbnail' if has_thumb else ''} of {side} x {side}")
    parts = [(tiled_raster_index(cols, rows, side).to(scores.device), rows * side, cols * side)]
    if has_thumb:
        parts.append((torch.arange(n_mosaic, n, dtype=torch.long, device=scores.device), side, side))
    sizes = [int(ix.numel()) for ix, _, _ in parts]
    if int(budget) < len(parts) or int(budget) > n:
        raise ValueError(f"B={budget} is infeasible for {len(parts)} grids of {sizes} tokens")
    budgets = largest_remainder_allocation(sizes, sizes, int(budget), minimum=1)
    selected, allocs = [], []
    for (ix, gh, gw), b in zip(parts, budgets):
        sel, alloc = select_s2prune_tokens(scores.index_select(0, ix), image, gh, gw, int(b), grid_size_for(int(b), gh, gw))
        selected += ix.index_select(0, sel).tolist()
        allocs.append(alloc)
    selected = sorted(int(i) for i in selected)
    if len(selected) != int(budget) or len(set(selected)) != int(budget):
        raise RuntimeError(f"Selected {len(selected)} tokens, expected {budget} distinct")
    return selected, budgets, allocs


class S2Prune(Compressor):
    name = "s2prune"
    stage = "llm_layer"
    layer = 1
    prune_earlier_kv = True                      # official: the layer-0 KV cache is gathered to the survivors

    def check_requirements(self, ctx: CompressionContext) -> None:
        if ctx.extra.get("visual_layer0_input") is None:
            raise RuntimeError("s2prune needs the layer-0 input of the visual tokens (adapter hooks)")

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        import torch
        from PIL import Image
        img = ctx.image_spans.index((start, end)) if ctx.image_spans else 0
        _, h, w = ctx.grids[img]
        # h^1 = output of decoder layer 0 (equal to ctx.visual when pruning at layer 1; Qwen3-VL prunes at layer 3,
        # after its DeepStack injections, and still scores with the layer-0 change)
        h1 = ctx.extra.get("visual_layer1_input", ctx.visual)[start:end]
        h0 = ctx.extra["visual_layer0_input"][start:end]
        if not isinstance(h1, torch.Tensor):
            h1, h0 = torch.as_tensor(np.asarray(h1)), torch.as_tensor(np.asarray(h0))
        erc = torch.linalg.vector_norm((h1 - h0).float(), ord=2, dim=-1)
        B = self.n_keep(end - start)
        with Image.open(ctx.sample.image_paths[img]) as im:
            source = im.convert("RGB")
        layouts = ctx.extra.get("tile_layouts")
        if layouts is not None:                  # tiled input (InternVL): our adaptation, see the module docstring
            cols, rows, has_thumb = layouts[img]
            sel, budgets, alloc = select_s2prune_tiled(erc, source, int(cols), int(rows), bool(has_thumb), int(h), B)
            ctx.extra.setdefault("s2prune_grid_budgets", []).append(budgets)
            ctx.extra.setdefault("s2prune_region_budgets", []).append(alloc)
            return [start + int(i) for i in sel]
        sel, alloc = select_s2prune_tokens(erc, source, h, w, B, grid_size_for(B, h, w))
        ctx.extra.setdefault("s2prune_region_budgets", []).append(alloc)
        return [start + int(i) for i in sel.tolist()]


# ---------------------------------------------------------------------------- legacy re-implementation
def laplacian_variance_map(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    p = np.pad(g, 1, mode="edge")
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * g
    return lap


def grid_regions(h: int, w: int, K: int) -> List[Tuple[int, int, int, int]]:
    """K x K regions as (r0, r1, c0, c1) with linearly spaced rounded boundaries."""
    rb = np.round(np.linspace(0, h, K + 1)).astype(int)
    cb = np.round(np.linspace(0, w, K + 1)).astype(int)
    regs = []
    for i in range(K):
        for j in range(K):
            if rb[i + 1] > rb[i] and cb[j + 1] > cb[j]:
                regs.append((rb[i], rb[i + 1], cb[j], cb[j + 1]))
    return regs


def allocate(scores: np.ndarray, sizes: np.ndarray, B: int) -> np.ndarray:
    G = len(scores)
    alloc = np.ones(G, dtype=int)
    rem = B - G
    if rem <= 0:
        return np.minimum(alloc, sizes)
    s = scores.astype(np.float64)
    if s.sum() <= np.finfo(np.float64).eps:
        s = np.ones(G)
    frac = rem * s / s.sum()
    add = np.floor(frac).astype(int)
    add = np.minimum(add, sizes - alloc)
    alloc += add
    left = B - alloc.sum()
    order = np.argsort(-(frac - np.floor(frac)))
    while left > 0:
        progressed = False
        for g in order:
            if left == 0:
                break
            if alloc[g] < sizes[g]:
                alloc[g] += 1; left -= 1; progressed = True
        if not progressed:
            break
    return alloc


def split_cells(region: Tuple[int, int, int, int], n: int) -> List[Tuple[int, int, int, int]]:
    cells = [region]
    while len(cells) < n:
        idx = max(range(len(cells)), key=lambda i: (cells[i][1] - cells[i][0]) * (cells[i][3] - cells[i][2]))
        r0, r1, c0, c1 = cells.pop(idx)
        H, W = r1 - r0, c1 - c0
        if H * W <= 1:
            cells.append((r0, r1, c0, c1)); break
        if H >= W and H > 1:
            m = r0 + H // 2
            cells += [(r0, m, c0, c1), (m, r1, c0, c1)]
        else:
            m = c0 + W // 2
            cells += [(r0, r1, c0, m), (r0, r1, m, c1)]
    return cells


def k_from_budget(B: int) -> int:
    # paper: B=32->K=4, 64->5, 128->8, 192->9 on a 24x24 grid; K ~ 0.7*sqrt(B)
    return max(2, int(round(0.7 * math.sqrt(B))))


class S2PruneLite(Compressor):
    """Pre-2026-10-23 re-implementation: Laplacian on the processed-size image, other rounding, tie-breaking and
    cell order than the official code, K = round(0.7 sqrt(B)), layer-0 KV cache not pruned."""
    name = "s2prune_lite"
    stage = "llm_layer"
    layer = 1

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        from PIL import Image
        img = ctx.image_spans.index((start, end)) if ctx.image_spans else 0
        t, h, w = ctx.grids[img]
        meta = ctx.metas[img]
        h1 = self._to_numpy(ctx.visual)[start:end]
        h0 = self._to_numpy(ctx.extra["visual_layer0_input"])[start:end]
        erc = np.linalg.norm(h1 - h0, axis=1)
        B = self.n_keep(end - start)
        K = min(k_from_budget(B), h, w)
        regs = grid_regions(h, w, K)
        # Laplacian variance per region on the processed-size grayscale image
        with Image.open(ctx.sample.image_paths[img]) as im:
            gray = np.asarray(im.convert("L").resize((meta.proc_w or w * 28, meta.proc_h or h * 28), Image.BICUBIC))
        lap = laplacian_variance_map(gray)
        ph, pw = gray.shape[0] / h, gray.shape[1] / w
        scores, sizes = [], []
        for (r0, r1, c0, c1) in regs:
            blk = lap[int(r0 * ph):int(math.ceil(r1 * ph)), int(c0 * pw):int(math.ceil(c1 * pw))]
            scores.append(float(blk.var()) if blk.size else 0.0)
            sizes.append((r1 - r0) * (c1 - c0))
        scores = np.array(scores); sizes = np.array(sizes)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + np.finfo(np.float32).eps)
        alloc = allocate(scores, sizes, B)
        keep: List[int] = []
        for reg, bg in zip(regs, alloc):
            for (r0, r1, c0, c1) in split_cells(reg, int(bg)):
                cand = [r * w + c for r in range(r0, r1) for c in range(c0, c1)]
                if cand:
                    keep.append(max(cand, key=lambda i: erc[i]))
        keep = sorted(set(keep))
        if len(keep) > B:   # safety: should not happen, but never exceed the budget
            keep = sorted(keep, key=lambda i: -erc[i])[:B]; keep.sort()
        return [start + i for i in keep]
