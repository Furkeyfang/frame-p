"""S2Prune on tiled input (InternVL, 2026-11-18; eval/methods/s2prune.py select_s2prune_tiled): our adaptation, checked
against its definition -- the official selection on the stitched tile grid and on the thumbnail grid, the budget split
in proportion to the token counts."""
import numpy as np
import pytest
from PIL import Image

from analysis.token_roles import mosaic_seq_index
from eval.methods import get_method
from eval.methods.base import CompressionContext
from eval.models.coords import ImageMeta
from eval.schema import Sample

torch = pytest.importorskip("torch")
SIDE = 16


def _image(seed=0, w=640, h=427):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), "RGB")


@pytest.mark.parametrize("cols,rows", [(1, 1), (2, 1), (3, 2), (2, 3), (4, 3)])
def test_tiled_raster_index_is_the_mosaic_layout(cols, rows):
    from eval.methods.s2prune import tiled_raster_index
    ix = tiled_raster_index(cols, rows, SIDE)
    assert ix.tolist() == mosaic_seq_index(cols, rows, SIDE).reshape(-1).tolist()
    assert sorted(ix.tolist()) == list(range(cols * rows * SIDE * SIDE))


@pytest.mark.parametrize("cols,rows,ratio", [(3, 2, 1 / 9), (3, 2, 1 / 18), (4, 3, 1 / 18), (2, 1, 1 / 3), (1, 2, 2 / 9)])
def test_tiled_selection_is_the_official_one_per_grid(cols, rows, ratio):
    from eval.methods.s2prune import (grid_size_for, largest_remainder_allocation, select_s2prune_tiled,
                                      select_s2prune_tokens, tiled_raster_index)
    n_mos = cols * rows * SIDE * SIDE
    n = n_mos + SIDE * SIDE
    budget = int(np.ceil(n * ratio - 1e-6))
    image = _image(cols * 10 + rows)
    scores = torch.from_numpy(np.random.default_rng(7).normal(size=n).astype(np.float32))
    sel, budgets, allocs = select_s2prune_tiled(scores, image, cols, rows, True, SIDE, budget)
    assert sel == sorted(set(sel)) and len(sel) == budget and 0 <= sel[0] and sel[-1] < n
    assert budgets == largest_remainder_allocation([n_mos, SIDE * SIDE], [n_mos, SIDE * SIDE], budget, minimum=1)
    assert sum(budgets) == budget and abs(budgets[1] - budget * SIDE * SIDE / n) < 1 and [sum(a) for a in allocs] == budgets
    ix = tiled_raster_index(cols, rows, SIDE)
    gh, gw = rows * SIDE, cols * SIDE
    ref_m, _ = select_s2prune_tokens(scores[ix], image, gh, gw, budgets[0], grid_size_for(budgets[0], gh, gw))
    ref_t, _ = select_s2prune_tokens(scores[n_mos:], image, SIDE, SIDE, budgets[1], grid_size_for(budgets[1], SIDE, SIDE))
    assert sel == sorted(ix[ref_m].tolist() + (n_mos + ref_t).tolist())
    assert sum(i >= n_mos for i in sel) == budgets[1]


def test_single_tile_is_the_official_selection():
    from eval.methods.s2prune import grid_size_for, select_s2prune_tiled, select_s2prune_tokens
    image = _image(3, 300, 300)
    scores = torch.from_numpy(np.random.default_rng(1).normal(size=SIDE * SIDE).astype(np.float32))
    sel, budgets, _ = select_s2prune_tiled(scores, image, 1, 1, False, SIDE, 29)
    ref, _ = select_s2prune_tokens(scores, image, SIDE, SIDE, 29, grid_size_for(29, SIDE, SIDE))
    assert sel == ref.tolist() and budgets == [29]


def test_tiled_score_count_and_budget_are_checked():
    from eval.methods.s2prune import select_s2prune_tiled
    image = _image(4)
    with pytest.raises(ValueError):
        select_s2prune_tiled(torch.zeros(3 * 256), image, 3, 1, True, SIDE, 40)       # thumbnail tokens missing
    with pytest.raises(ValueError):
        select_s2prune_tiled(torch.zeros(4 * 256), image, 3, 1, True, SIDE, 1)        # fewer tokens than grids


def test_compressor_uses_the_tile_layout(tmp_path):
    cols, rows = 3, 2
    n = (cols * rows + 1) * SIDE * SIDE
    rng = np.random.default_rng(5)
    img = tmp_path / "im.png"
    _image(9).save(img)
    s = Sample(bench_id="s", dataset="d", image_paths=[str(img)], prompt="the cat", answers=[[10, 10, 60, 60]],
               answer_image_idx=[0], widths=[640], heights=[427])
    m = ImageMeta(orig_w=640, orig_h=427, grid_h=None, grid_w=None)
    h1 = torch.from_numpy(rng.normal(size=(n, 8)).astype(np.float32))
    ctx = CompressionContext(stage="llm_layer", ratio=1 / 9, sample=s, metas=[m], visual=h1, image_spans=[(0, n)],
                             grids=[(cols * rows + 1, SIDE, SIDE)], layer=1)
    ctx.extra["visual_layer0_input"] = torch.from_numpy(rng.normal(size=(n, 8)).astype(np.float32))
    ctx.extra["tile_layouts"] = [(cols, rows, True)]
    comp = get_method("s2prune", 1 / 9, pos_policy="gather")
    comp.check_requirements(ctx)
    keep = comp.select(ctx)
    assert keep == sorted(set(keep)) and len(keep) == comp.n_keep(n) == 200
    gb = ctx.extra["s2prune_grid_budgets"][0]
    assert sum(gb) == 200 and sum(i >= cols * rows * 256 for i in keep) == gb[1] and gb[1] in (28, 29)
    from eval.methods.s2prune import select_s2prune_tiled
    erc = torch.linalg.vector_norm((h1 - ctx.extra["visual_layer0_input"]).float(), ord=2, dim=-1)
    with Image.open(img) as im:
        ref, _, _ = select_s2prune_tiled(erc, im.convert("RGB"), cols, rows, True, SIDE, 200)
    assert keep == ref
