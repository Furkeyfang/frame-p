import numpy as np
import pytest
from PIL import Image

from eval.schema import Sample
from eval.models.coords import ImageMeta
from eval.methods import get_method
from eval.methods.base import CompressionContext
from eval.methods.cdpruner import greedy_map_dpp
from eval.methods.s2prune import grid_regions, allocate, split_cells


def ctx_with(tmp_path, h=8, w=8, d=16, ratio=0.25, seed=0):
    rng = np.random.default_rng(seed)
    N = h * w
    img = tmp_path / "im.png"
    Image.fromarray(rng.integers(0, 255, (h * 28, w * 28), dtype=np.uint8)).save(img)
    s = Sample(bench_id="s", dataset="d", image_paths=[str(img)], prompt="the cat", answers=[[10, 10, 60, 60]],
               answer_image_idx=[0], widths=[w * 28], heights=[h * 28])
    metas = [ImageMeta(orig_w=w * 28, orig_h=h * 28, proc_w=w * 28, proc_h=h * 28, grid_h=h, grid_w=w)]
    c = CompressionContext(stage="llm_layer", ratio=ratio, sample=s, metas=metas, visual=rng.normal(size=(N, d)),
                           image_spans=[(0, N)], grids=[(1, h, w)], text=rng.normal(size=(5, d)),
                           attn_to_visual=rng.random(N), seed=seed)
    c.extra["visual_layer0_input"] = rng.normal(size=(N, d))
    c.extra["attn_text_to_visual"] = rng.random((5, N))
    c.extra["ivc_cos"] = rng.normal(size=N); c.extra["ivc_sin"] = rng.normal(size=N)
    return c


@pytest.mark.parametrize("name", ["cdpruner", "s2prune", "s2prune_lite", "ivcprune_lite", "sparsevlm_lite"])
def test_new_methods_respect_budget(tmp_path, name):
    ctx = ctx_with(tmp_path)
    m = get_method(name, 0.25)
    keep = m.select(ctx)
    assert keep == sorted(set(keep)) and all(0 <= i < 64 for i in keep)
    assert len(keep) == 16, (name, len(keep))


def test_cdpruner_is_deterministic_and_uses_text(tmp_path):
    ctx = ctx_with(tmp_path)
    a = get_method("cdpruner", 0.25).select(ctx)
    b = get_method("cdpruner", 0.25).select(ctx)
    assert a == b
    ctx.text = ctx.text * -1.0 + 3.0
    c = get_method("cdpruner", 0.25).select(ctx)
    assert a != c


def test_greedy_map_dpp_prefers_diverse_high_quality():
    f = np.array([[1, 0], [1, 0.01], [0, 1], [0.7, 0.7]], dtype=float)
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    L = f @ f.T
    S = greedy_map_dpp(L, 2).tolist()
    assert S == [0, 2] or S == [1, 2]   # near-duplicates (0,1) are never both chosen


def test_s2prune_structure_helpers():
    regs = grid_regions(8, 8, 2)
    assert len(regs) == 4 and regs[0] == (0, 4, 0, 4)
    alloc = allocate(np.array([0.0, 1.0, 0.5, 0.0]), np.array([16, 16, 16, 16]), 10)
    assert alloc.sum() == 10 and alloc.min() >= 1 and alloc[1] >= alloc[2] >= alloc[0]
    cells = split_cells((0, 4, 0, 4), 4)
    assert len(cells) == 4 and sum((r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in cells) == 16


def test_s2prune_keeps_one_token_per_region_at_least(tmp_path):
    ctx = ctx_with(tmp_path, ratio=0.0625)   # 4 tokens of 64 -> K=2 -> 4 regions
    keep = get_method("s2prune_lite", 0.0625).select(ctx)
    assert len(keep) == 4
    rows = {i // 8 < 4 for i in keep}; cols = {i % 8 < 4 for i in keep}
    assert rows == {True, False} and cols == {True, False}


# official S2Prune regression tests (S2Prune @b0ac197 tests/test_allocation.py), transcribed against our port
S2_GOLDEN_SELECTED_HASHES = {
    32: "df8362790cd6c23585723b17d9cb48ff9566e3ac1311c12ac80fa1c0343672a5",
    64: "832405ce160618fee8987947ef93b408d2579db9cc17cb3530474c72d3f4171c",
    128: "889bbf89aaa06b2bb06b8a669b0ad031afe5cbd6b36c64be43d3f8fd372e9b5a",
    192: "5f622bbcfe8c9f7023765f0ec9bfa498a7d26bb695b7545d5a2c1367a809bf1a",
}


def test_s2prune_official_golden_selection():
    import hashlib
    torch = pytest.importorskip("torch")
    from eval.methods.s2prune import select_s2prune_tokens, grid_size_for
    generator = np.random.default_rng(2026)
    image = Image.fromarray(generator.integers(0, 256, size=(97, 113, 3), dtype=np.uint8), "RGB")
    scores = torch.from_numpy(generator.normal(size=576).astype(np.float32))
    for budget, grid_size in ((32, 4), (64, 5), (128, 8), (192, 9)):
        assert grid_size_for(budget, 24, 24) == grid_size
        sel, alloc = select_s2prune_tokens(scores, image, 24, 24, budget, grid_size)
        assert hashlib.sha256(sel.cpu().numpy().tobytes()).hexdigest() == S2_GOLDEN_SELECTED_HASHES[budget]
        assert sum(alloc) == budget and sel.equal(sel.sort().values)


def test_s2prune_official_allocator_cases():
    from eval.methods.s2prune import build_coarse_regions, largest_remainder_allocation, recursive_region_cells
    for grid_size in (4, 5, 8, 9):
        coverage = np.zeros((24, 24), dtype=np.int64)
        regions = build_coarse_regions(24, 24, grid_size, grid_size)
        assert len(regions) == grid_size ** 2
        for r0, r1, c0, c1 in regions:
            coverage[r0:r1, c0:c1] += 1
        assert (coverage == 1).all()
    for budget in (1, 2, 5, 13, 56):
        coverage = np.zeros((7, 8), dtype=np.int64)
        cells = recursive_region_cells((2, 9, 3, 11), budget)
        assert len(cells) == budget
        for r0, r1, c0, c1 in cells:
            coverage[r0 - 2:r1 - 2, c0 - 3:c1 - 3] += 1
        assert (coverage == 1).all()
    assert largest_remainder_allocation([0.0, 0.0, 0.0, 0.0], [10, 10, 10, 10], budget=13) == [4, 3, 3, 3]
    assert largest_remainder_allocation([1.0, 2.0, 3.0], [10, 10, 10], budget=12) == [2, 4, 6]


def test_ivcprune_includes_ivc_set(tmp_path):
    ctx = ctx_with(tmp_path, ratio=0.5)
    m = get_method("ivcprune_lite", 0.5)
    keep = set(m.select(ctx))
    top_cos = set(np.argsort(-ctx.extra["ivc_cos"])[:6].tolist())
    assert top_cos <= keep and ctx.extra["ivc_source"] == "rope_exact"
