import numpy as np
import pytest

from eval.schema import Sample
from eval.models.coords import ImageMeta
from eval.methods import get_method, REGISTRY
from eval.methods.base import CompressionContext
from eval.methods.baselines import uniform_grid_indices
from eval.methods.position import ivc_indices


def make_ctx(n_images=1, h=8, w=8, d=16, ratio=0.25, seed=0, with_attn=True):
    rng = np.random.default_rng(seed)
    N = n_images * h * w
    s = Sample(bench_id="s1", dataset="d", image_paths=["a.jpg"] * n_images, prompt="the cat",
               answers=[[10, 10, 40, 40]], answer_image_idx=[0], widths=[80] * n_images, heights=[80] * n_images)
    metas = [ImageMeta(orig_w=80, orig_h=80, grid_h=h, grid_w=w) for _ in range(n_images)]
    spans = [(i * h * w, (i + 1) * h * w) for i in range(n_images)]
    return CompressionContext(stage="encoder", ratio=ratio, sample=s, metas=metas, visual=rng.normal(size=(N, d)),
                              image_spans=spans, grids=[(1, h, w)] * n_images,
                              attn_to_visual=rng.random(N) if with_attn else None, seed=seed)


NEEDS_EXTRA_CONTEXT = {"cdpruner", "cdpruner_lite", "s2prune", "s2prune_lite", "ivcprune", "ivcprune_lite", "sparsevlm", "sparsevlm_lite", "visionzip", "dart",
                       "vispruner"}   # covered in test_new_methods.py / test_layer_hooks_tiny.py
MULTI_STAGE = {"pdrop", "sparsevlm"}                                                  # covered by test_pdrop_official_schedule


@pytest.mark.parametrize("name", [n for n in REGISTRY if n not in ("none", "resize") and n not in NEEDS_EXTRA_CONTEXT | MULTI_STAGE])
def test_every_method_keeps_budget_and_sorted(name):
    ctx = make_ctx(ratio=0.25)
    ctx.stage = REGISTRY[name].stage
    m = get_method(name, 0.25)
    keep = m.select(ctx)
    assert keep == sorted(set(keep))
    assert len(keep) == m.n_keep(64) == 16
    assert all(0 <= i < 64 for i in keep)


def test_random_is_seeded_and_differs_across_seeds():
    ctx = make_ctx()
    a = get_method("random", 0.5, seed=0).select(ctx)
    b = get_method("random", 0.5, seed=0).select(ctx)
    c = get_method("random", 0.5, seed=1).select(ctx)
    assert a == b and a != c


def test_grid_is_spatially_uniform():
    idx = uniform_grid_indices(8, 8, 16)
    rows = sorted({i // 8 for i in idx}); cols = sorted({i % 8 for i in idx})
    assert len(idx) == 16 and len(rows) == 4 and len(cols) == 4


def test_per_image_quota_multi_image():
    ctx = make_ctx(n_images=2, ratio=0.25)
    keep = get_method("divprune", 0.25).select(ctx)
    assert sum(1 for i in keep if i < 64) == 16 and sum(1 for i in keep if i >= 64) == 16


def test_fastv_requires_attention():
    ctx = make_ctx(with_attn=False); ctx.stage = "llm_layer"
    with pytest.raises(RuntimeError):
        m = get_method("fastv", 0.25); m.check_requirements(ctx)


def test_fastv_picks_top_attention():
    ctx = make_ctx(ratio=0.25); ctx.stage = "llm_layer"
    keep = get_method("fastv", 0.25).select(ctx)
    top = set(np.argsort(-ctx.attn_to_visual)[:16].tolist())
    assert set(keep) == top


def test_anchor_quota_forces_gt_ring_tokens():
    ctx = make_ctx(ratio=0.5)
    m = get_method("random+gtring50", 0.5, seed=3)
    keep = set(m.select(ctx))
    from eval.models.coords import box_to_token_mask
    ring = box_to_token_mask([10, 10, 40, 40], ctx.metas[0], ring=1)
    k_anchor = min(len(ring), round(32 * 0.5))
    assert len(keep) == 32 and len(keep & set(ring)) >= k_anchor
    assert m.name == "random+gtring50" and m.keep_position_ids is False


def test_kpid_propagates_through_tag():
    m = get_method("divprune", 0.25, keep_position_ids=True)
    assert m.tag == "divprune_kpid"


def test_ivc_indices_are_ruler_lines():
    idx = ivc_indices(8, 8, frac=0.125)
    rows = {i // 8 for i in idx}; cols = {i % 8 for i in idx}
    # union of a few full rows and full columns
    assert any(sum(1 for i in idx if i // 8 == r) == 8 for r in rows)
    assert any(sum(1 for i in idx if i % 8 == c) == 8 for c in cols)


def test_vispruner_incremental_matches_full_recompute():
    """The incremental running-max greedy must pick exactly what the O(k^2) recompute picked."""
    from eval.methods.visual_cue import VisPruner, _saliency      # legacy vispruner_norm
    from eval.methods.diversity import _normed
    ctx = make_ctx(h=10, w=10, d=24, ratio=0.3, seed=5)
    m = VisPruner(0.3)
    fast = m.select(ctx)
    # reference: original implementation
    feats = ctx.visual
    n = feats.shape[0]; k = m.n_keep(n); k_imp = max(1, int(round(k * m.alpha)))
    s = np.linalg.norm(feats, axis=1)
    imp = set(np.argpartition(-s, k_imp - 1)[:k_imp].tolist())
    rest = [i for i in range(n) if i not in imp]
    f = _normed(feats); chosen = list(imp)
    while len(chosen) < k and rest:
        sims = (f[rest] @ f[chosen].T).max(1)
        chosen.append(rest.pop(int(np.argmin(sims))))
    assert fast == sorted(chosen)


def _official_divprune_reference(visual_feature_vectors, image_feature_length, threshold_ratio):
    """divprune @799e2d9 LLaVA/llava/model/llava_arch.py lines 147-170 (pairwise_cosine_similarity + DivPrune),
    transcribed."""
    import torch
    norm_matrix = visual_feature_vectors / visual_feature_vectors.norm(dim=1, keepdim=True)
    cosine_matrix = 1.0 - torch.mm(norm_matrix, norm_matrix.t())
    threshold_terms = int(round(threshold_ratio * image_feature_length))
    s = torch.empty(threshold_terms, dtype=torch.long, device=visual_feature_vectors.device)
    for i in range(threshold_terms):
        if i == 0:
            m2 = cosine_matrix
        else:
            m2 = torch.index_select(cosine_matrix, 0, torch.index_select(s, 0, torch.arange(0, i, device=cosine_matrix.device)))
        if i == 0:
            scores = torch.topk(m2, 2, dim=0, largest=False).values[1, :]
        else:
            scores = torch.min(m2, dim=0).values
        s[i] = torch.argmax(scores)
    return s


@pytest.mark.parametrize("n,k,dtype", [(64, 16, "float32"), (300, 30, "float32"), (576, 56, "bfloat16"),
                                       (40, 39, "float32")])
def test_divprune_matches_official_code(n, k, dtype):
    torch = pytest.importorskip("torch")
    from eval.methods.diversity import divprune_official
    g = torch.Generator().manual_seed(n)
    x = torch.randn(n, 32, generator=g)
    x[5] = x[7]                                          # an exact duplicate pair
    x = x.to(getattr(torch, dtype))
    ref = _official_divprune_reference(x, n, k / n)
    assert torch.equal(divprune_official(x, k), ref)
    ctx = make_ctx(h=1, w=n, d=32, ratio=k / n)
    ctx.visual = x
    keep = get_method("divprune", k / n).select(ctx)                 # budget n_keep = ceil (official: round)
    assert keep == sorted(divprune_official(x, len(keep)).tolist())


def test_divprune_never_reselects():
    from eval.methods.diversity import farthest_point_select
    x = np.repeat(np.random.default_rng(0).normal(size=(5, 8)), 4, axis=0)   # 20 rows, 5 unique
    sel = farthest_point_select(x, 10, seed=0)
    assert len(set(sel.tolist())) == 10


def test_spread_order_prefix_is_spread():
    from eval.methods.position import spread_order
    idx = list(range(100))
    pre = sorted(spread_order(idx)[:10])
    assert len(set(pre)) == 10 and pre[0] < 15 and pre[-1] > 80   # not a contiguous head


def test_anchor_quota_truncation_covers_whole_box():
    """With a quota smaller than the box, kept anchors must span the box, not its top rows."""
    ctx = make_ctx(h=16, w=16, ratio=0.1)                          # 26 kept of 256
    ctx.sample.answers = [[0, 0, 80, 80]]; ctx.metas[0] = ImageMeta(orig_w=80, orig_h=80, grid_h=16, grid_w=16)
    m = get_method("random+gtbox50", 0.1, seed=1)                  # 13 anchor slots << 256 box tokens
    keep = m.select(ctx)
    rows = sorted({i // 16 for i in keep})
    assert rows[0] <= 3 and rows[-1] >= 12


def test_random_is_reproducible_across_processes():
    import subprocess, sys, json
    code = ("import sys; sys.path.insert(0, '.'); from tests.test_methods import make_ctx; "
            "from eval.methods import get_method; import json; print(json.dumps(get_method('random', 0.25, seed=2).select(make_ctx())))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=".").stdout.strip() for _ in range(3)}
    assert len(outs) == 1 and outs != {""}


def test_hybrid_spec_splits_ratio():
    m = get_method("hyb-divprune", 1 / 9, keep_position_ids=True)
    assert abs(m.ratio - 1 / 3) < 1e-9 and abs(m.pre_resize - 1 / 3) < 1e-9
    assert m.tag == "hyb-divprune_kpid" and m.stage == "encoder"
    import pytest as _p
    with _p.raises(ValueError):
        get_method("hyb-resize", 1 / 9)


def test_upscale_spec_divides_the_ratio():
    """up<f>-<spec>: the inner method keeps r / f of the f x upscaled input; r = f keeps every token."""
    m = get_method("up4-frame-r25-qd75", 1 / 9, pos_policy="gather")
    assert abs(m.ratio - 1 / 36) < 1e-12 and m.pre_resize == 4.0 and m.tag == "up4-frame-r25-qd75_kpid"
    assert m.n_keep(4 * 980) == 109 and get_method("frame-r25-qd75", 1 / 9).n_keep(980) == 109
    full = get_method("up4-frame-r0-qd75", 4.0, pos_policy="gather")
    assert full.ratio == 1.0 and full.n_keep(3920) == 3920 and full.always_apply and m.always_apply
    assert getattr(get_method("frame-r25-qd75", 1 / 9), "pre_resize", None) is None      # plain specs untouched
    import pytest as _p
    for bad in ("up4-resize", "up1-frame-r0"):
        with _p.raises(ValueError):
            get_method(bad, 1 / 9)


def test_qwen_prepare_upscales_only_above_ratio_one(monkeypatch):
    """_prepare(resize_ratio > 1) sets min = max = ratio x the default pixels (images below the cap are enlarged);
    resize_ratio <= 1 (the resize baseline) and None (every other method) keep their settings."""
    import sys
    import types
    from eval.models.coords import smart_resize_qwen
    from eval.models.qwen25vl import Qwen25VL
    from eval.schema import Sample
    seen = []
    fake = types.ModuleType("qwen_vl_utils")

    def process_vision_info(messages, image_patch_size=14):
        seen.append([dict(c) for c in messages[0]["content"] if c["type"] == "image"])
        raise RuntimeError("stop")                          # nothing after the message dicts matters here
    fake.process_vision_info = process_vision_info
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", fake)
    ad = Qwen25VL("x")
    ad.patch, ad.merge = 14, 2
    ad.processor = types.SimpleNamespace(apply_chat_template=lambda m, tokenize=False, add_generation_prompt=True: "t")
    s = Sample(bench_id="b", dataset="d", image_paths=["im.png"], prompt="p", answers=[[0, 0, 1, 1]],
               answer_image_idx=[0], widths=[640], heights=[480])
    hb, wb = smart_resize_qwen(480, 640, factor=28, min_pixels=ad.min_pixels, max_pixels=ad.max_pixels)
    for ratio, lo, hi in ((4.0, int(4.0 * hb * wb), int(4.0 * hb * wb)), (1 / 9, 28 * 28, int(hb * wb / 9)),
                          (None, ad.min_pixels, ad.max_pixels)):
        seen.clear()
        try:
            ad._prepare(s, False, resize_ratio=ratio)
        except RuntimeError:
            pass
        c = seen[0][0]
        assert (c["min_pixels"], c["max_pixels"]) == (lo, hi), ratio
    monkeypatch.delitem(sys.modules, "qwen_vl_utils")
    try:
        from qwen_vl_utils import smart_resize as real                 # the installed package
    except Exception:
        return
    h, w = real(480, 640, factor=28, min_pixels=int(4.0 * hb * wb), max_pixels=int(4.0 * hb * wb))
    assert 3.6 < h * w / (hb * wb) < 4.4                                # enlarged to ~4 x the default pixels


def test_internvl_resize_is_token_matched_per_image():
    from types import SimpleNamespace
    from eval.models.internvl import InternVL
    from eval.models.internvl_preprocess import tile_layout
    m = InternVL.__new__(InternVL)
    m.max_tiles, m.tile = 12, 448

    def tiles(s, mn):
        c, r, th = tile_layout(s.widths[0], s.heights[0], max_num=mn, image_size=448)
        return c * r + int(th)
    for w, h in ((1280, 960), (1920, 1080), (800, 800)):
        s = SimpleNamespace(widths=[w], heights=[h])
        _, full = m.resize_max_tiles(s, 1.0)
        prev = full
        for r in (1 / 3, 2 / 9, 1 / 9, 1 / 18):
            mn, f = m.resize_max_tiles(s, r)
            n = tiles(s, mn)
            assert f == full and n <= prev                      # monotone in the ratio
            assert n <= r * full or n == 1                      # never above budget, except the one-tile floor
            prev = n
    s = SimpleNamespace(widths=[1920], heights=[1080])          # 16:9 -> 4x2 + thumbnail = 9; 1/3 -> 2x1 + thumbnail
    assert tiles(s, m.resize_max_tiles(s, 1 / 3)[0]) == 3


def test_late_drop_keeps_the_encoder_selection():
    import numpy as np
    from eval.methods import get_method
    from eval.methods.base import CompressionContext
    from eval.schema import Sample
    s = Sample(bench_id="late0", dataset="x", image_paths=["a.jpg"], prompt="p", answers=[[0, 0, 10, 10]],
               answer_image_idx=[0], widths=[100], heights=[100])
    emb = np.random.default_rng(0).normal(size=(64, 16)).astype("float32")
    for base in ("random", "divprune"):
        enc = get_method(base, 1 / 9, keep_position_ids=True)
        late = get_method(f"late4-{base}", 1 / 9, keep_position_ids=True)
        assert late.stage == "llm_layer" and late.layer == 4 and late.tag == f"late4-{base}_kpid"
        ectx = CompressionContext(stage="encoder", ratio=1 / 9, sample=s, metas=[], visual=emb,
                                  image_spans=[(0, 64)], grids=[(1, 8, 8)])
        lctx = CompressionContext(stage="llm_layer", ratio=1 / 9, sample=s, metas=[], visual=emb * 0 + 1.0,
                                  image_spans=[(0, 64)], grids=[(1, 8, 8)], layer=4)
        lctx.extra["visual_layer0_input"] = emb
        assert late.select(lctx) == enc.select(ectx)          # same tokens, only the drop layer differs
    from analysis.flops_view import cell_flops, CFG
    f0, f4 = cell_flops("divprune", 1 / 9, 514, CFG["qwen2.5-vl-7b"]), cell_flops("late4-divprune", 1 / 9, 514, CFG["qwen2.5-vl-7b"])
    assert f0 < f4 < 1.0


def test_late0_is_the_encoder_method_with_its_own_tag():
    from eval.methods import get_method
    m = get_method("late0-random", 1 / 9, keep_position_ids=True)
    assert m.stage == "encoder" and m.tag == "late0-random_kpid"


def test_pdrop_official_schedule():
    """Official PyramidDrop: 4 equal stages, keep int(N * lambda^(s+1)) of the ORIGINAL count, top-k by the query's
    attention, survivors in order; lambda = 0.5 at ratio 1/8 (scripts/v1_5/pdrop_eval: [0.5, 0.25, 0.125])."""
    import numpy as np
    from eval.methods.base import CompressionContext
    m = get_method("pdrop", 1 / 8)
    assert abs(m.lam - 0.5) < 1e-9 and m.ratio_list == [1.0, 0.5, 0.25, 0.125]
    assert m.stages_for(32) == [8, 16, 24] and m.stages_for(28) == [7, 14, 21] and m.stages_for(36) == [9, 18, 27]
    rng = np.random.default_rng(0)
    alive = list(range(576))
    for si, expect in enumerate((288, 144, 72)):
        a = rng.random(len(alive))
        ctx = CompressionContext(stage="llm_layer", ratio=1 / 8, sample=None, metas=[], visual=np.zeros((len(alive), 4)),
                                 image_spans=[(0, len(alive))], grids=[(1, 24, 24)], attn_to_visual=a)
        ctx.extra.update(n_visual_full=576, full_spans=[(0, 576)])
        keep = m.select_stage(ctx, si)
        assert len(keep) == expect and keep == sorted(keep)
        assert set(keep) == set(np.argsort(-a)[:expect].tolist())       # exactly the top-k of the scores
        alive = [alive[i] for i in keep]
