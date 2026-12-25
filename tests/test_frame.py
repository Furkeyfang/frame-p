"""FRAME (eval/methods/frame.py): spread orders, spec parsing, the per-image selection, and the whole method through
the adapters' own layer-pruning paths on tiny random models (CPU, float32; helpers of tests/test_fastv_rows.py).

Checked:
1. spread_1d / spread_2d are scripts/make_oracle_sets' orders (the oracles RhT / THhP the method is built from);
2. spec parsing and defaults; every variant gets its own name (= prediction directory);
3. select_one on synthetic scores: exactly n_keep(N) tokens, the frame is the first |F| tokens of the carrier's spread
   order (row 0 for a single grid, the thumbnail lattice for a tiled image, the tile itself without a thumbnail),
   |F| = min(round(ref B), carrier cap, B - 1), and the evidence is the top of the remaining scores (smoothing
   included);
4. through the adapters (Qwen2.5-VL, Qwen3-VL, InternVL-like; both position policies, several layouts and ratios):
   "frame-k2-r0-qlast" (no frame, the last prompt token's row) keeps exactly fastv_rows' tokens, so the query-row
   plumbing reproduces FastV's scores; with a frame, the kept set contains the frame and has n_keep tokens per image;
   the text-query variant runs and keeps n_keep tokens; and the KV caches of layers < K are pruned (the decode of
   frame-k2-r0-qlast differs from fastv_rows only through that pruning, so the kept sets, not the decodes, are compared).
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.methods import get_method                                    # noqa: E402
from eval.methods.frame import FRAME, spread_1d, spread_2d, frame_order  # noqa: E402


# ------------------------------------------------------------------------------------------------ orders / spec
def test_spread_orders_match_the_oracles():
    from scripts.make_oracle_sets import spread_1d as o1, spread_2d as o2
    for n in list(range(1, 40)) + [64, 100]:
        assert spread_1d(n) == o1(n), n
        assert sorted(spread_1d(n)) == list(range(n))
    for side in (2, 4, 8, 16):
        assert spread_2d(side) == o2(side), side
        assert sorted(spread_2d(side)) == list(range(side * side))


def test_spec_parsing():
    f = get_method("frame", 1 / 9, pos_policy="gather")
    assert isinstance(f, FRAME) and (f.layer, f.ref, f.query, f.smooth, f.frame, f.cap) == (None, 0.5, "text", 0.0,
                                                                                         "auto", 0.5)
    assert f.tag == "frame_kpid" and f.prune_earlier_kv and f.needs_prev_layer_query_rows
    g = get_method("frame-k2-r25-qlast-s10-frow0-c100", 1 / 18, pos_policy="gather")
    assert (g.layer, g.ref, g.query, g.smooth, g.frame, g.cap) == (2, 0.25, "last", 1.0, "row0", 1.0)
    assert g.tag == "frame-k2-r25-qlast-s10-frow0-c100_kpid"
    assert get_method("frame-k16", 1 / 9).layer_for(28, "qwen2.5-vl") == 16
    assert get_method("frame", 1 / 9).layer_for(28, "qwen2.5-vl") == 16          # IVC-Prune's depth
    assert get_method("frame", 1 / 9).layer_for(36, "internvl3.5") == 18
    with pytest.raises(KeyError):
        get_method("frame-z3", 1 / 9)


# ------------------------------------------------------------------------------------------------ selection
@pytest.mark.parametrize("grid,tiles", [((1, 6, 10), None), ((1, 9, 5), None), ((3, 4, 4), (2, 1, True)),
                                        ((1, 4, 4), (1, 1, False)), ((7, 16, 16), (3, 2, True))])
@pytest.mark.parametrize("ratio", [1 / 3, 1 / 9, 1 / 18])
@pytest.mark.parametrize("ref,smooth", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (1.0, 0.0)])
def test_select_one(grid, tiles, ratio, ref, smooth):
    t, h, w = grid
    n = t * h * w
    sc = torch.rand(n, generator=torch.Generator().manual_seed(n + int(100 * ref)))
    f = FRAME(ratio, ref=ref, smooth=smooth, pos_policy="gather")
    keep = f.select_one(sc, grid, tiles)
    B = f.n_keep(n)
    assert len(keep) == B == len(set(keep)) and keep == sorted(keep) and all(0 <= i < n for i in keep)
    kind = "lat" if tiles is not None else "row0"
    order = frame_order(grid, kind, 0.5)
    if kind == "row0":
        assert order == spread_1d(w)[:-(-w // 2)]
    else:
        off = (t - 1) * h * w if t > 1 else 0
        assert order == [off + i for i in spread_2d(h)]
    n_f = min(int(round(ref * B)), len(order), max(0, B - 1))
    frame = set(order[:n_f])
    assert frame <= set(keep)
    rest = [i for i in range(n) if i not in frame]
    s = sc.clone()
    if smooth:
        for v in range(t):
            x = sc[v * h * w:(v + 1) * h * w].view(1, 1, h, w)
            s[v * h * w:(v + 1) * h * w] += smooth * torch.nn.functional.avg_pool2d(
                x, 3, stride=1, padding=1, count_include_pad=False).view(-1)
    top = sorted(rest, key=lambda i: -float(s[i]))[:B - n_f]
    assert set(keep) == frame | set(top)


def test_frame_none_is_pure_evidence():
    sc = torch.rand(60, generator=torch.Generator().manual_seed(1))
    f = FRAME(1 / 9, frame="none")
    assert f.select_one(sc, (1, 6, 10), None) == sorted(sc.topk(f.n_keep(60)).indices.tolist())


# ------------------------------------------------------------------------------------------------ through the adapters
from test_fastv_rows import _run, Q_LAYOUTS, IVL_LAYOUTS        # noqa: E402

CASES = [("q25", k) for k in Q_LAYOUTS] + [("q3", k) for k in Q_LAYOUTS] + [("ivl", k) for k in IVL_LAYOUTS]


@pytest.mark.parametrize("policy", ["reindex", "gather"])
@pytest.mark.parametrize("family,layout_key", CASES)
def test_frame_r0_last_keeps_fastv_rows_tokens(family, layout_key, policy):
    for seed in (0, 1):
        for ratio in (0.25, 1 / 9):
            a = _run(family, "eager", "fastv_rows", policy, ratio, layout_key, seed)
            b = _run(family, "eager", "frame-k2-r0-qlast", policy, ratio, layout_key, seed)
            assert a[1] == b[1], (family, layout_key, policy, seed, ratio)
            assert torch.equal(a[2].float(), b[2].float())          # ctx.attn_to_visual handed to the selection


def _spans_and_grids(family, layout_key):
    if family == "ivl":
        n_t = [c * r + int(t) for (c, r, t) in IVL_LAYOUTS[layout_key]]
        grids = [(n, 4, 4) for n in n_t]
        tiles = IVL_LAYOUTS[layout_key]
    else:
        grids = [(1, h // 2, w // 2) for (h, w) in Q_LAYOUTS[layout_key]]
        tiles = [None] * len(grids)
    spans, off = [], 0
    for g in grids:
        n = g[0] * g[1] * g[2]
        spans.append((off, off + n)); off += n
    return spans, grids, tiles


@pytest.mark.parametrize("method", ["frame-k2", "frame-k2-qlast-s10", "frame-k3-r100"])
@pytest.mark.parametrize("family,layout_key", CASES)
def test_frame_keeps_the_frame_and_the_budget(family, layout_key, method):
    spans, grids, tiles = _spans_and_grids(family, layout_key)
    for seed in (0, 1):
        for ratio in (0.25, 1 / 9):
            text, kept, scores, _ = _run(family, "eager", method, "gather", ratio, layout_key, seed)
            f = get_method(method, ratio, pos_policy="gather")
            assert isinstance(text, str) and len(kept) == len(set(kept))
            for (s, e), g, tl in zip(spans, grids, tiles):
                mine = [i - s for i in kept if s <= i < e]
                B = f.n_keep(e - s)
                assert len(mine) == B, (family, layout_key, method, B, len(mine))
                order = frame_order(g, "lat" if family == "ivl" else "row0", f.cap)
                n_f = min(int(round(f.ref * B)), len(order), max(0, B - 1))
                assert set(order[:n_f]) <= set(mine)


def test_frame_prunes_earlier_kv():
    """Layers < K hold only the kept tokens' keys after prefill (IVC-Prune style), unlike fastv_rows."""
    from eval.models import qwen25vl as q
    seen = {}
    orig = q._prune_cache

    def spy(cache, j, new_seq):
        seen["called"] = (j, int(new_seq.numel()))
        return orig(cache, j, new_seq)
    q._prune_cache = spy
    try:
        _run("q25", "eager", "frame-k3", "gather", 1 / 9, "one", 0)
    finally:
        q._prune_cache = orig
    assert seen.get("called") and seen["called"][0] == 3


# ------------------------------------------------------------------------------------------------ -e val (IVC-Prune score)
def test_spec_evidence_option():
    f = get_method("frame-ev", 1 / 9, pos_policy="gather")
    assert f.evidence == "val" and f.needs_prev_layer_values and f.tag == "frame-ev_kpid"
    assert get_method("frame-k16", 1 / 9).evidence == "att" and not get_method("frame-k16", 1 / 9).needs_prev_layer_values


def test_select_one_takes_seeds_first():
    sc = torch.rand(60, generator=torch.Generator().manual_seed(3))
    f = FRAME(1 / 9, frame="none", evidence="val")
    low = sorted(range(60), key=lambda i: float(sc[i]))[:2]           # two lowest-scored tokens as seeds
    keep = f.select_one(sc, (1, 6, 10), None, seeds=low)
    B = f.n_keep(60)
    assert set(low) <= set(keep) and len(keep) == B
    rest = sorted((i for i in range(60) if i not in low), key=lambda i: -float(sc[i]))[:B - 2]
    assert set(keep) == set(low) | set(rest)


def _run_comp(family, comp, layout_key, seed):
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS[layout_key], seed, 14 if family == "q25" else 16)
    return _qwen_adapter(family, model, inputs, grids)._generate_layer_pruned(None, False, comp)


@pytest.mark.parametrize("family,layout_key", [("q25", k) for k in Q_LAYOUTS] + [("q3", k) for k in Q_LAYOUTS])
def test_frame_none_val_is_ivcprune_without_ivc_tokens(family, layout_key):
    """frame -fnone -e val keeps exactly the official IVC-Prune selection with no IVC (cos / sin) tokens."""
    from eval.methods.ivcprune import IVCPrune
    for seed in (0, 1):
        for ratio in (0.25, 1 / 9):
            a = _run_comp(family, IVCPrune(ratio, layer=3, ivc_frac=0.0, pos_policy="gather"), layout_key, seed)
            b = _run_comp(family, get_method("frame-k3-fnone-ev", ratio, pos_policy="gather"), layout_key, seed)
            assert a.kept_indices == b.kept_indices, (family, layout_key, seed, ratio)
            assert a.text == b.text                                   # same tokens, both prune the earlier KV


@pytest.mark.parametrize("family,layout_key", CASES)
def test_frame_val_keeps_the_frame_and_the_budget(family, layout_key):
    spans, grids, tiles = _spans_and_grids(family, layout_key)
    for ratio in (0.25, 1 / 9):
        text, kept, _, _ = _run(family, "eager", "frame-k3-ev", "gather", ratio, layout_key, 0)
        f = get_method("frame-k3-ev", ratio, pos_policy="gather")
        for (s, e), g, tl in zip(spans, grids, tiles):
            mine = [i - s for i in kept if s <= i < e]
            B = f.n_keep(e - s)
            assert len(mine) == B
            order = frame_order(g, "lat" if family == "ivl" else "row0", f.cap)
            assert set(order[:min(int(round(f.ref * B)), len(order), max(0, B - 1))]) <= set(mine)


# ------------------------------------------------------------------------------------------------ -e h (localization heads)
def _heads_file(d, model, ranked):
    import json
    (d / f"{model}.json").write_text(json.dumps({"model": model, "ranked": [[l, h, 1.0 - 0.01 * i]
                                                                           for i, (l, h) in enumerate(ranked)]}))


def test_spec_heads_option(tmp_path):
    f = get_method("frame-eh", 1 / 9, pos_policy="gather")
    assert f.evidence == "head" and f.n_heads == 16 and f.tag == "frame-eh_kpid" and not f.needs_prev_layer_values
    assert get_method("frame-k3-eh-h2", 1 / 9).n_heads == 2
    with pytest.raises(KeyError):
        get_method("frame-h8", 1 / 9)                                      # -h needs -eh
    assert get_method("frame-k16", 1 / 9).query_row_layers(28, "m") == []
    _heads_file(tmp_path, "m", [(5, 1), (20, 0), (2, 3), (15, 2), (2, 0)])
    g = FRAME(1 / 9, layer=16, evidence="head", n_heads=3, heads_dir=tmp_path)
    assert g.query_row_layers(28, "m") == [2, 5, 15] and g._heads == [(5, 1), (2, 3), (15, 2)]   # layer 20 >= K dropped
    with pytest.raises(ValueError):
        FRAME(1 / 9, layer=16, evidence="head", n_heads=5, heads_dir=tmp_path).query_row_layers(28, "m")
    with pytest.raises(FileNotFoundError):
        FRAME(1 / 9, evidence="head", heads_dir=tmp_path).query_row_layers(28, "other")


def test_head_scores_normalize_each_head():
    from eval.methods.frame import head_attention, head_scores
    g = torch.Generator().manual_seed(0)
    A = {l: torch.softmax(torch.randn(1, 4, 3, 30, generator=g), -1) for l in range(3)}
    vis = torch.arange(5, 25)
    x = head_attention(A[1], vis)
    assert x.shape == (4, 20) and torch.allclose(x.sum(-1), torch.ones(4))
    ref = (A[1][0, 2][:, vis] / A[1][0, 2][:, vis].sum(-1, keepdim=True)).mean(0)
    assert torch.allclose(x[2], ref)
    s = head_scores(lambda l, rows: A[l], [(1, 2), (0, 1), (1, 0)], [0, 1, 2], vis)
    want = (head_attention(A[1], vis)[2] + head_attention(A[0], vis)[1] + head_attention(A[1], vis)[0]) / 3
    assert torch.allclose(s, want)


@pytest.mark.parametrize("family,layout_key", [("q25", k) for k in Q_LAYOUTS] + [("q3", k) for k in Q_LAYOUTS])
def test_layer_query_rows_are_the_layers_own_rows(family, layout_key):
    """ctx.extra["layer_query_rows"](l, rows) equals layer l's eager attention map in an uncompressed forward."""
    from test_fastv_rows import _capture_layer_io
    got = {}

    class Spy(FRAME):
        def query_row_layers(self, n_layers, model=""):
            return [0, 1, 2]

        def select_stage(self, ctx, si):
            q = int(ctx.extra["seq_query_pos"])
            got["rows"] = [q - 3, q - 1, q]
            for l in (0, 1, 2):
                got[l] = ctx.extra["layer_query_rows"](l, got["rows"]).clone()
            got["prev"] = ctx.extra["prev_layer_query_rows"](got["rows"]).clone()
            return super().select_stage(ctx, si)
    _run_comp(family, Spy(1 / 9, layer=3, pos_policy="gather"), layout_key, 0)
    _, _, _, maps, _ = _capture_layer_io(family, 0, layout_key)
    for l in (0, 1, 2):
        assert torch.allclose(got[l], maps[l][:, :, got["rows"]], atol=1e-6), l
    assert torch.equal(got[2], got["prev"])


@pytest.mark.parametrize("family,layout_key", CASES)
def test_frame_heads_keeps_the_frame_and_the_budget(family, layout_key, tmp_path, monkeypatch):
    from eval.methods import frame as fm
    monkeypatch.setattr(fm, "HEADS_DIR", tmp_path)
    for model in ("qwen2.5-vl", "qwen3-vl", "internvl"):
        _heads_file(tmp_path, model, [(2, 1), (0, 3), (1, 0), (2, 2), (5, 0)])
    spans, grids, tiles = _spans_and_grids(family, layout_key)
    for ratio in (0.25, 1 / 9):
        text, kept, _, _ = _run(family, "eager", "frame-k3-eh-h3", "gather", ratio, layout_key, 0)
        f = get_method("frame-k3-eh-h3", ratio, pos_policy="gather")
        for (s, e), g, tl in zip(spans, grids, tiles):
            mine = [i - s for i in kept if s <= i < e]
            B = f.n_keep(e - s)
            assert len(mine) == B
            order = frame_order(g, "lat" if family == "ivl" else "row0", f.cap)
            assert set(order[:min(int(round(f.ref * B)), len(order), max(0, B - 1))]) <= set(mine)


def test_frame_heads_selects_the_heads_top_tokens(tmp_path, monkeypatch):
    """No frame, one image: the kept tokens are the top-B of head_scores over the listed heads."""
    from eval.methods import frame as fm
    from eval.methods.frame import head_scores
    monkeypatch.setattr(fm, "HEADS_DIR", tmp_path)
    _heads_file(tmp_path, "qwen2.5-vl", [(1, 2), (0, 0)])
    seen = {}

    class Spy(FRAME):
        def select_stage(self, ctx, si):
            vis = ctx.extra["seq_vis_pos"]
            rows = self.query_rows(ctx, 0, len(vis))
            seen["sc"] = head_scores(ctx.extra["layer_query_rows"], [(1, 2), (0, 0)], rows, vis)
            return super().select_stage(ctx, si)
    comp = Spy(1 / 9, layer=3, evidence="head", n_heads=2, frame="none", pos_policy="gather")
    out = _run_comp("q25", comp, "one", 0)
    B = comp.n_keep(len(seen["sc"]))
    assert out.kept_indices == sorted(seen["sc"].topk(B).indices.tolist())


# ------------------------------------------------------------------------------------------------ scripts/locate_heads
def test_gt_offsets_match_the_role_maps():
    import numpy as np
    from eval.schema import Sample
    from scripts.locate_heads import gt_offsets
    from scripts.make_role_sets import Item
    from scripts.make_xarch_sets import TiledItem
    for (W, H, box) in ((640, 480, [100, 50, 300, 200]), (1000, 700, [0, 0, 999, 10]), (333, 800, [10, 700, 20, 799])):
        s = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[box], answer_image_idx=[0],
                   widths=[W], heights=[H])
        assert np.array_equal(gt_offsets(s, (1, 17, 23), None), np.sort(Item(s, 17, 23).G))
        for tl in ((3, 2, True), (1, 1, False), (2, 4, True)):
            it = TiledItem(s, *tl)
            assert np.array_equal(gt_offsets(s, (tl[0] * tl[1] + int(tl[2]), 16, 16), tl), np.sort(it.G))
    s2 = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[[0, 0, 10, 10], [600, 400, 640, 480]],
                answer_image_idx=[0, 0], widths=[640], heights=[480])
    assert list(gt_offsets(s2, (1, 4, 4), None)) == [0, 15]                  # union of both boxes


def test_hits_and_rank():
    import numpy as np
    from scripts.locate_heads import hits, rank
    sc = torch.tensor([[0.9, 0.1, 0.8, 0.0, 0.5], [0.0, 0.1, 0.2, 0.9, 0.8]])
    h2, h1 = hits(sc, np.array([0, 2]), [2, 1])
    assert np.allclose(h2, [1.0, 0.0]) and np.allclose(h1, [1.0, 0.0])
    recs = [dict(hit9=np.array([[0.1, 0.9], [0.5, 0.2]]), hit18=np.array([[0.1, 0.7], [0.5, 0.2]]))] * 2
    assert [(l, h) for (l, h, _) in rank(recs, 2)] == [(0, 1), (1, 0), (1, 1), (0, 0)]
    assert [(l, h) for (l, h, _) in rank(recs, 1)] == [(0, 1), (0, 0)]


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_head_probe_keeps_everything_and_records(family):
    """The probe prunes nothing and records (layers below its stage, heads) hit arrays plus FRAME's default score."""
    import numpy as np
    from scripts.locate_heads import HeadProbe

    class P(HeadProbe):
        def gt(self, ctx):
            return np.array([0, 1, 5])
    p = P(3, pos_policy="gather")
    out = _run_comp(family, p, "one", 0)
    assert out.kept_indices == list(range(out.n_visual_full))
    (r,) = p.rec
    assert r["hit9"].shape == (p.n_probed, 4) == r["hit18"].shape and p.n_probed == 7 and np.all((r["hit9"] >= 0) & (r["hit9"] <= 1))
    assert len(r["base"]) == 2


def test_head_probe_runs_through_predict():
    """BaseVLM.predict at retain 1 runs the probe (always_apply), not the uncompressed baseline."""
    import numpy as np
    from eval.schema import Sample
    from scripts.locate_heads import HeadProbe
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14)
    ad = _qwen_adapter("q25", _model("q25", "eager"), inputs, grids)
    ad.name = "qwen2.5-vl"
    s = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[[0, 0, 40, 40]], answer_image_idx=[0],
               widths=[grids[0][2] * 16], heights=[grids[0][1] * 16])
    p = HeadProbe(3, pos_policy="gather")
    pred = ad.predict(s, method="headprobe", retain=1.0, keep_position_ids=True, compressor=p)
    assert pred.error is None and len(p.rec) == 1 and p.rec[0]["bid"] == "b"
    assert p.rec[0]["n_gt"] > 0 and p.rec[0]["hit9"].shape == (7, 4)


# ------------------------------------------------------------------------------------------------ -x (spread evidence)
def test_spec_expand_option():
    f = get_method("frame-r0-x20", 1 / 9, pos_policy="gather")
    assert f.expand == 2.0 and f.ref == 0.0 and f.tag == "frame-r0-x20_kpid"
    assert get_method("frame", 1 / 9).expand == 1.0
    assert get_method("frame-eh-h4-x15", 1 / 9).expand == 1.5


@pytest.mark.parametrize("grid,tiles", [((1, 6, 10), None), ((1, 23, 31), None), ((3, 16, 16), (2, 1, True)),
                                        ((7, 16, 16), (3, 2, True))])
@pytest.mark.parametrize("ratio", [1 / 3, 1 / 9, 1 / 18])
@pytest.mark.parametrize("ref,expand", [(0.0, 2.0), (0.5, 2.0), (0.5, 3.0), (0.25, 1.5)])
def test_select_one_spread(grid, tiles, ratio, ref, expand):
    import math
    from eval.methods.frame import _tz
    t, h, w = grid
    n = t * h * w
    sc = torch.rand(n, generator=torch.Generator().manual_seed(n + int(10 * expand)))
    f = FRAME(ratio, ref=ref, expand=expand, pos_policy="gather")
    keep = f.select_one(sc, grid, tiles)
    B = f.n_keep(n)
    assert len(keep) == B == len(set(keep)) and keep == sorted(keep)
    order = frame_order(grid, "lat" if tiles is not None else "row0", 0.5)
    n_f = min(int(round(ref * B)), len(order), max(0, B - 1))
    frame = set(order[:n_f])
    assert frame <= set(keep)
    k = B - n_f
    rest = sorted((i for i in range(n) if i not in frame), key=lambda i: -float(sc[i]))
    region = rest[:min(len(rest), max(k, math.ceil(expand * k)))]
    evid = set(keep) - frame
    assert evid <= set(region)                                       # only from the region
    cap = max(1, math.ceil(math.log2(max(h, w, 2))))
    lv = {i: min(_tz((i % (h * w)) // w, cap), _tz((i % (h * w)) % w, cap)) for i in region}
    lowest_kept = min(lv[i] for i in evid)                           # every coarser-level region token is kept
    assert all(i in evid for i in region if lv[i] > lowest_kept)


def test_spread_is_topk_when_expand_is_one():
    sc = torch.rand(300, generator=torch.Generator().manual_seed(5))
    a = FRAME(1 / 9, ref=0.5, expand=1.0).select_one(sc, (1, 15, 20), None)
    b = FRAME(1 / 9, ref=0.5).select_one(sc, (1, 15, 20), None)
    assert a == b


def test_spread_widens_the_kept_extent():
    """A peaked blob: top-k keeps its centre; -x20 keeps tokens out to the region's edge."""
    h = w = 30
    r, c = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    sc = torch.exp(-((r - 15.0) ** 2 + (c - 12.0) ** 2) / 40.0).reshape(-1)
    span = lambda keep: (max(i // w for i in keep) - min(i // w for i in keep))      # noqa: E731
    top = FRAME(1 / 18, frame="none").select_one(sc, (1, h, w), None)
    spread = FRAME(1 / 18, frame="none", expand=2.0).select_one(sc, (1, h, w), None)
    assert span(spread) > span(top)


@pytest.mark.parametrize("family,layout_key", CASES)
def test_frame_spread_through_the_adapters(family, layout_key):
    spans, grids, tiles = _spans_and_grids(family, layout_key)
    for ratio in (0.25, 1 / 9):
        text, kept, _, _ = _run(family, "eager", "frame-k3-x20", "gather", ratio, layout_key, 0)
        f = get_method("frame-k3-x20", ratio, pos_policy="gather")
        for (s, e), g, tl in zip(spans, grids, tiles):
            mine = [i - s for i in kept if s <= i < e]
            B = f.n_keep(e - s)
            assert len(mine) == B
            order = frame_order(g, "lat" if family == "ivl" else "row0", f.cap)
            assert set(order[:min(int(round(f.ref * B)), len(order), max(0, B - 1))]) <= set(mine)


# ------------------------------------------------------------------------------------------------ scripts/dump_layer_maps
@pytest.mark.parametrize("family", ["q25", "q3"])
def test_map_probe_matches_frame_scores(family):
    """The dumped map of layer K-1 is FRAME's -ea score at K (same uncompressed layer inputs)."""
    import numpy as np
    from eval.schema import Sample
    from scripts.dump_layer_maps import MapProbe
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    patch = 14 if family == "q25" else 16
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, patch)
    ad = _qwen_adapter(family, _model(family, "eager"), inputs, grids)
    s = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[[0, 0, 40, 40]], answer_image_idx=[0],
               widths=[grids[0][2] * 16], heights=[grids[0][1] * 16])
    mp = MapProbe(1, pos_policy="gather")
    pred = ad.predict(s, method="mapprobe", retain=1.0, keep_position_ids=True, compressor=mp)
    assert pred.error is None and mp.rec[0]["maps"].shape == (7, grids[0][1] * grids[0][2])
    seen = {}

    class Spy(FRAME):
        def _scores(self, ctx):
            seen["sc"] = super()._scores(ctx).cpu().numpy()
            return torch.as_tensor(seen["sc"])
    _run_comp(family, Spy(1 / 9, layer=3, pos_policy="gather"), "one", 0)
    assert np.allclose(mp.rec[0]["maps"][2], seen["sc"], rtol=1e-5, atol=1e-8)
    assert len(mp.rec[0]["gt"]) > 0


# ------------------------------------------------------------------------------------------------ -e m (attention + IVC score)
def test_rank_pct():
    from eval.methods.frame import rank_pct
    x = torch.tensor([0.3, 0.1, 0.9, 0.5])
    assert torch.allclose(rank_pct(x), torch.tensor([1 / 3, 0.0, 1.0, 2 / 3]))


@pytest.mark.parametrize("family,layout_key", [("q25", "one"), ("q25", "two"), ("q3", "one")])
def test_frame_mix_is_the_mean_rank_of_both_scores(family, layout_key):
    from eval.methods.frame import rank_pct
    seen = {}

    class Spy(FRAME):
        def _scores(self, ctx):
            out = super()._scores(ctx)
            seen["mix"] = out.clone()
            seen["att"] = self._attention_scores(ctx)
            seen["val"] = self._value_scores(ctx)
            seen["spans"] = list(ctx.image_spans or [(0, len(out))])
            self._seeds = {}
            return out
    comp = Spy(1 / 9, layer=3, evidence="mix", frame="none", pos_policy="gather")
    assert get_method("frame-r0-em", 1 / 9).evidence == "mix" and comp.needs_prev_layer_values
    out = _run_comp(family, comp, layout_key, 0)
    for (s, e) in seen["spans"]:
        want = (rank_pct(seen["att"][s:e]) + rank_pct(seen["val"][s:e])) / 2
        assert torch.allclose(seen["mix"][s:e], want)
        mine = [i - s for i in out.kept_indices if s <= i < e]
        assert sorted(mine) == sorted(want.topk(comp.n_keep(e - s)).indices.tolist())


# ------------------------------------------------------------------------------------------------ -o / -kv probes
def test_box_lattice_is_coarse_to_fine_over_the_box():
    from eval.methods.frame import box_lattice
    r1, r2, c1, c2, w = 1, 4, 2, 6, 10
    order = box_lattice(r1, r2, c1, c2, w)
    cells = {r * w + c for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
    assert len(order) == len(cells) and set(order) == cells
    assert set(order[:4]) == {r1 * w + c1, r1 * w + c2, r2 * w + c1, r2 * w + c2}
    assert box_lattice(3, 3, 5, 5, w) == [3 * w + 5]


def test_spec_probe_options():
    from eval.methods.frame import FRAME as F
    assert F.prune_earlier_kv
    for spec, o, kv in (("frame-r0-oe", "e", False), ("frame-r0-ol", "l", False), ("frame-r25-og", "g", False),
                        ("frame-r0-kv", None, True), ("frame-r0-ol-kv", "l", True), ("frame-r0", None, False),
                        ("frame-r25-qd75-os", "s", False), ("frame-r30-qd75-or", "r", False)):
        f = get_method(spec, 1 / 9, pos_policy="gather")
        assert f.oracle == o and f.prune_earlier_kv == (not kv) and f.tag == f"{spec}_kpid", spec
    with pytest.raises(KeyError):
        get_method("frame-r0-ox", 1 / 9)


def _blob(h, w, r0, c0):
    r, c = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.exp(-((r - r0) ** 2 + (c - c0) ** 2) / 4.0).reshape(-1)


def test_select_one_probes():
    h, w, gt = 12, 16, (3, 8, 4, 11)                       # 6 x 8 = 48 box tokens > the 22-token budget
    inside = lambda i: gt[0] <= i // w <= gt[1] and gt[2] <= i % w <= gt[3]     # noqa: E731
    sc = _blob(h, w, 5.5, 7.5) + 1e-3 * torch.rand(h * w, generator=torch.Generator().manual_seed(0))   # no ties
    base = FRAME(1 / 9, frame="none").select_one(sc, (1, h, w), None)
    B = len(base)
    lat = FRAME(1 / 9, frame="none", oracle="l").select_one(sc, (1, h, w), None, gt=gt)
    assert len(lat) == B and all(inside(i) for i in lat)
    assert {gt[0] * w + gt[2], gt[0] * w + gt[3], gt[1] * w + gt[2], gt[1] * w + gt[3]} <= set(lat)
    by_score = FRAME(1 / 9, frame="none", oracle="g").select_one(sc, (1, h, w), None, gt=gt)
    box = [i for i in range(h * w) if inside(i)]
    assert by_score == sorted(sorted(box, key=lambda i: -float(sc[i]))[:B])
    # edge completion keeps the budget and the frame, reaches every GT edge, and swaps at most 4 tokens
    f = FRAME(1 / 9, ref=0.25, oracle="e")
    plain = FRAME(1 / 9, ref=0.25).select_one(sc, (1, h, w), None)
    edge = f.select_one(sc, (1, h, w), None, gt=gt)
    order = frame_order((1, h, w), "row0", f.cap)
    assert len(edge) == B and set(order[:min(int(round(0.25 * B)), len(order), B - 1)]) <= set(edge)
    kg = [(i // w, i % w) for i in edge if inside(i)]
    assert {r for r, _ in kg} >= {gt[0], gt[1]} and {c for _, c in kg} >= {gt[2], gt[3]}
    assert len(set(edge) - set(plain)) <= 4
    # without a GT box the probes are the plain selection
    assert FRAME(1 / 9, ref=0.25, oracle="e").select_one(sc, (1, h, w), None, gt=None) == plain
    # -os / -or move the same number of kept box tokens to the box lattice / random box tokens; the rest stays
    fr = set(order[:min(int(round(0.25 * B)), len(order), B - 1)])
    n_in = sum(inside(i) and i not in fr for i in plain)
    outside = {i for i in plain if not inside(i) or i in fr}
    for o in ("s", "r"):
        moved = FRAME(1 / 9, ref=0.25, oracle=o).select_one(sc, (1, h, w), None, gt=gt)
        assert len(moved) == B and outside <= set(moved) and sum(inside(i) and i not in fr for i in moved) == n_in
        assert moved == FRAME(1 / 9, ref=0.25, oracle=o).select_one(sc, (1, h, w), None, gt=gt)      # deterministic
        if o == "s":
            from eval.methods.frame import box_lattice
            assert set(moved) - outside == set(box_lattice(*gt, w)[:n_in])
    assert FRAME(1 / 9, ref=0.25, oracle="s").select_one(sc, (1, h, w), None, gt=None) == plain


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_probes_through_the_adapter(family):
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    from eval.methods.frame import gt_box_cells
    from eval.schema import Sample
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    _, metas, _ = ad._prepare(None, False)
    _, h, w = _spans_and_grids(family, "one")[1][0]
    W, H = metas[0].orig_w, metas[0].orig_h
    s = Sample(bench_id="s", dataset="d", image_paths=["im0.png"], prompt="x", answers=[[0.2 * W, 0.3 * H, 0.8 * W, 0.9 * H]],
               answer_image_idx=[0], widths=[W], heights=[H])

    class Ctx:
        sample = s
    gt = gt_box_cells(Ctx, 0, h, w)
    inside = lambda i: gt[0] <= i // w <= gt[1] and gt[2] <= i % w <= gt[3]     # noqa: E731
    for ratio in (0.25, 1 / 9):
        comp = get_method("frame-k3-fnone-ol", ratio, pos_policy="gather")
        out = ad._generate_layer_pruned(s, False, comp)
        B = comp.n_keep(h * w)
        n_box = (gt[1] - gt[0] + 1) * (gt[3] - gt[2] + 1)
        assert len(out.kept_indices) == B
        assert sum(inside(i) for i in out.kept_indices) == min(B, n_box)
        comp = get_method("frame-k3-r25-oe", ratio, pos_policy="gather")
        out = ad._generate_layer_pruned(s, False, comp)
        kg = [(i // w, i % w) for i in out.kept_indices if inside(i)]
        reached = {r for r, _ in kg} >= {gt[0], gt[1]} and {c for _, c in kg} >= {gt[2], gt[3]}
        frame = set(frame_order((1, h, w), "row0", comp.cap))
        assert len(out.kept_indices) == B
        assert reached or all(inside(i) or i in frame for i in out.kept_indices)   # no token left to swap out


def test_grid_frame_is_a_coarse_to_fine_lattice():
    """-fg<s>: the frame is the stride-s lattice of the grid, coarse levels first; a frame share takes a sparse cover."""
    h, w = 12, 20
    order = frame_order((1, h, w), "g2", 0.5)
    assert sorted(order) == sorted(r * w + c for r in range(0, h, 2) for c in range(0, w, 2)) and order[0] == 0
    assert len(set(order)) == len(order)
    head = order[:6]                                         # the coarsest cells sit on rows / columns that are
    assert all((i // w) % 4 == 0 and (i % w) % 4 == 0 for i in head)   # multiples of 2 * stride first
    f = get_method("frame-r50-qd75-fg4", 1 / 9, pos_policy="gather")
    assert f.frame == "g4" and f.tag == "frame-r50-qd75-fg4_kpid"
    assert get_method("up4-frame-r50-qd75-fg4", 1 / 3, pos_policy="gather").frame == "g4"
    g = torch.Generator().manual_seed(0)
    sc = torch.rand(h * w, generator=g)
    keep = f.select_one(sc, (1, h, w), None)
    B = f.n_keep(h * w)
    lat = set(frame_order((1, h, w), "g4", f.cap)[:min(int(round(0.5 * B)), B - 1)])
    assert len(keep) == B and lat <= set(keep)
    with pytest.raises(ValueError):
        frame_order((2, 4, 4), "g2", 0.5)                    # tiled span without its layout
    with pytest.raises(KeyError):
        get_method("frame-r50-fg0", 1 / 9)
    # tiled spans (InternVL): the lattice runs over the tile mosaic (tiled_box_offsets' layout), no thumbnail token
    side, tiles = 4, (2, 2, 1)                               # 2 x 2 tiles of 4 x 4 + a thumbnail = 80 tokens
    tl = frame_order((5, side, side), "g2", 0.5, tiles)
    assert len(tl) == 16 and len(set(tl)) == 16 and max(tl) < 4 * side * side and tl[0] == 0
    assert ((4 // side) * 2 + 6 // side) * side * side + (4 % side) * side + 6 % side in tl      # mosaic cell (4, 6)
    fi = get_method("frame-r25-qd75-fg2", 1 / 9, pos_policy="gather")
    sc_t = torch.rand(5 * side * side, generator=g)
    kept = fi.select_one(sc_t, (5, side, side), tiles)
    nf = min(int(round(0.25 * fi.n_keep(80))), len(tl), fi.n_keep(80) - 1)
    assert len(kept) == fi.n_keep(80) and set(tl[:nf]) <= set(kept)
    with pytest.raises(ValueError):
        frame_order((5, side, side), "rg2", 0.5, tiles)
    # -frg<s>: the row-0 frame first (so a small share equals FRAME-P v2's frame), then the lattice without repeats
    row0 = frame_order((1, h, w), "row0", 0.5)
    rg = frame_order((1, h, w), "rg4", 0.5)
    assert rg[:len(row0)] == row0 and len(set(rg)) == len(rg)
    assert set(rg) == set(row0) | set(frame_order((1, h, w), "g4", 0.5))
    v2 = get_method("frame-r30-qd75", 1 / 18, pos_policy="gather")
    small = get_method("frame-r30-qd75-frg4", 1 / 18, pos_policy="gather")
    assert small.frame == "rg4" and small.tag == "frame-r30-qd75-frg4_kpid"
    n_f = min(int(round(0.3 * v2.n_keep(h * w))), len(row0), v2.n_keep(h * w) - 1)
    if n_f < len(row0):                                       # within the row cap the two frames coincide
        assert small.select_one(sc, (1, h, w), None) == v2.select_one(sc, (1, h, w), None)


def test_merge_update_averages_dropped_tokens_into_the_closest_kept_token():
    from eval.methods.base import CompressionContext
    f = get_method("frame-r25-qd75-mg80", 1 / 9, pos_policy="gather")
    assert f.merge == 0.8 and f.tag == "frame-r25-qd75-mg80_kpid" and get_method("frame-r25", 1 / 9).merge is None
    g = torch.Generator().manual_seed(0)
    h, w = 6, 8
    n = h * w
    V = torch.randn(n, 16, generator=g)
    V[20] = V[10] + 0.01 * torch.randn(16, generator=g)          # dropped near copies of kept evidence token 10
    V[30] = 2.0 * V[10] + 0.01 * torch.randn(16, generator=g)
    V[21] = V[0] + 0.01 * torch.randn(16, generator=g)           # a near copy of a FRAME token: frames take no merge
    keep, frames = [0, 7, 10, 40], {0, 7}
    ctx = CompressionContext(stage="llm_layer", ratio=1 / 9, sample=None, metas=[], visual=V, image_spans=[(0, n)],
                             grids=[(1, h, w)], extra={"visual_update_supported": True})
    FRAME(1 / 9, merge=0.95)._merge_update(ctx, keep, frames)
    idx, vec = ctx.extra.pop("visual_update")
    m = (V[10] + V[20] + V[30]) / 3
    assert idx == [10] and torch.allclose(vec[0], m * V[10].norm() / m.norm(), atol=1e-5)
    FRAME(1 / 9, merge=1.0)._merge_update(ctx, keep, frames)
    assert "visual_update" not in ctx.extra                       # nothing above the threshold: no update
    ctx.extra = {}
    with pytest.raises(RuntimeError, match="visual_update"):
        FRAME(1 / 9, merge=0.5)._merge_update(ctx, keep, frames)


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_merge_through_the_adapter(family):
    """-mg: same kept set; the layer-K input rows of the merged tokens are the method's vectors and nothing else
    changes; -mg100 (nothing passes) is plain FRAME exactly."""
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    from eval.schema import Sample
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    s = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[[0, 0, 40, 40]], answer_image_idx=[0],
               widths=[grids[0][2] * 16], heights=[grids[0][1] * 16])
    seen, ups, outs = [], {}, {}

    def grab(mod, inp, out):
        if inp[0].shape[1] > 1:
            seen.append(inp[0].detach().clone())
    hd = ad._decoder_layers()[3].input_layernorm.register_forward_hook(grab)
    try:
        for spec in ("frame-k3-r25", "frame-k3-r25-mg0", "frame-k3-r25-mg100"):
            comp = get_method(spec, 1 / 9, pos_policy="gather")
            real = comp._merge_update

            def spy(ctx, keep, frames, _real=real, _spec=spec):
                _real(ctx, keep, frames)
                ups[_spec] = ctx.extra.get("visual_update")
            comp._merge_update = spy
            seen.clear()
            out = ad._generate_layer_pruned(s, False, comp)
            outs[spec] = (out, seen[0])
    finally:
        hd.remove()
    (p, hp), (m0, h0), (m1, h1) = (outs[k] for k in ("frame-k3-r25", "frame-k3-r25-mg0", "frame-k3-r25-mg100"))
    assert p.kept_indices == m0.kept_indices == m1.kept_indices
    assert ups["frame-k3-r25-mg100"] is None and torch.equal(h1, hp) and m1.text == p.text
    idx, vec = ups["frame-k3-r25-mg0"]
    diff = torch.nonzero((h0[0] != hp[0]).any(-1)).squeeze(-1)
    assert 0 < len(diff) == len(idx)
    assert torch.allclose(h0[0, diff], vec.to(h0.dtype), atol=1e-5)


def test_full_kv_probe_keeps_the_earlier_kv():
    from eval.models import qwen25vl as q
    seen = {}
    orig = q._prune_cache

    def spy(cache, j, new_seq):
        seen["called"] = True
        return orig(cache, j, new_seq)
    q._prune_cache = spy
    try:
        _run("q25", "eager", "frame-k3-kv", "gather", 1 / 9, "one", 0)
    finally:
        q._prune_cache = orig
    assert not seen


# ------------------------------------------------------------------------------------------------ -b (first-pass box prior)
def test_box_cells_of_widens_and_clamps():
    from eval.methods.frame import box_cells_of
    assert box_cells_of([], 100, 100, 10, 10) is None
    assert box_cells_of([[20, 30, 41, 50]], 100, 100, 10, 10) == (3, 4, 2, 4)
    assert box_cells_of([[20, 30, 41, 50]], 100, 100, 10, 10, margin=1) == (2, 5, 1, 5)
    assert box_cells_of([[0, 0, 100, 100]], 100, 100, 10, 10, margin=2) == (0, 9, 0, 9)
    assert box_cells_of([[20, 30, 41, 50], [70, 10, 80, 20]], 100, 100, 10, 10) == (1, 4, 2, 7)


def test_spec_prior_option():
    f = get_method("frame-r0-b1", 1 / 9, pos_policy="gather")
    assert f.prior_margin == 1 and f.oracle is None and f.tag == "frame-r0-b1_kpid" and f.prune_earlier_kv
    assert get_method("frame-r0", 1 / 9).prior_margin is None


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_prior_box_fills_like_the_gt_lattice(family, tmp_path, monkeypatch):
    """-b<m> with the first pass's box = the GT box keeps what -ol keeps (margin 0); no prior row = plain FRAME."""
    import json
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    from eval.schema import Sample
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    _, metas, _ = ad._prepare(None, False)
    W, H = metas[0].orig_w, metas[0].orig_h
    box = [0.2 * W, 0.3 * H, 0.8 * W, 0.9 * H]
    mk = lambda bid: Sample(bench_id=bid, dataset="d", image_paths=["im0.png"], prompt="x", answers=[box],  # noqa: E731
                            answer_image_idx=[0], widths=[W], heights=[H])
    for ratio in (0.25, 1 / 9):
        (tmp_path / f"retain{ratio:g}.jsonl").write_text(
            json.dumps({"bench_id": "s", "boxes": [box], "box_image_idx": [0]}) + "\n{torn", encoding="utf-8")
    monkeypatch.setenv("GRIP_FRAME_PRIOR", str(tmp_path))
    for ratio in (0.25, 1 / 9):
        lat = ad._generate_layer_pruned(mk("s"), False, get_method("frame-k3-r25-ol", ratio, pos_policy="gather"))
        pri = ad._generate_layer_pruned(mk("s"), False, get_method("frame-k3-r25-b0", ratio, pos_policy="gather"))
        assert pri.kept_indices == lat.kept_indices
        plain = ad._generate_layer_pruned(mk("t"), False, get_method("frame-k3-r25", ratio, pos_policy="gather"))
        nopri = ad._generate_layer_pruned(mk("t"), False, get_method("frame-k3-r25-b0", ratio, pos_policy="gather"))
        assert nopri.kept_indices == plain.kept_indices


# ------------------------------------------------------------------------------------------------ scripts/dump_row_maps
@pytest.mark.parametrize("family", ["q25", "q3"])
def test_row_map_probe_rows_average_to_the_frame_score(family):
    """Each recorded layer holds one map per FRAME query row; their mean is FRAME's -ea score at K = layer + 1."""
    import numpy as np
    from eval.schema import Sample
    from scripts.dump_row_maps import RowMapProbe
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    patch = 14 if family == "q25" else 16
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, patch)
    ad = _qwen_adapter(family, _model(family, "eager"), inputs, grids)
    s = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[[0, 0, 40, 40]], answer_image_idx=[0],
               widths=[grids[0][2] * 16], heights=[grids[0][1] * 16])
    rp = RowMapProbe([1, 2], pos_policy="gather")
    pred = ad.predict(s, method="rowprobe", retain=1.0, keep_position_ids=True, compressor=rp)
    n = grids[0][1] * grids[0][2]
    m = rp.rec[0]["maps"]
    assert pred.error is None and m.shape[0] == 2 and m.shape[2] == n and m.shape[1] == rp.rec[0]["R"] >= 1
    seen = {}

    class Spy(FRAME):
        def _scores(self, ctx):
            seen["sc"] = super()._scores(ctx).cpu().numpy()
            return torch.as_tensor(seen["sc"])
    _run_comp(family, Spy(1 / 9, layer=3, pos_policy="gather"), "one", 0)
    assert np.allclose(m[1].astype(np.float32).mean(0), seen["sc"], rtol=2e-3, atol=1e-6)    # float16 storage


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_prior_box_edges_match_the_gt_edge_probe(family, tmp_path, monkeypatch):
    """-be0 with the first pass's box = the GT box keeps what -oe keeps; the spec parses both -b modes."""
    import json
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    from eval.schema import Sample
    f = get_method("frame-r0-be2", 1 / 9, pos_policy="gather")
    assert f.prior_margin == 2 and f.prior_mode == "e" and f.tag == "frame-r0-be2_kpid"
    assert get_method("frame-r0-b2", 1 / 9).prior_mode == "l"
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    _, metas, _ = ad._prepare(None, False)
    W, H = metas[0].orig_w, metas[0].orig_h
    box = [0.3 * W, 0.4 * H, 0.7 * W, 0.8 * H]
    s = Sample(bench_id="s", dataset="d", image_paths=["im0.png"], prompt="x", answers=[box], answer_image_idx=[0],
               widths=[W], heights=[H])
    for ratio in (0.25, 1 / 9):
        (tmp_path / f"retain{ratio:g}.jsonl").write_text(json.dumps({"bench_id": "s", "boxes": [box], "box_image_idx": [0]}),
                                                          encoding="utf-8")
    monkeypatch.setenv("GRIP_FRAME_PRIOR", str(tmp_path))
    for ratio in (0.25, 1 / 9):
        a = ad._generate_layer_pruned(s, False, get_method("frame-k3-r25-oe", ratio, pos_policy="gather"))
        b = ad._generate_layer_pruned(s, False, get_method("frame-k3-r25-be0", ratio, pos_policy="gather"))
        assert a.kept_indices == b.kept_indices


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_prior_box_quota(family, tmp_path, monkeypatch):
    """-bq<p>: p % of the evidence inside the first-pass box widened by 1, then that box's edges (-bq0 == -be1)."""
    import json
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    from eval.methods.frame import box_cells_of
    from eval.schema import Sample
    f = get_method("frame-r25-bq50", 1 / 9, pos_policy="gather")
    assert f.prior_mode == "q" and f.prior_quota == 0.5 and f.prior_margin == 1 and f.tag == "frame-r25-bq50_kpid"
    with pytest.raises(KeyError):
        get_method("frame-r0-b1-bq50", 1 / 9)
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    _, metas, _ = ad._prepare(None, False)
    _, h, w = _spans_and_grids(family, "one")[1][0]
    W, H = metas[0].orig_w, metas[0].orig_h
    box = [0.35 * W, 0.4 * H, 0.6 * W, 0.7 * H]
    s = Sample(bench_id="s", dataset="d", image_paths=["im0.png"], prompt="x", answers=[box], answer_image_idx=[0],
               widths=[W], heights=[H])
    for ratio in (0.25, 1 / 9):
        (tmp_path / f"retain{ratio:g}.jsonl").write_text(json.dumps({"bench_id": "s", "boxes": [box], "box_image_idx": [0]}),
                                                          encoding="utf-8")
    monkeypatch.setenv("GRIP_FRAME_PRIOR", str(tmp_path))
    r1, r2, c1, c2 = box_cells_of([box], W, H, h, w, 1)
    inside = lambda i: r1 <= i // w <= r2 and c1 <= i % w <= c2          # noqa: E731
    for ratio in (0.25, 1 / 9):
        a = ad._generate_layer_pruned(s, False, get_method("frame-k3-r25-be1", ratio, pos_policy="gather"))
        b = ad._generate_layer_pruned(s, False, get_method("frame-k3-r25-bq0", ratio, pos_policy="gather"))
        assert a.kept_indices == b.kept_indices
        comp = get_method("frame-k3-r25-bq50", ratio, pos_policy="gather")
        q = ad._generate_layer_pruned(s, False, comp)
        B = comp.n_keep(h * w)
        n_f = min(int(round(0.25 * B)), len(frame_order((1, h, w), "row0", comp.cap)), B - 1)
        n_box = (r2 - r1 + 1) * (c2 - c1 + 1)
        frame = set(frame_order((1, h, w), "row0", comp.cap)[:n_f])
        assert len(q.kept_indices) == B
        assert sum(inside(i) and i not in frame for i in q.kept_indices) >= min(n_box, int(round(0.5 * (B - n_f))))


def test_tiled_box_offsets():
    from eval.methods.frame import tiled_box_offsets
    # 2 x 1 tiles + thumbnail, side 4: the left half of the image = tile 0 whole, thumbnail columns 0-1
    off = tiled_box_offsets([[0, 0, 448, 448]], 896, 448, (2, 1, True), 4)
    assert off == list(range(16)) + [32 + r * 4 + c for r in range(4) for c in range(2)]
    assert tiled_box_offsets([[0, 0, 448, 448]], 896, 448, (2, 1, False), 4) == list(range(16))
    assert len(tiled_box_offsets([[500, 10, 600, 100]], 896, 448, (2, 1, True), 4, margin=1)) > \
        len(tiled_box_offsets([[500, 10, 600, 100]], 896, 448, (2, 1, True), 4))


@pytest.mark.parametrize("layout_key", ["3x2", "2x1", "1x1"])
def test_tiled_box_quota_and_gt_probe(layout_key, tmp_path, monkeypatch):
    """InternVL: -og keeps only box tokens (tiles + thumbnail) as evidence when the box outnumbers it; -bq100 with the
    first pass's box = the GT box does the same plus the widening; other box options refuse tiled images."""
    import json
    from test_fastv_rows import _model, _ivl_adapter
    from eval.methods.frame import tiled_box_offsets
    ad, s = _ivl_adapter(_model("ivl", "eager"), IVL_LAYOUTS[layout_key], 0)
    W, H = s.widths[0], s.heights[0]
    box = [0.1 * W, 0.1 * H, 0.9 * W, 0.9 * H]
    s.answers = [box]
    tiles = IVL_LAYOUTS[layout_key][0]
    for ratio in (0.25, 1 / 9):
        out = ad._generate_pruned(s, False, get_method("frame-k3-r0-og", ratio, pos_policy="gather"))
        offs = set(tiled_box_offsets([box], W, H, tiles, 4))
        assert out.kept_indices and set(out.kept_indices) <= offs
        (tmp_path / f"retain{ratio:g}.jsonl").write_text(json.dumps({"bench_id": "s", "boxes": [box], "box_image_idx": [0]}),
                                                          encoding="utf-8")
    monkeypatch.setenv("GRIP_FRAME_PRIOR", str(tmp_path))
    for ratio in (0.25, 1 / 9):
        out = ad._generate_pruned(s, False, get_method("frame-k3-r0-bq100", ratio, pos_policy="gather"))
        assert set(out.kept_indices) <= set(tiled_box_offsets([box], W, H, tiles, 4, margin=1))
    with pytest.raises(Exception):
        ad._generate_pruned(s, False, get_method("frame-k3-r0-oe", 1 / 9, pos_policy="gather"))


# ------------------------------------------------------------------ -qptr / -qpre (answer-prefix pointer query)
def test_pointer_query_rows():
    """-qptr queries only the last prompt position (the forced prefix's last token); -qpre the instruction rows that
    end before the prefix; both ask the adapter for the Qwen answer prefix."""
    from eval.methods.frame import FRAME as F
    from eval.models.qwen25vl import ANSWER_PREFIXES
    assert ANSWER_PREFIXES["qwen-json"] == '```json\n[\n\t{"bbox_2d": ['
    for q in ("ptr", "pre"):
        f = get_method(f"frame-r25-q{q}", 1 / 9, pos_policy="gather")
        assert f.query == q and f.answer_prefix == "answer" and f.tag == f"frame-r25-q{q}_kpid"
    assert get_method("frame-r25", 1 / 9).answer_prefix is None

    class Ctx:
        extra = {"seq_vis_pos": torch.arange(5, 25), "seq_query_pos": 60, "answer_prefix_len": 12}
    assert F(1 / 9, query="ptr").query_rows(Ctx, 0, 20) == [60]
    assert F(1 / 9, query="pre").query_rows(Ctx, 0, 20) == list(range(26, 49))       # vision_end = 25, 60 - 12 = 48
    assert F(1 / 9, query="text").query_rows(Ctx, 0, 20) == list(range(26, 61))


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_pointer_query_through_the_adapter(family):
    """The adapter hands the prefix to _prepare, prepends it to the text, and FRAME scores with the last row."""
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    seen = {}
    prep = ad._prepare

    def spy(sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None):
        seen["prefix"] = answer_prefix
        ad._answer_prefix_len = 3
        return prep(sample, multi_box)
    ad._prepare = spy
    out = ad._generate_layer_pruned(None, False, get_method("frame-k3-r25-qptr", 1 / 9, pos_policy="gather"))
    assert seen["prefix"] == '```json\n[\n\t{"bbox_2d": [' and out.text.startswith(seen["prefix"])
    ptr = _run_comp(family, get_method("frame-k3-r0-qlast", 1 / 9, pos_policy="gather"), "one", 0)
    assert sorted(out.kept_indices) != [] and len(out.kept_indices) == len(ptr.kept_indices)


@pytest.mark.parametrize("layout_key", ["2x1", "1x1"])
def test_pointer_query_through_the_internvl_adapter(layout_key):
    """InternVL: the prefix ids are appended after the prompt, the query is the last position, the decoded text gets
    the visible prefix, and -qpre keeps the plain FRAME selection."""
    from test_fastv_rows import _model, _ivl_adapter
    ad, s = _ivl_adapter(_model("ivl", "eager"), IVL_LAYOUTS[layout_key], 0)
    seen = {}

    class FakeTok:
        eos_token_id = ad.tokenizer.eos_token_id
        convert_tokens_to_ids = staticmethod(ad.tokenizer.convert_tokens_to_ids)

        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            seen["prefix"] = text
            return {"input_ids": torch.tensor([[101, 102, 103]])}

        def decode(self, ids, skip_special_tokens=True):
            return "x[["
    tok = ad.tokenizer
    ad.tokenizer = FakeTok()
    out = ad._generate_pruned(s, False, get_method("frame-k3-r0-qptr", 1 / 9, pos_policy="gather"))
    assert seen["prefix"] == "<ref>x</ref><box>[[" and out.text.startswith("x[[") and ad._answer_prefix_len == 3
    pre = ad._generate_pruned(s, False, get_method("frame-k3-r0-qpre", 1 / 9, pos_policy="gather"))
    ad.tokenizer = tok
    plain = ad._generate_pruned(s, False, get_method("frame-k3-r0", 1 / 9, pos_policy="gather"))
    assert pre.kept_indices == plain.kept_indices and len(out.kept_indices) == len(plain.kept_indices)


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_pointer_mix_weights(family):
    """-qm<w>: w = 100 keeps -qptr's tokens, w = 0 keeps -qpre's (= plain FRAME's) tokens; both ask for the prefix."""
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    f = get_method("frame-r25-qm50", 1 / 9, pos_policy="gather")
    assert f.ptr_weight == 0.5 and f.answer_prefix == "answer" and f.tag == "frame-r25-qm50_kpid"
    with pytest.raises(Exception):
        get_method("frame-r25-qm150", 1 / 9)
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    prep = ad._prepare

    def spy(sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None):
        ad._answer_prefix_len = 3
        return prep(sample, multi_box)
    ad._prepare = spy
    run = lambda spec: ad._generate_layer_pruned(None, False, get_method(spec, 1 / 9, pos_policy="gather")).kept_indices  # noqa: E731
    assert run("frame-k3-r25-qm100") == run("frame-k3-r25-qptr")
    assert run("frame-k3-r25-qm0") == run("frame-k3-r25-qpre")


# ------------------------------------------------------------------------------------------------ scripts/dump_ptr_heads
@pytest.mark.parametrize("family", ["q25", "q3", "ivl"])
def test_ptr_head_probe_records_per_head_maps(family):
    """One (layers, heads, n) map per source; every head's map sums to 1 over the image; the probe asks for the
    adapter's answer prefix."""
    import numpy as np
    from eval.schema import Sample
    from scripts.dump_ptr_heads import PtrHeadProbe
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter, _ivl_adapter
    probe = PtrHeadProbe([1, 2], pos_policy="gather")
    assert probe.answer_prefix == "answer"
    if family == "ivl":
        ad, s = _ivl_adapter(_model("ivl", "eager"), IVL_LAYOUTS["2x1"], 0)

        class FakeTok:
            eos_token_id = ad.tokenizer.eos_token_id
            convert_tokens_to_ids = staticmethod(ad.tokenizer.convert_tokens_to_ids)

            def __call__(self, text, add_special_tokens=False, return_tensors=None):
                return {"input_ids": torch.tensor([[101, 102]])}

            def decode(self, ids, skip_special_tokens=True):
                return "x[["
        ad.tokenizer = FakeTok()
        probe.gt = lambda ctx: np.array([0])          # gt_offsets assumes the real 16 x 16 tiles (tiny model: 4 x 4)
    else:
        inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
        ad = _qwen_adapter(family, _model(family, "eager"), inputs, grids)
        s = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[[0, 0, 40, 40]], answer_image_idx=[0],
                   widths=[grids[0][2] * 16], heights=[grids[0][1] * 16])
    pred = ad.predict(s, method="ptrheads", retain=1.0, keep_position_ids=True, compressor=probe)
    assert pred.error is None
    r = probe.rec[0]
    assert r["ptr"].shape == r["pre"].shape and r["ptr"].shape[0] == 2 and r["ptr"].shape[2] == r["n"]
    assert np.allclose(r["ptr"].astype(np.float32).sum(-1), 1, atol=1e-2)
    assert np.allclose(r["pre"].astype(np.float32).sum(-1), 1, atol=1e-2) and len(r["gt"]) > 0


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_feat_probe_records_maps_and_layer_k_states(family):
    """scripts/dump_feat_maps.FeatProbe: keep-all at FRAME's layer K; pointer / instruction maps of layer K-1 sum to 1
    over the image; the projected layer-K states are (n, D) and equal the projection of the visual hidden states."""
    import numpy as np
    from eval.schema import Sample
    from scripts.dump_feat_maps import FeatProbe
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    probe = FeatProbe(8, pos_policy="gather")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    model = _model(family, "eager")
    ad = _qwen_adapter(family, model, inputs, grids)
    s = Sample(bench_id="b", dataset="d", image_paths=["x"], prompt="p", answers=[[0, 0, 40, 40]], answer_image_idx=[0],
               widths=[grids[0][2] * 16], heights=[grids[0][1] * 16])
    seen = {}
    real = probe.select_stage

    def spy(ctx, si):
        seen["visual"], seen["layer"] = ctx.visual.float().clone(), ctx.layer
        return real(ctx, si)
    probe.select_stage = spy
    pred = ad.predict(s, method="featmaps", retain=1.0, keep_position_ids=True, compressor=probe)
    assert pred.error is None
    r = probe.rec[0]
    assert seen["layer"] == probe.K and 0 < probe.K
    assert r["ptr"].shape == r["pre"].shape == (r["n"],) and r["feat"].shape == (r["n"], 8)
    assert np.allclose(r["ptr"].astype(np.float32).sum(), 1, atol=1e-2) and np.allclose(r["pre"].astype(np.float32).sum(), 1, atol=1e-2)
    want = (seen["visual"] @ probe._proj.cpu()).numpy()
    assert np.allclose(r["feat"].astype(np.float32), want, rtol=2e-2, atol=2e-2) and len(r["gt"]) > 0


# ------------------------------------------------------------------ dropped probes (-qd / -qx)
def test_spec_probe_queries():
    f = get_method("frame-r25-qx75", 1 / 9, pos_policy="gather")
    assert f.probe == "x2" and f.answer_prefix == "answer" and f.ptr_weight == 0.75 and f.tag == "frame-r25-qx75_kpid"
    f = get_method("frame-r0-qd75", 1 / 9, pos_policy="gather")
    assert f.probe == "answer" and f.answer_prefix is None and f.ptr_weight == 0.75
    assert get_method("frame-r0-qm75", 1 / 9).probe is None


def _with_appended(ad, inputs, k, forced):
    """_prepare spy: the real inputs plus k appended text ids, the adapter's bookkeeping as _prepare would set it."""
    prep = ad._prepare

    def spy(sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None):
        inp, metas, grids = prep(sample, multi_box)
        inp = dict(inp)
        extra = torch.arange(11, 11 + k, dtype=inp["input_ids"].dtype).view(1, k)
        inp["input_ids"] = torch.cat([inp["input_ids"], extra], 1)
        inp["attention_mask"] = torch.cat([inp["attention_mask"], torch.ones_like(extra)], 1)
        ad._answer_prefix_len, ad._probe_len = k, k - forced
        return inp, metas, grids
    return spy


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_dropped_probe_is_invisible(family):
    """A probe that leaves at layer K and is not used for scoring changes nothing: same kept set, same decode."""
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    for ratio in (0.25, 1 / 9):
        ad = _qwen_adapter(family, model, inputs, grids)
        plain = ad._generate_layer_pruned(None, False, get_method("frame-k3-r0", ratio, pos_policy="gather"))
        comp = get_method("frame-k3-r0-qpre", ratio, pos_policy="gather")
        comp.answer_prefix, comp.probe = None, "answer"           # the same rows, the appended text only a probe
        ad._prepare = _with_appended(ad, inputs, 4, 0)
        probed = ad._generate_layer_pruned(None, False, comp)
        assert probed.kept_indices == plain.kept_indices
        assert probed.text == plain.text, (family, ratio)
        assert ad._probe_len == 0                                  # reset after the generation


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_dropped_probe_is_invisible_reindexed(family):
    """The same under reindexing (X3 ablation, 11-08): the dropped probe changes neither the kept set nor the decode."""
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    for ratio in (0.25, 1 / 9):
        ad = _qwen_adapter(family, model, inputs, grids)
        plain_c = get_method("frame-k3-r0", ratio)
        assert not plain_c.keep_position_ids
        plain = ad._generate_layer_pruned(None, False, plain_c)
        comp = get_method("frame-k3-r0-qpre", ratio)
        comp.answer_prefix, comp.probe = None, "answer"
        ad._prepare = _with_appended(ad, inputs, 4, 0)
        probed = ad._generate_layer_pruned(None, False, comp)
        assert probed.kept_indices == plain.kept_indices
        assert probed.text == plain.text, (family, ratio)
        gathered = _qwen_adapter(family, model, inputs, grids)._generate_layer_pruned(
            None, False, get_method("frame-k3-r0", ratio, pos_policy="gather"))
        assert gathered.kept_indices == plain.kept_indices          # same selection, only the ids differ
        out = ad._generate_layer_pruned(None, False, get_method("frame-k3-r25-qd75", ratio))
        assert out.kept_indices and ad._probe_len == 0


def test_dropped_probe_is_invisible_reindexed_on_internvl():
    from test_fastv_rows import _model, _ivl_adapter

    class FakeTok:
        eos_token_id = 998
        convert_tokens_to_ids = staticmethod(lambda t: 997)

        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            return {"input_ids": torch.arange(101, 101 + max(1, len(text) // 4)).view(1, -1)}

        def decode(self, ids, skip_special_tokens=True):
            return "x[["
    for ratio in (0.25, 1 / 9):
        ad, s = _ivl_adapter(_model("ivl", "eager"), IVL_LAYOUTS["2x1"], 0)
        plain = ad._generate_pruned(s, False, get_method("frame-k3-r0", ratio))
        ad.tokenizer = FakeTok()
        comp = get_method("frame-k3-r0-qpre", ratio)
        comp.answer_prefix, comp.probe = None, "answer"
        probed = ad._generate_pruned(s, False, comp)
        assert probed.kept_indices == plain.kept_indices and probed.text == plain.text, ratio
        out = ad._generate_pruned(s, False, get_method("frame-k3-r0-qd75", ratio))
        assert out.kept_indices


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_two_pointer_query_runs(family):
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    ad._prepare = _with_appended(ad, inputs, 5, 3)
    out = ad._generate_layer_pruned(None, False, get_method("frame-k3-r25-qx75", 1 / 9, pos_policy="gather"))
    assert out.text.startswith('```json\n[\n\t{"bbox_2d": [') and out.kept_indices
    ad._prepare = _with_appended(ad, inputs, 3, 0)
    out = ad._generate_layer_pruned(None, False, get_method("frame-k3-r25-qd75", 1 / 9, pos_policy="gather"))
    assert not out.text.startswith("```json") and out.kept_indices


def test_dropped_probe_is_invisible_on_internvl():
    from test_fastv_rows import _model, _ivl_adapter

    class FakeTok:
        eos_token_id = 998
        convert_tokens_to_ids = staticmethod(lambda t: 997)

        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            return {"input_ids": torch.arange(101, 101 + max(1, len(text) // 4)).view(1, -1)}

        def decode(self, ids, skip_special_tokens=True):
            return "x[["
    for ratio in (0.25, 1 / 9):
        ad, s = _ivl_adapter(_model("ivl", "eager"), IVL_LAYOUTS["2x1"], 0)
        plain = ad._generate_pruned(s, False, get_method("frame-k3-r0", ratio, pos_policy="gather"))
        ad.tokenizer = FakeTok()
        comp = get_method("frame-k3-r0-qpre", ratio, pos_policy="gather")
        comp.answer_prefix, comp.probe = None, "answer"
        probed = ad._generate_pruned(s, False, comp)
        assert probed.kept_indices == plain.kept_indices and probed.text == plain.text, ratio
        out = ad._generate_pruned(s, False, get_method("frame-k3-r0-qx75", ratio, pos_policy="gather"))
        assert out.text.startswith("x[[") and out.kept_indices


# ------------------------------------------------------------------ -ph<n> (pointer heads)
def test_spec_pointer_heads():
    f = get_method("frame-r0-qm75-ph4", 1 / 9, pos_policy="gather")
    assert f.ptr_heads == 4 and f.ptr_weight == 0.75 and f.tag == "frame-r0-qm75-ph4_kpid"
    assert get_method("frame-r25-qx75-ph2", 1 / 9).ptr_heads == 2
    with pytest.raises(AssertionError):
        get_method("frame-r0-ph4", 1 / 9)


@pytest.mark.parametrize("family", ["q25", "q3"])
def test_pointer_heads_through_the_adapter(family, tmp_path, monkeypatch):
    """-ph reads ptr_<model>.json (layer K-1), keeps the budget, and differs from the all-head pointer only by the heads;
    a file for another layer is refused."""
    import json
    from test_fastv_rows import _model, _mm_inputs, _qwen_adapter
    from eval.methods import frame as fm
    monkeypatch.setattr(fm, "HEADS_DIR", tmp_path)
    model = _model(family, "eager")
    inputs, grids = _mm_inputs(Q_LAYOUTS["one"], 0, 14 if family == "q25" else 16)
    ad = _qwen_adapter(family, model, inputs, grids)
    prep = ad._prepare

    def spy(sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None):
        ad._answer_prefix_len, ad._probe_len = 3, 0
        return prep(sample, multi_box)
    ad._prepare = spy
    (tmp_path / f"ptr_{ad.name}.json").write_text(json.dumps({"layer": 2, "ranked": [[1, 0.5], [0, 0.4]]}))
    for ratio in (0.25, 1 / 9):
        comp = get_method("frame-k3-r0-qm75-ph1", ratio, pos_policy="gather")
        out = ad._generate_layer_pruned(None, False, comp)
        assert comp._ptr_heads == [1] and len(out.kept_indices) == comp.n_keep(grids[0][1] * grids[0][2])
    (tmp_path / f"ptr_{ad.name}.json").write_text(json.dumps({"layer": 5, "ranked": [[1, 0.5]]}))
    with pytest.raises(ValueError):
        ad._generate_layer_pruned(None, False, get_method("frame-k3-r0-qm75-ph1", 1 / 9, pos_policy="gather"))
