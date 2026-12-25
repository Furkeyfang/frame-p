"""11-07 additions: the given-set op pos_off (anchor-shift experiment M1) and the
FRAME frame-shape controls -fr0l / -fr0m / -fr0e / -fr0r / -flrow / -fc0 / -fivc (X2).

pos_off: (1) parsing -- absolute indices handed to the adapter, invalid lines refused, reindex refused, LateDrop
refuses it; (2) on the tiny random Qwen2.5-VL the rope override receives exactly the original ids plus the offsets
(after pos_src), a zero offset reproduces the plain keep bit for bit and a non-zero one changes the logits.
Frames: (3) each shape's order on a small grid, the row-0 frame's cap, single grids only; (4) FRAME keeps exactly the
budget with the frame = the shape's first |F| tokens, |F| the same as the row-0 frame's; (5) -fivc = IVC-Prune's
alternating cos / sin picks in order (the set equals given.ivc_alternating) and needs ctx.extra ivc_cos / ivc_sin.
"""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from eval.methods import get_method                                   # noqa: E402
from eval.methods.frame import FRAME, SHAPE_KINDS, frame_order, ivc_order, spread_1d   # noqa: E402
from eval.methods.given import EXT_FIELDS, ADAPTER_OPS, ivc_alternating   # noqa: E402
from tests.test_given_ext_tiny import (BASE, GRID, N_VIS, R9, ROW0, VIS0, _line, _prune, _run, _stub_ctx,   # noqa: E402
                                       _tiny_adapter, _write_set)


# ----------------------------------------------------------------------------- (1) pos_off parsing

def test_pos_off_is_an_adapter_op_and_a_mechanism_field():
    assert "pos_off" in EXT_FIELDS and "pos_off" in ADAPTER_OPS


def test_pos_off_reaches_ctx_as_absolute_indices(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    _write_set(tmp_path, "off", [_line(BASE, pos_off=[[0, 0, 3, 0], [5, 0, -2, 4]])])
    m = get_method("given-off", R9, pos_policy="gather")
    ctx = _stub_ctx(supported=("pos_src", "pos_off"), spans=[(0, N_VIS)])
    keep = m.select(ctx)
    assert keep == BASE
    assert ctx.extra["given_pos_off"] == [(0, 0, 3, 0), (5, 0, -2, 4)]
    assert ctx.extra["given_ops"]["n_pos_off"] == 2


@pytest.mark.parametrize("bad,msg", [
    ([[6, 0, 1, 0]], "not kept"),
    ([[0, 0, 1, 0], [0, 0, 2, 0]], "more than once"),
    ([[0, 1, 0]], "integers"),
    ([[0, 0, 1.5, 0]], "integers"),
    ([[0, 0, True, 0]], "integers"),
    ([[24, 0, 1, 0]], "outside"),
])
def test_pos_off_invalid_lines_raise(tmp_path, monkeypatch, bad, msg):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    _write_set(tmp_path, "bad", [_line(BASE, pos_off=bad)])
    with pytest.raises(ValueError, match=msg):
        get_method("given-bad", R9, pos_policy="gather").select(_stub_ctx(supported=("pos_off",)))


def test_pos_off_refused_under_reindex_and_without_adapter_support(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    _write_set(tmp_path, "off", [_line(BASE, pos_off=[[0, 0, 1, 0]])])
    with pytest.raises(ValueError, match="gather only"):
        get_method("given-off", R9, pos_policy="reindex").select(_stub_ctx(supported=("pos_off",)))
    with pytest.raises(NotImplementedError):
        get_method("given-off", R9, pos_policy="gather").select(_stub_ctx(supported=("pos_src",)))


def test_late_drop_refuses_pos_off(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    _write_set(tmp_path, "off", [_line(BASE, pos_off=[[0, 0, 1, 0]])])
    with pytest.raises(Exception):
        get_method("late2-given-off", R9, pos_policy="gather").select(_stub_ctx(supported=("pos_off",)))


# ----------------------------------------------------------------------------- (2) pos_off on the tiny model

def test_pos_off_shifts_exactly_the_listed_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    offs = {c: (0, 2, -1) for c in ROW0[:3]}
    offs[ROW0[4]] = (1, -3, 5)
    _write_set(tmp_path, "base", [_line(BASE)])
    _write_set(tmp_path, "zero", [_line(BASE, pos_off=[[c, 0, 0, 0] for c in ROW0])])
    _write_set(tmp_path, "shift", [_line(BASE, pos_off=[[c, *d] for c, d in offs.items()])])
    _write_set(tmp_path, "both", [_line(BASE, pos_src=[[ROW0[0], 9]], pos_off=[[ROW0[0], 0, 1, 1]])])
    ref = _run(ad, logits, "given-base")
    zero = _run(ad, logits, "given-zero")
    assert zero[0].text == ref[0].text and all(torch.equal(a, b) for a, b in zip(zero[1], ref[1]))
    _, p0, _, _ = _prune(ad, inputs, "given-base")
    _, p1, _, _ = _prune(ad, inputs, "given-shift")
    want = p0.clone()
    for c, d in offs.items():
        want[:, 0, VIS0 + BASE.index(c)] += torch.as_tensor(d, dtype=want.dtype)
    assert torch.equal(p1, want) and not torch.equal(p1, p0)
    shifted = _run(ad, logits, "given-shift")
    assert not torch.allclose(shifted[1][0], ref[1][0], atol=1e-4)
    # pos_off is added on top of pos_src
    with torch.inference_mode():
        _, _, vidx, P = ad._prefill_embeds(inputs)
    _, p2, _, _ = _prune(ad, inputs, "given-both")
    w2 = p0.clone()
    w2[:, :, VIS0 + BASE.index(ROW0[0])] = P[:, :, int(vidx[9])] + torch.as_tensor([0, 1, 1], dtype=P.dtype).view(3, 1)
    assert torch.equal(p2, w2)


# ----------------------------------------------------------------------------- (3) frame shapes

def test_shape_orders_on_a_small_grid():
    g = (1, 5, 9)                                   # h 5, w 9; cap 0.5 -> 5 tokens
    assert frame_order(g, "r0l", 0.5) == [0, 1, 2, 3, 4]
    assert frame_order(g, "r0m", 0.5) == [4, 3, 5, 2, 6]
    assert frame_order(g, "r0e", 0.5) == [0, 8, 1, 7, 2]
    assert frame_order(g, "lrow", 0.5) == [36 + c for c in spread_1d(9)[:5]]
    assert frame_order(g, "c0", 0.5) == [r * 9 for r in spread_1d(5)][:5]
    r = frame_order(g, "r0r", 0.5)
    assert len(r) == 5 and set(r) <= set(range(9)) and r == frame_order(g, "r0r", 0.5)
    assert frame_order(g, "row0", 0.5) == spread_1d(9)[:5]
    for k in SHAPE_KINDS:                           # the same cap as the row-0 frame (c0 also bounded by h)
        assert len(frame_order(g, k, 0.5)) == min(5, 5 if k != "c0" else 5)
        assert len(frame_order(g, k, 1.0)) == (9 if k != "c0" else 5)
    assert frame_order((1, 4, 8), "r0e", 1.0) == [0, 7, 1, 6, 2, 5, 3, 4]
    assert frame_order((1, 4, 7), "r0e", 1.0) == [0, 6, 1, 5, 2, 4, 3]


def test_shapes_need_a_single_grid():
    for k in SHAPE_KINDS:
        with pytest.raises(ValueError):
            frame_order((3, 16, 16), k, 0.5, tiles=(1, 2, True))


@pytest.mark.parametrize("kind", list(SHAPE_KINDS) + ["row0"])
@pytest.mark.parametrize("ratio", [1 / 9, 1 / 18, 1 / 3])
def test_frame_shape_keeps_budget_and_frame(kind, ratio):
    grid = (1, 12, 18)
    n = 12 * 18
    f = FRAME.from_spec(f"frame-r30-qd75-f{kind}", ratio)
    assert f.frame == kind
    sc = torch.rand(n, generator=torch.Generator().manual_seed(1))
    keep = f.select_one(sc, grid, None)
    B = f.n_keep(n)
    n_f = min(int(round(0.3 * B)), int(math.ceil(0.5 * 18)), B - 1)
    order = frame_order(grid, kind, 0.5)
    assert len(keep) == B and set(order[:n_f]) <= set(keep) and f._last_frame == set(order[:n_f])
    base = FRAME.from_spec("frame-r30-qd75", ratio).select_one(sc, grid, None)
    assert len(base) == B


# ----------------------------------------------------------------------------- (5) IVC-token frame

def test_ivc_order_is_the_alternating_pick_sequence():
    g = np.random.default_rng(3)
    cos, sin = g.random(40), g.random(40)
    for k in (1, 2, 5, 11, 40):
        o = ivc_order(cos, sin, k)
        assert len(o) == k and len(set(o)) == k
        assert set(o) == set(ivc_alternating(cos, sin, range(40), k))
    o = ivc_order(cos, sin, 4)
    from eval.methods.given import ivc_rank
    assert o[0] == ivc_rank(cos, range(40))[0]


def test_fivc_frame_uses_ivc_tokens_and_needs_scores():
    grid, n = (1, 6, 10), 60
    g = np.random.default_rng(4)
    cos, sin = g.random(n), g.random(n)
    f = FRAME.from_spec("frame-r30-qd75-fivc", 1 / 9)
    sc = torch.rand(n, generator=torch.Generator().manual_seed(2))
    keep = f.select_one(sc, grid, None, ivc=(cos, sin))
    B = f.n_keep(n)
    n_f = min(int(round(0.3 * B)), 5, B - 1)
    assert len(keep) == B and f._last_frame == set(ivc_order(cos, sin, 5)[:n_f])
    with pytest.raises(ValueError):
        f.select_one(sc, grid, None)
