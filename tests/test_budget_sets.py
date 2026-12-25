"""scripts/make_budget_sets.py on hand-made items: nested target subsets shared by both arms, the reference present /
absent as specified, the same total on every cell of a sample, and the fill never re-adding target or reference tokens.

Grid item 6 x 8 (N = 48): G = flat 27-29, 35-37 (6 tokens), row 0 = 0-7 (k = 8), B = 6 -> total = 14.
Tiled item 2 x 1 tiles + thumbnail (N = 768): Gt = 300-303, thumbnail GT 600-601, R = 512-767, total = 4 + 256 = 260.
"""
import numpy as np
import pytest

from scripts import make_budget_sets as M


class GridItem:
    bid, gh, gw, N, th = "g0", 6, 8, 48, False
    G = np.array([27, 28, 29, 35, 36, 37])


class TiledItem:
    bid, tc, tr, th, N = "t0", 2, 1, True, 768
    G = np.array([300, 301, 302, 303, 600, 601])


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(M, "take_tiers", lambda it, pool, k, rng, **kw: (np.flatnonzero(pool)[:k], 0))
    monkeypatch.setattr(M, "row", lambda it, keep, r, **f: dict(keep=sorted(int(i) for i in keep), **f))


def test_grid_cells():
    it = GridItem()
    c = M.build(it, False, 0)
    G = set(it.G.tolist()); R0 = set(range(8))
    tgt = {s: set(c[s]["keep"]) & G for s in c}
    assert tgt["f100_ref"] == G and tgt["f100_noref"] == G
    assert tgt["f25_ref"] <= tgt["f50_ref"] <= tgt["f100_ref"]                 # nested
    assert all(tgt[f"f{x}_ref"] == tgt[f"f{x}_noref"] for x in ("100", "50", "25"))   # same target in both arms
    assert all(len(c[s]["keep"]) == 14 for s in c)                            # fixed total
    assert all(R0 <= set(c[s]["keep"]) for s in c if s.endswith("_ref"))
    assert all(not (R0 & set(c[s]["keep"])) for s in c if s.endswith("noref"))
    assert len(tgt["f50_ref"]) == 3 and len(tgt["f25_ref"]) == 2


def test_tiled_cells():
    it = TiledItem()
    c = M.build(it, True, 0)
    th = set(range(512, 768)); Gt = {300, 301, 302, 303}
    assert all(len(c[s]["keep"]) == 260 for s in c)
    assert th <= set(c["f50_ref"]["keep"]) and not (th & set(c["f50_noref"]["keep"]))   # no thumbnail token at all
    for x in ("100", "50", "25"):
        assert set(c[f"f{x}_ref"]["keep"]) & Gt == set(c[f"f{x}_noref"]["keep"]) & Gt
    dropped = Gt - set(c["f25_ref"]["keep"])
    assert len(dropped) == 3 and not (dropped & set(c["f25_noref"]["keep"]))          # dropped target never refilled
