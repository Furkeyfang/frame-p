"""scripts/make_oracle_sets.py: spread orders, the exact budget and the priority of each rule on hand-made items."""
import math

import numpy as np
import pytest

from scripts import make_oracle_sets as M


class GridItem:
    bid, gh, gw, N = "g0", 6, 8, 48
    G = np.array([27, 28, 29, 35, 36, 37])


class TiledItem:
    bid, tc, tr, th, N = "t0", 2, 1, True, 768
    G = np.array([300, 301, 302, 303, 600, 601])


@pytest.fixture(autouse=True)
def stub_row(monkeypatch):
    monkeypatch.setattr(M, "row", lambda it, keep, r, **f: dict(keep=list(keep), **f))


def test_spread_orders():
    assert M.spread_1d(8)[:4] == [0, 7, 4, 2] and sorted(M.spread_1d(8)) == list(range(8))
    s = M.spread_2d(16)
    assert sorted(s) == list(range(256)) and s[:4] == [0, 8, 128, 136]        # coarse 8-lattice first


def test_q25_rules():
    it = GridItem()
    L = M.q25_lines(it, 1 / 4, 0)                                             # n = 12
    for keep, f in L.values():
        assert len(keep) == 12 == f["budget"] and len(set(keep.tolist())) == 12
    assert set(L["T"][0]) >= set(it.G)                                         # target first
    assert set(L["RT"][0]) >= set(range(8)) and len(set(L["RT"][0]) & set(it.G)) == 4   # row 0, then 4 GT
    half = set(L["RhT"][0]) & set(range(8))
    assert len(half) == 4 and {0, 7} <= half and set(L["RhT"][0]) >= set(it.G)  # 4 + 6 + 2 random


def test_ivl_rules():
    it = TiledItem()
    n = math.ceil(768 / 9)                                                    # 86
    L = M.ivl_lines(it, 1 / 9, 0)
    for keep, f in L.values():
        assert len(keep) == n
    th = set(range(512, 768))
    assert set(L["TH"][0]) <= th                                               # 2 GT + 84 thumbnail lattice tokens
    assert {600, 601} <= set(L["TH"][0])
    tth = set(L["TtH"][0])
    assert {300, 301, 302, 303, 600, 601} <= tth and len(tth & th) == n - 4
    assert {300, 301, 302, 303, 600, 601} <= set(L["T"][0])


def test_perimeter_first():
    G = np.array([18, 9, 26, 11, 25, 10, 27, 17, 19])                       # 3 x 3 box, rows 1-3, cols 1-3 of gw 8
    P = M.perimeter_first(G, {int(g): divmod(int(g), 8) for g in G})
    assert set(P[:4]) == {9, 11, 25, 27} and set(P[4:8]) == {10, 17, 19, 26} and P[8] == 18
    assert P[:4] == [9, 11, 25, 27] and M.perimeter_first([], {}) == []      # stable within a group


def test_perimeter_rules_keep_corners():
    it = GridItem()
    it.G = np.array([9, 10, 11, 17, 18, 19, 25, 26, 27])
    keep = M.q25_lines(it, 4 / 48, 0)["P"][0]
    assert set(keep) == {9, 11, 25, 27}
    rh = set(M.q25_lines(it, 8 / 48, 0)["RhP"][0])                           # 4 row-0 tokens + the 4 corners
    assert rh == {0, 7, 4, 2} | {9, 11, 25, 27}


def test_ivl_perimeter_on_mosaic():
    class Two:                                                                # 2 x 1 tiles, no thumbnail
        bid, tc, tr, th, N = "t1", 2, 1, False, 512
        G = np.array([15, 256, 257, 31, 272, 273, 47, 288, 289])              # mosaic rows 0-2 x cols 15-17
    L = M.ivl_lines(Two(), 4 / 512, 0)
    assert set(L["THhP"][0]) == {15, 257, 47, 289}
    it = TiledItem()
    k = set(M.ivl_lines(it, 1 / 9, 0)["THhP"][0])                             # 2 Gh + 42 lattice + 4 Gt + 38 random
    assert {300, 301, 302, 303, 600, 601} <= k and set(M.spread_2d(16)[:42]) <= {i - 512 for i in k}
