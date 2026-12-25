"""scripts/make_seqcue_sets.py on hand-made items (no model files): the k extras of before / after / head lie where
they should, the no-go row is respected, the budget rule holds and n_pre counts the kept tokens before the target.

Grid item: 6 x 8 (N = 48), GT box = rows 3-4, cols 3-5 (flat 27-29, 35-37), so the first GT token is 27, k = 8
(row 0 has no GT token), B = ceil(48 / 9) = 6 < |G| + k: over budget, keep = G U P exactly.
Tiled item: 2 x 1 tiles + thumbnail (N = 768); G = tile-1 tokens 300-303 plus thumbnail tokens 600-601.
"""
import numpy as np
import pytest

from scripts import make_seqcue_sets as M


class GridItem:
    def __init__(self):
        self.bid, self.gh, self.gw, self.N = "s0", 6, 8, 48
        self.G = np.array([27, 28, 29, 35, 36, 37])
        self.Rf = np.zeros(48, dtype=int)


class TiledItem:
    def __init__(self):
        self.bid, self.tc, self.tr, self.th, self.N = "t0", 2, 1, True, 768
        self.G = np.array([300, 301, 302, 303, 600, 601])
        self.Rf = np.zeros(768, dtype=int)


@pytest.fixture(autouse=True)
def no_fill(monkeypatch):
    monkeypatch.setattr(M, "take_tiers", lambda it, pool, k, rng, **kw: (np.array([], dtype=int), 0))   # extras only
    monkeypatch.setattr(M, "row", lambda it, keep, r, **f: dict(keep=sorted(int(i) for i in keep), **f))


def extras(r, G):
    return sorted(set(r["keep"]) - set(int(g) for g in G))


def test_grid_before_after():
    it = GridItem()
    b = M.build(it, "before", False, 0)
    a = M.build(it, "after", False, 0)
    assert b["k"] == 8 and a["k"] == 8 and b["n_short"] == 0 and a["n_short"] == 0
    eb, ea = extras(b, it.G), extras(a, it.G)
    assert len(eb) == 8 and all(8 <= i < 27 for i in eb)          # after row 0, before the first GT token
    assert len(ea) == 8 and all(i > 37 for i in ea)
    assert b["n_pre"] == 8 and a["n_pre"] == 0
    assert b["over_budget"] == 1 and len(b["keep"]) == 14


def test_tiled_before_after_head():
    it = TiledItem()
    T, k, Gseq, end = M.layout(it, True)
    assert end == 512 and k == 32 and list(Gseq) == [300, 301, 302, 303]
    b, a, h = (M.build(it, x, True, 0) for x in ("before", "after", "head"))
    Tset = set(T.tolist())
    eb, ea, eh = extras(b, it.G), extras(a, it.G), extras(h, it.G)
    assert len(eb) == 32 and all(i < 300 and i not in Tset for i in eb)
    assert len(ea) == 32 and all(303 < i < 512 and i not in Tset for i in ea)   # never the thumbnail
    assert eh[:32] == list(range(32))                                            # the sequence start, T allowed
    assert b["n_pre"] >= 32 and a["n_pre"] == 0


def test_fill_avoids_top_rows(monkeypatch):
    seen = {}
    monkeypatch.setattr(M, "take_tiers", lambda it, pool, k, rng, **kw: (seen.setdefault("pool", pool.copy()) is None
                                                                         or np.array([], dtype=int), 0))
    it = TiledItem()
    T = M.layout(it, True)[0]
    M.build(it, "before", True, 0)
    assert not seen.pop("pool")[T].any()                               # placebo-style: no fill from T
    M.build(it, "head", True, 0)
    assert seen.pop("pool")[T[16:]].any()                              # head is a variant: T allowed


def test_short_pool():
    it = GridItem()
    it.G = np.array([9, 10, 17, 18])                                   # target right under row 0
    b = M.build(it, "before", False, 0)
    assert b["k"] == 8 and b["n_short"] == 7                           # only token 8 precedes 9 outside row 0
    assert extras(b, it.G) == [8]
