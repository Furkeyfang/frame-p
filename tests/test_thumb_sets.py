"""scripts/make_thumb_sets.py on a hand-made 2 x 1 tile + thumbnail item (N = 768, tiles 0-511, thumbnail 512-767):
G = tile tokens 300-303 + thumbnail tokens 600-601.  nothumb keeps no thumbnail token, thumbfull keeps all of it, the
placebo keeps as many extra tokens as thumbfull (254) but none in the thumbnail beyond G."""
import numpy as np
import pytest

from scripts import make_thumb_sets as M


class TiledItem:
    def __init__(self):
        self.bid, self.tc, self.tr, self.th, self.N = "t0", 2, 1, True, 768
        self.G = np.array([300, 301, 302, 303, 600, 601])
        self.Rf = np.zeros(768, dtype=int)


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(M, "take_tiers", lambda it, pool, k, rng, **kw: (np.flatnonzero(pool)[:k], 0))
    monkeypatch.setattr(M, "row", lambda it, keep, r, **f: dict(keep=sorted(int(i) for i in keep), **f))


def test_sets():
    it = TiledItem()
    no, full, rnd = (M.build(it, k, 0) for k in ("nothumb", "thumbfull", "rnd"))
    assert all(i < 512 for i in no["keep"]) and {300, 301, 302, 303} <= set(no["keep"])
    assert set(range(512, 768)) <= set(full["keep"]) and full["n_thumb_kept"] == 256
    assert full["k"] == 254 and rnd["k"] == 254
    assert len(rnd["keep"]) == len(full["keep"]) == 6 + 254                  # over budget (B = 86): no fill
    assert rnd["n_thumb_kept"] == 2                                          # only the GT thumbnail tokens
    assert len(no["keep"]) == 86                                             # Gt + fill to B from the tiles
