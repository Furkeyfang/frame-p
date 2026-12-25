"""scripts/make_thumbswap_sets.py on a hand-made 2 x 1 tile + thumbnail item (tiles 0-511, thumbnail 512-767).
K = 40 tile tokens + 6 thumbnail tokens: k = min(250 missing thumbnail tokens, 40 tile tokens) = 40, so the thumb arm
swaps every tile token for thumbnail tokens and the placebo swaps them for random tile tokens; budget unchanged."""
import numpy as np
import pytest

from scripts import make_thumbswap_sets as M


class TiledItem:
    def __init__(self, th=True):
        self.bid, self.tc, self.tr, self.th = "t0", 2, 1, th
        self.N = 768 if th else 256


@pytest.fixture
def K():
    return np.concatenate([np.arange(100, 140), np.arange(512, 518)])


def test_arms(K):
    arms = M.build(TiledItem(), K, 0)
    base, thumb, rnd = (arms[a][0] for a in ("base", "thumb", "rnd"))
    assert list(base) == sorted(K)
    assert len(thumb) == len(rnd) == len(K)                                  # budget unchanged
    assert arms["thumb"][1]["k"] == 40 and arms["rnd"][1]["k"] == 40
    assert set(range(512, 518)) <= set(thumb) and all(i >= 512 for i in thumb)   # all tile tokens gave way
    assert (np.asarray(rnd) >= 512).sum() == 6 and not set(rnd) & set(range(100, 140))


def test_partial_and_single_tile():
    K = np.concatenate([np.arange(0, 300), np.arange(512, 600)])            # 168 thumbnail tokens missing
    arms = M.build(TiledItem(), K, 0)
    thumb, rnd = arms["thumb"][0], arms["rnd"][0]
    assert arms["thumb"][1]["k"] == 168 and set(range(512, 768)) <= set(thumb)
    dropped_t = set(range(0, 300)) - set(thumb); dropped_r = set(range(0, 300)) - set(rnd)
    assert dropped_t == dropped_r and len(dropped_t) == 168                  # the same draw in both arms
    one = M.build(TiledItem(th=False), np.arange(30), 0)
    assert all(list(one[a][0]) == list(range(30)) for a in ("base", "thumb", "rnd"))
