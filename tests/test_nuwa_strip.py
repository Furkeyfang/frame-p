"""E8 on Nüwa (eval/methods/nuwa_strip.py, 11-08): the stage-2 keep list of official Nüwa loses its row-0 (top) /
last-row (bot) tokens or as many random inner ones (rnd / rndb), refilled from the stage-1 survivors off both rows."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.methods import get_method                                   # noqa: E402
from eval.methods.nuwa_strip import ARMS, bands_of, rng_for, strip_keep  # noqa: E402


def _toy(seed=3):
    """A 6 x 7 image: 30 stage-1 survivors, a 12-token stage-2 set with 3 row-0 and 2 last-row tokens."""
    h, w = 6, 7
    rs = np.random.default_rng(seed)
    row0, last, inner = list(range(w)), list(range((h - 1) * w, h * w)), list(range(w, (h - 1) * w))
    keep1 = sorted(rs.choice(row0, 5, replace=False).tolist() + rs.choice(last, 4, replace=False).tolist()
                   + rs.choice(inner, 21, replace=False).tolist())
    bands = bands_of(keep1, [(0, h * w)], [(1, h, w)])
    loc = {b: [j for j in range(len(keep1)) if bands[j] == b] for b in (0, 1, 2)}
    local = sorted(loc[1][:3] + loc[2][:2] + loc[0][:7])
    return keep1, bands, local


def test_bands_follow_the_token_grid():
    keep1 = [0, 6, 7, 20, 34, 35, 41, 42, 48]
    spans, grids = [(0, 42), (42, 49)], [(1, 6, 7), (1, 1, 7)]
    assert bands_of(keep1, spans, grids).tolist() == [1, 1, 0, 0, 0, 2, 2, -1, -1]


@pytest.mark.parametrize("arm", ARMS)
def test_strip_removes_its_band_and_refills_from_the_pool(arm):
    keep1, bands, local = _toy()
    out, info = strip_keep(local, bands, arm, rng_for("s", 0))
    K, new = set(local), set(out)
    removed, added = K - new, new - K
    assert len(out) == len(local) and info["n_removed"] == info["n_added"] == len(removed) == len(added)
    assert (info["k0"], info["kL"]) == (3, 2)
    assert all(bands[j] == 0 and j not in K for j in added)              # pool: survivors outside K and both rows
    want = {"top": {j for j in K if bands[j] == 1}, "bot": {j for j in K if bands[j] == 2}}.get(arm)
    if want is not None:
        assert removed == want
    else:
        assert all(bands[j] == 0 for j in removed) and len(removed) == (3 if arm == "rnd" else 2)


def test_arms_add_prefixes_of_one_permutation():
    keep1, bands, local = _toy()
    adds = {}
    for arm in ARMS:
        out, _ = strip_keep(local, bands, arm, rng_for("s", 0))
        adds[arm] = set(out) - set(local)
    assert adds["top"] == adds["rnd"] and adds["bot"] == adds["rndb"] and adds["bot"] < adds["top"]
    other, _ = strip_keep(local, bands, "top", rng_for("t", 0))
    assert set(other) != set(strip_keep(local, bands, "top", rng_for("s", 0))[0])   # per-sample stream


def test_single_row_image_is_left_alone():
    keep1 = list(range(7))
    bands = bands_of(keep1, [(0, 7)], [(1, 1, 7)])
    out, info = strip_keep([0, 3, 6], bands, "top", rng_for("s", 0))
    assert out == [0, 3, 6] and info["k0"] == info["kL"] == info["n_removed"] == 0


def test_registry_names_and_unknown_arm():
    for arm in ARMS:
        m = get_method(f"nuwa-x{arm}", 1 / 9, pos_policy="gather")
        assert m.tag == f"nuwa-x{arm}_kpid" and m.arm == arm and m.stage == "encoder+llm_layer"
        ref = get_method("nuwa", 1 / 9, pos_policy="gather")
        assert (m.s1, m.s2, m.top_n) == (ref.s1, ref.s2, ref.top_n)
    with pytest.raises(KeyError):
        get_method("nuwa-xmid", 1 / 9)


@pytest.mark.parametrize("arm", ["top", "rnd", "bot"])
def test_tiny_two_stage_strip_edits_only_the_final_set(arm):
    """Same tiny model and inputs as tests/test_nuwa.py: stage 1 is official Nüwa's, the final set is exactly the
    official final set edited by strip_keep (row 0 / last row of the 5 x 7 grid), the count is unchanged."""
    import test_nuwa as tn
    model = tn._tiny()
    ad, _ = tn._adapter(model)
    ref = ad.generate_compressed(tn._sample(), False, get_method("nuwa", 1 / 3, pos_policy="gather"))
    comp = get_method(f"nuwa-x{arm}", 1 / 3, pos_policy="gather")
    out = ad.generate_compressed(tn._sample(), False, comp)
    k1, fin = ref.extra["stage_kept"]
    assert out.extra["stage_kept"][0] == k1
    local = [k1.index(i) for i in fin]
    bands = bands_of(k1, [(0, tn.N_VIS)], [tn.GRID])
    want, info = strip_keep(local, bands, arm, rng_for(tn._sample().bench_id, 0))
    assert out.kept_indices == [k1[j] for j in want] == out.extra["stage_kept"][1]
    assert len(out.kept_indices) == len(fin) and comp.last_strip == info
    _, h, w = tn.GRID
    if arm == "top":
        assert not any(i < w for i in out.kept_indices)
    if arm == "bot":
        assert not any(i >= (h - 1) * w for i in out.kept_indices)
    assert math.isfinite(len(out.text))
