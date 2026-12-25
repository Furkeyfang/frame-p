"""Origin probe, phase 2 on InternVL (2026-11-18): the shifted re-encoding input (internvl_preprocess), the 1-D id ops
of the adapter, and the set generator scripts/make_shift_sets_ivl.py."""
import types

import numpy as np
import pytest
from PIL import Image

from analysis.token_roles import TILE_SIDE
from eval.schema import Sample
from scripts import make_shift_sets_ivl as M
from scripts.make_xarch_sets import TiledItem

PER = TILE_SIDE * TILE_SIDE


def _item(tc=3, tr=2, box=(200, 100, 330, 220), w=640, h=427):
    s = Sample(bench_id="s1", dataset="d", image_paths=["x.png"], prompt="the cat", answers=[list(box)],
               answer_image_idx=[0], widths=[w], heights=[h])
    return TiledItem(s, tc, tr, True)


def test_mosaic_index_round_trip():
    for tc, tr in ((3, 2), (1, 2), (4, 3)):
        for i in range(0, tc * tr * PER, 37):
            R, C = M.mosaic_rc(i, tc)
            assert 0 <= R < tr * TILE_SIDE and 0 <= C < tc * TILE_SIDE and M.mosaic_flat(R, C, tc) == i


def test_groups_and_id_ops():
    it = _item()
    t0 = it.tc * it.tr * PER
    keep = list(range(it.N))
    grp = M.groups_of(keep, it, 0)
    G = set(int(i) for i in it.G)
    assert set(grp["tgt"]) == {i for i in G if i < t0} and set(grp["tgh"]) == {i for i in G if i >= t0}
    assert grp["thm"] == list(range(t0, it.N)) and grp["all"] == keep
    assert len(grp["plc"]) == len(grp["tgt"]) and not set(grp["plc"]) & G and max(grp["plc"]) < t0
    assert grp["plc"] == M.groups_of(keep, it, 0)["plc"]                       # deterministic per (sample, seed)
    for g, d in (("tgt", 4), ("thm", -1), ("all", 4), ("plc", 8), ("tgh", 1)):
        ops = M.line_ops(g, d, grp, it)
        assert ops["k"] == len(grp[g]) and [p[0] for p in ops["pos_off"]] == grp[g]
        assert all(p[1:] == [0, TILE_SIDE * d, 0] for p in ops["pos_off"])
    assert M.line_ops("vst", 4, grp, it) == dict(seq_off=[[-1, 0, 64, 0]], k=1)


def test_feature_ops_map_to_the_shifted_cells():
    it = _item()
    t0 = it.tc * it.tr * PER
    grp = M.groups_of(list(range(it.N)), it, 0)
    ops = M.line_ops("ftgt", 4, grp, it)
    assert ops["feat_src"]["pad"] == [4, 0] and [i for i, _ in ops["feat_src"]["pairs"]] == grp["tgt"]
    for i, j in ops["feat_src"]["pairs"]:
        (R, C), (R2, C2) = M.mosaic_rc(i, it.tc), M.mosaic_rc(j, it.tc)
        assert (R2, C2) == (R + 4, C)
    ctl = M.line_ops("fctl", 4, grp, it)
    assert ctl["feat_src"] == dict(pad=[0, 4], pairs=[[i, i] for i in grp["tgt"]])
    th = M.line_ops("fthm", 1, grp, it)
    rows = [(i - t0) // TILE_SIDE for i, _ in th["feat_src"]["pairs"]]
    assert th["feat_src"]["pad"] == [it.tr, 0] and max(rows) == TILE_SIDE - 2 and len(rows) == PER - TILE_SIDE
    assert all(j == i + TILE_SIDE for i, j in th["feat_src"]["pairs"])
    thc = M.line_ops("fthc", 1, grp, it)
    assert thc["feat_src"]["pad"] == [0, it.tr] and thc["feat_src"]["pairs"] == [[i, i] for i, _ in th["feat_src"]["pairs"]]


def test_target_at_the_bottom_is_left_out_of_the_feature_cells():
    it = _item(box=(200, 330, 330, 420))                     # reaches the last mosaic rows
    grp = M.groups_of(list(range(it.N)), it, 0)
    assert max(M.mosaic_rc(i, it.tc)[0] for i in grp["tgt"]) + 4 >= it.tr * TILE_SIDE
    assert M.line_ops("ftgt", 4, grp, it) is None and M.line_ops("fctl", 4, grp, it) is None
    assert M.line_ops("tgt", 4, grp, it) is not None


def test_parse_spec_and_names():
    assert M.parse_spec(["tgt:-4,4,8", "fthm:1"]) == [("tgt", -4), ("tgt", 4), ("tgt", 8), ("fthm", 1)]
    assert M.set_name("shi_t", "tgt", -4) == "shi_t_tgt_rm4" and M.set_name("shif", "fthm", 1) == "shif_fthm_rp1"
    with pytest.raises(AssertionError):
        M.parse_spec(["ftgt:-4"])
    from analysis.shift_ivl import NAME
    m = NAME.match("shi_t_tgt_rm4")
    assert (m["prefix"], m["g"], m["s"], m["d"]) == ("shi_t", "tgt", "m", "4")


def test_shift_down_is_an_identity_at_zero_and_moves_the_content():
    from eval.models.internvl_preprocess import shift_down
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 256, size=(40, 30, 3), dtype=np.uint8), "RGB")
    a = np.asarray(im)
    assert np.array_equal(np.asarray(shift_down(im, 0, 0, (9, 9, 9))), a)
    b = np.asarray(shift_down(im, 7, 0, (9, 9, 9)))
    assert np.array_equal(b[7:], a[:-7]) and (b[:7] == 9).all()
    c = np.asarray(shift_down(im, 0, 5, (9, 9, 9)))
    assert np.array_equal(c[:-5], a[:-5]) and (c[-5:] == 9).all()


def test_load_image_shifted_matches_the_plain_loader(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from eval.models.internvl_preprocess import load_image_dynamic, load_image_shifted
    rng = np.random.default_rng(1)
    p = tmp_path / "im.png"
    Image.fromarray(rng.integers(0, 256, size=(427, 640, 3), dtype=np.uint8), "RGB").save(p)
    pv, lay = load_image_dynamic(str(p))
    pv0, lay0 = load_image_shifted(str(p), 0, 0)
    assert lay == lay0 and torch.equal(pv, pv0)
    cols, rows, th = lay
    assert th and rows >= 1
    pv4, _ = load_image_shifted(str(p), 4, 0)
    mos = lambda t: t[:cols * rows].view(rows, cols, 3, 448, 448).permute(2, 0, 3, 1, 4).reshape(3, rows * 448, cols * 448)
    a, b = mos(pv), mos(pv4)
    assert torch.equal(b[:, 112:], a[:, :-112]) and b[:, :112].abs().max() < 0.02       # blank = the mean colour
    sh = round(112 / rows)
    assert torch.equal(pv4[-1][:, sh:], pv[-1][:, :-sh]) and pv4[-1][:, :sh].abs().max() < 0.02
    pvb, _ = load_image_shifted(str(p), 0, 4)
    c = mos(pvb)
    assert torch.equal(c[:, :-112], a[:, :-112]) and c[:, -112:].abs().max() < 0.02
    with pytest.raises(ValueError):
        load_image_shifted(str(p), rows * 16, 0)


def test_one_dimensional_id_ops():
    torch = pytest.importorskip("torch")
    from eval.models.internvl import InternVL
    IMG = 99
    ids = torch.tensor([1, 2, 3, 7] + [IMG] * 8 + [5, 6])            # token 7 right before the image
    vis = torch.nonzero(ids == IMG).squeeze(-1)
    keep = [1, 4, 6]
    keep_seq = torch.tensor([0, 1, 2, 3, 5, 8, 10, 12, 13])
    pos = keep_seq.view(1, -1).clone()
    fake = types.SimpleNamespace(img_context_token_id=IMG)
    ops = {}
    out = InternVL._apply_pos_ops_1d(fake, pos, keep_seq, vis, keep, ids, [(4, 0, 16, 0), (6, 0, -32, 0)],
                                     [(-1, 0, 64, 0)], ops)
    assert out.tolist() == [[0, 1, 2, 3 + 64, 5, 8 + 16, 10 - 32, 12, 13]] and pos.tolist() == [keep_seq.tolist()]
    assert ops == {"seq_off_token_ids": [7]}
    with pytest.raises(ValueError):                                   # rel -1 from a later visual token is visual
        InternVL._apply_pos_ops_1d(fake, pos, keep_seq, vis[1:], keep, ids, [], [(-1, 0, 1, 0)], None)
