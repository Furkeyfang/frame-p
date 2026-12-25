"""E2 origin attribution probe (11-14): the given-set ops seq_off and feat_src (eval/methods/given.py,
Qwen25VL._apply_seq_off / _apply_feat_src), the set lines of scripts/make_shift_sets.line_ops and the group names of
analysis/shift_summary, on the tiny random Qwen2.5-VL of tests/test_given_ext_tiny.py (CPU, float32).

(1) seq_off moves exactly the ids of the token right before the image (<|vision_start|>, id 312) and nothing else;
    its token id is recorded; rel >= 0, reindex and a visual target raise;
(2) feat_src with pad [0, 0] and j = i reproduces the plain keep exactly (embeddings, ids, greedy text and logits)
    when the re-encoding gets the same pixels; with pad [2, 0] the listed kept slots carry exactly the re-encoded
    tokens j and every other slot and every id is unchanged; an out-of-range j raises;
(3) make_shift_sets.line_ops: vst / ftgt / fctl / fall lines map every token to the specified cell; parse_spec refuses
    feature groups off the row axis or with d <= 0; shift_summary parses the new set names.
"""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.test_given_ext_tiny import (BASE, GH, GW, GRID, N_VIS, PIX_GRID, R9, VIS0, _line, _prune, _run,   # noqa: E402
                                       _tiny_adapter, _write_set)

TGT = [8, 9, 14, 15]                       # kept tokens of BASE inside a 2 x 2 "target"


class _IP:
    image_mean = [0.5, 0.5, 0.5]


def _with_images(ad):
    from PIL import Image
    ad._last_images = [Image.new("RGB", (GW * 28, GH * 28), (10, 20, 30))]
    ad.processor.image_processor = _IP()
    return ad


# ----------------------------------------------------------------------------- (1) seq_off

def test_seq_off_moves_only_the_token_before_the_image(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    _write_set(tmp_path, "base", [_line(BASE)])
    _write_set(tmp_path, "vst", [_line(BASE, seq_off=[[-1, 0, 2, 0]])])
    e0, p0, _, _ = _prune(ad, inputs, "given-base")
    e1, p1, k1, _ = _prune(ad, inputs, "given-vst")
    assert k1 == BASE and torch.equal(e1, e0)
    want = p0.clone()
    want[1, :, VIS0 - 1] += 2                       # the h axis of slot VIS0 - 1 = <|vision_start|>
    assert torch.equal(p1, want) and not torch.equal(p1, p0)
    assert int(inputs["input_ids"][0, VIS0 - 1]) == 312
    out, lg = _run(ad, logits, "given-vst")
    ops = out.extra["given_ops"]
    assert ops["seq_off"] == [[-1, 0, 2, 0]] and ops["seq_off_token_ids"] == [312]
    ref = _run(ad, logits, "given-base")
    assert not torch.allclose(lg[0], ref[1][0], atol=1e-6)


@pytest.mark.parametrize("bad", [[[0, 0, 1, 0]], [[1, 0, 1, 0]], [[-1, 0, 1, 0], [-1, 0, 2, 0]], [[-1, 0, 1]]])
def test_seq_off_invalid_lines_raise(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, _ = _tiny_adapter()
    _write_set(tmp_path, "bad", [_line(BASE, seq_off=bad)])
    with pytest.raises(ValueError):
        _prune(ad, inputs, "given-bad")


def test_seq_off_needs_gather(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, _ = _tiny_adapter()
    _write_set(tmp_path, "vst", [_line(BASE, seq_off=[[-1, 0, 2, 0]])])
    with pytest.raises(ValueError):
        _prune(ad, inputs, "given-vst", policy="reindex")


def test_seq_off_before_the_sequence_start_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, _ = _tiny_adapter()
    _write_set(tmp_path, "far", [_line(BASE, seq_off=[[-(VIS0 + 1), 0, 2, 0]])])
    with pytest.raises(ValueError, match="not a text token"):
        _prune(ad, inputs, "given-far")


# ----------------------------------------------------------------------------- (2) feat_src

def _alt_inputs(inputs, top, bottom, seed=3):
    """Pixel inputs of the padded re-encoding: pad [0, 0] -> the original pixels; else random pixels of the padded
    patch grid (the tiny model has no image processor; the wiring, not the padding, is under test here)."""
    if top == bottom == 0:
        return inputs["pixel_values"], inputs["image_grid_thw"]
    t, h, w = PIX_GRID
    h2 = h + 2 * (top + bottom)
    g = torch.Generator().manual_seed(seed)
    return torch.randn(t * h2 * w, inputs["pixel_values"].shape[1], generator=g), torch.tensor([[t, h2, w]])


def test_feat_src_identity_reproduces_the_plain_keep(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    _with_images(ad)
    monkeypatch.setattr(ad, "_alt_pixel_inputs", lambda im: _alt_inputs(inputs, 0, 0))
    _write_set(tmp_path, "base", [_line(BASE)])
    _write_set(tmp_path, "fid", [_line(BASE, feat_src={"pad": [0, 0], "pairs": [[i, i] for i in BASE]})])
    e0, p0, _, _ = _prune(ad, inputs, "given-base")
    e1, p1, _, _ = _prune(ad, inputs, "given-fid")
    assert torch.equal(e1, e0) and torch.equal(p1, p0)
    a, b = _run(ad, logits, "given-base"), _run(ad, logits, "given-fid")
    assert a[0].text == b[0].text and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
    assert b[0].extra["given_ops"]["feat_pad"] == [0, 0] and b[0].extra["given_ops"]["feat_alt_grid"] == [GH, GW]


def test_feat_src_top_pad_moves_exactly_the_listed_features(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    _with_images(ad)
    monkeypatch.setattr(ad, "_alt_pixel_inputs", lambda im: _alt_inputs(inputs, 2, 0))
    pairs = [[i, (i // GW + 2) * GW + i % GW] for i in TGT]
    _write_set(tmp_path, "base", [_line(BASE)])
    _write_set(tmp_path, "ftgt", [_line(BASE, feat_src={"pad": [2, 0], "pairs": pairs})])
    e0, p0, _, _ = _prune(ad, inputs, "given-base")
    e1, p1, _, _ = _prune(ad, inputs, "given-ftgt")
    pv, thw = _alt_inputs(inputs, 2, 0)
    with torch.inference_mode():
        alt = ad._image_features(pv, thw)[0]
    assert alt.shape[0] == (GH + 2) * GW
    want = e0.clone()
    for i, j in pairs:
        want[0, VIS0 + BASE.index(i)] = alt[j]
    assert torch.equal(e1, want) and torch.equal(p1, p0) and not torch.equal(e1, e0)


def test_feat_src_out_of_range_source_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, _ = _tiny_adapter()
    _with_images(ad)
    monkeypatch.setattr(ad, "_alt_pixel_inputs", lambda im: _alt_inputs(inputs, 2, 0))
    _write_set(tmp_path, "far", [_line(BASE, feat_src={"pad": [2, 0], "pairs": [[8, (GH + 2) * GW]]})])
    with pytest.raises(ValueError):
        _prune(ad, inputs, "given-far")


@pytest.mark.parametrize("fs", [{"pad": [-1, 0], "pairs": [[8, 8]]}, {"pad": [1], "pairs": [[8, 8]]},
                                {"pad": [1, 0], "pairs": [[7, 7]]}, {"pad": [1, 0], "pairs": [[8, 8], [8, 9]]},
                                {"pad": [1, 0], "pairs": [[8, -1]]}])
def test_feat_src_invalid_lines_raise(tmp_path, monkeypatch, fs):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, _ = _tiny_adapter()
    _with_images(ad)
    _write_set(tmp_path, "bad", [_line(BASE, feat_src=fs)])
    with pytest.raises(ValueError):
        _prune(ad, inputs, "given-bad")


# ----------------------------------------------------------------------------- (3) set lines and names

def test_line_ops_and_names():
    from scripts.make_shift_sets import FEAT, line_ops, parse_spec
    from analysis.shift_summary import NAME
    w, d = 6, 3
    grp = dict(tgt=[8, 9, 14], all=[0, 8, 9, 14, 21], ref=[0], plc=[21], col=[], bot=[21])
    assert line_ops("vst", "r", d, grp, w) == dict(seq_off=[[-1, 0, 3, 0]], k=1)
    assert line_ops("vst", "c", -2, grp, w) == dict(seq_off=[[-1, 0, 0, -2]], k=1)
    ft = line_ops("ftgt", "r", d, grp, w)["feat_src"]
    assert ft["pad"] == [3, 0] and ft["pairs"] == [[8, 26], [9, 27], [14, 32]]       # (row + 3) * 6 + col
    fc = line_ops("fctl", "r", d, grp, w)["feat_src"]
    assert fc["pad"] == [0, 3] and fc["pairs"] == [[8, 8], [9, 9], [14, 14]]
    fa = line_ops("fall", "r", d, grp, w)
    assert fa["k"] == 5 and [p[0] for p in fa["feat_src"]["pairs"]] == grp["all"]
    assert line_ops("ref", "r", 4, grp, w) == dict(pos_off=[[0, 0, 4, 0]], k=1)
    for g in FEAT:
        with pytest.raises(AssertionError):
            parse_spec([f"{g}:c:4"])
        with pytest.raises(AssertionError):
            parse_spec([f"{g}:r:-4"])
    for name, g in (("shp_q25_vst_rp4", "vst"), ("shn_glm_ftgt_rp4", "ftgt"), ("shn_glm_fctl_rp4", "fctl"),
                    ("shnf_mimo_fall_rp4", "fall"), ("sh_q3_ref_rm4", "ref")):
        m = NAME.match(name)
        assert m and m["g"] == g
    assert NAME.match("shnf_glm_base") is None


def test_bands_partition_the_rows_without_the_target():
    """E2b: bd0 .. bd7 split the grid's rows by relative height, cover every non-GT token once, exclude the GT box;
    with gh = 16 each band is two rows, with gh = 5 some bands are empty."""
    from scripts.make_shift_sets import BANDS, groups_of, line_ops, parse_spec
    from analysis.shift_summary import NAME
    for gh, gw in ((16, 3), (5, 4), (23, 7)):
        keep = list(range(gh * gw))
        G = [gw + 1, 2 * gw + 1] if gh > 2 else []
        grp = groups_of(keep, G, gw, "b", 0, gh=gh)
        got = sorted(i for b in BANDS for i in grp[b])
        assert got == sorted(set(keep) - set(G))
        for k, b in enumerate(BANDS):
            lo, hi = (k * gh) // 8, ((k + 1) * gh) // 8
            assert all(lo <= i // gw < hi for i in grp[b])
        if gh == 16:
            assert grp["bd0"] == [0, 1, 2, 3, 5]          # rows 0-1 minus the GT token 4
    assert line_ops("bd3", "r", 4, dict(bd3=[7, 8]), 3) == dict(pos_off=[[7, 0, 4, 0], [8, 0, 4, 0]], k=2)
    assert parse_spec(["bd0:r:4", "bd7:r:4"]) == [("bd0", "r", 4), ("bd7", "r", 4)]
    assert NAME.match("sb_glm_bd7_rp4")["g"] == "bd7" and NAME.match("sb_q25_bd8_rp4") is None
