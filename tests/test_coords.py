import math

from eval.models.coords import (CoordSpace, ImageMeta, to_original, from_original, parse_boxes,
                                box_to_token_mask, smart_resize_qwen, says_no_target)


def test_rel_1000_roundtrip():
    m = ImageMeta(orig_w=640, orig_h=480)
    b = [64, 48, 320, 240]
    orig = to_original(b, CoordSpace.REL_1000, m)
    assert all(abs(x - y) < 1e-9 for x, y in zip(orig, [40.96, 23.04, 204.8, 115.2]))
    back = from_original(orig, CoordSpace.REL_1000, m)
    assert all(abs(x - y) < 1e-9 for x, y in zip(back, b))


def test_abs_processed_scales_by_resize():
    m = ImageMeta(orig_w=1000, orig_h=500, proc_w=500, proc_h=250)
    assert to_original([50, 25, 100, 50], CoordSpace.ABS_PROCESSED, m) == [100, 50, 200, 100]


def test_rel_unit_and_clipping_and_ordering():
    m = ImageMeta(orig_w=100, orig_h=100)
    assert to_original([0.9, 0.9, 0.1, 1.5], CoordSpace.REL_UNIT, m) == [10, 90, 90, 100]


def test_parse_json_block_qwen_format():
    t = 'Here:\n```json\n[{"bbox_2d": [10, 20, 30, 40], "label": "cat"}, {"bbox_2d": [1,2,3,4], "label": "dog"}]\n```'
    assert parse_boxes(t) == [[10, 20, 30, 40], [1, 2, 3, 4]]
    assert parse_boxes(t, max_boxes=1) == [[10, 20, 30, 40]]


def test_parse_internvl_tags_and_bare():
    assert parse_boxes("<ref>cat</ref><box>[[12, 34, 56, 78]]</box>") == [[12, 34, 56, 78]]
    assert parse_boxes("the box is [0.1, 0.2, 0.3, 0.4].") == [[0.1, 0.2, 0.3, 0.4]]
    assert parse_boxes("no numbers here") == []


def test_no_target_detection():
    assert says_no_target("There is no such object in the image.")
    assert not says_no_target("Found it at [1,2,3,4]")


def test_box_to_token_mask_interior_and_ring():
    m = ImageMeta(orig_w=100, orig_h=100, grid_h=10, grid_w=10)   # 10px cells
    interior = box_to_token_mask([20, 20, 39, 39], m)              # cells (2..3, 2..3)
    assert sorted(interior) == [22, 23, 32, 33]
    ring = box_to_token_mask([20, 20, 39, 39], m, ring=1)         # 4x4 block minus the 2x2 core... core is empty here
    assert 22 not in ring or len(ring) == 16                       # with ring=1 the inner block (3..2) is empty -> full 4x4
    assert len(ring) == 16


def test_smart_resize_multiple_of_28():
    h, w = smart_resize_qwen(1080, 1920, max_pixels=1280 * 28 * 28)
    assert h % 28 == 0 and w % 28 == 0 and h * w <= 1280 * 28 * 28
