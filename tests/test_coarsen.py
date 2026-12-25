from eval.models.pruning_utils import coarsen_position_list, coarsen_factor


def test_coarsen_follows_get_rope_index_layout():
    # sequence: 2 text | 4x4 image (16 tokens) | 3 text ; keep all -> factor 1 reproduces Qwen ids
    vis = list(range(2, 18))
    keep = list(range(21))
    pos, coarse = coarsen_position_list(keep, vis, [(0, 16)], [(1, 4, 4)], factor=1.0)
    assert pos[0] == (0, 0, 0) and pos[1] == (1, 1, 1)
    assert pos[2] == (2, 2, 2) and pos[2 + 5] == (2, 3, 3)          # token (r=1, c=1)
    assert pos[17] == (2, 5, 5)                                        # last image token (3, 3)
    assert pos[18] == (6, 6, 6)                                        # text resumes at max + 1
    assert coarse == [(4, 4)]


def test_coarsen_shrinks_grid_and_text_offset():
    vis = list(range(2, 2 + 36))                                       # 6x6 image
    keep = [0, 1] + [2 + r * 6 + c for r in (0, 3) for c in (0, 3)] + [38, 39]
    pos, coarse = coarsen_position_list(keep, vis, [(0, 36)], [(1, 6, 6)], factor=3.0)
    img = pos[2:6]
    assert {(p[1] - 2, p[2] - 2) for p in img} == {(0, 0), (0, 1), (1, 0), (1, 1)}   # dense 2x2 coarse grid
    assert coarse == [(2, 2)]
    assert pos[6] == (4, 4, 4)                                         # after max coarse id (3) + 1


def test_factor():
    assert abs(coarsen_factor(1 / 9) - 3.0) < 1e-9


def test_per_axis_factor_expands_rows_only():
    vis = list(range(1, 1 + 9))                 # 1 text | 3x3 image | 1 text
    keep = list(range(11))
    pos, coarse = coarsen_position_list(keep, vis, [(0, 9)], [(1, 3, 3)], factor=(0.5, 1.0))
    img = pos[1:10]
    rows = sorted({p[1] - 1 for p in img}); cols = sorted({p[2] - 1 for p in img})
    assert rows == [0, 2, 4] and cols == [0, 1, 2]
    assert pos[10] == (6, 6, 6) and coarse == [(5, 3)]
