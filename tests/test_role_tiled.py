"""InternVL tiled token roles (analysis/token_roles.py role_map_tiled / role_features_tiled / tile_grid) and the
InternVL path of analysis/role_anatomy.py on a synthetic preds tree."""
import csv
import json

import numpy as np

from analysis.token_roles import (ROLES, mosaic_seq_index, n_tiled_tokens, role_features, role_features_tiled,
                                  role_map, role_map_tiled, tile_grid)
from eval.schema import Sample

G_CODES = (ROLES["g_edge"], ROLES["g_core"])


# ----------------------------------------------------------------------------- tile grid

def _official_tile_layout(width, height, min_num=1, max_num=12, image_size=448, use_thumbnail=True):
    """Direct transcription of the rule in eval/models/internvl_preprocess.py (find_closest_aspect_ratio +
    tile_layout, used by load_image_dynamic <- InternVL._load_tiles with max_num = 12, input_size = 448), which mirrors
    InternVL's official dynamic_preprocess: target ratios = set of (i, j) with min_num <= i*j <= max_num sorted by
    i*j; the closest aspect ratio wins, an exact tie goes to the later ratio iff area > 0.5 * size^2 * i * j."""
    aspect_ratio = width / height
    target_ratios = set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                        if min_num <= i * j <= max_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    best_ratio_diff, best_ratio, area = float("inf"), (1, 1), width * height
    for ratio in target_ratios:
        ratio_diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if ratio_diff < best_ratio_diff:
            best_ratio_diff, best_ratio = ratio_diff, ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio[0], best_ratio[1], bool(use_thumbnail and best_ratio[0] * best_ratio[1] != 1)


def test_tile_grid_known_sizes():
    cases = {(640, 480): (4, 3, True),          # 4:3 -> 12 tiles + thumbnail (13, as in internvl.resize_max_tiles)
             (1000, 1000): (3, 3, True),        # square ties 1x1 / 2x2 / 3x3: area rule picks 3x3
             (600, 600): (1, 1, False),         # area 360000 <= 0.5*448^2*4 -> stays 1x1, no thumbnail
             (896, 448): (2, 1, True),
             (200, 100): (2, 1, True),          # 2:1 ties 2x1 / 4x2: small image keeps 2x1
             (1920, 1080): (4, 2, True),        # 16:9: 2x1 / 4x2 tie at 0.22, large image -> 4x2
             (480, 1200): (2, 5, True)}
    for (W, H), want in cases.items():
        assert tile_grid(W, H) == want, (W, H)
        assert _official_tile_layout(W, H) == want, (W, H)
    assert tile_grid(640, 480, max_tiles=6) == (3, 2, True)          # resize budget: 7 tiles
    assert tile_grid(640, 480, max_tiles=1) == (1, 1, False)


def test_tile_grid_matches_official_rule():
    from eval.models.internvl_preprocess import tile_layout          # pure function, no torch needed
    rng = np.random.default_rng(0)
    sizes = [(int(w), int(h)) for w, h in rng.integers(16, 4000, (400, 2))]
    for i in range(1, 13):                                             # exact candidate ratios and their midpoints
        for j in range(1, 13):
            if i * j <= 12:
                sizes += [(448 * i, 448 * j), (100 * i, 100 * j), (150 * i + 150, 100 * j + 100)]
    for mx in (12, 6, 3):
        for W, H in sizes:
            want = _official_tile_layout(W, H, max_num=mx)
            assert tile_grid(W, H, max_tiles=mx) == want, (W, H, mx)
            assert tile_layout(W, H, max_num=mx) == want, (W, H, mx)


# ----------------------------------------------------------------------------- role map / features

def _sample(W, H, gt, dis=(), bid="s"):
    return Sample(bench_id=bid, dataset="syn", image_paths=["x.jpg"], prompt="the thing", answers=[list(gt)],
                  answer_image_idx=[0], widths=[W], heights=[H], size_bin="small",
                  bbox_ratio=(gt[2] - gt[0]) * (gt[3] - gt[1]) / (W * H), distractor_boxes=[list(d) for d in dis])


# 2 x 1 tiles + thumbnail: 896 x 448 px, mosaic 16 x 32 cells of 28 px; thumbnail cells 56 x 28 px.
W2, H2 = 896, 448
GT_RIGHT = [560.0, 112.0, 672.0, 224.0]           # mosaic rows 4-7, cols 20-23 = right tile local cols 4-7
RIGHT_G = sorted(256 + r * 16 + c for r in range(4, 8) for c in range(4, 8))
RIGHT_CORE = sorted(256 + r * 16 + c for r in range(5, 7) for c in range(5, 7))
THUMB_G = sorted(512 + r * 16 + c for r in range(4, 8) for c in range(10, 12))     # thumbnail cols 10-11, rows 4-7


def test_role_map_tiled_right_tile():
    s = _sample(W2, H2, GT_RIGHT)
    assert tile_grid(W2, H2) == (2, 1, True)
    R, part = role_map_tiled(s, 2, 1, True)
    assert len(R) == len(part) == n_tiled_tokens(2, 1, True) == 768
    assert (part[:512] == 0).all() and (part[512:] == 1).all()
    g = np.flatnonzero(np.isin(R, G_CODES))
    assert g.tolist() == RIGHT_G + THUMB_G                            # only right-tile and thumbnail tokens
    assert np.flatnonzero(R == ROLES["g_core"]).tolist() == RIGHT_CORE
    assert set(np.flatnonzero(R[512:] == ROLES["g_edge"]) + 512) == set(THUMB_G)   # 2-column box: all edge
    # left tile: rows 4-7 are row anchors (box rows), never GT
    assert not np.isin(R[:256], G_CODES).any() and (R[4 * 16:8 * 16] == ROLES["a_row"]).all()
    # mosaic tokens carry exactly role_map on the 16 x 32 mosaic grid, thumbnail role_map on 16 x 16
    assert (R[mosaic_seq_index(2, 1)] == role_map(s, 16, 32)).all()
    assert (R[512:].reshape(16, 16) == role_map(s, 16, 16)).all()
    # a box straddling the tile boundary stays one contiguous block on the mosaic
    s2 = _sample(W2, H2, [392.0, 28.0, 504.0, 84.0], dis=[[0.0, 300.0, 100.0, 400.0]])
    R2, _ = role_map_tiled(s2, 2, 1, True)
    assert (R2[mosaic_seq_index(2, 1)] == role_map(s2, 16, 32)).all()
    left = {int(i) for i in np.flatnonzero(np.isin(R2, G_CODES)) if i < 256}
    right = {int(i) for i in np.flatnonzero(np.isin(R2, G_CODES)) if 256 <= i < 512}
    assert left == {r * 16 + c for r in (1, 2) for c in (14, 15)}
    assert right == {256 + r * 16 + c for r in (1, 2) for c in (0, 1)}         # mosaic cols 14-17, rows 1-2


def test_role_features_tiled_sequence_order():
    s = _sample(W2, H2, GT_RIGHT)
    R, part = role_map_tiled(s, 2, 1, True)
    left_low = [r * 16 + c for r in range(8, 16) for c in range(16)]          # left tile, mosaic rows 8-15
    dele = set(left_low) | {256, 511, 512 + 2 * 16 + 2, THUMB_G[0]}
    kept = sorted(set(range(768)) - dele)
    f = role_features_tiled(kept, R, part, 2, 1, gt_rc=(4, 7, 20, 23))
    # the left tile precedes the right tile in sequence order: its 128 deletions (mosaic rows BELOW the box) and
    # token 256 count before the target; in mosaic raster order they would not
    assert f["n_del_before"] == 128 + 1
    Km = np.zeros(768, dtype=bool); Km[kept] = True
    raster = role_features(np.flatnonzero(Km[mosaic_seq_index(2, 1)].reshape(-1)), role_map(s, 16, 32))
    assert raster["n_del_before"] == 1
    assert f["n_del_after"] == 1 + 2 and f["n_del_inside_span"] == 0     # token 511 + 2 thumbnail deletions
    assert f["rows_del_before"] == 0 and f["rows_alive"] == 16 and f["cols_alive"] == 32
    assert f["n_full"] == 512 and f["n_kept"] == 512 - 130 and f["recall_g_all"] == 1.0
    assert f["n_g_edge"] + f["n_g_core"] == 16
    assert abs(f["th_recall_g_all"] - 7 / 8) < 1e-12 and abs(f["th_kept_frac"] - 254 / 256) < 1e-12
    th_bg = int(((R == ROLES["bg"]) & (part == 1)).sum())
    assert abs(f["th_recall_bg"] - (th_bg - 1) / th_bg) < 1e-12
    for k in raster:                                                    # same keys as role_features
        assert k in f
    # mosaic rows 0-1 dead in both tiles -> 2 dead rows above the GT box
    kept2 = sorted(set(range(768)) - set(range(32)) - set(range(256, 288)))
    f2 = role_features_tiled(kept2, R, part, 2, 1, gt_rc=(4, 7, 20, 23))
    assert f2["rows_del_before"] == 2 and f2["n_del_before"] == 64


def test_single_tile_has_no_thumbnail():
    s = _sample(448, 448, [100.0, 100.0, 200.0, 200.0])
    assert tile_grid(448, 448) == (1, 1, False)
    R, part = role_map_tiled(s, 1, 1, False)
    assert len(R) == 256 and not part.any()
    assert (R.reshape(16, 16) == role_map(s, 16, 16)).all()
    f = role_features_tiled(range(0, 256, 2), R, part, 1, 1)
    assert np.isnan(f["th_recall_g_all"]) and np.isnan(f["th_recall_bg"]) and np.isnan(f["th_kept_frac"])
    for k, v in role_features(range(0, 256, 2), R.reshape(16, 16)).items():     # one tile: mosaic = raster
        assert f[k] == v or (np.isnan(f[k]) and np.isnan(v)), k


# ----------------------------------------------------------------------------- role_anatomy end to end

MODEL = "internvl3.5-8b"
SIZES = [(896, 448), (448, 896), (448, 448), (1344, 448)]       # 2x1+th, 1x2+th, 1x1, 3x1+th
TAGS = {"mA": False, "mB_kpid": True}
RATIOS = (0.5, 0.25)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pred(bid, tag, r, boxes, n, t, kept=None, kpid=False, grids=True):
    p = {"bench_id": bid, "model": MODEL, "method": tag, "retain": r, "keep_position_ids": kpid, "raw_text": "",
         "boxes": boxes, "format_ok": bool(boxes), "n_visual_tokens_full": n}
    if grids:
        p["visual_grids"] = [[t, 16, 16]]
    if kept is not None:
        p["kept_indices"] = sorted(int(k) for k in kept)
        p["n_visual_tokens_kept"] = len(kept)
    return p


def _tree(tmp_path, n_samples=40):
    rng = np.random.default_rng(0)
    samples, info = [], {}
    for i in range(n_samples):
        W, H = SIZES[i % len(SIZES)]
        tc, tr, th = tile_grid(W, H)
        cw, ch = W / (16 * tc), H / (16 * tr)
        h, w = (int(v) for v in rng.integers(1, 6, 2))
        r1, c1 = int(rng.integers(0, 16 * tr - h + 1)), int(rng.integers(0, 16 * tc - w + 1))
        gt = [c1 * cw, r1 * ch, (c1 + w) * cw, (r1 + h) * ch]
        if i == 0:
            gt = GT_RIGHT
        dis = [[0.0, H - 2 * ch, 2 * cw, float(H)]] if i % 3 == 0 else []
        b = f"s{i:02d}"
        info[b] = (gt, dis, n_tiled_tokens(tc, tr, th), tc * tr + int(th), ch)
        samples.append(_sample(W, H, gt, dis, bid=b).to_json())
    split = tmp_path / "split.jsonl"
    _write(split, samples)
    root = tmp_path / "preds"
    _write(root / MODEL / "none" / "retain1.jsonl",
           [_pred(b, "none", 1.0, [gt] if int(b[1:]) % 8 != 7 else [[0.0, 0.0, 5.0, 5.0]], n, t)
            for b, (gt, _, n, t, _) in info.items()])
    for tag, kpid in TAGS.items():
        for r in RATIOS:
            rows = []
            for b, (gt, dis, n, t, ch) in info.items():
                kept = rng.choice(n, int(n * r), replace=False)
                u = rng.random()
                if u < 0.45:
                    box = [gt]
                elif u < 0.6 and dis:
                    box = [dis[0]]
                elif u < 0.9:
                    box = [[gt[0], gt[1] + 2 * ch, gt[2], gt[3] + 2 * ch]]        # 2 mosaic cells down
                else:
                    box = []
                if tag == "mA" and r == 0.5 and b == "s00":
                    # left tile fully deleted, right tile and thumbnail kept: box on kept cells, 256 deleted before
                    kept, box = list(range(256, 768)), [GT_RIGHT]
                rows.append(_pred(b, tag, r, box, n, t, kept, kpid, grids=int(b[1:]) % 2 == 0))
            _write(root / MODEL / tag / f"retain{r:g}.jsonl", rows)
    return split, root


def test_role_anatomy_internvl(tmp_path):
    from analysis.role_anatomy import main
    split, root = _tree(tmp_path)
    out = tmp_path / "out"
    assert main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--out", str(out),
                 "--min-broken", "2"]) == 0
    with open(out / f"role_features_{MODEL}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 40 * len(TAGS) * len(RATIOS)                  # no row skipped
    md = (out / f"role_anatomy_{MODEL}.md").read_text(encoding="utf-8")
    assert "Rows skipped for a grid mismatch / unknown grid: none." in md
    for h in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "Tiled input (InternVL)"):
        assert h in md
    heads = [ln for ln in md.split("## 2.")[0].splitlines() if ln.startswith(("| cell |", "| policy | ratio | cells |"))]
    assert len(heads) == 2 and all("th_recall_g_all" in h and "th_kept_frac" in h for h in heads)   # per-cell, pooled
    for r in rows:
        for k, v in r.items():
            if (k.startswith("recall_") or k.startswith("th_")) and v not in ("", "nan"):
                assert 0.0 <= float(v) <= 1.0
    pick = {(r["bench_id"], r["tag"], float(r["ratio"])): r for r in rows}
    r0 = pick[("s00", "mA", 0.5)]
    assert float(r0["n_del_before"]) == 256 and float(r0["rows_del_before"]) == 0
    assert float(r0["recall_g_all"]) == 1.0 and float(r0["th_kept_frac"]) == 1.0
    assert float(r0["on_kept"]) == 1.0 and float(r0["iou"]) == 1.0 and abs(float(r0["dy_c"])) < 1e-9
    assert float(r0["n_full"]) == 512 and float(r0["tile_cols"]) == 2 and float(r0["thumbnail"]) == 1
    single = [r for r in rows if float(r["tile_cols"]) == 1 and float(r["tile_rows"]) == 1]
    assert single and all(r["th_kept_frac"] in ("", "nan") for r in single)
    shifted = [r for r in rows if r["dy_c"] not in ("", "nan") and abs(float(r["dy_c"]) - 2.0) < 1e-9]
    assert shifted                                                     # dy_c in mosaic token cells


def test_internvl_count_mismatch_skipped(tmp_path):
    from analysis.aggregate import load_preds
    from analysis.role_anatomy import build_rows
    from eval.schema import load_samples
    split, root = _tree(tmp_path, n_samples=8)
    bad = root / MODEL / "mA" / "retain0.5.jsonl"
    rows = [json.loads(x) for x in bad.read_text(encoding="utf-8").splitlines()]
    rows[0]["n_visual_tokens_full"] += 256                             # s00: 4 tiles claimed, layout gives 3
    rows[1]["visual_grids"] = [[2, 16, 16]]                            # s01 (1x2 + thumbnail = 3) mislabelled
    _write(bad, rows)
    S = {s.bench_id: s for s in load_samples(split)}
    _, out, skipped = build_rows(S, load_preds(root, MODEL), MODEL)
    assert dict(skipped) == {"mA": 2}
    assert len(out) == 8 * len(TAGS) * len(RATIOS) - 2
