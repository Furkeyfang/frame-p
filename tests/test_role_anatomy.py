"""analysis/role_anatomy.py on a tiny synthetic preds tree (6x6 token grid, 20-px cells)."""
import csv
import json

import numpy as np

from analysis.role_anatomy import main
from eval.schema import Sample

GH = GW = 6
CELL = 20
MODEL = "qwen2.5-vl-7b"
TAGS = {"mA": False, "mB_kpid": True, "mC_kpid": True}      # tag -> keep_position_ids
RATIOS = (0.5, 0.25)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pred(bid, tag, r, boxes, kept=None, kpid=False):
    p = {"bench_id": bid, "model": MODEL, "method": tag, "retain": r, "keep_position_ids": kpid, "raw_text": "",
         "boxes": boxes, "format_ok": bool(boxes), "n_visual_tokens_full": GH * GW,
         "visual_grids": [[1, GH, GW]]}
    if kept is not None:
        p["kept_indices"] = sorted(int(k) for k in kept)
        p["n_visual_tokens_kept"] = len(kept)
    return p


def _tree(tmp_path):
    rng = np.random.default_rng(0)
    samples, gts = [], {}
    for i in range(40):
        h, w = rng.integers(1, 5, 2)
        r1, c1 = rng.integers(0, GH - h + 1), rng.integers(0, GW - w + 1)
        gt = [float(c1 * CELL), float(r1 * CELL), float((c1 + w) * CELL), float((r1 + h) * CELL)]
        if i in (0, 1):
            gt = [20.0, 20.0, 60.0, 60.0] if i == 0 else [20.0, 40.0, 60.0, 80.0]
        dis = [[100.0, 100.0, 120.0, 120.0]] if i % 3 == 0 else []
        gts[f"s{i}"] = (gt, dis)
        samples.append(Sample(bench_id=f"s{i}", dataset="syn", image_paths=[f"img{i}.jpg"], prompt="the thing",
                              answers=[gt], answer_image_idx=[0], widths=[GW * CELL], heights=[GH * CELL],
                              size_bin="small", bbox_ratio=(gt[2] - gt[0]) * (gt[3] - gt[1]) / (GW * GH * CELL ** 2),
                              n_distractor=len(dis), distractor_boxes=dis).to_json())
    split = tmp_path / "split.jsonl"
    _write(split, samples)
    root = tmp_path / "preds"
    _write(root / MODEL / "none" / "retain1.jsonl",
           [_pred(b, "none", 1.0, [gt] if int(b[1:]) % 8 != 7 else [[0.0, 0.0, 5.0, 5.0]]) for b, (gt, _) in gts.items()])
    for tag, kpid in TAGS.items():
        for r in RATIOS:
            rows = []
            for b, (gt, dis) in gts.items():
                kept = rng.choice(GH * GW, int(GH * GW * r), replace=False)
                u = rng.random()
                if u < 0.45:
                    box = [gt]
                elif u < 0.6 and dis:
                    box = [dis[0]]
                elif u < 0.9:
                    box = [[gt[0], gt[1] + 40.0, gt[2], gt[3] + 40.0]]
                else:
                    box = []
                if tag == "mA" and r == 0.5 and b == "s0":
                    # alive rows {0,1,2,3,5}, row 4 dead; box rows/cols 1-2 holds kept (1,1) and (2,2)
                    kept, box = [0, 7, 14, 23, 30], [[20.0, 20.0, 60.0, 60.0]]
                if tag == "mA" and r == 0.5 and b == "s1":
                    kept, box = [0, 1, 30, 31], [[20.0, 40.0, 60.0, 80.0]]      # alive rows {0,5}; box rows 2-3
                rows.append(_pred(b, tag, r, box, kept, kpid))
            _write(root / MODEL / tag / f"retain{r:g}.jsonl", rows)
    return split, root


def test_role_anatomy(tmp_path):
    split, root = _tree(tmp_path)
    out = tmp_path / "out"
    assert main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--out", str(out),
                 "--min-broken", "2"]) == 0
    with open(out / f"role_features_{MODEL}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 40 * len(TAGS) * len(RATIOS)
    assert len({(r["bench_id"], r["tag"], r["ratio"]) for r in rows}) == len(rows)
    for r in rows:
        for k, v in r.items():
            if k.startswith("recall_") and v not in ("", "nan"):
                assert 0.0 <= float(v) <= 1.0
        assert r["policy"] == ("gather" if TAGS[r["tag"]] else "reindex")
    pick = {(r["bench_id"], r["tag"], float(r["ratio"])): r for r in rows}
    r0 = pick[("s0", "mA", 0.5)]
    assert abs(float(r0["on_kept"]) - 0.5) < 1e-9                 # 2 of the 4 cells under the box are kept
    assert abs(float(r0["snap_y"]) - (-2.5)) < 1e-9               # edges on alive rows 1, 2; dead row 4
    assert float(r0["snap_y"]) < 0 and r0["group"] == "kept"
    assert abs(float(r0["dy_c"])) < 1e-9 and float(r0["iou"]) == 1.0
    r1 = pick[("s1", "mA", 0.5)]
    assert float(r1["snap_y"]) > 0                                 # edges on dead rows 2, 3
    assert float(r1["rows_del_before"]) == 1.0                     # GT top row 2: row 1 dead, row 0 alive
    # a shifted prediction is 2 cells down
    shifted = [r for r in rows if r["dy_c"] not in ("", "nan") and abs(float(r["dy_c"]) - 2.0) < 1e-9]
    assert shifted
    md = (out / f"role_anatomy_{MODEL}.md").read_text(encoding="utf-8")
    for h in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6."):
        assert h in md
    assert "th_recall" not in md and "Tiled input" not in md and "th_kept_frac" not in rows[0]   # InternVL-only


def test_paired_and_spearman():
    from analysis.role_anatomy import ROLE_NAMES, paired_values, spearman

    def row(tag, rec, brk, rdb=0.0):
        f = {f"recall_{n}": 0.5 for n in ROLE_NAMES}
        f.update({f"recall_{k}": v for k, v in rec.items()})
        return dict(f, bench_id="s", ratio=0.25, policy="gather", tag=tag, rows_del_before=rdb,
                    group="broken" if brk else "kept")

    rows = [row("a", {"g_edge": 0.1, "d": float("nan")}, True), row("b", {"g_edge": 0.6}, False),
            row("c", {"g_edge": 0.65, "r1": 0.9}, True)]
    pv = paired_values(rows)
    v, g = pv[("g_edge", "gather")]
    assert v == [1.0] and g == ["s"]               # only (a, b): (a, c) differs in r1 too
    assert pv[("r1", "gather")][0] == [-1.0]      # (b, c): b keeps 0.4 less r1, g_edge within 0.1; b ok, c broken
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 3, 1]) + spearman([1, 2, 3, 4], [1, 3, 3, 4])) < 1e-12
