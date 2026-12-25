"""Convert Ref-L4 (Chen et al. 2024; HF JierunChen/Ref-L4, CC BY-NC 4.0) to GRIP-v2 jsonl.

Parquet columns: id, caption, bbox [x, y, w, h], bbox_area, bbox_id, ori_category_id, image_id,
height, width, file_name, is_rewrite, split.  Images ship in images.tar.gz (extract to <raw>/images).

Axes: L1 (long expressions, the dataset's purpose) for every sample; S1 additionally when the box
is tiny/small (< 5% of the image).  n_distractor is unknown here (no full-instance annotation);
left None and later estimated by a detector (checklist B9).

python -m data.convert_refl4 --raw data/refl4_raw --split val --out data/refl4
"""
from __future__ import annotations

import argparse
from pathlib import Path

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin


def convert(raw: Path, split: str, out: Path, images_dir: Path | None = None, limit: int | None = None):
    import pyarrow.parquet as pq
    images_dir = images_dir or (raw / "images")
    t = pq.read_table(raw / f"ref-l4-{split}.parquet")
    rows = []
    for i, r in enumerate(t.to_pylist()):
        if limit is not None and i >= limit:
            break
        x, y, w, h = r["bbox"]
        W, H = r["width"], r["height"]
        area = (w * h) / (W * H)
        sb = size_bin(area)
        axes = ["L1"] + (["S1"] if sb in ("tiny", "small") else [])
        expr = r["caption"].strip()
        rows.append({
            "bench_id": f"refl4_{split}_{r['id']}", "dataset": f"refl4_{split}",
            "image_paths": [str(images_dir / r["file_name"])], "prompt": expr,
            "answers": [[float(x), float(y), float(x + w), float(y + h)]], "answer_image_idx": [0],
            "widths": [W], "heights": [H], "axes": axes, "size_bin": sb, "bbox_ratio": area,
            "n_distractor": None, "expr_len": len(expr.split()), "n_targets": 1,
            "distractor_boxes": [], "grip_v1_hard": False,
            "extra": {"bbox_id": r["bbox_id"], "category": r["ori_category_id"], "image_id": r["image_id"],
                      "is_rewrite": r["is_rewrite"], "source": "o365" if str(r["image_id"]).startswith("o365") else "coco"},
        })
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"refl4_{split}.jsonl"
    write_jsonl(p, rows)
    from collections import Counter
    print(f"[convert_refl4] {split}: {len(rows)} samples; size_bin {Counter(r['size_bin'] for r in rows)}; "
          f"expr_len median {sorted(r['expr_len'] for r in rows)[len(rows) // 2]} -> {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", required=True); ap.add_argument("--images", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    convert(Path(a.raw), a.split, Path(a.out), Path(a.images) if a.images else None, a.limit)


if __name__ == "__main__":
    main()
