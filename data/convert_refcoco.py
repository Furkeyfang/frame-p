"""Convert lmms-lab RefCOCO / RefCOCO+ / RefCOCOg parquet files (images embedded) to GRIP-v2 jsonl.

Each parquet row = one object with several referring expressions (`answer`) and a COCO
[x, y, w, h] bbox.  Following the standard REC protocol every expression becomes one sample
(val: 8,811 objects -> 10,834 expressions).  JPEG bytes are written once per image.

python -m data.convert_refcoco --raw data/refcoco_raw --split val --out data/refcoco
  -> data/refcoco/images/*.jpg, data/refcoco/refcoco_val.jsonl
"""
from __future__ import annotations

import argparse
import glob
import io
import json
from pathlib import Path

from PIL import Image

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin


def convert(raw: Path, split: str, out: Path, limit_objects: int | None = None, name: str = "refcoco"):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(raw / "data" / f"{split}-*.parquet")))
    assert files, f"no parquet for split {split} under {raw}"
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, n_obj, sizes = [], 0, {}
    for f in files:
        t = pq.read_table(f)
        for r in t.to_pylist():
            if limit_objects is not None and n_obj >= limit_objects:
                break
            n_obj += 1
            img = r["image"]
            base = img.get("path") or r["file_name"].rsplit("_", 1)[0] + ".jpg"
            path = img_dir / base
            if base not in sizes:
                if not path.exists():
                    path.write_bytes(img["bytes"])
                with Image.open(io.BytesIO(img["bytes"])) as im:
                    sizes[base] = im.size
            W, H = sizes[base]
            x, y, w, h = r["bbox"]
            box = [float(x), float(y), float(x + w), float(y + h)]
            for k, expr in enumerate(r["answer"]):
                expr = expr.strip()
                if not expr:
                    continue
                rows.append({
                    "bench_id": f"{name}_{split}_{r['question_id']}_{k}",
                    "dataset": f"{name}_{split}",
                    "image_paths": [str(path)], "prompt": expr,
                    "answers": [box], "answer_image_idx": [0],
                    "widths": [W], "heights": [H],
                    "axes": ["S3"], "size_bin": size_bin(w * h / (W * H)), "bbox_ratio": w * h / (W * H),
                    "n_distractor": None, "expr_len": len(expr.split()), "n_targets": 1,
                    "distractor_boxes": [], "grip_v1_hard": False,
                    "extra": {"question_id": r["question_id"], "iscrowd": r["iscrowd"], "coco_file": r["file_name"]},
                })
    out_path = out / f"{name}_{split}.jsonl"
    write_jsonl(out_path, rows)
    print(f"[convert_refcoco] {split}: {n_obj} objects, {len(rows)} expressions, {len(sizes)} images -> {out_path}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--split", default="val", help="val | test | testA | testB (RefCOCO/+) ; val | test (RefCOCOg)")
    ap.add_argument("--name", default="refcoco", choices=["refcoco", "refcocoplus", "refcocog"],
                    help="dataset tag; lmms-lab repos: lmms-lab/RefCOCO, lmms-lab/RefCOCOplus, lmms-lab/RefCOCOg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-objects", type=int, default=None)
    a = ap.parse_args(argv)
    convert(Path(a.raw), a.split, Path(a.out), a.limit_objects, a.name)


if __name__ == "__main__":
    main()
