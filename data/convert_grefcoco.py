"""Convert gRefCOCO (GREC; Liu et al. CVPR 2023) to GRIP-v2 jsonl.

Inputs (from the KeepParallel/gRefCOCO HF mirror, `grefs.tar.gz`):
  grefs(unc).json : list of refs  {ref_id, image_id, file_name, ann_id: [..], category_id: [..],
                                   no_target: bool, sentences: [{sent,...}], split: train|val|testA|testB}
  instances.json  : COCO-2014 instances (all objects of every image) -> full-instance annotations

Each sentence becomes one sample.  answers = boxes of ann_id (0 boxes for no-target, >1 for
multi-target).  distractor_boxes = other instances of the same category in the image.
Axes: G1 (multi-target), L2 (no-target), S2 (single target with >=1 same-class distractor),
      S3 otherwise (plain single-target referring).

python -m data.convert_grefcoco --raw data/grefcoco_raw --coco-images data/coco/train2014 --split val --out data/grefcoco
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin


def _as_list(v):
    if isinstance(v, str):
        return json.loads(v)
    return v


def convert(raw: Path, coco_images: Path, split: str, out: Path, limit: int | None = None):
    refs = json.load(open(raw / "grefs(unc).json", encoding="utf-8"))
    inst = json.load(open(raw / "instances.json", encoding="utf-8"))
    img_info = {im["id"]: im for im in inst["images"]}
    ann_by_id = {a["id"]: a for a in inst["annotations"]}
    anns_by_img = defaultdict(list)
    for a in inst["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    rows, n_refs = [], 0
    for r in refs:
        if r["split"] != split:
            continue
        if limit is not None and n_refs >= limit:
            break
        n_refs += 1
        image_id = int(r["image_id"])
        im = img_info[image_id]
        W, H = im["width"], im["height"]
        ann_ids = [int(a) for a in _as_list(r["ann_id"])]
        no_target = str(r.get("no_target", False)).lower() == "true" or not _as_list(r["ann_id"])
        boxes = []
        cats = set()
        if not no_target:
            for aid in ann_ids:
                if aid in ann_by_id:
                    x, y, w, h = ann_by_id[aid]["bbox"]
                    boxes.append([float(x), float(y), float(x + w), float(y + h)])
                    cats.add(ann_by_id[aid]["category_id"])
        distractors = []
        for a in anns_by_img[image_id]:
            if a["id"] not in ann_ids and a["category_id"] in cats and not a.get("iscrowd", 0):
                x, y, w, h = a["bbox"]
                distractors.append([float(x), float(y), float(x + w), float(y + h)])
        sents = _as_list(r["sentences"]) if isinstance(r["sentences"], str) else r["sentences"]
        m = re.match(r"^(COCO_train2014_\d{12})_\d+\.jpg$", r["file_name"])   # strip RefCOCO ann suffix
        fname = m.group(1) + ".jpg" if m else r["file_name"]
        path = coco_images / fname
        for k, s in enumerate(sents):
            expr = (s.get("sent") or s.get("raw") or "").strip()
            if not expr:
                continue
            if no_target:
                axes = ["L2"]
            elif len(boxes) > 1:
                axes = ["G1"]
            elif distractors:
                axes = ["S2"]
            else:
                axes = ["S3"]
            area = (boxes[0][2] - boxes[0][0]) * (boxes[0][3] - boxes[0][1]) / (W * H) if boxes else None
            rows.append({
                "bench_id": f"grefcoco_{split}_{r['ref_id']}_{k}", "dataset": f"grefcoco_{split}",
                "image_paths": [str(path)], "prompt": expr,
                "answers": boxes, "answer_image_idx": [0] * len(boxes),
                "widths": [W], "heights": [H], "axes": axes,
                "size_bin": size_bin(area) if area is not None else None, "bbox_ratio": area,
                "n_distractor": len(distractors), "expr_len": len(expr.split()), "n_targets": len(boxes),
                "distractor_boxes": distractors, "grip_v1_hard": False,
                "extra": {"ref_id": r["ref_id"], "image_id": image_id, "no_target": no_target,
                          "category_ids": sorted(cats)},
            })
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"grefcoco_{split}.jsonl"
    write_jsonl(out_path, rows)
    from collections import Counter
    print(f"[convert_grefcoco] {split}: {n_refs} refs -> {len(rows)} samples; axes {Counter(a for r in rows for a in r['axes'])} -> {out_path}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--coco-images", required=True, help="COCO train2014 image directory")
    ap.add_argument("--split", default="val", choices=["train", "val", "testA", "testB"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="max refs")
    a = ap.parse_args(argv)
    convert(Path(a.raw), Path(a.coco_images), a.split, Path(a.out), a.limit)


if __name__ == "__main__":
    main()
