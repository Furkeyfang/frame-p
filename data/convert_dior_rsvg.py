"""DIOR-RSVG (Zhan et al. 2023; HF mirror LittleCollections/DIOR-RSVG, research use) -> GRIP-v2 jsonl.

Layout: Annotations/<id>.xml (VOC style, ONE object per file with <name>, <bndbox>, <description>),
JPEGImages/<id>.jpg, and train/val/test.txt listing indices into the sorted XML list.
Axes: D1 (remote-sensing domain); S1 additionally for tiny/small boxes.

python -m data.convert_dior_rsvg --raw data/dior_rsvg_raw --split test --out data/dior_rsvg
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin


def convert(raw: Path, split: str, out: Path, limit: int | None = None):
    ann_dir = raw / "Annotations"
    img_dir = raw / "JPEGImages"
    xmls = sorted(ann_dir.glob("*.xml"))
    idx = [int(l.strip()) for l in open(raw / f"{split}.txt", encoding="utf-8") if l.strip()]
    rows = []
    for n, i in enumerate(idx):
        if limit is not None and n >= limit:
            break
        if i >= len(xmls):
            continue
        root = ET.parse(xmls[i]).getroot()
        fname = root.findtext("filename") or (xmls[i].stem + ".jpg")
        W = int(root.findtext("size/width")); H = int(root.findtext("size/height"))
        for k, obj in enumerate(root.findall("object")):
            name = obj.findtext("name") or ""
            desc = (obj.findtext("description") or "").strip()
            bb = obj.find("bndbox")
            box = [float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")]
            if not desc:
                continue
            area = (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
            sb = size_bin(area)
            axes = ["D1"] + (["S1"] if sb in ("tiny", "small") else [])
            rows.append({
                "bench_id": f"dior_{split}_{xmls[i].stem}_{k}", "dataset": f"dior_rsvg_{split}",
                "image_paths": [str(img_dir / fname)], "prompt": desc, "answers": [box], "answer_image_idx": [0],
                "widths": [W], "heights": [H], "axes": axes, "size_bin": sb, "bbox_ratio": area,
                "n_distractor": None, "expr_len": len(desc.split()), "n_targets": 1,
                "distractor_boxes": [], "grip_v1_hard": False,
                "extra": {"category": name, "xml_index": i},
            })
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"dior_rsvg_{split}.jsonl"
    write_jsonl(p, rows)
    from collections import Counter
    print(f"[convert_dior_rsvg] {split}: {len(idx)} ids -> {len(rows)} samples; size_bin {Counter(r['size_bin'] for r in rows)} -> {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    convert(Path(a.raw), a.split, Path(a.out), a.limit)


if __name__ == "__main__":
    main()
