"""Flickr30k Entities (Plummer et al. 2015) -> GRIP-v2 jsonl (axis D1 natural-image phrase grounding).

Annotations/<img>.xml : VOC-style; each <object> has <name> = entity id (may repeat for multi-box entities)
                        and a <bndbox>, or <nobndbox>1</nobndbox> for non-visual entities.
Sentences/<img>.txt   : 5 captions with  [/EN#<id>/<type> phrase]  markup.
Images                : flickr30k-images/<img>.jpg (from the HF nlphuji/flickr30k zip).

Per image we keep phrases whose entity has exactly ONE box (single-target) and whose phrase is not a
bare pronoun/"man"/"woman" duplicate within the image; up to `per_image` phrases per image.
Image split: we use the Flickr30k Entities test split ids if `--split-file` is given, else all.

python -m data.convert_flickr30k --raw data/flickr30k_raw --images data/flickr30k_raw/flickr30k-images --out data/flickr30k
"""
from __future__ import annotations

import argparse
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from PIL import Image

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin

PHRASE = re.compile(r"\[/EN#(\d+)/([a-z/]+)\s([^\]]+)\]")
GENERIC = {"man", "woman", "person", "people", "boy", "girl", "it", "they", "someone", "one", "two"}


def parse_boxes(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    W = int(root.findtext("size/width")); H = int(root.findtext("size/height"))
    boxes = defaultdict(list)
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        box = [float(bb.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")]
        for nm in obj.findall("name"):
            boxes[nm.text.strip()].append(box)
    return W, H, boxes


def convert(raw: Path, images: Path, out: Path, per_image: int = 2, seed: int = 0, limit_images: int | None = None,
            split_file: Path | None = None):
    rng = random.Random(seed)
    ids = None
    if split_file and split_file.exists():
        ids = {l.strip() for l in open(split_file, encoding="utf-8") if l.strip()}
    rows, n_img = [], 0
    for xml_path in sorted((raw / "Annotations").glob("*.xml")):
        img_id = xml_path.stem
        if ids is not None and img_id not in ids:
            continue
        if limit_images is not None and n_img >= limit_images:
            break
        img = images / f"{img_id}.jpg"
        if not img.exists():
            continue
        W, H, boxes = parse_boxes(xml_path)
        sent_file = raw / "Sentences" / f"{img_id}.txt"
        if not sent_file.exists():
            continue
        cands = []
        seen_eid = set()            # one phrase per entity: bench_id is (image, entity)
        for line in open(sent_file, encoding="utf-8"):
            for eid, etype, phrase in PHRASE.findall(line):
                phrase = phrase.strip()
                if eid not in boxes or len(boxes[eid]) != 1 or eid in seen_eid:
                    continue
                if phrase.lower() in GENERIC:
                    continue
                seen_eid.add(eid)
                cands.append((eid, etype, phrase, boxes[eid][0]))
        if not cands:
            continue
        n_img += 1
        rng.shuffle(cands)
        for k, (eid, etype, phrase, box) in enumerate(cands[:per_image]):
            area = (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
            sb = size_bin(area)
            rows.append({
                "bench_id": f"flickr_{img_id}_{eid}", "dataset": "flickr30k_entities",
                "image_paths": [str(img)], "prompt": phrase, "answers": [box], "answer_image_idx": [0],
                "widths": [W], "heights": [H], "axes": ["D1"] + (["S1"] if sb in ("tiny", "small") else []),
                "size_bin": sb, "bbox_ratio": area, "n_distractor": None, "expr_len": len(phrase.split()),
                "n_targets": 1, "distractor_boxes": [], "grip_v1_hard": False,
                "extra": {"entity_type": etype, "entity_id": eid},
            })
    out.mkdir(parents=True, exist_ok=True)
    p = out / "flickr30k_entities.jsonl"
    write_jsonl(p, rows)
    print(f"[convert_flickr30k] {n_img} images -> {len(rows)} samples -> {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-image", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-images", type=int, default=None); ap.add_argument("--split-file", default=None)
    a = ap.parse_args(argv)
    convert(Path(a.raw), Path(a.images), Path(a.out), a.per_image, a.seed, a.limit_images,
            Path(a.split_file) if a.split_file else None)


if __name__ == "__main__":
    main()
