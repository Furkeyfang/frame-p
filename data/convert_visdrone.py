"""VisDrone2019-DET (val / test-dev) -> GRIP-v2 jsonl with template expressions (axes S1 scale, S2 density).

Supports two layouts:
  * original: <split>/images/*.jpg + <split>/annotations/*.txt with lines
        x,y,w,h,score,category,truncation,occlusion   (category 1..10; 0 = ignored regions, 11 = others)
  * YOLO mirror (banu4prasad/VisDrone-Dataset): <split>/images/*.jpg + <split>/labels/*.txt with
        cls cx cy w h  normalised, cls 0..9

python -m data.convert_visdrone --raw data/visdrone_raw --split val --out data/visdrone --per-image 2
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin
from data.template_expr import make_expression, distractors_of

CLASSES = ["pedestrian", "person", "bicycle", "car", "van", "truck", "tricycle", "awning tricycle", "bus", "motorbike"]


def read_instances(label_file: Path, W: int, H: int):
    inst = []
    for line in open(label_file, encoding="utf-8"):
        parts = line.replace(",", " ").split()
        if len(parts) < 5:
            continue
        vals = [float(v) for v in parts]
        if len(parts) >= 8 and max(vals[:4]) > 1.5:          # original format (absolute xywh, category at index 5)
            x, y, w, h, score, cat = vals[:6]
            if cat < 1 or cat > 10 or score == 0:
                continue
            inst.append((CLASSES[int(cat) - 1], [x, y, x + w, y + h]))
        else:                                                   # YOLO normalised
            cls, cx, cy, w, h = vals[:5]
            if not (0 <= cls < len(CLASSES)):
                continue
            inst.append((CLASSES[int(cls)], [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
    return inst


def find_split_dir(raw: Path, split: str) -> Path:
    for cand in [raw / split, raw / f"VisDrone2019-DET-{split}", raw / "VisDrone2019-DET" / split]:
        if cand.exists():
            return cand
    hits = [p for p in raw.rglob("*") if p.is_dir() and split in p.name and (p / "images").exists()]
    if hits:
        return hits[0]
    raise FileNotFoundError(f"split dir for {split} under {raw}")


def convert(raw: Path, split: str, out: Path, per_image: int = 2, seed: int = 0, limit_images: int | None = None):
    sd = find_split_dir(raw, split)
    img_dir = sd / "images"
    lab_dir = (sd / "labels") if (sd / "labels").exists() else (sd / "annotations")
    rng = random.Random(seed)
    rows, n_img = [], 0
    for img in sorted(img_dir.glob("*.jpg")):
        if limit_images is not None and n_img >= limit_images:
            break
        lab = lab_dir / (img.stem + ".txt")
        if not lab.exists():
            continue
        with Image.open(img) as im:
            W, H = im.size
        inst = read_instances(lab, W, H)
        if len(inst) < 2:
            continue
        n_img += 1
        cands = list(range(len(inst)))
        rng.shuffle(cands)
        made = 0
        for t in cands:
            if made >= per_image:
                break
            expr = make_expression(inst, t, W, H)
            if expr is None:
                continue
            b = [float(v) for v in inst[t][1]]
            area = (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
            if area <= 0:
                continue
            dis = distractors_of(inst, t)
            sb = size_bin(area)
            axes = ["S1"] + (["S2"] if len(dis) >= 3 else [])
            rows.append({
                "bench_id": f"visdrone_{split}_{img.stem}_{t}", "dataset": f"visdrone_{split}",
                "image_paths": [str(img)], "prompt": expr, "answers": [b], "answer_image_idx": [0],
                "widths": [W], "heights": [H], "axes": axes, "size_bin": sb, "bbox_ratio": area,
                "n_distractor": len(dis), "expr_len": len(expr.split()), "n_targets": 1,
                "distractor_boxes": dis, "grip_v1_hard": False,
                "extra": {"class": inst[t][0], "n_instances": len(inst), "expr_source": "template"},
            })
            made += 1
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"visdrone_{split}.jsonl"
    write_jsonl(p, rows)
    from collections import Counter
    print(f"[convert_visdrone] {split}: {n_img} images -> {len(rows)} samples; size_bin {Counter(r['size_bin'] for r in rows)} -> {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True); ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit-images", type=int, default=None)
    a = ap.parse_args(argv)
    convert(Path(a.raw), a.split, Path(a.out), a.per_image, a.seed, a.limit_images)


if __name__ == "__main__":
    main()
