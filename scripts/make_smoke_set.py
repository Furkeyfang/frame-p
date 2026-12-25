"""Synthetic smoke set for verifying the coordinate pipeline end-to-end without any real dataset.

Each image: a plain background with light noise, a few distractor shapes, and ONE target
rectangle of a distinct colour.  GT box is exact.  Image sizes are deliberately not
multiples of 28 (Qwen smart-resize) or 448 (InternVL tiles) so a wrong resize/normalise
mapping shows up as a systematic IoU drop.

python scripts/make_smoke_set.py --out data/smoke --n 12
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

COLOURS = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 170, 60), "yellow": (240, 210, 20),
           "purple": (140, 40, 180), "orange": (250, 140, 20)}
SIZES = [(640, 480), (1023, 767), (811, 1203), (1917, 1077), (500, 333), (1500, 1500)]


def make_one(i: int, rng: random.Random, out_dir: Path):
    W, H = SIZES[i % len(SIZES)]
    img = Image.new("RGB", (W, H), (235, 235, 230))
    d = ImageDraw.Draw(img)
    for _ in range(300):  # noise
        x, y = rng.randrange(W), rng.randrange(H)
        d.point((x, y), fill=(rng.randrange(200, 240),) * 3)
    names = list(COLOURS)
    rng.shuffle(names)
    target, distractors = names[0], names[1:1 + rng.randrange(1, 4)]
    boxes = []

    def place(scale_lo, scale_hi):
        for _ in range(100):
            w, h = int(W * rng.uniform(scale_lo, scale_hi)), int(H * rng.uniform(scale_lo, scale_hi))
            x1, y1 = rng.randrange(0, W - w), rng.randrange(0, H - h)
            b = [x1, y1, x1 + w, y1 + h]
            if all(b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3] for o in boxes):
                boxes.append(b)
                return b
        raise RuntimeError("could not place")

    size_tier = ["tiny", "small", "medium", "large"][i % 4]
    lo, hi = {"tiny": (0.04, 0.08), "small": (0.1, 0.2), "medium": (0.25, 0.4), "large": (0.45, 0.7)}[size_tier]
    tb = place(lo, hi)
    d.rectangle(tb, fill=COLOURS[target], outline=(0, 0, 0), width=2)
    dboxes = []
    for c in distractors:
        b = place(0.08, 0.25)
        d.ellipse(b, fill=COLOURS[c], outline=(0, 0, 0), width=2)
        dboxes.append(b)
    path = out_dir / "images" / f"smoke_{i:03d}.png"
    img.save(path)
    area = (tb[2] - tb[0]) * (tb[3] - tb[1]) / (W * H)
    return {
        "bench_id": f"smoke_{i:03d}", "dataset": "smoke", "image_paths": [str(path)],
        "prompt": f"the {target} rectangle", "answers": [[float(v) for v in tb]], "answer_image_idx": [0],
        "widths": [W], "heights": [H], "axes": ["S1" if size_tier in ("tiny", "small") else "P1"],
        "bbox_ratio": area, "n_distractor": 0, "expr_len": 3, "n_targets": 1,
        "distractor_boxes": [[float(v) for v in b] for b in dboxes],
        "extra": {"size_tier": size_tier, "target_colour": target},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/smoke")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    rows = [make_one(i, rng, out) for i in range(a.n)]
    with open(out / "smoke.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} samples to {out / 'smoke.jsonl'}")


if __name__ == "__main__":
    main()
