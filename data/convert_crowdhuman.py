"""CrowdHuman (val split) -> GRIP-v2 jsonl with template expressions (axes S2 density, S1 scale).

annotation_val.odgt: one JSON per line {"ID": ..., "gtboxes": [{"tag": "person"|"mask", "fbox": [x,y,w,h],
"vbox": [...], "hbox": [...], "extra": {"ignore": 0|1, ...}}, ...]}.  We use the full-body box `fbox`
of non-ignored "person" instances.  Images: Images/<ID>.jpg.

Per image we pick up to `per_image` targets (random, seeded) that admit a unique template expression.

python -m data.convert_crowdhuman --raw data/crowdhuman_raw --out data/crowdhuman --per-image 2
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin
from data.template_expr import make_expression, distractors_of


def convert(raw: Path, out: Path, per_image: int = 2, seed: int = 0, limit_images: int | None = None,
            min_persons: int = 3):
    odgt = raw / "annotation_val.odgt"
    img_dir = next((p for p in [raw / "Images", raw / "images", raw / "CrowdHuman_val" / "Images"] if p.exists()), raw / "Images")
    rng = random.Random(seed)
    rows, n_img = [], 0
    with open(odgt, encoding="utf-8") as f:
        for line in f:
            if limit_images is not None and n_img >= limit_images:
                break
            d = json.loads(line)
            path = img_dir / f"{d['ID']}.jpg"
            if not path.exists():
                continue
            inst = []
            for g in d["gtboxes"]:
                if g.get("tag") != "person" or g.get("extra", {}).get("ignore", 0):
                    continue
                x, y, w, h = g["fbox"]
                inst.append(("person", [float(x), float(y), float(x + w), float(y + h)]))
            if len(inst) < min_persons:
                continue
            with Image.open(path) as im:
                W, H = im.size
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
                b = inst[t][1]
                area = (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
                dis = distractors_of(inst, t)
                sb = size_bin(area)
                axes = ["S2"] + (["S1"] if sb in ("tiny", "small") else [])
                rows.append({
                    "bench_id": f"crowdhuman_val_{d['ID']}_{t}", "dataset": "crowdhuman_val",
                    "image_paths": [str(path)], "prompt": expr, "answers": [b], "answer_image_idx": [0],
                    "widths": [W], "heights": [H], "axes": axes, "size_bin": sb, "bbox_ratio": area,
                    "n_distractor": len(dis), "expr_len": len(expr.split()), "n_targets": 1,
                    "distractor_boxes": dis, "grip_v1_hard": False,
                    "extra": {"n_persons": len(inst), "expr_source": "template"},
                })
                made += 1
    out.mkdir(parents=True, exist_ok=True)
    p = out / "crowdhuman_val.jsonl"
    write_jsonl(p, rows)
    print(f"[convert_crowdhuman] {n_img} images -> {len(rows)} samples -> {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-image", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-images", type=int, default=None)
    a = ap.parse_args(argv)
    convert(Path(a.raw), Path(a.out), a.per_image, a.seed, a.limit_images)


if __name__ == "__main__":
    main()
