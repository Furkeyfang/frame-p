"""PACO-LVIS val (Ramanathan et al. CVPR 2023, CC BY 4.0) -> GRIP-v2 jsonl, axis S3 (part / attribute grounding).

paco_lvis_v1_val.json is LVIS-style: images (file_name = train2017/xxx.jpg), annotations with bbox [x,y,w,h],
category_id (object categories and part categories named "object:part"), obj_ann_id (part -> its object),
attribute_ids / dom_color_ids.  Images are COCO train2017; `--images` is a directory holding them by basename.

Expressions (template, unique by construction):
  part   : "the {part} of the {object}"        only if the image has exactly ONE instance of that object class
  object : "the {color} {object}"              only if exactly one instance of the class has that dominant colour
Distractors: other instances of the same object class (for part targets) -> n_distractor.

python -m data.convert_paco --raw data/paco_raw --images data/coco/paco_train2017 --out data/paco
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from eval.schema import write_jsonl
from eval.metrics.iou import size_bin


def _nice(name: str) -> str:
    return name.split("_(")[0].replace("_", " ")


def convert(raw: Path, images: Path, out: Path, per_image: int = 2, seed: int = 0, limit_images: int | None = None):
    d = json.load(open(raw / "paco_lvis_v1_val.json", encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    attrs = {a["id"]: a["name"] for a in d.get("attributes", [])}
    imgs = {im["id"]: im for im in d["images"]}
    anns_by_img = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    rng = random.Random(seed)
    rows, n_img = [], 0
    for img_id, anns in anns_by_img.items():
        if limit_images is not None and n_img >= limit_images:
            break
        im = imgs[img_id]
        path = images / Path(im["file_name"]).name
        if not path.exists():
            continue
        W, H = im["width"], im["height"]
        objs = [a for a in anns if ":" not in cats[a["category_id"]]]
        parts = [a for a in anns if ":" in cats[a["category_id"]]]
        by_cls = defaultdict(list)
        for a in objs:
            by_cls[cats[a["category_id"]]].append(a)
        obj_by_id = {a["id"]: a for a in objs}
        cands = []
        for p in parts:                         # part targets
            obj = obj_by_id.get(p.get("obj_ann_id"))
            if obj is None:
                continue
            ocls = cats[obj["category_id"]]
            if len(by_cls[ocls]) != 1:
                continue
            pname = cats[p["category_id"]].split(":", 1)[1]
            cands.append((f"the {_nice(pname)} of the {_nice(ocls)}", p["bbox"], "part", 0))
        for ocls, lst in by_cls.items():        # colour-qualified object targets
            if len(lst) < 2:
                continue
            for a in lst:
                cols = [attrs.get(c, "") for c in (a.get("dom_color_ids") or [])]
                cols = [c.split(":")[-1] for c in cols if c]
                if len(cols) != 1 or a.get("unknown_color"):
                    continue
                others = [b for b in lst if b is not a]
                if any(len(b.get("dom_color_ids") or []) == 1 and attrs.get(b["dom_color_ids"][0], "").split(":")[-1] == cols[0] for b in others):
                    continue
                cands.append((f"the {cols[0]} {_nice(ocls)}", a["bbox"], "colour", len(others)))
        if not cands:
            continue
        n_img += 1
        rng.shuffle(cands)
        for k, (expr, bbox, kind, nd) in enumerate(cands[:per_image]):
            x, y, w, h = bbox
            box = [float(x), float(y), float(x + w), float(y + h)]
            area = w * h / (W * H)
            sb = size_bin(area)
            rows.append({
                "bench_id": f"paco_val_{img_id}_{k}", "dataset": "paco_val",
                "image_paths": [str(path)], "prompt": expr, "answers": [box], "answer_image_idx": [0],
                "widths": [W], "heights": [H], "axes": ["S3"] + (["S1"] if sb in ("tiny", "small") else []),
                "size_bin": sb, "bbox_ratio": area, "n_distractor": nd, "expr_len": len(expr.split()),
                "n_targets": 1, "distractor_boxes": [], "grip_v1_hard": False,
                "extra": {"kind": kind, "expr_source": "template"},
            })
    out.mkdir(parents=True, exist_ok=True)
    p = out / "paco_val.jsonl"
    write_jsonl(p, rows)
    from collections import Counter
    print(f"[convert_paco] {n_img} images -> {len(rows)} samples; kinds {Counter(r['extra']['kind'] for r in rows)}; size {Counter(r['size_bin'] for r in rows)} -> {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-image", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-images", type=int, default=None)
    a = ap.parse_args(argv)
    convert(Path(a.raw), Path(a.images), Path(a.out), a.per_image, a.seed, a.limit_images)


if __name__ == "__main__":
    main()
