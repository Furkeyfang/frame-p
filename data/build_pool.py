"""Merge converted per-dataset jsonl files into one candidate pool and report axis coverage.

python -m data.build_pool --root data --out data/pool.jsonl [--include refcoco refcocoplus ...]

Then:  python -m data.sample --pool data/pool.jsonl --per-axis 600 --out data/v2
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval.schema import read_jsonl, write_jsonl

DEFAULT_SETS = {
    "refcoco": ["refcoco/refcoco_testA.jsonl", "refcoco/refcoco_testB.jsonl"],
    "refcocoplus": ["refcocoplus/refcocoplus_testA.jsonl", "refcocoplus/refcocoplus_testB.jsonl", "refcocoplus/refcocoplus_val.jsonl"],
    "refcocog": ["refcocog/refcocog_test.jsonl", "refcocog/refcocog_val.jsonl"],
    "refl4": ["refl4/refl4_val.jsonl"],
    "grefcoco": ["grefcoco/grefcoco_val.jsonl", "grefcoco/grefcoco_testA.jsonl", "grefcoco/grefcoco_testB.jsonl"],
    "crowdhuman": ["crowdhuman/crowdhuman_val.jsonl"],
    "visdrone": ["visdrone/visdrone_val.jsonl", "visdrone/visdrone_test-dev.jsonl"],
    "dior": ["dior_rsvg/dior_rsvg_test.jsonl", "dior_rsvg/dior_rsvg_val.jsonl"],
    "flickr": ["flickr30k/flickr30k_entities.jsonl"],
    "paco": ["paco/paco_val.jsonl"],
}

# dataset-specific axis enrichment on top of what converters set
def enrich(r: dict) -> dict:
    axes = set(r.get("axes") or [])
    ds = r["dataset"]
    el = r.get("expr_len") or 0
    if ds.startswith(("refcoco_", "refcocog")):
        axes.discard("S3")           # converter default; plain RefCOCO / RefCOCOg are not attribute-focused
    if ds.startswith("refcocog") and el >= 8:
        axes.add("L1")
    if ds.startswith("refcocoplus"):
        axes.add("S3")
    if ds.startswith(("refcoco_", "refcocog")) and ("left" in r["prompt"] or "right" in r["prompt"] or "behind" in r["prompt"]
                                                   or "next to" in r["prompt"] or "front" in r["prompt"]):
        axes.add("S4")
    if r.get("size_bin") in ("tiny", "small") and len(r.get("answers") or []) == 1:
        axes.add("S1")
    if r.get("n_targets", 1) == 1 and r.get("answers"):
        axes.add("P1")   # every single-target sample feeds the precision analysis
    r["axes"] = sorted(axes)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data"); ap.add_argument("--out", default="data/pool.jsonl")
    ap.add_argument("--include", nargs="*", default=None)
    ap.add_argument("--no-check-images", dest="check_images", action="store_false", help="skip image existence check")
    a = ap.parse_args(argv)
    root = Path(a.root)
    sets = a.include or list(DEFAULT_SETS)
    rows, seen = [], set()
    per_ds = Counter()
    for name in sets:
        for rel in DEFAULT_SETS[name]:
            p = root / rel
            if not p.exists():
                print(f"  [skip] {rel} (missing)")
                continue
            for r in read_jsonl(p):
                if r["bench_id"] in seen:
                    continue
                if a.check_images and not all(Path(ip).exists() for ip in r["image_paths"]):
                    per_ds[r["dataset"] + "(missing image)"] += 1
                    continue
                seen.add(r["bench_id"])
                rows.append(enrich(r)); per_ds[r["dataset"]] += 1
    write_jsonl(a.out, rows)
    ax = Counter(x for r in rows for x in r["axes"])
    by_ax_ds = defaultdict(Counter)
    for r in rows:
        for x in r["axes"]:
            by_ax_ds[x][r["dataset"]] += 1
    print(f"[build_pool] {len(rows)} samples -> {a.out}")
    print("per dataset:", dict(per_ds))
    for x in sorted(ax):
        print(f"  {x}: {ax[x]:6d}  ", dict(by_ax_ds[x].most_common(6)))


if __name__ == "__main__":
    main()
