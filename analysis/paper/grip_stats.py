"""Read-only counts for the GRIP description: pool and sample sizes, distinct images, axis x dataset crosstab."""
import os
import json
from collections import Counter, defaultdict

D = os.environ.get("GRIP_ROOT", ".").rstrip("/") + "/data/"


def load(name):
    with open(D + name, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


pool = load("pool.jsonl")
allv = load("v2_all.jsonl")
out = {}
for tag, rows in (("pool", pool), ("grip", allv)):
    imgs = {p for r in rows for p in r["image_paths"]}
    per_ds = Counter(r["dataset"] for r in rows)
    img_ds = defaultdict(set)
    for r in rows:
        img_ds[r["dataset"]].update(r["image_paths"])
    out[tag] = {"n": len(rows), "images": len(imgs), "per_dataset": dict(per_ds),
                "images_per_dataset": {k: len(v) for k, v in img_ds.items()}}
ct = defaultdict(Counter)
for r in allv:
    for a in r["axes"]:
        ct[a][r["dataset"]] += 1
out["axis_x_dataset"] = {a: dict(c) for a, c in ct.items()}
out["axis_total"] = {a: sum(c.values()) for a, c in ct.items()}
out["splits"] = {n: len(load(n)) for n in ("v2_dev.jsonl", "v2_test.jsonl", "v2_tune.jsonl", "v2_test_rest.jsonl")}
out["expr_len"] = {"mean": sum(r["expr_len"] for r in allv) / len(allv), "max": max(r["expr_len"] for r in allv)}
out["n_targets"] = dict(Counter(min(r["n_targets"], 3) for r in allv))
print(json.dumps(out, indent=1, sort_keys=True))
