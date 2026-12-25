"""Read-only.  Main comparison (FRAME-P minus the reference method of the main tables) on (a) all samples with a
target, (b) only samples whose image appears in neither the tune split nor the standard test splits.  CIs: bootstrap
over IMAGES (all expressions of an image are resampled together), 4000 draws."""
import json
import os
import random
import re

E = os.environ.get("GRIP_ROOT", ".").rstrip("/") + "/"
R = {"1/3": "retain0.333333.jsonl", "2/9": "retain0.222222.jsonl", "1/9": "retain0.111111.jsonl",
     "1/18": "retain0.0555556.jsonl"}


def rows(p):
    return [json.loads(l) for l in open(E + p, encoding="utf-8") if l.strip()]


def key(path):
    b = os.path.basename(path)
    m = re.search(r"(\d{12})", b)
    if m and ("coco" in path.lower() or "paco" in path.lower()):
        return "coco:" + str(int(m.group(1)))
    return b


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


tune_img = {key(p) for r in rows("data/v2_tune.jsonl") for p in r["image_paths"]}
std_img = {key(p) for r in rows("data/stdref/stdref_test.jsonl") for p in r["image_paths"]}
SPL = {"dev": rows("data/v2_dev.jsonl"), "held": rows("data/v2_test_rest.jsonl")}
OURS = {"qwen2.5-vl-7b": "frame-r30-qd75_kpid", "qwen3-vl-8b": "frame-r30-qd75_kpid", "internvl3.5-8b": "frame-r0-qd75_kpid"}
REF = {  # (split, model, ratio) -> reference cell of the main tables
    "dev": {"qwen2.5-vl-7b": {r: "ivcprune_kpid" for r in R}, "qwen3-vl-8b": {r: "ivcprune_kpid" for r in R},
            "internvl3.5-8b": {"1/3": "fastv_kpid", "2/9": "resize", "1/9": "resize", "1/18": "fastv_kpid"}},
    "held": {"qwen2.5-vl-7b": {"1/9": "ivcprune_kpid", "1/18": "ivcprune_kpid"},
             "qwen3-vl-8b": {"1/9": "ivcprune_kpid", "1/18": "ivcprune_kpid"},
             "internvl3.5-8b": {"1/9": "fastv_kpid", "1/18": "fastv_kpid"}},
}
DIRS = {"dev": (["preds/frame_dev"], ["preds/v3", "preds/v2"]), "held": (["preds/frame_test"], ["preds/frame_test", "preds/v3", "preds/v2"])}


def find(dirs, m, cell, rf):
    for d in dirs:
        p = f"{E}{d}/{m}/{cell}/{rf}"
        if os.path.exists(p):
            return p
    return None


random.seed(0)
for sp, data in SPL.items():
    gt = {r["bench_id"]: r["answers"] for r in data if r["answers"]}
    img = {r["bench_id"]: key(r["image_paths"][0]) for r in data}
    clean = {b for b in gt if img[b] not in tune_img and img[b] not in std_img}
    notune = {b for b in gt if img[b] not in tune_img}
    print(f"== {sp}: with target {len(gt)}, image not in tune {len(notune)}, image in neither tune nor std test {len(clean)}")

    def hits(path):
        out = {}
        for l in open(path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["bench_id"] in gt:
                    b = r.get("boxes") or []
                    out[r["bench_id"]] = float(bool(b) and max(iou(b[0], g) for g in gt[r["bench_id"]]) >= 0.5)
        return out

    for m in OURS:
        for ratio, refc in REF[sp][m].items():
            pa, pb = find(DIRS[sp][0], m, OURS[m], R[ratio]), find(DIRS[sp][1], m, refc, R[ratio])
            if not pa or not pb:
                print(f"   {m} {ratio}: missing {OURS[m] if not pa else refc}")
                continue
            ha, hb = hits(pa), hits(pb)
            line = f"   {m:15s} {ratio:5s} vs {refc:14s}"
            for name, ids in (("all", set(gt)), ("no-tune-img", notune), ("clean", clean)):
                use = [i for i in ids if i in ha and i in hb]
                by = {}
                for i in use:
                    by.setdefault(img[i], []).append(ha[i] - hb[i])
                groups = list(by.values())
                n = len(use)
                mean = sum(sum(g) for g in groups) / n
                bs = []
                for _ in range(4000):
                    s = random.choices(groups, k=len(groups))
                    bs.append(sum(sum(g) for g in s) / sum(len(g) for g in s))
                bs.sort()
                line += f" | {name} n={n} {100*mean:+.1f} [{100*bs[100]:+.1f},{100*bs[3899]:+.1f}]"
            print(line)
