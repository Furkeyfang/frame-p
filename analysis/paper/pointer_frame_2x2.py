"""Read-only.  Pointer x frame 2x2 on GRIP dev (samples with a target), Acc@0.5, Qwen2.5-VL and Qwen3-VL at 1/9 and 1/18.
Main effects, interaction and paired differences with a bootstrap over IMAGES (4000 draws)."""
import json
import os
import random
import re

E = os.environ.get("GRIP_ROOT", ".").rstrip("/") + "/"
R = {"1/9": "retain0.111111.jsonl", "1/18": "retain0.0555556.jsonl"}
CELLS = {"none": "frame-r0_kpid", "ptr": "frame-r0-qd75_kpid", "frm": "frame-r30_kpid", "both": "frame-r30-qd75_kpid"}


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


data = [json.loads(l) for l in open(E + "data/v2_dev.jsonl", encoding="utf-8") if l.strip()]
gt = {r["bench_id"]: r["answers"] for r in data if r["answers"]}
img = {r["bench_id"]: key(r["image_paths"][0]) for r in data}


def hits(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["bench_id"] in gt:
                b = r.get("boxes") or []
                out[r["bench_id"]] = float(bool(b) and max(iou(b[0], g) for g in gt[r["bench_id"]]) >= 0.5)
    return out


def ci(vals_by_id, ids):
    by = {}
    for i in ids:
        by.setdefault(img[i], []).append(vals_by_id[i])
    groups = list(by.values())
    mean = sum(sum(g) for g in groups) / len(ids)
    bs = []
    for _ in range(4000):
        s = random.choices(groups, k=len(groups))
        bs.append(sum(sum(g) for g in s) / sum(len(g) for g in s))
    bs.sort()
    return f"{100*mean:+.1f} [{100*bs[100]:+.1f},{100*bs[3899]:+.1f}]"


random.seed(0)
print("with target:", len(gt))
for m in ("qwen2.5-vl-7b", "qwen3-vl-8b"):
    for ratio, rf in R.items():
        H = {k: hits(f"{E}preds/frame_dev/{m}/{c}/{rf}") for k, c in CELLS.items()}
        ids = [i for i in gt if all(i in H[k] for k in H)]
        acc = {k: 100 * sum(H[k][i] for i in ids) / len(ids) for k in H}
        print(f"== {m} {ratio} n={len(ids)}  " + "  ".join(f"{k}={acc[k]:.1f}" for k in CELLS))
        d = lambda a, b: {i: H[a][i] - H[b][i] for i in ids}
        print("   pointer | no frame :", ci(d("ptr", "none"), ids))
        print("   pointer | frame    :", ci(d("both", "frm"), ids))
        print("   frame   | no ptr   :", ci(d("frm", "none"), ids))
        print("   frame   | pointer  :", ci(d("both", "ptr"), ids))
        print("   both - none        :", ci(d("both", "none"), ids))
        inter = {i: H["both"][i] - H["frm"][i] - H["ptr"][i] + H["none"][i] for i in ids}
        print("   interaction        :", ci(inter, ids))
