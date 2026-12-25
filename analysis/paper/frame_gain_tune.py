"""Read-only recheck of fig:frame-rule, bottom panel: tune Acc@0.5 of frame share 0.30 minus 0 (same pointer),
mean of 1/9 and 1/18, paired bootstrap 95% CI over samples with a target."""
import json
import os
import random

E = os.environ.get("GRIP_ROOT", ".").rstrip("/") + "/"
MODELS = ["qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b", "glm-4.6v-flash", "mimo-vl-7b"]
RS = ["retain0.111111.jsonl", "retain0.0555556.jsonl"]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


gt = {}
for line in open(E + "data/v2_tune.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r["answers"]:
            gt[r["bench_id"]] = r["answers"]


def hits(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["bench_id"] in gt:
                b = r.get("boxes") or []
                out[r["bench_id"]] = float(bool(b) and max(iou(b[0], g) for g in gt[r["bench_id"]]) >= 0.5)
    return out


random.seed(0)
for m in MODELS:
    d = E + "preds/frame_tune/" + m + "/"
    if not os.path.isdir(d):
        print(m, "no dir", sorted(os.listdir(E + "preds/frame_tune"))[:8])
        continue
    cells = sorted(os.listdir(d))
    a, b = d + "frame-r30-qd75_kpid/", d + "frame-r0-qd75_kpid/"
    if not (os.path.isdir(a) and os.path.isdir(b)):
        print(m, "cells:", cells)
        continue
    diffs = None
    acc = {}
    for rf in RS:
        ha, hb = hits(a + rf), hits(b + rf)
        ids = sorted(set(ha) & set(hb))
        acc[rf] = (sum(ha[i] for i in ids) / len(ids), sum(hb[i] for i in ids) / len(ids), len(ids))
        dv = {i: ha[i] - hb[i] for i in ids}
        diffs = dv if diffs is None else {i: (diffs[i] + dv[i]) / 2 for i in diffs if i in dv}
    v = list(diffs.values())
    n = len(v)
    mean = sum(v) / n
    bs = sorted(sum(random.choices(v, k=n)) / n for _ in range(4000))
    print(f"{m:16s} n={n} diff={100*mean:+.2f} [{100*bs[100]:+.2f}, {100*bs[3899]:+.2f}] | r30/r0 at 1/9: "
          f"{100*acc[RS[0]][0]:.1f}/{100*acc[RS[0]][1]:.1f}  1/18: {100*acc[RS[1]][0]:.1f}/{100*acc[RS[1]][1]:.1f}")
