"""Read-only.  (1) Image-level overlap between the GRIP splits and with the standard RefCOCO/+/g test splits.
(2) Frame-share selection (rho grid, mean Acc@0.5 at 1/9 and 1/18) repeated on the tune samples whose IMAGE does not
appear in the standard test splits, and on those whose image appears in neither dev nor held-out."""
import json
import os
import re

E = os.environ.get("GRIP_ROOT", ".").rstrip("/") + "/"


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


S = {n: rows(f"data/{f}") for n, f in (("tune", "v2_tune.jsonl"), ("dev", "v2_dev.jsonl"),
                                         ("held", "v2_test_rest.jsonl"), ("std", "stdref/stdref_test.jsonl"))}
IMG = {n: {key(p) for r in v for p in r["image_paths"]} for n, v in S.items()}
BID = {n: {r["bench_id"] for r in v} for n, v in S.items()}
print("rows", {n: len(v) for n, v in S.items()}, "| images", {n: len(v) for n, v in IMG.items()})
for a, b in (("tune", "dev"), ("tune", "held"), ("dev", "held"), ("tune", "std"), ("dev", "std"), ("held", "std")):
    na = sum(1 for r in S[a] if any(key(p) in IMG[b] for p in r["image_paths"]))
    print(f"{a} vs {b}: shared images {len(IMG[a] & IMG[b])}, shared bench_ids {len(BID[a] & BID[b])}, "
          f"{a} rows on a shared image {na}")

gt = {r["bench_id"]: r["answers"] for r in S["tune"] if r["answers"]}
img_of = {r["bench_id"]: [key(p) for p in r["image_paths"]] for r in S["tune"]}
subsets = {
    "all tune": set(gt),
    "no std-test expression": {b for b in gt if b not in BID["std"]},
    "no std-test image": {b for b in gt if not any(k in IMG["std"] for k in img_of[b])},
    "no dev/held-out image": {b for b in gt if not any(k in IMG["dev"] | IMG["held"] for k in img_of[b])},
    "no std/dev/held-out image": {b for b in gt if not any(k in IMG["std"] | IMG["dev"] | IMG["held"] for k in img_of[b])},
}
RS = ["retain0.111111.jsonl", "retain0.0555556.jsonl"]
GRID = {"qwen2.5-vl-7b": [0, 20, 25, 30], "qwen3-vl-8b": [0, 20, 25, 30], "internvl3.5-8b": [0, 20, 25, 30],
        "glm-4.6v-flash": [0, 20, 25, 30], "mimo-vl-7b": [0, 20, 25, 30]}


def hits(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["bench_id"] in gt:
                b = r.get("boxes") or []
                out[r["bench_id"]] = float(bool(b) and max(iou(b[0], g) for g in gt[r["bench_id"]]) >= 0.5)
    return out


for m, grid in GRID.items():
    H = {}
    for s in grid:
        d = f"{E}preds/frame_tune/{m}/frame-r{s}-qd75_kpid/"
        if all(os.path.exists(d + rf) for rf in RS):
            H[s] = [hits(d + rf) for rf in RS]
    print("==", m, "shares with cells:", sorted(H))
    for name, ids in subsets.items():
        sc = {}
        for s, hh in H.items():
            use = [i for i in ids if all(i in h for h in hh)]
            sc[s] = (sum(sum(h[i] for i in use) / len(use) for h in hh) / len(hh), len(use))
        best = max(sc, key=lambda s: (round(sc[s][0], 3), -s))
        print(f"   {name:28s} n={next(iter(sc.values()))[1]:3d} " + "  ".join(f"r{s}={100*v[0]:.2f}" for s, v in sorted(sc.items())) + f"  -> rho={best/100:.2f}")
