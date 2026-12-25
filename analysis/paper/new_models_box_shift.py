"""N2 box-geometry diagnostic (read-only, CPU): how does adding row 0 / the last row (instead of matched random tokens)
change the predicted boxes of GLM-4.6V-Flash and MiMo-VL?  All offsets are in token rows (merged grid), pred - GT."""
import os
import json
import statistics as st
import sys

E = os.environ.get("GRIP_ROOT", ".")
GT = {}
for line in open(f"{E}/data/v2_dev_singlebox.jsonl"):
    r = json.loads(line)
    GT[r["bench_id"]] = (r["answers"][0], r["widths"][0], r["heights"][0])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load(model, meth):
    out = {}
    for line in open(f"{E}/preds/v5_new/{model}/{meth}/retain0.111111.jsonl"):
        p = json.loads(line)
        g, W, H = GT[p["bench_id"]]
        t, gh, gw = p["visual_grids"][0]
        if gh * gw != p["n_visual_tokens_full"]:
            gh, gw = gh // 2, gw // 2
        rows = gh / H
        if not p["boxes"]:
            out[p["bench_id"]] = None
            continue
        b = p["boxes"][0]
        out[p["bench_id"]] = dict(
            ok=iou(b, g) >= 0.5,
            top=(b[1] - g[1]) * rows, bot=(b[3] - g[3]) * rows,
            cy=((b[1] + b[3]) - (g[1] + g[3])) / 2 * rows,
            h=(b[3] - b[1]) / max(1e-6, g[3] - g[1]),
            at_top=b[1] * rows < 0.5, at_bot=(H - b[3]) * rows < 0.5,
            gt_top=g[1] * rows < 0.5)
    return out


def summ(name, d, ids=None):
    v = [x for k, x in d.items() if x is not None and (ids is None or k in ids)]
    n = len(v)
    med = lambda key: st.median(x[key] for x in v)
    mean = lambda key: st.mean(x[key] for x in v)
    frac = lambda key: 100.0 * sum(x[key] for x in v) / n
    print(f"  {name:<34} n={n:4d} acc={frac('ok'):5.1f}  top {mean('top'):+5.2f} (med {med('top'):+5.2f})  "
          f"bot {mean('bot'):+5.2f} (med {med('bot'):+5.2f})  cy {mean('cy'):+5.2f}  h-ratio med {med('h'):4.2f}  "
          f"box reaches top {frac('at_top'):5.1f}%  bottom {frac('at_bot'):5.1f}%")


for model in ["glm-4.6v-flash", "mimo-vl-7b"]:
    print(f"== {model}")
    sets = {}
    for tag, meth in [("matched random, kept ids", "given-only_gall_rndgw_kpid"),
                      ("row 0, kept ids", "given-only_gall_top_kpid"),
                      ("last row, kept ids", "given-only_gall_bottom_kpid"),
                      ("matched random, re-indexed", "given-only_gall_rndgw"),
                      ("row 0, re-indexed", "given-only_gall_top")]:
        try:
            sets[tag] = load(model, meth)
        except FileNotFoundError:
            print(f"  {tag}: missing")
            continue
        summ(tag, sets[tag])
    a, b = sets["matched random, kept ids"], sets["row 0, kept ids"]
    common = [k for k in a if a[k] is not None and b.get(k) is not None]
    broken = {k for k in common if a[k]["ok"] and not b[k]["ok"]}
    fixed = {k for k in common if b[k]["ok"] and not a[k]["ok"]}
    print(f"  row 0 vs matched random (kept ids): broken {len(broken)}, fixed {len(fixed)}")
    if broken:
        summ("  broken, with row 0", b, broken)
        summ("  broken, with matched random", a, broken)
    gt_top = {k for k in common if a[k]["gt_top"]}
    print(f"  targets touching the top row: {len(gt_top)}")
    for tag in ["matched random, kept ids", "row 0, kept ids"]:
        summ(f"  not touching top, {tag}", sets[tag], set(common) - gt_top)
sys.stdout.flush()
