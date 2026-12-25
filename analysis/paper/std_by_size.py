"""Read-only diagnostic (11-10): Qwen3-VL-8B on the standard splits at 1/18, FRAME-P (frame-r30-qd75) vs IVC-Prune,
paired on the expressions both have, split by target size (box area / image area, terciles over the common rows)
and by split.  Also the same at 1/9 for contrast.  Question: does FRAME-P lose to IVC-Prune at 1/18 on large
targets (testA = people), i.e. does the frame's share of the budget crowd out a large target?
Run from the grip-v2 code dir:  PYTHONPATH=$PWD python -m analysis.paper.std_by_size [model ...] [--json out.json]
(11-10 22:30) several models in one run (each with its own seed, so the numbers do not depend on the order) and an
optional JSON with every number printed, read by paper/.../figures/make_std_table.py for the Limitations macros."""
import os
import json
import random
from pathlib import Path

from analysis.aggregate import per_sample_iou
from eval.schema import load_samples

E = Path(os.environ.get("GRIP_ROOT", "."))
import sys
ARGS = sys.argv[1:]
JSON_OUT = None
if "--json" in ARGS:
    i = ARGS.index("--json")
    JSON_OUT = ARGS[i + 1]
    del ARGS[i:i + 2]
MODELS = ARGS or ["qwen3-vl-8b"]
S = {s.bench_id: s for s in load_samples(E / "data/stdref/stdref_test.jsonl")}


def rows(p):
    for ln in open(p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if "_meta" not in r:
            yield r


PRED_AREA = {}


def hits(p):
    out, pa = {}, {}
    for r in rows(p):
        b = r.get("bench_id")
        if b in S and not r.get("error"):
            out[b] = float(per_sample_iou(r, S[b])[0] >= 0.5)
            g = S[b].answers[0]
            ga = max(1e-6, (g[2] - g[0]) * (g[3] - g[1]))
            if r.get("boxes"):
                x1, y1, x2, y2 = r["boxes"][0][:4]
                pa[b] = max(0.0, (x2 - x1) * (y2 - y1)) / ga
    PRED_AREA[str(p)] = pa
    return out


def area(s):
    if s.bbox_ratio is not None:
        return s.bbox_ratio
    x1, y1, x2, y2 = s.answers[0][:4]
    return max(0.0, (x2 - x1) * (y2 - y1)) / (s.widths[0] * s.heights[0])


def ci(d, rnd):
    bs = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(1000))
    return bs[24], bs[974]


def split_of(b):
    return S[b].dataset


def miss_stats(pa, h_, g):
    miss = sorted(pa[b] for b in g if b in pa and not h_[b])
    if not miss:
        return None
    q = lambda f: miss[int(f * (len(miss) - 1))]  # noqa: E731
    return {"n": len(miss), "median": q(.5), "q1": q(.25), "q3": q(.75),
            "smaller": sum(1 for v in miss if v < 1) / len(miss)}


OUT = {}
for MODEL in MODELS:
    P = E / "preds/stdref" / MODEL
    rnd = random.Random(0)
    OUT[MODEL] = {}
    for tag, fr, iv in (("1/18", "frame-r30-qd75_kpid/retain0.0555556.jsonl", "ivcprune_kpid/retain0.0555556.jsonl"),
                        ("1/9", "frame-r30-qd75_kpid/retain0.111111.jsonl", "ivcprune_kpid/retain0.111111.jsonl")):
        hf, hi = hits(P / fr), hits(P / iv)
        ids = sorted(set(hf) & set(hi))
        a = {b: area(S[b]) for b in ids}
        cut = sorted(a.values())
        t1, t2 = cut[len(cut) // 3], cut[2 * len(cut) // 3]
        pf, pi = PRED_AREA[str(P / fr)], PRED_AREA[str(P / iv)]
        rec = OUT[MODEL][tag] = {"n": len(ids), "n_all": len(S), "cuts": [t1, t2], "terciles": {}, "splits": {}}
        print(f"\n## {MODEL} {tag}: n {len(ids)}; area terciles at {t1:.3f} / {t2:.3f} of the image")
        for name, sel in (("small", lambda v: v < t1), ("medium", lambda v: t1 <= v < t2), ("large", lambda v: v >= t2)):
            g = [b for b in ids if sel(a[b])]
            d = [hf[b] - hi[b] for b in g]
            lo, hi_ = ci(d, rnd)
            fa, ia = sum(hf[b] for b in g) / len(g), sum(hi[b] for b in g) / len(g)
            print(f"  {name:6s} n {len(g):5d}  FRAME-P {100 * fa:5.1f}  "
                  f"IVC {100 * ia:5.1f}  diff {100 * sum(d) / len(d):+5.1f} "
                  f"[{100 * lo:+.1f}, {100 * hi_:+.1f}]")
            t = rec["terciles"][name] = {"n": len(g), "frame": fa, "ivc": ia, "d": sum(d) / len(d), "lo": lo, "hi": hi_}
            for nm, key, h_, pa in (("FRAME-P", "frame_miss", hf, pf), ("IVC", "ivc_miss", hi, pi)):
                m = t[key] = miss_stats(pa, h_, g)
                if m:
                    print(f"           {nm:7s} misses {m['n']:4d}: pred/GT area median {m['median']:.2f} "
                          f"(IQR {m['q1']:.2f}-{m['q3']:.2f}), {100 * m['smaller']:.0f}% smaller than the target")
        by = {}
        for b in ids:
            by.setdefault(split_of(b), []).append(b)
        for sp, g in sorted(by.items()):
            d = [hf[b] - hi[b] for b in g]
            med = sorted(a[b] for b in g)[len(g) // 2]
            rec["splits"][sp] = {"n": len(g), "median_area": med, "d": sum(d) / len(d)}
            print(f"  split {sp:20s} n {len(g):5d}  median area {med:.3f}  diff {100 * sum(d) / len(d):+5.1f}")
if JSON_OUT:
    Path(JSON_OUT).write_text(json.dumps(OUT, indent=1) + "\n", encoding="utf-8")
