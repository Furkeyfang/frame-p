"""Read-only: refusal (N-acc on no-target samples) and Acc@0.5 (target samples) of every method cell of one model,
with the paired difference FRAME-P minus the method.  Same definitions as score_fill.py ("ho" part).

python -m analysis.paper.no_target <model> <split.jsonl> <official preds root> <ours preds root> <ours tag> <ratio> [<ratio> ...]
"""
import os
import sys
from pathlib import Path

import numpy as np

from analysis.aggregate import load_preds
from analysis.frame_summary import correct_by_cell, paired
from eval.schema import load_samples

E = Path(os.environ.get("GRIP_ROOT", "."))
M, SPLIT, OFF, OURS, TAG = sys.argv[1:6]
RATIOS = [float(x) for x in sys.argv[6:]]
s = {x.bench_id: x for x in load_samples(str(E / "data" / SPLIT))}
nt = [b for b, x in s.items() if x.is_no_target]
P, PO = load_preds(E / "preds" / OFF, M), load_preds(E / "preds" / OURS, M)
c = correct_by_cell(E / "preds" / OFF, M, s, lambda t: True)
co = correct_by_cell(E / "preds" / OURS, M, s, lambda t: t == TAG)


def rk(by, r):
    k = min(by, key=lambda k: abs(float(k) - r))
    return k if abs(float(k) - r) < 1e-3 else None


def nacc(pp, tag, r):
    by = pp.get(tag) or {}
    k = rk(by, r) if by else None
    if k is None:
        return None
    pm = by[k]
    out = {}
    for b in nt:
        if b not in pm:
            continue
        p = pm[b]
        if isinstance(p, dict):
            if p.get("error"):
                continue
            out[b] = float(len(p.get("boxes") or []) == 0)
        else:
            out[b] = float(len(getattr(p, "boxes", None) or []) == 0)
    return out


def cell(cc, tag, r):
    ks = [k for k in cc if k[0] == tag and abs(float(k[1]) - r) < 1e-3]
    return cc[ks[0]] if ks else None


def fmt(p):
    return "n/a" if p is None else f"{100 * p['d']:+.1f} [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}]"


print(f"== {M} {SPLIT}: {len(nt)} no-target samples; ours = {OURS}/{TAG}; official root = {OFF}")
for r in RATIOS:
    o = nacc(PO, TAG, r)
    oa = cell(co, TAG, r)
    print(f"-- ratio {r:.4f}: FRAME-P N-acc {100 * np.mean(list(o.values())):.1f} (n={len(o)}, refusals {int(sum(o.values()))})"
          f"  Acc {100 * np.mean(list(oa.values())):.1f} (n={len(oa)})")
    rows = []
    for tag in sorted(P):
        v = nacc(P, tag, r)
        if not v:
            continue
        a = cell(c, tag, r)
        rows.append((np.mean(list(v.values())), tag, v, a))
    for m, tag, v, a in sorted(rows, key=lambda x: -x[0]):
        acc = f"{100 * np.mean(list(a.values())):.1f} (n={len(a)})" if a else "n/a"
        print(f"   {tag:28s} N-acc {100 * m:5.1f} (n={len(v)}, refusals {int(sum(v.values()))})  Acc {acc}"
              f"  FRAME-P - it: N-acc {fmt(paired(o, v))} | Acc {fmt(paired(oa, a)) if a else 'n/a'}")
