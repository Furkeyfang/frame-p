"""Standard RefCOCO / RefCOCO+ / RefCOCOg results (11-08).

  python -m analysis.std_table --preds $E/preds/stdref --split $E/data/stdref/stdref_test.jsonl \
      --tune $E/data/v2_tune.jsonl --out reports/v5/std_test

For every model under --preds and every cell: Acc@0.5 per split (the `dataset` field), the unweighted mean of the split
accuracies (Avg, as papers report it) and the pooled accuracy, each on the rows the cell has finished (the
completeness column says how many).  Per ratio, the best official cell is the admissible one (analysis.official,
in budget: mean kept / mean ceil(N r) <= 1.02, no frame* / hyb* cell) with the highest pooled accuracy on the rows it
shares with FRAME-P; FRAME-P's paired difference to it is given pooled and per split (bootstrap 95% CI), and pooled
without the rows that are also in GRIP-v2's tune split.  Writes <out>.md and <out>.json."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.frame_summary import budget_use, correct_by_cell, paired
from analysis.official import admissible
from eval.schema import load_samples

OURS = {"qwen2.5-vl-7b": "frame-r30-qd75_kpid", "qwen3-vl-8b": "frame-r30-qd75_kpid",
        "internvl3.5-8b": "frame-r0-qd75_kpid"}
SPLITS = ["refcoco_testA", "refcoco_testB", "refcocoplus_testA", "refcocoplus_testB", "refcocog_test",
          "refcoco_val", "refcocoplus_val", "refcocog_val"]


def acc(d: dict, ids=None):
    v = [d[i] for i in (ids if ids is not None else d) if i in d]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--tune", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split)}
    by_split = defaultdict(list)
    for bid, s in S.items():
        by_split[s.dataset].append(bid)
    splits = [k for k in SPLITS if k in by_split]
    tune = set()
    if a.tune:
        tune = {s.bench_id for s in load_samples(a.tune)} & set(S)
    res = {}
    lines = [f"# Standard benchmarks ({a.preds}; {len(S)} expressions: "
             + ", ".join(f"{k} {len(by_split[k])}" for k in splits) + f"; {len(tune)} also in GRIP-v2 tune)", ""]
    for mdir in sorted(p for p in Path(a.preds).iterdir() if p.is_dir()):
        model = mdir.name
        cells = correct_by_cell(Path(a.preds), model, S, lambda t: True)
        use = budget_use(Path(a.preds), model, lambda t: True)
        ours = OURS.get(model)
        rows = []
        for (tag, r), d in sorted(cells.items(), key=lambda kv: (kv[0][0] != "none", -kv[0][1], kv[0][0])):
            per = {k: acc(d, by_split[k]) for k in splits}
            avg = float(np.mean([per[k][0] for k in splits if per[k][0] is not None])) if d else None
            rows.append(dict(tag=tag, ratio=r, n=len(d), pooled=acc(d)[0], avg=avg,
                             per={k: v[0] for k, v in per.items()}, done={k: v[1] for k, v in per.items()},
                             use=use.get((tag, r))))
        comps = []
        if ours:
            for (tag, r), d in cells.items():
                if tag != ours:
                    continue
                refs = [(t, d2) for (t, r2), d2 in cells.items() if abs(r2 - r) < 1e-4 and t not in ("none",)
                        and not t.startswith(("frame", "hyb")) and admissible(t, model)
                        and not (use.get((t, r2), 1.0) > 1.02)]
                if not refs:
                    continue
                best_t, best_d = max(refs, key=lambda td: acc(td[1], list(set(td[1]) & set(d)))[0] or -1)
                c = dict(ratio=r, ref=best_t, pooled=paired(d, best_d),
                         per={k: paired({i: d[i] for i in by_split[k] if i in d},
                                        {i: best_d[i] for i in by_split[k] if i in best_d}) for k in splits},
                         no_tune=paired({i: v for i, v in d.items() if i not in tune},
                                        {i: v for i, v in best_d.items() if i not in tune}))
                comps.append(c)
        res[model] = dict(rows=rows, comps=comps)
        f = lambda v: "–" if v is None else f"{100 * v:.1f}"  # noqa: E731
        lines += [f"## {model}", "", "| method | ratio | rows | " + " | ".join(splits) + " | Avg | pooled | budget use |",
                  "|---|---|---|" + "---|" * (len(splits) + 3)]
        for x in rows:
            lines.append(f"| {x['tag']} | {x['ratio']:.3g} | {x['n']} | "
                         + " | ".join(f"{f(x['per'][k])} ({x['done'][k]})" for k in splits)
                         + f" | {f(x['avg'])} | {f(x['pooled'])} | "
                         + ("–" if x['use'] is None or np.isnan(x['use']) else f"{x['use']:.2f}") + " |")
        for c in comps:
            p = c["pooled"]
            g = lambda q: "–" if q is None else f"{100 * q['d']:+.1f} [{100 * q['lo']:+.1f}, {100 * q['hi']:+.1f}] (n={q['n']})"  # noqa: E731
            lines += ["", f"FRAME-P vs {c['ref']} at {c['ratio']:.3g}: pooled {g(p)}; without tune rows {g(c['no_tune'])}"]
            lines += [f"  - {k}: {g(c['per'][k])}" for k in splits]
        lines.append("")
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text + "\n", encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
