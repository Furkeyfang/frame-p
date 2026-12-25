"""Summary of the fixed-budget factorial (scripts/make_budget_sets.py).

Per model: the six cells bud_<m>_f<100|50|25>_<ref|noref> (gather, keep-only 1/9), read on the matched samples (every
cell's fill complete, so all six keep the same number of tokens; InternVL: multi-tile samples only).  Reports Acc per
cell, the reference gain (ref − noref) at each target fraction, its interaction with the fraction (gain at f − gain at
100%, paired per sample), the target dose within each arm, and the budget trade-off (f50_ref / f25_ref − f100_noref).
Bootstrap 95% CIs over samples (1000 resamples, seed 0).

    python -m analysis.budget_summary --roles-preds $E/preds/v2_roles --split $E/data/v2_dev.jsonl --sets $E/sets \
        --out $E/reports/xarch/budget.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis.seqcue_summary import RET, boot, ci, lines, nm, outcomes
from eval.schema import load_samples

MODELS = {"qwen2.5-vl-7b": ("bud_q25", "row 0"), "internvl3.5-8b": ("bud_ivl", "whole thumbnail")}
FS = ("100", "50", "25")


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--roles-preds", "--split", "--sets", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    L = ["# Fixed-budget factorial: target completeness x global reference", "",
         "matched = samples where all six cells keep the same number of tokens (no fill shortfall); InternVL: multi-tile "
         "only.  gain = ref − noref (paired); interaction = gain at f − gain at 100%.", ""]
    for model, (pre, rname) in MODELS.items():
        cells = {f"f{f}_{arm}": f"{pre}_f{f}_{arm}" for f in FS for arm in ("ref", "noref")}
        ln = {k: lines(Path(a.sets), v) for k, v in cells.items()}
        O = {k: outcomes(Path(a.roles_preds) / model / f"given-{v}_kpid" / RET, S) for k, v in cells.items()}
        L += [f"## {model} (reference = {rname})", ""]
        if not all(O.values()):
            L += ["not available: " + ", ".join(cells[k] for k, o in O.items() if not o), ""]
            continue
        ids = set.intersection(*[set(o) for o in O.values()])
        ids = {b for b in ids if all(ln[k].get(b, {}).get("fill_short", 1) == 0 for k in cells)
               and (not pre.endswith("ivl") or ln["f100_ref"][b].get("thumbnail", 0))}
        ids = sorted(ids)
        v = {k: np.array([O[k][b]["right"] for b in ids]) for k in cells}
        L += [f"matched samples: {len(ids)}; kept tokens {np.mean([len(ln['f100_ref'][b]['keep']) for b in ids]):.1f}, "
              f"target tokens at 100% {np.mean([ln['f100_ref'][b]['n_target_full'] for b in ids]):.1f}", "",
              "| target kept | Acc with reference | Acc without | gain [95% CI] | dy with / without | lw with / without |",
              "|---|---|---|---|---|---|"]
        for f in FS:
            r, n = f"f{f}_ref", f"f{f}_noref"
            L.append(f"| {f}% | {v[r].mean():.3f} | {v[n].mean():.3f} | {ci(boot(v[r] - v[n]))} | "
                     f"{nm([O[r][b]['dy'] for b in ids]):+.3f} / {nm([O[n][b]['dy'] for b in ids]):+.3f} | "
                     f"{nm([O[r][b]['lw'] for b in ids]):+.3f} / {nm([O[n][b]['lw'] for b in ids]):+.3f} |")
        g = {f: v[f"f{f}_ref"] - v[f"f{f}_noref"] for f in FS}
        L += ["", "| contrast | Δ [95% CI] |", "|---|---|",
              f"| interaction: gain at 50% − gain at 100% | {ci(boot(g['50'] - g['100']))} |",
              f"| interaction: gain at 25% − gain at 100% | {ci(boot(g['25'] - g['100']))} |",
              f"| dose with reference: 100% − 50% | {ci(boot(v['f100_ref'] - v['f50_ref']))} |",
              f"| dose with reference: 50% − 25% | {ci(boot(v['f50_ref'] - v['f25_ref']))} |",
              f"| dose without reference: 100% − 50% | {ci(boot(v['f100_noref'] - v['f50_noref']))} |",
              f"| dose without reference: 50% − 25% | {ci(boot(v['f50_noref'] - v['f25_noref']))} |",
              f"| trade-off: 50% + reference − 100% without | {ci(boot(v['f50_ref'] - v['f100_noref']))} |",
              f"| trade-off: 25% + reference − 100% without | {ci(boot(v['f25_ref'] - v['f100_noref']))} |", ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
