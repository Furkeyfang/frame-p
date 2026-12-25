"""Summary of the InternVL3.5-8B thumbnail-protection test (scripts/make_thumbswap_sets.py).

Per method (vispruner, divprune) and ratio (2/9, 1/9): Acc of the three given- cells (base = the official keep-set K,
thumb = K with its missing thumbnail tokens swapped in for random tile tokens of K, rnd = the same tile tokens swapped
for random tile tokens), the official cell, and resize at the same ratio.  Read on the multi-tile samples with k > 0
(the samples the swap changes) and on all samples.  Contrasts: thumb − rnd, thumb − base, base − official (should be
~0: given-K reproduces the encoder-stage method), thumb − resize; paired bootstrap 95% CIs (1000, seed 0).

    python -m analysis.thumbswap_summary --preds $E/preds/v2 --roles-preds $E/preds/v2_roles \
        --split $E/data/v2_dev_singlebox.jsonl --sets $E/sets --out $E/reports/xarch/thumbswap.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis.oracle_summary import read
from analysis.seqcue_summary import boot, ci, lines
from eval.schema import load_samples

M = "internvl3.5-8b"
RATIOS = {"2_9": "retain0.222222.jsonl", "1_9": "retain0.111111.jsonl"}
METHODS = ("vispruner", "divprune")
ARMS = ("base", "thumb", "rnd")


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--preds", "--roles-preds", "--split", "--sets", "--out"):
        ap.add_argument(x, required=True)
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    L = ["# InternVL3.5-8B: protecting the thumbnail inside the official keep-sets (budget unchanged)", "",
         "changed = multi-tile samples whose keep-set missed thumbnail tokens and had tile tokens to give up (k > 0).", ""]
    for m in METHODS:
        for rl, ret in RATIOS.items():
            ln = lines(Path(a.sets), f"thsw_thumb_{m}_{rl}")
            O = {arm: read(Path(a.roles_preds) / M / f"given-thsw_{arm}_{m}_{rl}_kpid" / ret, S) for arm in ARMS}
            O["official"] = read(Path(a.preds) / M / f"{m}_kpid" / ret, S)
            O["resize"] = read(Path(a.preds) / M / "resize" / ret, S)
            L += [f"## {m}, ratio {rl.replace('_', '/')}", ""]
            if not all(O.values()):
                L += ["not available: " + ", ".join(k for k, v in O.items() if not v), ""]
                continue
            ids_all = sorted(set(ln).intersection(*[set(v) for v in O.values()]))
            ids_ch = [b for b in ids_all if ln[b].get("thumbnail") and ln[b].get("k", 0) > 0]
            L += [f"samples: all {len(ids_all)}, changed {len(ids_ch)}; mean k (changed) "
                  f"{np.mean([ln[b]['k'] for b in ids_ch]):.1f}, thumbnail tokens already in K (changed) "
                  f"{np.mean([ln[b]['n_thumb_K'] for b in ids_ch]):.1f} of 256", "",
                  "| samples | official | base (given K) | thumb | rnd | resize | thumb − rnd | thumb − base | base − official | thumb − resize |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for nm, ids in (("changed", ids_ch), ("all", ids_all)):
                v = {k: np.array([O[k][b][0] for b in ids]) for k in O}
                L.append(f"| {nm} | {v['official'].mean():.3f} | {v['base'].mean():.3f} | {v['thumb'].mean():.3f} | "
                         f"{v['rnd'].mean():.3f} | {v['resize'].mean():.3f} | {ci(boot(v['thumb'] - v['rnd']))} | "
                         f"{ci(boot(v['thumb'] - v['base']))} | {ci(boot(v['base'] - v['official']))} | "
                         f"{ci(boot(v['thumb'] - v['resize']))} |")
            L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
