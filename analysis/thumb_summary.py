"""InternVL3.5-8B global-view test (scripts/make_thumb_sets.py): is the thumbnail InternVL's "first row"?

Gather, keep-only 1/9, multi-tile samples only (single-tile images have no thumbnail).  Cells: only_gall_ivl (target
tile + thumbnail tokens + fill), nothumb (target tile tokens + fill from the tiles, no thumbnail token), thumbfull
(target + the whole thumbnail + fill), thumbfull_rnd (target + as many random tile tokens, count-matched placebo).
Contrasts paired with a bootstrap 95% CI; dy / dx / lw as in analysis/seqcue_summary.py; also by number of tiles.

    python -m analysis.thumb_summary --roles-preds $E/preds/v2_roles --split $E/data/v2_dev.jsonl --sets $E/sets \
        --out $E/reports/xarch/thumb.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis.seqcue_summary import RET, boot, ci, lines, nm, outcomes
from eval.schema import load_samples

M = "internvl3.5-8b"
CELLS = {"full_gt": "only_gall_ivl", "nothumb": "only_gall_ivl_nothumb", "thumbfull": "only_gall_ivl_thumbfull",
         "thumbfull_rnd": "only_gall_ivl_thumbfull_rnd"}
CONTRASTS = [("thumbfull", "thumbfull_rnd"), ("full_gt", "nothumb"), ("thumbfull", "full_gt"), ("thumbfull_rnd", "nothumb")]
TB = [("2-4 tiles", 2, 4), ("5-8", 5, 8), ("9-12", 9, 12)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--roles-preds", "--split", "--sets", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--model", default=M)
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    ln = lines(Path(a.sets), CELLS["thumbfull"])
    multi = {b for b, d in ln.items() if d["thumbnail"]}
    nt = {b: d["tile_cols"] * d["tile_rows"] for b, d in ln.items()}
    O = {k: outcomes(Path(a.roles_preds) / a.model / f"given-{v}_kpid" / RET, S) for k, v in CELLS.items()}
    L = [f"# {a.model} global-view test ({len(multi)} multi-tile samples, gather, keep-only 1/9)", "",
         "| cell | set | n | Acc | dy | dx | lw | kept tokens (mean) |", "|---|---|---|---|---|---|---|---|"]
    kept = {k: lines(Path(a.sets), v) for k, v in CELLS.items()}
    for k, v in CELLS.items():
        o = O[k]
        ids = [b for b in o if b in multi] if o else []
        if not ids:
            L.append(f"| {k} | {v} | not available | | | | | |")
            continue
        km = np.mean([len(kept[k][b]["keep"]) for b in ids if b in kept[k]]) if kept[k] else float("nan")
        L.append(f"| {k} | {v} | {len(ids)} | {np.mean([o[b]['right'] for b in ids]):.3f} | {nm([o[b]['dy'] for b in ids]):+.3f} | "
                 f"{nm([o[b]['dx'] for b in ids]):+.3f} | {nm([o[b]['lw'] for b in ids]):+.3f} | {km:.1f} |")
    L += ["", "| contrast | n | Δ Acc [95% CI] | " + " | ".join(t for t, _, _ in TB) + " |", "|---|---|---|" + "---|" * len(TB)]
    for A, B in CONTRASTS:
        if not O[A] or not O[B]:
            continue
        c = sorted(set(O[A]) & set(O[B]) & multi)
        d = np.array([O[A][b]["right"] - O[B][b]["right"] for b in c])
        per = []
        for _, lo, hi in TB:
            cc = [b for b in c if lo <= nt[b] <= hi]
            per.append(ci(boot([O[A][b]["right"] - O[B][b]["right"] for b in cc])) + f" ({len(cc)})" if cc else "—")
        L.append(f"| {A} − {B} | {len(c)} | {ci(boot(d))} | " + " | ".join(per) + " |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
