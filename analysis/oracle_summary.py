"""GT-oracle keep-sets (scripts/make_oracle_sets.py) against every official method at the same budget.

Per model and ratio (1/9, 1/18): Acc and mean kept tokens of each official cell ($E/preds/v2/<model>/<tag>) and each oracle
cell ($E/preds/v2_roles/<model>/[late16-]given-orc_*_kpid), all on the same samples (the single-box population of the
oracle sets, intersected with every cell that covers it; cells that miss samples are listed apart).  Stage = where the
tokens are dropped: "input" (before the LLM: encoder-stage methods, resize, the given- oracle cells) or "LLM" (inside
the LLM: FastV / DART / PDrop / SparseVLM / IVC-Prune / S2Prune and the late16- oracle cells).  Contrasts: each oracle
rule − the best official cell overall, − the best official input-stage cell and − the best official cell within the
budget, paired bootstrap 95% CIs (1000, seed 0).  "over budget" = an official cell keeping > 1% more tokens on average than
the oracle's exact n_keep (InternVL resize keeps 256 at every ratio).
"diag" = our late<k>- drop-depth diagnostics of encoder-stage methods (M9): listed, never taken as the best official.
"official" (since 2026-10-30, analysis/official.py): only the cell in the method's official position configuration
(e.g. FastV / IVC-Prune kept ids, PyramidDrop / SparseVLM re-indexed), both cells of a method without an official
position setting (VisPruner, DivPrune; VisionZip / CDPruner off Qwen), and the baselines.  "variant" cells (the other
position setting) are ranked but never taken as the best official -- before 10-30 pdrop_kpid was, wrongly.

    python -m analysis.oracle_summary --preds $E/preds/v2 --roles-preds $E/preds/v2_roles \
        --split $E/data/v2_dev_singlebox.jsonl --sets $E/sets --out $E/reports/xarch/oracle.md
    (--models internvl3.5-8b: InternVL only, e.g. v3 official cells against its unaffected v2_roles oracle cells)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.official import admissible, cell_label
from analysis.seqcue_summary import boot, ci, lines
from analysis.token_anatomy import fate
from eval.schema import load_samples

MODELS = {"qwen2.5-vl-7b": ("orc_q25", ("T", "P", "RT", "RhT", "RhP"), ("", "late16-")),
          "internvl3.5-8b": ("orc_ivl", ("T", "TH", "TtH", "THhP"), ("", "late16-"))}
RATIOS = {"1_9": "retain0.111111.jsonl", "1_18": "retain0.0555556.jsonl"}
LLM_STAGE = ("fastv", "dart", "pdrop", "sparsevlm", "ivcprune", "s2prune")


def stage(tag: str) -> str:
    t = tag.split("-")[0]
    if t.startswith("late") and t[4:].isdigit():
        return "input" if t == "late0" else "LLM"
    return "LLM" if tag.split("_")[0] in LLM_STAGE else "input"


def read(path: Path, S: dict):
    """bench_id -> (right, kept) for the rows of S; None if the file is missing."""
    if not path.exists():
        return None
    out = {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            try:
                p = json.loads(ln)
            except json.JSONDecodeError:              # a lane killed mid-write leaves a torn line
                continue
            s = S.get(p.get("bench_id"))
            if s is None or p.get("error"):
                continue
            out[p["bench_id"]] = (float(fate(p, s)[0] == "right"), p.get("n_visual_tokens_kept"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for x in ("--preds", "--roles-preds", "--split", "--sets", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS),
                    help="summarise only these models (e.g. one whose oracle and official cells are both current)")
    a = ap.parse_args(argv)
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    L = ["# GT-oracle keep-sets vs the official methods at the same budget", "",
         "oracle = the GT box is known; kept tokens = n_keep = max(1, ceil(N r)) exactly (the official count).  Stage: input "
         "= dropped before the LLM, LLM = dropped inside it (late16 = at layer 16).  Rules: T target only; P target "
         "perimeter-first; RT row 0 then target; RhT half of row 0 then target; RhP half of row 0 then perimeter-first; "
         "TH thumbnail GT, rest of the thumbnail, then tile GT; TtH thumbnail GT, tile GT, then the thumbnail; THhP "
         "thumbnail GT, half of the remaining budget on the thumbnail lattice, then tile GT perimeter-first.", ""]
    for model in a.models:
        pre, rules, stages = MODELS[model]
        base = read(Path(a.preds) / model / "none" / "retain1.jsonl", S) or {}
        for rl, ret in RATIOS.items():
            pop = set(lines(Path(a.sets), f"{pre}_T_{rl}")) & set(base)
            off = {t.name: read(t / ret, S) for t in sorted((Path(a.preds) / model).iterdir())
                   if t.is_dir() and t.name != "none"}
            off = {k: v for k, v in off.items() if v}
            orc = {f"{st}{r}": read(Path(a.roles_preds) / model / f"{st}given-{pre}_{r}_{rl}_kpid" / ret, S)
                   for st in stages for r in rules}
            done = {k: v for k, v in orc.items() if v and pop <= set(v)}
            L += [f"## {model}, ratio {rl.replace('_', '/')}", ""]
            if not done:
                L += ["oracle cells not available yet: " + ", ".join(k for k in orc), ""]
                continue
            full = {k: v for k, v in off.items() if pop <= set(v)}
            ids = sorted(pop)
            rows = [(k, stage(k), v, "diag" if k.startswith("late") else "official" if admissible(k, model)
                     else "variant") for k, v in full.items()] + \
                   [(f"oracle {k}", "LLM" if k.startswith("late") else "input", v, "oracle") for k, v in done.items()]
            acc = {k: np.mean([v[b][0] for b in ids]) for k, _, v, _ in rows}
            kept = {k: np.mean([v[b][1] for b in ids if v[b][1] is not None] or [np.nan]) for k, _, v, _ in rows}
            budget = np.mean([v[b][1] for v in done.values() for b in ids if v[b][1] is not None])
            over = {k for k, _, _, kind in rows if kind in ("official", "variant") and kept[k] > 1.01 * budget}
            L += [f"samples: {len(ids)}; uncompressed Acc {np.mean([base[b][0] for b in ids]):.3f}", "",
                  "| rank | cell | setting | stage | kept | Acc |", "|---|---|---|---|---|---|"]
            for i, (k, st, v, kind) in enumerate(sorted(rows, key=lambda x: -acc[x[0]])):
                name = f"**{k}**" if kind == "oracle" else f"{k} (diag)" if kind == "diag" else \
                    f"{k} (over budget)" if k in over else k
                setting = "oracle" if kind == "oracle" else "diagnostic" if kind == "diag" else cell_label(k, model)
                L.append(f"| {i + 1} | {name} | {setting} | {st} | {kept[k]:.1f} | {acc[k]:.3f} |")
            part = [f"{k} {len(pop & set(v))}/{len(pop)}" for k, v in {**off, **orc}.items()
                    if v and k not in full and k not in done]
            if part:
                L += ["", "incomplete (not ranked): " + ", ".join(sorted(part))]
            if set(orc) - set(done) - {k for k, v in orc.items() if v}:
                L += ["", "oracle cells pending: " + ", ".join(k for k, v in orc.items() if not v)]
            offs = [(k, v) for k, st, v, kind in rows if kind == "official"]
            best = max(offs, key=lambda x: acc[x[0]])
            best_in = max([x for x in offs if stage(x[0]) == "input"], key=lambda x: acc[x[0]])
            best_b = max([x for x in offs if x[0] not in over], key=lambda x: acc[x[0]])
            best_bi = max([x for x in offs if x[0] not in over and stage(x[0]) == "input"], key=lambda x: acc[x[0]])
            L += ["", f"budget (oracle n_keep, mean): {budget:.1f}; best official = over official-configuration cells only "
                  "(variants excluded)", "",
                  f"| oracle − best official | vs {best[0]} (overall) | vs {best_in[0]} (input stage) | "
                  f"vs {best_b[0]} (within budget) | vs {best_bi[0]} (input stage, within budget) |",
                  "|---|---|---|---|---|"]
            for k, v in done.items():
                d = lambda o: ci(boot([v[b][0] - o[b][0] for b in ids]))
                L.append(f"| {k} | {d(best[1])} | {d(best_in[1])} | {d(best_b[1])} | {d(best_bi[1])} |")
            L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
