"""Paper main table (Acc@0.5): every official method, the baselines and FRAME-P, per model, on dev (refs preds/v3,
ours preds/frame_dev, 4 ratios, with the uncompressed model) and held-out v2_test_rest (refs and ours preds/frame_test,
1/9 and 1/18).  python -m analysis.paper.main_tables <q25 cell> <q3 cell> <ivl cell> <out prefix>  ->  <prefix>.md, <prefix>.tex
One row per method: its admissible cells only (analysis.official); a method whose two position cells are both
admissible (no official setting, or a baseline) shows the one with the higher mean Acc over the ratios on which both
cells are complete (>= 98% of our rows; with none, the cell complete at more ratios);
random is the mean over seeds.  Marks: dagger = budget use > 1.02 (excluded from "best"); (n) = fewer than 98% of
our rows (excluded from "best"); underline = best in-budget official value of the column; FRAME-P bold = paired
bootstrap 95% CI against that best cell above 0 (same rule as frame_summary --official)."""
import os
import re
import sys
from pathlib import Path
import numpy as np
from analysis.frame_summary import correct_by_cell, budget_use, paired
from analysis.official import admissible, split_tag
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
OURS = dict(zip(("qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b"), sys.argv[1:4]))
PREFIX = Path(sys.argv[4])
MNAME = {"qwen2.5-vl-7b": "Qwen2.5-VL-7B", "qwen3-vl-8b": "Qwen3-VL-8B", "internvl3.5-8b": "InternVL3.5-8B"}
NAME = {"none": "Uncompressed", "fastv": "FastV", "pdrop": "PyramidDrop", "sparsevlm": "SparseVLM", "visionzip": "VisionZip",
        "vispruner": "VisPruner", "divprune": "DivPrune", "cdpruner": "CDPruner", "dart": "DART", "ivcprune": "IVC-Prune",
        "s2prune": "S2Prune", "resize": "Resize", "random": "Random", "grid": "Grid", "nuwa": "Nüwa"}
TEXNAME = {"Nüwa": 'N\\"{u}wa'}                    # 11-08: Nüwa (2602.02951) added, Qwen2.5-VL only
RN = {1 / 3: "1/3", 2 / 9: "2/9", 1 / 9: "1/9", 1 / 18: "1/18"}
SPLITS = (("dev", "v2_dev", "frame_dev", "v3", (1 / 3, 2 / 9, 1 / 9, 1 / 18)),
          ("held-out", "v2_test_rest", "frame_test", "frame_test", (1 / 9, 1 / 18)))


def at(d, tag, r):
    return next((v for (t, rr), v in d.items() if t == tag and abs(rr - r) < 1e-4), None)


def table(split_name, split, ours_root, ref_root, ratios, model):
    S = {s.bench_id: s for s in load_samples(E / f"data/{split}.jsonl")}
    ours_tag = OURS[model]
    mine = correct_by_cell(E / "preds" / ours_root, model, S, lambda t: t in (ours_tag, "frame-r0_kpid"))
    keep = lambda t: admissible(t, model) and not t.startswith("frame")  # noqa: E731
    refs = correct_by_cell(E / "preds" / ref_root, model, S, keep)
    use = budget_use(E / "preds" / ref_root, model, keep)
    n_ours = {r: len(at(mine, ours_tag, r) or {}) for r in ratios}
    # group admissible tags by (method, position); random seeds averaged sample-wise
    groups = {}
    for (t, r) in refs:
        m, pos = split_tag(t)
        groups.setdefault((m, pos), set()).add(t)
    cells = {}                                     # (method, pos) -> {r: (acc dict, use)}
    for (m, pos), tags in groups.items():
        per_r = {}
        for r in ratios:
            ds = [at(refs, t, r) for t in sorted(tags) if at(refs, t, r) is not None]
            if not ds:
                continue
            ids = set.intersection(*(set(d) for d in ds))
            acc = {i: float(np.mean([d[i] for d in ds])) for i in ids}
            us = [at(use, t, r) for t in sorted(tags) if at(use, t, r) is not None]
            per_r[r] = (acc, float(np.nanmean(us)) if us else float("nan"))
        if per_r:
            cells[(m, pos)] = per_r
    # position cell per method: compared on the ratios where every candidate cell is complete (>= 98% of our rows);
    # with no such ratio, the cell complete at more ratios (11-04: a variant still running no longer wins on 80 rows)
    done = lambda r, a: len(a) >= 0.98 * n_ours[r] if n_ours.get(r) else True  # noqa: E731
    by_m = {}
    for (m, pos), per_r in cells.items():
        by_m.setdefault(m, {})[pos] = per_r
    rows = {}                                      # method -> (score, {r: (acc dict, use)}, pos)
    for m, cand in by_m.items():
        comp = {pos: {r for r, (a, _) in per_r.items() if done(r, a)} for pos, per_r in cand.items()}
        common = set.intersection(*comp.values())
        def key(pos):
            per_r = cand[pos]
            if common:
                return (1, np.mean([np.mean(list(per_r[r][0].values())) for r in common]))
            return (0, len(comp[pos]), np.mean([np.mean(list(a.values())) for a, _ in per_r.values()]))
        pos = max(cand, key=key)
        rows[m] = (key(pos)[-1], cand[pos], pos)
    full = None
    if "none" in rows:
        full = np.mean(list(next(iter(rows.pop("none")[1].values()))[0].values()))
    else:
        full_d = correct_by_cell(E / "preds" / ref_root, model, S, lambda t: t == "none")
        if full_d:
            full = np.mean(list(next(iter(full_d.values())).values()))
    best = {}
    for r in ratios:
        ok = {m: v[1][r][0] for m, v in rows.items() if r in v[1] and not (v[1][r][1] > 1.02)
              and len(v[1][r][0]) >= 0.98 * n_ours[r]}
        if ok:
            bm = max(ok, key=lambda m: np.mean(list(ok[m].values())))
            best[r] = (bm, ok[bm])
    out = []
    for m in sorted(rows, key=lambda m: -rows[m][0]):
        cols = []
        for r in ratios:
            if r not in rows[m][1]:
                cols.append(dict(txt="–"))
                continue
            acc, u = rows[m][1][r]
            v = np.mean(list(acc.values()))
            cols.append(dict(v=v, over=u > 1.02, short=len(acc) < 0.98 * n_ours[r], n=len(acc),
                             best=best.get(r, (None,))[0] == m))
        out.append((NAME.get(m, m), rows[m][2], cols))
    ours_rows = []
    for tag, label in ((ours_tag, "FRAME-P (ours)"), ("frame-r0_kpid", "FRAME r0 (pre-specified)")):
        cols = []
        for r in ratios:
            o = at(mine, tag, r)
            if not o:
                cols.append(dict(txt="–"))
                continue
            p = paired(o, best[r][1]) if r in best else None
            cols.append(dict(v=np.mean(list(o.values())), sota=bool(p and p["lo"] > 0),
                             delta=(p["d"], p["lo"], p["hi"]) if p else None, n=len(o)))
        ours_rows.append((label, cols))
    return full, out, ours_rows, best


def fmt_md(c):
    if "txt" in c:
        return c["txt"]
    s = f"{c['v']:.3f}"
    if c.get("best"):
        s = f"<u>{s}</u>"
    if c.get("sota"):
        s = f"**{s}**"
    if c.get("over"):
        s += "†"
    if c.get("short"):
        s += f" ({c['n']})"
    return s


def fmt_tex(c):
    if "txt" in c:
        return "--"
    s = f"{100 * c['v']:.1f}"
    if c.get("best"):
        s = f"\\underline{{{s}}}"
    if c.get("sota"):
        s = f"\\textbf{{{s}}}"
    if c.get("over"):
        s += "$^\\dagger$"
    if c.get("short"):
        s += "$^\\ast$"
    return s


md, tex = [f"# Paper main table (Acc@0.5; FRAME-P = {', '.join(f'{k} {v}' for k, v in OURS.items())})", "",
           "† budget use > 1.02 (not counted as best); (n) fewer than 98% of our rows (not counted as best); "
           "underline = best in-budget official cell; bold = FRAME-P paired-bootstrap CI vs that cell above 0. "
           "Position cell shown for methods where both cells are admissible: the better one by mean Acc over the ratios where both are complete.", ""], []
for split_name, split, ours_root, ref_root, ratios in SPLITS:
    tex += [f"% ---- {split_name} ----", "\\begin{tabular}{l" + "c" * (len(ratios)) + "}", "\\toprule",
            "Method & " + " & ".join(RN[r] for r in ratios) + " \\\\"]
    md += [f"## {split_name} ({split})", ""]
    for model in OURS:
        full, rows, ours_rows, best = table(split_name, split, ours_root, ref_root, ratios, model)
        md += [f"### {MNAME[model]}" + (f" — uncompressed {full:.3f}" if full is not None else ""), "",
               "| method | cell | " + " | ".join(RN[r] for r in ratios) + " |", "|---|---|" + "---|" * len(ratios)]
        tex += ["\\midrule", f"\\multicolumn{{{len(ratios) + 1}}}{{l}}{{\\textit{{{MNAME[model]}}}"
                + (f" (uncompressed {100 * full:.1f})" if full is not None else "") + "} \\\\"]
        for name, pos, cols in rows:
            cell = "—" if name == "Resize" else ("kept ids" if pos == "kpid" else "re-indexed")
            md.append(f"| {name} | {cell} | " + " | ".join(fmt_md(c) for c in cols) + " |")
            tex.append(f"{TEXNAME.get(name, name)} & " + " & ".join(fmt_tex(c) for c in cols) + " \\\\")
        for label, cols in ours_rows:
            md.append(f"| **{label}** | kept ids | " + " | ".join(fmt_md(c) for c in cols) + " |")
            tex.append(f"{label} & " + " & ".join(fmt_tex(c) for c in cols) + " \\\\")
        d = ours_rows[0][1]
        md.append("| Δ vs best | | " + " | ".join(
            f"{c['delta'][0]:+.3f} [{c['delta'][1]:+.3f}, {c['delta'][2]:+.3f}]" if c.get("delta") else "–" for c in d) + " |")
        md.append("")
    tex += ["\\bottomrule", "\\end{tabular}", ""]
PREFIX.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
PREFIX.with_suffix(".tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
print("\n".join(md))
