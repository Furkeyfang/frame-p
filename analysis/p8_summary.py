"""Summary of the P8 mechanism dissections (scripts/make_role_sets.py family "dissect"; slurm/plans/roles_p8.plan).

python -m analysis.p8_summary --preds $E/preds/v2 --roles-preds $E/preds/v2_roles --split $E/data/v2_dev.jsonl \
    --sets $E/sets --model qwen2.5-vl-7b --out $E/reports/p8

Two prediction roots: --preds holds the baseline (tag none, retain 1) and the official cells (<m>_kpid = gather);
--roles-preds holds the intervention cells <pipe>given-<set> (reindex) / <pipe>given-<set>_kpid (gather), <pipe> =
PIPE[m] of scripts/make_role_sets.py ('' = encoder stage, 'late<k>-' = drop at LLM layer k).  --sets (optional) is the
directory of the set files; their per-line bookkeeping (n_added, n_match, n_border_d, n_row0_deleted, n_added_edge)
defines the count-matched / clean subsets and the mean number of tokens added.

Population, outcomes, geometry: analysis.intervention_summary.Ctx -- single-image single-box samples with an
error-free baseline whose token grid matches n_visual_tokens_full; right = fate 'right' (IoU >= 0.5); rows with an
error are left out of their cell; dy / dx = centre shift of the predicted box relative to the BASELINE prediction of
the same sample, in token cells (dy > 0 = down; |.| = mean absolute value over samples with both boxes).

Every comparison A − B is paired on the intersection of the samples of the cells involved (sorted bench_id order, so
the result does not depend on the hash seed).  Δ = mean(A) − mean(B) with the paired bootstrap 95% CI of
analysis.p6_summary.boot (1000 resamples, seed 0); fixed = B wrong -> A right, broken = B right -> A wrong
(p6_summary's convention, B = the reference).  A cell that is not there yet is reported as "not available".

Q1 (encoder stage, nominal 1/9, both policies; retain0.111111): every frame set only_gall_<x> vs only_gall (GT box +
   random bg fill), x in top (P5 frame family), tok0 / corners / topmid / left / right / topblank / bimgrnd / rndgw
   (dissect), lr (frame), bimg (only); key contrasts top − rndgw (row 0 vs as many random non-GT tokens outside row 0;
   also on the rows where rndgw is not short), top − bimgrnd (vs as many other border tokens; also on the clean rows
   n_added >= n_match and n_border_d == 0), top − topblank (row 0's content: same keep, row-0 embeddings outside the box
   blanked), tok0 − only_gall, corners − tok0, top − corners; mean |dy| / |dx| of every set.
Q2 (ratio 1, gather; retain1): loro_before, loro_before_keep0, loro_before_keeptok0, blank_before, ctrl_before,
   loro_after, ctrl_after, loro_before_near, loro_before_far vs the baseline; contrasts before − ctrl_before,
   keep0 − before, keeptok0 − before, keep0 − keeptok0, blank_before − before, after − ctrl_after, near − far (all, and
   the clean subset where near deletes no row-0 token and far deletes the whole row 0, from n_row0_deleted).
Q3 (gather; the repair pipelines PIPE[m], m in ivcprune / fastv / divprune, ratios 2/9 and 1/9): rep_addedge vs the
   placebo rep_rndswap (same samples, same removed tokens, as many random unkept non-GT tokens added) with rep_base on
   the same samples; rep_addedge_all / rep_addg_all vs the same-pipeline base on all samples: fixed among base-wrong,
   broken among base-right, net ΔAcc.  Base: the cell <pipe>given-anc_base_<m>_<r>_kpid when it exists (P6; built
   for the NEEDS_BASE methods at 1/9 and 1/18 only), else rep_base on the official-broken samples it covers plus the
   official cell <m>_kpid on every other sample ("rep_base + official"; for divprune given-K reproduces the official
   cell, for ivcprune / fastv the official part is a different pipeline -- late<k>-given does not gather the earlier
   layers' KV -- so their 2/9 rows (marked *) carry a pipeline difference in both broken and fixed and a net-ΔAcc
   shift whose sign is that of anc_base − official on the samples outside rep_base, measured in Q3c where anc_base
   exists; each * row also gets a pure same-pipeline row vs rep_base on the official-broken samples, and the summary
   keeps * cells apart; "official only" when rep_base is missing).
Q1 fill note: the dissect sets never fill from row 0; only_gall / only_gall_bimg / only_gall_top / only_gall_lr (only
   / frame families) can once bg runs out (fill_short > 0) -- Q1a counts those lines ('row-0 fill').

Outputs <out>/p8_<model>.md (answer summary, then one section per question: heading, tables, 2-3 sentences) and
<out>/p8_cells_<model>.csv (one row per table line, available or not).
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis.intervention_summary import Ctx, given_tag, rep_tag
from analysis.p6_summary import NA, boot, ci, f3, header, md_row, ok
from analysis.role_anatomy import nmean
from scripts.make_role_sets import METHODS, ONLY, PIPE, REP_R, Item

POLS = ("gather", "reindex")
R9 = 1 / 9
RL = {"2_9": "2/9", "1_9": "1/9"}
REF1 = "only_gall"
Q1_SETS = ["top", "tok0", "corners", "topmid", "left", "right", "lr", "bimg", "topblank", "bimgrnd", "rndgw"]
# (A, B, subset): A / B are only_gall_<x> suffixes or REF1
Q1_CONTRASTS = [("top", "rndgw", "all"), ("top", "rndgw", "matched"), ("top", "bimgrnd", "all"),
                ("top", "bimgrnd", "clean"), ("top", "topblank", "all"), ("tok0", REF1, "all"),
                ("corners", "tok0", "all"), ("top", "corners", "all")]
Q2_SETS = ["loro_before", "loro_before_keep0", "loro_before_keeptok0", "blank_before", "ctrl_before", "loro_after",
           "ctrl_after", "loro_before_near", "loro_before_far"]
Q2_CONTRASTS = [("loro_before", "ctrl_before", "all"), ("loro_before_keep0", "loro_before", "all"),
                ("loro_before_keeptok0", "loro_before", "all"), ("loro_before_keep0", "loro_before_keeptok0", "all"),
                ("blank_before", "loro_before", "all"), ("loro_after", "ctrl_after", "all"),
                ("loro_before_near", "loro_before_far", "all"), ("loro_before_near", "loro_before_far", "clean")]
SUBSET_TXT = {"all": "all", "matched": "rndgw not short", "clean": "clean"}
REP_ALL = ("addedge_all", "addg_all")


# ----------------------------------------------------------------------------- helpers

def fname(x: str) -> str:
    """Q1 set name of a suffix (REF1 itself stays only_gall)."""
    return REF1 if x == REF1 else f"{REF1}_{x}"


def short(name: str) -> str:
    return name.replace("loro_before_", "before_").replace("loro_", "")


def abs_mean(O: dict, ids, k: str) -> float:
    return nmean([abs(O[b][k]) for b in ids]) if ids else float("nan")


def pair(A: Optional[dict], B: Optional[dict], ids=None) -> Optional[dict]:
    """A − B over the common samples of the outcome dicts A, B (restricted to ids), sorted by bench_id."""
    if not A or not B:
        return None
    c = set(A) & set(B)
    if ids is not None:
        c &= set(ids)
    c = sorted(c)
    if not c:
        return None
    a = np.array([A[x]["right"] for x in c]); b = np.array([B[x]["right"] for x in c])
    ai = np.array([A[x]["iou"] for x in c]); bi = np.array([B[x]["iou"] for x in c])
    fx, br = (b == 0) & (a == 1), (b == 1) & (a == 0)
    return dict(ids=c, n=len(c), acc_a=float(a.mean()), acc_b=float(b.mean()), miou_a=float(ai.mean()),
                miou_b=float(bi.mean()), d=boot([a - b]), dm=boot([ai - bi]), fixed=int(fx.sum()),
                broken=int(br.sum()), n_b_right=int((b == 1).sum()), n_b_wrong=int((b == 0).sum()),
                fixed_rate=boot([a[b == 0]]), broken_rate=boot([1.0 - a[b == 1]]),
                dy_a=nmean([A[x]["dy_c"] for x in c]), dy_b=nmean([B[x]["dy_c"] for x in c]),
                ady_a=abs_mean(A, c, "dy_c"), ady_b=abs_mean(B, c, "dy_c"),
                adx_a=abs_mean(A, c, "dx_c"), adx_b=abs_mean(B, c, "dx_c"),
                kept_a=nmean([A[x]["kept_frac"] for x in c]), kept_b=nmean([B[x]["kept_frac"] for x in c]),
                broken_fates=Counter(A[x]["fate"] for x, f in zip(c, br) if f))


def sig(t) -> str:
    if not t or not ok(t[0]) or not ok(t[1]):
        return "no estimate"
    if t[1] > 0:
        return "CI excludes 0, > 0"
    if t[2] < 0:
        return "CI excludes 0, < 0"
    return "CI includes 0"


def dci(p: Optional[dict]) -> str:
    return ci(p["d"]) if p else NA


def cs(p: Optional[dict]) -> str:
    """Δ [CI] (whether the CI excludes 0), or 'not available'."""
    return f"{ci(p['d'])} ({sig(p['d'])})" if p else NA


def fmt2(v: float) -> str:
    return f"{v:.2f}" if ok(v) and math.isfinite(v) else "—"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%" if ok(x) and math.isfinite(x) else "—"


def frac_txt(k: int, n: int) -> str:
    return f"{k}/{n} ({pct(k / n)})" if n else "—"


def two(a: float, b: float, signed: bool = False) -> str:
    fm = (lambda v: f"{v:+.2f}" if ok(v) and math.isfinite(v) else "—") if signed else \
        (lambda v: f"{v:.2f}" if ok(v) and math.isfinite(v) else "—")
    return f"{fm(a)} → {fm(b)}"


def line_mean(cx: Ctx, name: str, field: str, ids) -> float:
    _, lines = cx.set_lines(name)
    v = [float(lines[b][field]) for b in ids if b in lines and lines[b].get(field) is not None]
    return float(np.mean(v)) if v else float("nan")


def crow(section: str, table: str, label: str, p: Optional[dict], **extra) -> dict:
    d = dict(section=section, table=table, label=label, available=int(p is not None))
    if p:
        d.update(n=p["n"], acc_a=p["acc_a"], acc_b=p["acc_b"], d_acc=p["d"][0], d_acc_lo=p["d"][1],
                 d_acc_hi=p["d"][2], miou_a=p["miou_a"], miou_b=p["miou_b"], d_miou=p["dm"][0],
                 d_miou_lo=p["dm"][1], d_miou_hi=p["dm"][2], fixed=p["fixed"], broken=p["broken"],
                 n_b_right=p["n_b_right"], n_b_wrong=p["n_b_wrong"], fixed_rate=p["fixed_rate"][0],
                 fixed_rate_lo=p["fixed_rate"][1], fixed_rate_hi=p["fixed_rate"][2],
                 broken_rate=p["broken_rate"][0], broken_rate_lo=p["broken_rate"][1],
                 broken_rate_hi=p["broken_rate"][2], dy_a=p["dy_a"], dy_b=p["dy_b"], abs_dy_a=p["ady_a"],
                 abs_dy_b=p["ady_b"], abs_dx_a=p["adx_a"], abs_dx_b=p["adx_b"], kept_a=p["kept_a"],
                 kept_b=p["kept_b"])
    d.update(extra)
    return d


def missing(**cells) -> str:
    """'not available (missing: tag, ...)' for the cells (label -> (tag, outcome)) that are absent."""
    gone = [t for t, O in cells.values() if not O]
    return f"{NA} (missing: {', '.join(gone)})" if gone else f"{NA} (no common samples)"


def na_line(head: Sequence, what: str, ncols: int) -> str:
    cells = list(head) + [what]
    return md_row(cells + [""] * (ncols - len(cells)))


# ----------------------------------------------------------------------------- Q1

# Q1 sets whose fill (only / frame family) may take row-0 tokens once bg runs out (fill_short > 0); the dissect sets
# exclude row 0 from their fill (fam_dissect_frame: pool[:gw] = False).
Q1_ROW0_FILL_POSSIBLE = {REF1, "top", "lr", "bimg"}


def q1_named(it: Item, x: str) -> Optional[np.ndarray]:
    """Flat indices only_gall_<x> keeps entirely besides the GT box by construction (None for the random placebos)."""
    g = np.arange(it.N).reshape(it.gh, it.gw)
    fixed = {REF1: np.array([], dtype=int), "top": g[0], "tok0": np.array([0]), "corners": np.unique([0, it.gw - 1]),
             "topmid": g[0, 1:-1], "left": g[:, 0], "right": g[:, -1], "lr": np.concatenate([g[:, 0], g[:, -1]]),
             "topblank": g[0]}
    if x in fixed:
        return np.setdiff1d(fixed[x], it.G)
    if x == "bimg":
        return np.setdiff1d(it.roles(ONLY["only_gall_bimg"]), it.G)
    return None


def q1_lines(cx: Ctx, x: str, ids) -> Tuple[float, int, int]:
    """-> (mean tokens added besides the GT box, lines with a row-0 fill token, lines checked) of only_gall_<x> on ids.
    added: the set file's n_added when the line has it, else |named minus GT| from the construction (top / lr / bimg /
    only_gall).  row-0 fill: kept row-0 tokens outside the GT box and outside the named part (only / frame sets after
    bg ran out; 0 by construction for the dissect sets)."""
    _, lines = cx.set_lines(fname(x))
    added, n_r0, n = [], 0, 0
    for b in ids:
        l = lines.get(b)
        if l is None or b not in cx.grid:
            continue
        it = Item(cx.S[b], *cx.grid[b])
        named = q1_named(it, x)
        if l.get("n_added") is not None:
            added.append(float(l["n_added"]))
        elif named is not None:
            added.append(float(len(named)))
        keep = np.asarray(l.get("keep") or [], dtype=int)
        r0 = np.setdiff1d(keep[keep < it.gw], it.G)
        if named is not None:
            r0 = np.setdiff1d(r0, named)
        n += 1
        n_r0 += int(len(r0) > 0)
    return (float(np.mean(added)) if added else float("nan")), n_r0, n


def r0_txt(k: int, n: int) -> str:
    return f"{k}/{n}" if n else "—"


def q1_subset(cx: Ctx, kind: str) -> Optional[set]:
    """matched: rndgw lines with n_added >= n_match; clean: bimgrnd lines with n_added >= n_match and n_border_d == 0.
    None when the set file is not there."""
    name = fname("rndgw" if kind == "matched" else "bimgrnd")
    _, lines = cx.set_lines(name)
    if not lines:
        return None
    out = set()
    for b, l in lines.items():
        if l.get("n_added") is None or l.get("n_match") is None:
            continue
        if l["n_added"] < l["n_match"]:
            continue
        if kind == "clean" and l.get("n_border_d", 0) != 0:
            continue
        out.add(b)
    return out


def sec_q1(cx: Ctx, rows: List[dict]) -> Tuple[List[str], str]:
    L = ["## Q1. How many top tokens are needed, and is it their position or their content?", "",
         "Encoder stage, keep-only at the nominal budget ceil(N/9) (retain0.111111), both position policies.  Every "
         "set keeps the whole GT box plus the named tokens and fills up to the budget with random tokens, bg first "
         "(row 0 is never bg).  The dissect sets (tok0 / corners / topmid / left / right / topblank / bimgrnd / "
         "rndgw) exclude row 0 from the fill, so they keep exactly their named part of row 0; only_gall, "
         "only_gall_bimg (only family) and only_gall_top / only_gall_lr (frame family) do not, so once bg runs out "
         "(fill_short > 0) their fill can take row-0 tokens (b_img / a_col / r1 / d cells).  'row-0 fill' = lines "
         "of the row's samples whose keep has such a row-0 token outside the GT box and the named part (reference / "
         "set; from the set files' keep).  Reference = only_gall (GT box + random fill).  added = mean tokens kept "
         "besides the GT box (n_added of the set file, or |named minus GT| from the construction for top / lr / "
         "bimg); kept = mean kept fraction.  |dy| / |dx| = mean absolute centre shift vs the baseline prediction "
         "(token cells), reference → set, on the row's samples.", "", "### Q1a. Each frame set vs only_gall", ""]
    cols = ["set", "policy", "n", "added", "row-0 fill only_gall / set", "kept", "Acc only_gall", "Acc set",
            "ΔAcc [95% CI]", "fixed/broken", "ΔmIoU [95% CI]", "|dy| only_gall → set", "|dx| only_gall → set"]
    L += header(cols)
    res: Dict[tuple, Optional[dict]] = {}
    O: Dict[tuple, Optional[dict]] = {}
    for pol in POLS:
        for x in [REF1] + Q1_SETS:
            O[(x, pol)] = cx.outcome(given_tag(fname(x), pol), R9)
        B = O[(REF1, pol)]
        for x in Q1_SETS:
            A = O[(x, pol)]
            p = pair(A, B)
            res[(x, REF1, "all", pol)] = p
            tag, rtag = given_tag(fname(x), pol), given_tag(REF1, pol)
            ad, r0a, na_ = q1_lines(cx, x, p["ids"]) if p else (float("nan"), 0, 0)
            _, r0b, nb_ = q1_lines(cx, REF1, p["ids"]) if p else (float("nan"), 0, 0)
            rows.append(crow("Q1", "Q1a", f"{fname(x)} − {REF1}", p, policy=pol, a_tag=tag, b_tag=rtag,
                             ratio=R9, added=ad if p else "", row0_fill_a=r0a if na_ else "",
                             row0_fill_b=r0b if nb_ else "", row0_lines_a=na_ if p else "",
                             row0_lines_b=nb_ if p else ""))
            if p is None:
                L.append(na_line([fname(x), pol], missing(a=(tag, A), b=(rtag, B)), len(cols)))
                continue
            L.append(md_row([fname(x), pol, p["n"], f"{ad:.1f}" if math.isfinite(ad) else "—",
                             f"{r0_txt(r0b, nb_)} / {r0_txt(r0a, na_)}", f3(p["kept_a"]),
                             f3(p["acc_b"]), f3(p["acc_a"]), dci(p), f"{p['fixed']}/{p['broken']}", ci(p["dm"]),
                             two(p["ady_b"], p["ady_a"]), two(p["adx_b"], p["adx_a"])]))
    L += ["", "### Q1b. Key contrasts", "",
          "A − B paired on the samples of both cells (and of the subset).  rndgw = as many random non-GT tokens "
          "outside row 0 as only_gall_top adds (|row 0 minus GT|); bimgrnd = as many image-border tokens outside "
          "row 0 (b_img first, then other border cells, border distractors last).  Subsets: 'rndgw not short' = "
          "rndgw lines with n_added >= n_match; 'clean' = bimgrnd lines with n_added >= n_match and n_border_d == 0 "
          "(no distractor cell among the placebo tokens).  topblank keeps the same tokens as top with the row-0 "
          "embeddings outside the GT box replaced by the image mean, so top − topblank = the content of row 0.  "
          "fixed/broken = B wrong → A right / B right → A wrong.", ""]
    cols = ["contrast", "policy", "subset", "n", "Acc A", "Acc B", "Δ A − B [95% CI]", "fixed/broken",
            "|dy| B → A", "|dx| B → A"]
    L += header(cols)
    subs = {k: q1_subset(cx, k) for k in ("matched", "clean")}
    for pol in POLS:
        for a, b, sub in Q1_CONTRASTS:
            A, B = O[(a, pol)], O[(b, pol)]
            lab = f"{a} − {b}"
            ids = None if sub == "all" else subs[sub]
            if sub != "all" and ids is None:
                p, why = None, f"{NA} (no set file {fname('rndgw' if sub == 'matched' else 'bimgrnd')})"
            else:
                p = pair(A, B, ids)
                why = missing(a=(given_tag(fname(a), pol), A), b=(given_tag(fname(b), pol), B))
            res[(a, b, sub, pol)] = p
            rows.append(crow("Q1", "Q1b", lab, p, policy=pol, subset=sub, a_tag=given_tag(fname(a), pol),
                             b_tag=given_tag(fname(b), pol), ratio=R9))
            if p is None:
                L.append(na_line([lab, pol, SUBSET_TXT[sub]], why, len(cols)))
                continue
            L.append(md_row([lab, pol, SUBSET_TXT[sub], p["n"], f3(p["acc_a"]), f3(p["acc_b"]), dci(p),
                             f"{p['fixed']}/{p['broken']}", two(p["ady_b"], p["ady_a"]),
                             two(p["adx_b"], p["adx_a"])]))
    L.append("")
    txt, bullet = q1_text(res)
    L += [txt, ""]
    return L, bullet


def q1_text(res) -> Tuple[str, str]:
    g = lambda a, b="only_gall", sub="all", pol="gather": res.get((a, b, sub, pol))
    top = g("top")
    if top is None:
        s = ("Not available yet: the gather cells of only_gall and only_gall_top are needed to measure the row-0 "
             "effect.")
        return s, "Q1 (row 0: how many tokens, position or content): " + s
    parts = [f"{lab} {cs(g(x))}" for x, lab in (("tok0", "token 0 alone"), ("corners", "the two corners"),
                                                  ("topmid", "row 0 without corners"))]
    small = None
    for x in ("tok0", "corners", "topmid"):
        p = g(x)
        if p and ok(p["d"][1]) and p["d"][1] > 0:
            small = (x, p)
            break
    if small:
        tail = (f"so the smallest named part with a CI above 0 is {small[0]} (point estimate "
                f"{pct(small[1]['d'][0] / top['d'][0]) if top['d'][0] > 0 else '—'} of the row-0 gain)")
    elif any(g(x) for x in ("tok0", "corners", "topmid")):
        tail = "so no part of row 0 smaller than the whole row has a CI above 0"
    else:
        tail = "so the size of the needed part is not measurable yet"
    s1 = (f"Under gather, adding all of row 0 to the target changes Acc by {cs(top)} vs only_gall; "
          + ", ".join(parts) + f"; {tail}.")
    tb = g("top", "topblank")
    rg, rg_sub = (g("top", "rndgw", "matched"), "rndgw-not-short rows") if g("top", "rndgw", "matched") else         (g("top", "rndgw"), "all samples")
    bm, bm_sub = (g("top", "bimgrnd", "clean"), "clean rows") if g("top", "bimgrnd", "clean") else         (g("top", "bimgrnd"), "all samples")
    gain = bool(ok(top["d"][1]) and top["d"][1] > 0)           # the row-0 gain itself is established
    if tb:
        if not gain:
            why = ("not resolved: the row-0 gain itself (top − only_gall) does not have a CI above 0, so position "
                   "vs content cannot be read from it")
        elif tb["d"][1] > 0:
            why = "the row-0 content matters beyond its positions"
        elif tb["d"][2] < 0:
            why = "the blanked row does better than the real one"
        else:
            why = ("no evidence that the row-0 content matters beyond its positions (the blanked copy is not "
                   "measurably worse; this does not show the content is irrelevant)")
        s2 = f"Row 0 vs its blanked copy gives top − topblank = {cs(tb)}: {why}"
    else:
        s2 = "top − topblank is not available yet"
    s2 += (f"; against as many random non-GT tokens top − rndgw = {cs(rg)}" +
           (f" ({rg_sub})" if rg else "") + f", against as many other border tokens top − bimgrnd = {cs(bm)}" +
           (f" ({bm_sub})" if bm else "") + ".")
    rt, rtb = g("top", pol="reindex"), g("top", "topblank", pol="reindex")
    s3 = (f"Under reindex row 0 gives {cs(rt)} and top − topblank = {cs(rtb)}; under gather the mean |dy| / |dx| "
          f"vs the baseline prediction go from {fmt2(top['ady_b'])} / {fmt2(top['adx_b'])} (only_gall) to "
          f"{fmt2(top['ady_a'])} / {fmt2(top['adx_a'])} (top) token cells.")
    verdict = ("not resolved" if not tb or not gain else "content" if tb["d"][1] > 0 else
               "position (no evidence for content)" if sig(tb["d"]) == "CI includes 0" else
               "blanked row better")
    bullet = (f"Q1 (row 0: how many tokens, position or content): row 0 adds {dci(top)} under gather; "
              f"smallest part with a CI above 0 = "
              f"{small[0] if small else 'none below the full row' if any(g(x) for x in ('tok0', 'corners', 'topmid')) else 'not available'}; "
              f"top − topblank {dci(tb)} → {verdict}.")
    return " ".join([s1, s2, s3]), bullet


# ----------------------------------------------------------------------------- Q2

def q2_clean(cx: Ctx) -> Optional[set]:
    """Samples where near deletes no row-0 token and far deletes all gw tokens of row 0 (None without the files)."""
    _, ln = cx.set_lines("loro_before_near")
    _, lf = cx.set_lines("loro_before_far")
    if not ln or not lf:
        return None
    out = set()
    for b in set(ln) & set(lf):
        if b not in cx.grid:
            continue
        gw = cx.grid[b][1]
        if ln[b].get("n_row0_deleted") == 0 and lf[b].get("n_row0_deleted") == gw:
            out.add(b)
    return out


def q2_counts(cx: Ctx) -> str:
    mn, ln = cx.set_lines("loro_before_near")
    mf, lf = cx.set_lines("loro_before_far")
    if not ln or not lf:
        return "Set files loro_before_near / loro_before_far not found: row-0 bookkeeping not available."
    ids = sorted(b for b in set(ln) & set(lf) if b in cx.grid)
    n = len(ids)
    far_any = sum(1 for b in ids if (lf[b].get("n_row0_deleted") or 0) > 0)
    far_all = sum(1 for b in ids if lf[b].get("n_row0_deleted") == cx.grid[b][1])
    near_any = sum(1 for b in ids if (ln[b].get("n_row0_deleted") or 0) > 0)
    meta = mf or mn or {}
    extra = []
    if meta.get("row0_mixed") is not None:
        extra.append(f"_meta row0_mixed = {meta['row0_mixed']}")
    if (meta.get("skipped") or {}).get("before_lt_gw") is not None:
        extra.append(f"skipped (|before| < gw) = {meta['skipped']['before_lt_gw']}")
    return (f"Row-0 bookkeeping over the {n} population samples with both near / far lines: far deletes at least one "
            f"row-0 token in {frac_txt(far_any, n)} and the whole row 0 in {frac_txt(far_all, n)}; near deletes a "
            f"row-0 token in {frac_txt(near_any, n)}" + (f" ({'; '.join(extra)})" if extra else "") + ".")


def sec_q2(cx: Ctx, rows: List[dict]) -> Tuple[List[str], str]:
    L = ["## Q2. Is the cost of deleting the preceding tokens about the image start or about nearby context?", "",
         "Ratio 1 (retain1), encoder stage, gather.  before = every image token before the first GT token in raster "
         "order.  keep0 / keeptok0 = delete them except row 0 / token 0; blank_before = keep them, embeddings "
         "replaced by the image mean; ctrl_before / ctrl_after = as many random non-GT tokens as |before| / |after| "
         "(nested draws); near / far = k = min(floor(|before|/2), 3 gw) before tokens, the last k (rows next to the "
         "target) vs the first k (top of the image).  dy = mean signed centre shift vs the baseline prediction (< 0 "
         "= up), |dx| = mean absolute horizontal shift.", "", "### Q2a. Each set vs the uncompressed baseline", ""]
    cols = ["set", "n", "kept", "Acc none", "Acc set", "ΔAcc vs none [95% CI]", "fixed/broken", "dy", "|dx|"]
    L += header(cols)
    O = {s: cx.outcome(given_tag(s, "gather"), 1.0) for s in Q2_SETS}
    res: Dict[tuple, Optional[dict]] = {}
    for s in Q2_SETS:
        p = pair(O[s], cx.base)
        res[(s, "none", "all")] = p
        rows.append(crow("Q2", "Q2a", f"{s} − none", p, policy="gather", a_tag=given_tag(s, "gather"),
                         b_tag="none", ratio=1.0))
        if p is None:
            L.append(na_line([s], missing(a=(given_tag(s, "gather"), O[s])), len(cols)))
            continue
        L.append(md_row([s, p["n"], f3(p["kept_a"]), f3(p["acc_b"]), f3(p["acc_a"]), dci(p),
                         f"{p['fixed']}/{p['broken']}", f"{p['dy_a']:+.2f}" if math.isfinite(p["dy_a"]) else "—",
                         f"{p['adx_a']:.2f}" if math.isfinite(p["adx_a"]) else "—"]))
    clean = q2_clean(cx)
    L += ["", "### Q2b. Contrasts", "",
          "A − B paired on the samples of both cells.  'clean' = samples where near deletes no row-0 token and far "
          "deletes the whole row 0 (n_row0_deleted of the set files), so near − far there compares deleting the "
          "rows next to the target with deleting the image start at equal count.  fixed/broken = B wrong → A right / "
          "B right → A wrong.", ""]
    cols = ["contrast", "subset", "n", "Acc A", "Acc B", "Δ A − B [95% CI]", "fixed/broken", "dy B → A",
            "|dx| B → A"]
    L += header(cols)
    for a, b, sub in Q2_CONTRASTS:
        lab = f"{short(a)} − {short(b)}"
        if sub == "clean" and clean is None:
            p, why = None, f"{NA} (no near / far set files)"
        else:
            p = pair(O[a], O[b], clean if sub == "clean" else None)
            why = missing(a=(given_tag(a, "gather"), O[a]), b=(given_tag(b, "gather"), O[b]))
        res[(a, b, sub)] = p
        rows.append(crow("Q2", "Q2b", lab, p, policy="gather", subset=sub, a_tag=given_tag(a, "gather"),
                         b_tag=given_tag(b, "gather"), ratio=1.0))
        if p is None:
            L.append(na_line([lab, sub], why, len(cols)))
            continue
        L.append(md_row([lab, sub, p["n"], f3(p["acc_a"]), f3(p["acc_b"]), dci(p), f"{p['fixed']}/{p['broken']}",
                         two(p["dy_b"], p["dy_a"], signed=True), two(p["adx_b"], p["adx_a"])]))
    L += ["", q2_counts(cx), ""]
    txt, bullet = q2_text(cx, O, res)
    L += [txt, ""]
    return L, bullet


def recovered(cx: Ctx, O: dict, x: str) -> Optional[dict]:
    """Share of loro_before's cost (none − before) that x wins back, all three on the samples common to none, before
    and x: gain = Acc x − Acc before, cost = Acc none − Acc before, frac = gain / cost (None without a common sample)."""
    A, B = O.get(x), O.get("loro_before")
    if not A or not B or not cx.base:
        return None
    ids = sorted(set(A) & set(B) & set(cx.base))
    if not ids:
        return None
    a, b, z = (float(np.mean([D[i]["right"] for i in ids])) for D in (A, B, cx.base))
    return dict(n=len(ids), gain=a - b, cost=z - b, frac=(a - b) / (z - b) if abs(z - b) > 1e-12 else float("nan"))


def q2_text(cx: Ctx, O: dict, res) -> Tuple[str, str]:
    bb, bc = res.get(("loro_before", "none", "all")), res.get(("loro_before", "ctrl_before", "all"))
    k0, kt = res.get(("loro_before_keep0", "loro_before", "all")), res.get(("loro_before_keeptok0", "loro_before",
                                                                             "all"))
    bl = res.get(("blank_before", "loro_before", "all"))
    nf = res.get(("loro_before_near", "loro_before_far", "clean")) or res.get(("loro_before_near",
                                                                               "loro_before_far", "all"))
    nf_all = res.get(("loro_before_near", "loro_before_far", "all"))
    af = res.get(("loro_after", "ctrl_after", "all"))
    if bb is None:
        s = "Not available yet: given-loro_before_kpid (and the baseline) are needed."
        return s, "Q2 (image start vs nearby context): " + s
    s1 = (f"Deleting the before tokens costs {cs(bb)} vs the baseline and {cs(bc)} vs as many random non-GT "
          f"tokens.")
    R0, RT, RB = (recovered(cx, O, x) for x in ("loro_before_keep0", "loro_before_keeptok0", "blank_before"))
    r0 = R0["frac"] if R0 else float("nan")

    def rec(p, R):
        if not p:
            return ""
        s = f" (n = {p['n']})"
        if R and ok(R["frac"]) and math.isfinite(R["frac"]):
            s += (f", i.e. {pct(R['frac'])} of the cost on the n = {R['n']} samples of none, before and this set "
                  f"(gain {R['gain']:+.3f} / cost {R['cost']:+.3f})")
        return s
    s2 = (f"Keeping row 0 wins back {cs(k0)}{rec(k0, R0)}, token 0 alone {cs(kt)}{rec(kt, RT)}, and blanking "
          f"instead of deleting {cs(bl)}{rec(bl, RB)}.")
    which = "clean subset" if res.get(("loro_before_near", "loro_before_far", "clean")) else "all samples"
    start = bool(k0 and k0["d"][1] > 0 and ok(r0) and r0 >= 0.5) or bool(nf and nf["d"][1] > 0)
    near = bool(nf and nf["d"][2] < 0)
    verdict = ("both the image start and nearby context" if start and near else
               "mainly the image start" if start else "mainly nearby context" if near else
               "not resolved by the available cells")
    s3 = (f"At equal count near − far = {cs(nf)} on the {which} (> 0 = deleting the image start costs more)" +
          (f" and {ci(nf_all['d'])} on all samples" if nf_all and nf is not nf_all else "") +
          f", after − ctrl_after = {cs(af)}; reading: {verdict}.")
    bullet = (f"Q2 (image start vs nearby context): {verdict}; before costs {dci(bb)} vs none, keeping row 0 wins back "
              f"{dci(k0)}, near − far {dci(nf)} ({which}).")
    return " ".join([s1, s2, s3]), bullet


# ----------------------------------------------------------------------------- Q3

def anc_tag(m: str, rl: str) -> str:
    return f"{PIPE[m]}given-anc_base_{m}_{rl}_kpid"


def same_pipe_base(cx: Ctx, m: str, rl: str):
    """-> (outcome dict or None, kind, description, exact) of the same-pipeline base of method m at ratio rl.
    exact = the base is entirely in the repair's own pipeline: anc_base, or an encoder-stage method (PIPE[m] == '',
    where given-K reproduces the official cell); False = 'rep_base + official' / 'official only' of a late<k>- method,
    whose official part is a different pipeline."""
    r = REP_R[rl]
    t = anc_tag(m, rl)
    A = cx.outcome(t, r)
    if A:
        return A, "anc_base", t, True
    RB = cx.outcome(rep_tag("base", m, rl), r)
    OF = cx.outcome(f"{m}_kpid", r, "official")
    exact = PIPE[m] == ""
    if not OF:
        return None, "—", f"{m}_kpid (official) missing", exact
    if not RB:
        return dict(OF), "official only (rep_base missing)", f"{m}_kpid", exact
    comp = dict(OF)
    comp.update(RB)
    return comp, "rep_base + official", f"{rep_tag('base', m, rl)} on {len(RB)} samples + {m}_kpid elsewhere", exact


def fates_txt(c: Counter) -> str:
    return ", ".join(f"{k} {v}" for k, v in c.most_common()) or "—"


def rate_txt(k: int, n: int, t) -> str:
    return f"{k}/{n} = {pct(t[0])} [{pct(t[1])}, {pct(t[2])}]" if n else "—"


def sec_q3(cx: Ctx, rows: List[dict]) -> Tuple[List[str], str]:
    L = ["## Q3. Do repairs beat a placebo, and what do they break?", "",
         "Gather, in each method's official pipeline (PIPE: divprune encoder stage, fastv late2-, ivcprune late16-), "
         "ratios 2/9 and 1/9.  rep_addedge swaps every missing g_edge token into the official set (removing as many "
         "kept bg → b_img → a_col → a_row tokens) on the official-broken samples (baseline right, official wrong); "
         "rep_rndswap removes the same tokens and adds as many random unkept non-GT tokens (swaps = mean n_added_edge "
         "/ n_added of the rndswap lines).  Every row is paired on the samples of all its cells.", "",
         "### Q3a. rep_addedge vs the placebo rep_rndswap (same broken samples)", ""]
    cols = ["method", "ratio", "n", "swaps edge / rnd", "Acc rep_base", "Acc addedge", "Acc rndswap",
            "Δ addedge − base", "Δ rndswap − base", "Δ addedge − rndswap [95% CI]", "fixed/broken (rndswap → addedge)"]
    L += header(cols)
    resa, resb = {}, {}
    for m in METHODS:
        for rl, r in REP_R.items():
            E, Z, RB = (cx.outcome(rep_tag(k, m, rl), r) for k in ("addedge", "rndswap", "base"))
            ids = None
            if E and Z and RB:
                ids = set(E) & set(Z) & set(RB)
            p = pair(E, Z, ids)
            pe = pair(E, RB, p["ids"]) if p and RB else None
            pz = pair(Z, RB, p["ids"]) if p and RB else None
            resa[(m, rl)] = (p, pe, pz)
            nm = f"rep_rndswap_{m}_{rl}"
            se = line_mean(cx, nm, "n_added_edge", p["ids"]) if p else float("nan")
            sz = line_mean(cx, nm, "n_added", p["ids"]) if p else float("nan")
            rows.append(crow("Q3", "Q3a", f"rep_addedge − rep_rndswap {m} {rl}", p, policy="gather", method=m,
                             ratio=r, a_tag=rep_tag("addedge", m, rl), b_tag=rep_tag("rndswap", m, rl),
                             acc_rep_base=pe["acc_b"] if pe else "", d_addedge_base=pe["d"][0] if pe else "",
                             d_addedge_base_lo=pe["d"][1] if pe else "", d_addedge_base_hi=pe["d"][2] if pe else "",
                             d_rndswap_base=pz["d"][0] if pz else "", d_rndswap_base_lo=pz["d"][1] if pz else "",
                             d_rndswap_base_hi=pz["d"][2] if pz else "", swaps_edge=se, swaps_rnd=sz))
            if p is None:
                L.append(na_line([m, RL[rl]], missing(a=(rep_tag("addedge", m, rl), E),
                                                      b=(rep_tag("rndswap", m, rl), Z)), len(cols)))
                continue
            sw = (f"{se:.1f} / {sz:.1f}" if math.isfinite(se) and math.isfinite(sz) else "—")
            L.append(md_row([m, RL[rl], p["n"], sw, f3(pe["acc_b"]) if pe else NA, f3(p["acc_a"]), f3(p["acc_b"]),
                             dci(pe) if pe else NA, dci(pz) if pz else NA, dci(p), f"{p['fixed']}/{p['broken']}"]))
    L += ["", "### Q3b. rep_addedge_all / rep_addg_all vs the same-pipeline base (all samples)", "",
          "The construction of rep_addedge / rep_addg applied to EVERY population sample with an official set.  Base "
          "(column 'base'): anc_base = <pipe>given-anc_base_<m>_<r>_kpid (the official set K through the same "
          "pipeline; exists for the NEEDS_BASE methods at 1/9) when present; otherwise 'rep_base + official' = "
          "rep_base on the official-broken samples it covers and the official cell <m>_kpid on all others -- exact "
          "for divprune (given-K reproduces the official cell), a pipeline mix for fastv / ivcprune (marked *), "
          "whose official runs differ from late<k>-given (no early-KV gather).  In the * rows rep_base corrects only "
          "the official-broken samples (baseline right, official wrong); on every other sample the base is the "
          "official cell, so (i) official right but same pipeline wrong counts as base right and, when the repair "
          "is wrong there too, as broken (broken rate biased up), (ii) baseline and official wrong but same "
          "pipeline right counts as base wrong and, when the repair is right, as fixed (fixed rate biased up), and "
          "(iii) net ΔAcc is off by (share of those samples) x [Acc(same-pipeline base) − Acc(official) on them]: "
          "(i) pushes it down, (ii) up, so it overstates the repair when the same-pipeline base is more accurate "
          "than the official cell there and understates it when less (Q3c measures this gap where an anc_base cell "
          "exists).  The '* pure' rows compare the "
          "repair with rep_base on the official-broken samples only (both arms in the same pipeline; base right = "
          "rep_base right).  'official only' when rep_base is missing.  broken = base right → repair wrong (rate over "
          "base-right), fixed = base wrong → repair right (rate over base-wrong), net = paired ΔAcc; rate CIs = "
          "bootstrap over the samples of the denominator.  'broken → fates' = the repair's failure types on the "
          "broken samples.", ""]
    cols = ["method", "ratio", "repair", "base", "n", "base right", "broken", "base wrong", "fixed",
            "net ΔAcc [95% CI]", "broken → fates"]
    L += header(cols)
    gaps = {}
    for m in METHODS:
        for rl, r in REP_R.items():
            B, kind, desc, exact = same_pipe_base(cx, m, rl)
            RB = cx.outcome(rep_tag("base", m, rl), r)
            shown = kind + ("" if exact or kind == "—" else "*")
            for k in REP_ALL:
                A = cx.outcome(rep_tag(k, m, rl), r)
                p = pair(A, B)
                resb[(m, rl, k)] = (p, kind, exact)
                rows.append(crow("Q3", "Q3b", f"rep_{k} − base {m} {rl}", p, policy="gather", method=m, ratio=r,
                                 a_tag=rep_tag(k, m, rl), b_tag=desc, base_kind=kind, base_exact=int(exact),
                                 broken_fates=fates_txt(p["broken_fates"]) if p else ""))
                if p is None:
                    what = missing(a=(rep_tag(k, m, rl), A)) if A is None else f"{NA} (base: {desc})"
                    L.append(na_line([m, RL[rl], k, shown], what, len(cols)))
                else:
                    L.append(md_row([m, RL[rl], k, shown, p["n"], p["n_b_right"],
                                     rate_txt(p["broken"], p["n_b_right"], p["broken_rate"]), p["n_b_wrong"],
                                     rate_txt(p["fixed"], p["n_b_wrong"], p["fixed_rate"]), dci(p),
                                     fates_txt(p["broken_fates"])]))
                if exact or kind == "—":
                    continue
                pp = pair(A, RB)                           # pure same pipeline: official-broken samples only
                resb[(m, rl, k, "pure")] = pp
                rows.append(crow("Q3", "Q3b", f"rep_{k} − rep_base {m} {rl}", pp, policy="gather", method=m,
                                 ratio=r, a_tag=rep_tag(k, m, rl), b_tag=rep_tag("base", m, rl),
                                 base_kind="rep_base (official-broken samples)", base_exact=1,
                                 broken_fates=fates_txt(pp["broken_fates"]) if pp else ""))
                if pp is None:
                    L.append(na_line([m, RL[rl], k, "* pure: rep_base"],
                                     missing(a=(rep_tag(k, m, rl), A), b=(rep_tag("base", m, rl), RB)), len(cols)))
                else:
                    L.append(md_row([m, RL[rl], k, "* pure: rep_base", pp["n"], pp["n_b_right"],
                                     rate_txt(pp["broken"], pp["n_b_right"], pp["broken_rate"]), pp["n_b_wrong"],
                                     rate_txt(pp["fixed"], pp["n_b_wrong"], pp["fixed_rate"]), dci(pp),
                                     fates_txt(pp["broken_fates"])]))
    L += ["", "### Q3c. Pipeline gap of the official cell: anc_base − official", "",
          "For the late<k>- methods, Acc of the same-pipeline base (anc_base) minus Acc of the official cell <m>_kpid, "
          "paired on the samples outside rep_base's (where 'rep_base + official' uses the official cell).  Times the "
          "share of those samples it is the bias of the net ΔAcc of a * row (> 0 = the * rows overstate the repair, "
          "< 0 = understate it).  It can be measured only where an anc_base cell exists (1/9 of the NEEDS_BASE "
          "methods), and there the * rows are not used; at 2/9 it indicates the likely direction only.", ""]
    gcols = ["method", "ratio", "n", "Acc anc_base", "Acc official", "Δ anc_base − official [95% CI]",
             "fixed/broken (official → anc_base)"]
    L += header(gcols)
    for m in METHODS:
        if PIPE[m] == "":
            continue
        for rl, r in REP_R.items():
            AB, OF = cx.outcome(anc_tag(m, rl), r), cx.outcome(f"{m}_kpid", r, "official")
            RB = cx.outcome(rep_tag("base", m, rl), r)
            ids = (set(AB) - set(RB or {})) if AB else None
            pg = pair(AB, OF, ids)
            gaps[(m, rl)] = pg
            rows.append(crow("Q3", "Q3c", f"anc_base − official {m} {rl}", pg, policy="gather", method=m, ratio=r,
                             a_tag=anc_tag(m, rl), b_tag=f"{m}_kpid"))
            if pg is None:
                L.append(na_line([m, RL[rl]], missing(a=(anc_tag(m, rl), AB), b=(f"{m}_kpid", OF)), len(gcols)))
                continue
            L.append(md_row([m, RL[rl], pg["n"], f3(pg["acc_a"]), f3(pg["acc_b"]), dci(pg),
                             f"{pg['fixed']}/{pg['broken']}"]))
    L.append("")
    txt, bullet = q3_text(resa, resb, gaps)
    L += [txt, ""]
    return L, bullet


def q3_text(resa, resb, gaps=None) -> Tuple[str, str]:
    cells = [(m, rl, v[0], v[2]) for (m, rl), v in resa.items() if v[0]]
    if cells:
        above = [f"{m} {RL[rl]} {dci(p)}" for m, rl, p, _ in cells if p["d"][1] > 0]
        below = [f"{m} {RL[rl]} {dci(p)}" for m, rl, p, _ in cells if p["d"][2] < 0]
        s1 = (f"rep_addedge beats the count-matched random swap (CI of addedge − rndswap above 0) in {len(above)} of "
              f"{len(cells)} available cells" + (f" ({'; '.join(above)})" if above else "") +
              (f", and falls below it in {'; '.join(below)}" if below else "") + ".")
        plc = [(m, rl, z) for m, rl, _, z in cells if z]
        if plc:
            hurt = [f"{m} {RL[rl]}" for m, rl, z in plc if z["d"][2] < 0]
            helped = [f"{m} {RL[rl]}" for m, rl, z in plc if z["d"][1] > 0]
            s1 = s1[:-1] + (f"; the placebo itself vs rep_base has a CI above 0 in {', '.join(helped) or 'no cell'} "
                            f"and below 0 in {', '.join(hurt) or 'no cell'}.")
    else:
        above = []
        s1 = "No rep_addedge / rep_rndswap pair is available yet."
    allc = [(*key, *v) for key, v in resb.items() if len(key) == 3 and v[0]]

    def grp(sel):
        br = [p["broken_rate"][0] for _, _, _, p, _, _ in sel if p["n_b_right"]]
        fx = [p["fixed_rate"][0] for _, _, _, p, _, _ in sel if p["n_b_wrong"]]
        rg = lambda v: f"{pct(min(v))}–{pct(max(v))}" if v else "—"
        return dict(n=len(sel), br=rg(br), fx=rg(fx), ok=bool(br and fx),
                    neg=[f"{k} {m} {RL[rl]}" for m, rl, k, p, _, _ in sel if p["d"][2] < 0],
                    pos=[f"{k} {m} {RL[rl]}" for m, rl, k, p, _, _ in sel if p["d"][1] > 0])
    groups = (("same-pipeline base", grp([c for c in allc if c[5]])),
              ("pipeline-mix base* (fastv / ivcprune without anc_base; biased, see Q3b)",
               grp([c for c in allc if not c[5]])))
    if allc:
        s2 = "On all samples, " + "; ".join(
            f"with a {lab} ({G['n']} repair x method x ratio cells) the repairs break {G['br']} of the base-right "
            f"samples and fix {G['fx']} of the base-wrong ones, net ΔAcc CI above 0 in "
            f"{', '.join(G['pos']) or 'no cell'} and below 0 in {', '.join(G['neg']) or 'no cell'}"
            for lab, G in groups if G["n"]) + "."
        kinds = Counter(kind for *_, kind, _ in allc)
        s3 = "Base used: " + ", ".join(f"{k} ({v} cells)" for k, v in kinds.items())
        if groups[1][1]["n"]:
            pure = [f"{key[2]} {key[0]} {RL[key[1]]} {dci(p)}" for key, p in resb.items() if len(key) == 4 and p]
            gl = [f"{m} {RL[rl]} {dci(p)}" for (m, rl), p in (gaps or {}).items() if p]
            s3 += ("; the * cells mix pipelines, so their broken and fixed counts both carry the pipeline difference "
                   "and their net ΔAcc is shifted by the anc_base − official gap on the samples outside rep_base "
                   f"(Q3c: {'; '.join(gl) or 'not available'}); on the official-broken samples alone, where both arms "
                   f"share the pipeline, net = {'; '.join(pure) or 'not available'}")
        s3 += "."
    else:
        s2, s3 = "No rep_addedge_all / rep_addg_all cell is available yet.", ""
    if any(G["ok"] for _, G in groups):
        tail = "; ".join(f"{lab.split(' (')[0]}: break {G['br']} of base-right, fix {G['fx']} of base-wrong, net "
                         f"CI < 0 in {len(G['neg'])}/{G['n']} cells" for lab, G in groups if G["ok"]) + "."
    else:
        tail = "break rates not available yet."
    bullet = (f"Q3 (repairs vs placebo, break rates): addedge beats rndswap in {len(above)}/{len(cells)} cells; "
              f"on all samples, {tail}")
    return " ".join(x for x in (s1, s2, s3) if x), bullet


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="official root (baseline + official method cells)")
    ap.add_argument("--roles-preds", required=True, help="intervention root (<pipe>given-* tags)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets", default=None, help="directory of the set files (scripts/make_role_sets.py)")
    ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    roles = a.roles_preds if Path(a.roles_preds).exists() else None
    cx = Ctx(a.preds, roles, a.split, a.model, a.sets)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    b1, s1 = sec_q1(cx, rows)
    b2, s2 = sec_q2(cx, rows)
    b3, s3 = sec_q3(cx, rows)
    n_av = sum(r["available"] for r in rows)
    L = [f"# P8 mechanism dissections: row 0, preceding tokens, repair placebos -- {a.model}", "",
         f"Population: {len(cx.pop)} single-image single-box samples with a baseline ({len(cx.base_right)} right; "
         f"{cx.skipped} skipped for a grid mismatch).  Comparisons available: {n_av} of {len(rows)}; missing cells "
         f"are marked '{NA}' (jobs may still be running).  Roots: official {a.preds}, interventions {a.roles_preds}; "
         f"sets {a.sets or '—'}.", "",
         "Every comparison A − B is paired on the samples both cells (and the subset) have; Δ = paired difference "
         "with a bootstrap 95% CI over samples (1000 resamples, seed 0, sorted bench_id order); fixed = B wrong → A "
         "right, broken = B right → A wrong; Acc = Acc@0.5.", "", "## Answer summary", "",
         f"- {s1}", f"- {s2}", f"- {s3}", ""]
    md = out / f"p8_{a.model}.md"
    md.write_text("\n".join(L + b1 + b2 + b3), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"p8_cells_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    print(f"[p8] {n_av}/{len(rows)} comparisons available -> {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
