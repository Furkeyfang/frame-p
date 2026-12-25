"""Summary of the role-intervention runs P2-P4.

python -m analysis.intervention_summary --preds $E/preds/v2 --roles-preds $E/preds/v2_roles --split $E/data/v2_dev.jsonl \
    --model qwen2.5-vl-7b --sets $E/sets --out $E/reports/roles_official

Two prediction roots: --preds holds the baseline (tag none, retain 1) and the official method cells (<m>, <m>_kpid);
--roles-preds holds the given-set runs: given-<set> (reindex), given-<set>_kpid (gather), late<k>-given-<set>[_kpid]
(tokens dropped at LLM layer k).  Set families and names: scripts/make_role_sets.py.  --sets (optional) is the
directory of the set files; their per-line bookkeeping (n_added, n_removed, n_swapped, over_budget, ...) enters the
repair / keep-only / reallocation tables.

Population: single-image single-box samples with an error-free baseline whose token grid matches
n_visual_tokens_full.  Rows with an error are left out of a cell (counted, not scored as IoU 0: an intervention run
that failed is no measurement).  right = fate 'right' (IoU >= 0.5, analysis.token_anatomy.fate); base-right =
right without compression.  Every comparison is paired: both numbers are over the SAME samples (the intersection of
the cells involved), and the difference has a paired bootstrap 95% CI over samples (1000 resamples, seed 0).
Geometry (dy_c, dx_c, dlog_h, dlog_w; token-cell units, dy_c > 0 = box moved down) is relative to the baseline
prediction of the same sample (analysis.role_anatomy.geometry).  A cell that is not there yet is reported as
"not available" (the script is meant to run while the jobs are still writing files).

Sections: A LORO vs control (+ GT-size terciles, role ranking), B scaffold vs content (blank vs delete), C repair,
D transplant (selection x layer x policy sum of squares, early-KV effect), E keep-only, progressive deletion,
reallocation.  Outputs <out>/intervention_<model>.md and <out>/intervention_cells_<model>.csv (one row per set x
policy [x layer], available or not).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from analysis.aggregate import bootstrap_ci, load_preds
from analysis.role_anatomy import _box, geometry, nmean
from analysis.token_anatomy import fate, token_grid
from analysis.token_roles import ROLES, role_map
from eval.schema import load_samples
from scripts.make_role_sets import CTRL, LORO, METHODS, ONLY, PIPE, PROG, REP_R, SHORT, TRANSPLANT_LAYERS

POLS = ("gather", "reindex")
FATES = ("distractor", "wrong_location", "imprecise", "collapse")
REPAIRS = ("addg", "addedge", "deld")
NA = "not available"
OFFICIAL_LAYER = {m: (int(PIPE[m][4:-1]) if PIPE[m] else 0) for m in METHODS}     # late16- -> 16, '' -> 0
CSV_KEYS = ["section", "set", "family", "policy", "layer", "ratio", "tag", "available", "n_cell", "n_error",
            "partner", "partner_tag", "n", "acc", "miou", "acc_partner", "miou_partner", "d_acc", "d_acc_lo",
            "d_acc_hi", "d_miou", "d_miou_lo", "d_miou_hi", "acc_base", "miou_base", "d_acc_base", "d_acc_base_lo",
            "d_acc_base_hi"]


# ----------------------------------------------------------------------------- helpers

def find_ratio(by_r: Dict[float, dict], r: float) -> Optional[dict]:
    for k, v in (by_r or {}).items():
        if abs(k - r) < 1e-4:
            return v
    return None


def kp(pol: str) -> str:
    return "_kpid" if pol == "gather" else ""


def given_tag(name: str, pol: str, layer: int = 0) -> str:
    return ("" if layer == 0 else f"late{layer}-") + f"given-{name}" + kp(pol)


def f3(v) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.3f}"


def fs(v) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.3f}"


def ci(d, lo, hi) -> str:
    return "—" if d is None or not math.isfinite(d) else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def na_row(cells: Sequence[str], ncols: int, what: str = NA) -> str:
    cells = list(cells) + [what]
    return "| " + " | ".join(cells + [""] * (ncols - len(cells))) + " |"


def header(cols: Sequence[str]) -> List[str]:
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def paired(A: Optional[dict], B: Optional[dict], ids=None) -> Optional[dict]:
    """A, B: {bench_id: outcome}.  Paired Acc / mIoU difference A - B over the common samples (restricted to ids)."""
    if not A or not B:
        return None
    c = set(A) & set(B)
    if ids is not None:
        c &= set(ids)
    c = sorted(c)
    if not c:
        return None
    a, b = np.array([A[x]["right"] for x in c]), np.array([B[x]["right"] for x in c])
    ai, bi = np.array([A[x]["iou"] for x in c]), np.array([B[x]["iou"] for x in c])
    lo, hi = bootstrap_ci(a - b, c, n_boot=1000, seed=0)
    lo2, hi2 = bootstrap_ci(ai - bi, c, n_boot=1000, seed=0)
    return dict(n=len(c), acc_a=float(a.mean()), acc_b=float(b.mean()), miou_a=float(ai.mean()),
                miou_b=float(bi.mean()), d_acc=float((a - b).mean()), d_acc_lo=lo, d_acc_hi=hi,
                d_miou=float((ai - bi).mean()), d_miou_lo=lo2, d_miou_hi=hi2, ids=c)


def rate_ci(x: Sequence[float], ids: Sequence[str]):
    """mean of a 0/1 (or real) vector with a bootstrap 95% CI over samples."""
    x = np.asarray(x, dtype=float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    lo, hi = bootstrap_ci(x, list(ids), n_boot=1000, seed=0)
    return float(x.mean()), lo, hi


def mean_of(O: dict, ids, k: str) -> float:
    return nmean([O[b][k] for b in ids]) if ids else float("nan")


def abs_mean_of(O: dict, ids, k: str) -> float:
    return nmean([abs(O[b][k]) for b in ids]) if ids else float("nan")


# ----------------------------------------------------------------------------- data access

class Ctx:
    """Population, baseline and cached per-cell outcomes of both prediction roots."""

    def __init__(self, preds, roles_preds, split, model: str, sets=None):
        self.model = model
        self.S = {s.bench_id: s for s in load_samples(split)
                  if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
        self.P = load_preds(Path(preds), model)
        self.Q = load_preds(Path(roles_preds), model) if roles_preds else {}
        self.sets = Path(sets) if sets else None
        base = find_ratio(self.P.get("none", {}), 1.0)
        if not base:
            raise SystemExit("baseline (tag none, ratio 1) missing in --preds")
        self.grid, self.base_p, self.gt_frac = {}, {}, {}
        self.skipped = 0
        for b, p in base.items():
            s = self.S.get(b)
            if s is None or p.get("error"):
                continue
            if p.get("visual_grids"):
                g = tuple(int(v) for v in p["visual_grids"][0][1:])
            else:
                try:
                    g = token_grid(s, model)
                except KeyError:
                    g = None
            if g is None or p.get("n_visual_tokens_full") not in (None, g[0] * g[1]):
                self.skipped += 1
                continue
            self.grid[b], self.base_p[b] = g, p
            R = role_map(s, *g)
            self.gt_frac[b] = float(np.isin(R, [ROLES["g_edge"], ROLES["g_core"]]).mean())
        self.pop = sorted(self.base_p)
        self._cache: Dict[tuple, Optional[dict]] = {}
        self.n_err: Dict[tuple, int] = {}
        self.n_cell: Dict[tuple, int] = {}
        self._lines: Dict[str, tuple] = {}
        self.base = self.outcome("none", 1.0, "official")
        self.base_right = {b for b, o in self.base.items() if o["right"]}

    def outcome(self, tag: str, r: float, src: str = "roles") -> Optional[Dict[str, dict]]:
        key = (src, tag, round(r, 5))
        if key in self._cache:
            return self._cache[key]
        root = self.P if src == "official" else self.Q
        pm = find_ratio(root.get(tag, {}), r)
        out, n_err = {}, 0
        for b, p in (pm or {}).items():
            if b not in self.base_p:
                continue
            if p.get("error"):
                n_err += 1
                continue
            s = self.S[b]
            gh, gw = self.grid[b]
            N = gh * gw
            fa, iou = fate(p, s)
            ki = p.get("kept_indices")
            K = np.ones(N, dtype=bool)
            kf, nk = (1.0, float(N)) if tag == "none" else (float("nan"), float("nan"))
            if ki and p.get("n_visual_tokens_full") in (None, N) and max(ki) < N:
                K = np.zeros(N, dtype=bool); K[np.asarray(ki, dtype=int)] = True
                kf, nk = float(K.mean()), float(K.sum())
            g = geometry(_box(p), _box(self.base_p[b]), K.reshape(gh, gw), s, gh, gw)
            out[b] = dict(right=float(fa == "right"), iou=float(iou), fate=fa, kept_frac=kf, n_kept=nk, **g)
        self.n_err[key] = n_err
        self.n_cell[key] = len(out)
        self._cache[key] = out or None
        return self._cache[key]

    def set_lines(self, name: str):
        """-> (_meta or None, {bench_id: line}) of <sets>/<name>.jsonl."""
        if name not in self._lines:
            meta, lines = None, {}
            path = self.sets / f"{name}.jsonl" if self.sets else None
            if path is not None and path.exists():
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        d = json.loads(line)
                        if "_meta" in d:
                            meta = d["_meta"]
                        else:
                            lines[d["bench_id"]] = d
            self._lines[name] = (meta, lines)
        return self._lines[name]

    def line_mean(self, name: str, field: str, ids=None) -> float:
        _, lines = self.set_lines(name)
        v = [float(l[field]) for b, l in lines.items() if field in l and (ids is None or b in ids)]
        return float(np.mean(v)) if v else float("nan")


def csv_row(cx: Ctx, section, name, family, pol, tag, ratio, layer=0, src="roles", partner="", partner_tag="",
            pr: Optional[dict] = None, pb: Optional[dict] = None, **extra) -> dict:
    """pr: paired(set, partner); pb: paired(set, baseline)."""
    key = (src, tag, round(ratio, 5))
    O = cx.outcome(tag, ratio, src)
    d = dict(section=section, set=name, family=family, policy=pol, layer=layer, ratio=ratio, tag=tag,
             available=int(O is not None), n_cell=cx.n_cell.get(key, 0), n_error=cx.n_err.get(key, 0),
             partner=partner, partner_tag=partner_tag)
    if pr:
        d.update(n=pr["n"], acc=pr["acc_a"], miou=pr["miou_a"], acc_partner=pr["acc_b"], miou_partner=pr["miou_b"],
                 **{k: pr[k] for k in ("d_acc", "d_acc_lo", "d_acc_hi", "d_miou", "d_miou_lo", "d_miou_hi")})
    elif O:
        d.update(n=len(O), acc=float(np.mean([o["right"] for o in O.values()])),
                 miou=float(np.mean([o["iou"] for o in O.values()])))
    if pb:
        d.update(acc_base=pb["acc_b"], miou_base=pb["miou_b"], d_acc_base=pb["d_acc"], d_acc_base_lo=pb["d_acc_lo"],
                 d_acc_base_hi=pb["d_acc_hi"])
    d.update(extra)
    return d


# ----------------------------------------------------------------------------- A. LORO

def sec_a(cx: Ctx, out_rows: List[dict]) -> List[str]:
    L = ["## A. Leave-one-role-out (LORO) vs random-bg control", "",
         "Every token of the role deleted, everything else kept (ratio 1).  ctrl_<role> deletes as many tokens at "
         "random from bg (then b_img, a_col, a_row).  Set, control and baseline numbers are over the same samples "
         "(set ∩ ctrl ∩ baseline); Δ = paired difference with a bootstrap 95% CI.  Roles without a control (bimg, "
         "bg, before, after) are compared with the baseline only.", "",
         "### A1. Accuracy", ""]
    c1 = ["role", "policy", "n", "deleted frac", "Acc set", "Acc ctrl", "Acc base", "ΔAcc set−ctrl", "ΔAcc set−base",
          "mIoU set", "mIoU ctrl", "mIoU base", "ΔmIoU set−ctrl"]
    c2 = ["role", "policy", "n", "abs_dy_c", "abs_dx_c", "dy_c", "dlog_h", "dlog_w", "ctrl abs_dy_c",
          "broke (base-right)", *FATES]
    L += header(c1)
    L2 = ["", "### A2. Geometry vs the baseline prediction and fate of the base-right samples that broke", ""] + header(c2)
    res = {}
    for key in LORO:
        for pol in POLS:
            name = f"loro_{key}"
            tag = given_tag(name, pol)
            S_ = cx.outcome(tag, 1.0)
            C_ = cx.outcome(given_tag(f"ctrl_{key}", pol), 1.0) if key in CTRL else None
            if key in CTRL:                                           # the control set's own row (vs baseline)
                ct = given_tag(f"ctrl_{key}", pol)
                pcb = paired(C_, cx.base)
                out_rows.append(csv_row(cx, "A", f"ctrl_{key}", "ctrl", pol, ct, 1.0, partner="baseline",
                                        partner_tag="none", pr=pcb, pb=pcb,
                                        ctrl_short=cx.line_mean(f"ctrl_{key}", "ctrl_short")))
            ids = set(S_ or ()) & set(cx.base) & (set(C_) if C_ else set(S_ or ()))
            if S_ is None or not ids:
                L.append(na_row([key, pol], len(c1)))
                L2.append(na_row([key, pol], len(c2)))
                out_rows.append(csv_row(cx, "A", name, "loro", pol, tag, 1.0))
                continue
            pb = paired(S_, cx.base, ids)
            pc = paired(S_, C_, ids) if C_ else None
            res[(key, pol)] = (pc, pb)
            ids = pb["ids"]
            dfrac = 1 - mean_of(S_, ids, "kept_frac")
            L.append(f"| {key} | {pol} | {pb['n']} | {f3(dfrac)} | {f3(pb['acc_a'])} | "
                     f"{f3(pc['acc_b']) if pc else (NA if key in CTRL else '—')} | {f3(pb['acc_b'])} | "
                     f"{ci(pc['d_acc'], pc['d_acc_lo'], pc['d_acc_hi']) if pc else '—'} | "
                     f"{ci(pb['d_acc'], pb['d_acc_lo'], pb['d_acc_hi'])} | {f3(pb['miou_a'])} | "
                     f"{f3(pc['miou_b']) if pc else '—'} | {f3(pb['miou_b'])} | "
                     f"{ci(pc['d_miou'], pc['d_miou_lo'], pc['d_miou_hi']) if pc else '—'} |")
            broke = [b for b in ids if b in cx.base_right and not S_[b]["right"]]
            fc = Counter(S_[b]["fate"] for b in broke)
            geo = {k: abs_mean_of(S_, ids, k) for k in ("dy_c", "dx_c")}
            L2.append(f"| {key} | {pol} | {pb['n']} | {f3(geo['dy_c'])} | {f3(geo['dx_c'])} | "
                      f"{fs(mean_of(S_, ids, 'dy_c'))} | {fs(mean_of(S_, ids, 'dlog_h'))} | "
                      f"{fs(mean_of(S_, ids, 'dlog_w'))} | {f3(abs_mean_of(C_, ids, 'dy_c')) if C_ else '—'} | "
                      f"{len(broke)} | " + " | ".join(f3(fc[f] / len(broke)) if broke else "—" for f in FATES) + " |")
            extra = dict(deleted_frac=dfrac, abs_dy_c=geo["dy_c"], abs_dx_c=geo["dx_c"], dy_c=mean_of(S_, ids, "dy_c"),
                         dlog_h=mean_of(S_, ids, "dlog_h"), dlog_w=mean_of(S_, ids, "dlog_w"), n_broke=len(broke),
                         **{f"broke_{f}": (fc[f] / len(broke) if broke else float("nan")) for f in FATES})
            out_rows.append(csv_row(cx, "A", name, "loro", pol, tag, 1.0,
                                    partner="ctrl" if pc else "baseline",
                                    partner_tag=given_tag(f"ctrl_{key}", pol) if pc else "none",
                                    pr=pc or pb, pb=pb, **extra))
    L += L2
    # A3: GT-size terciles
    pop = np.array([cx.gt_frac[b] for b in cx.pop])
    edges = np.quantile(pop, [1 / 3, 2 / 3]) if len(pop) else np.array([0.0, 0.0])
    terc = {b: int(np.digitize(cx.gt_frac[b], edges)) for b in cx.pop}
    L += ["", f"### A3. ΔAcc by GT-size tercile (gt_frac = |G| / N; population edges {edges[0]:.3f} / {edges[1]:.3f})",
          "", "Partner = ctrl where it exists, else the baseline; entries Δ [95% CI] (n).", ""]
    L += header(["role", "policy", "partner", "T1 (small)", "T2", "T3 (large)"])
    for key in LORO:
        for pol in POLS:
            if (key, pol) not in res:
                L.append(na_row([key, pol], 6))
                continue
            pc, pb = res[(key, pol)]
            S_ = cx.outcome(given_tag(f"loro_{key}", pol), 1.0)
            B_ = cx.outcome(given_tag(f"ctrl_{key}", pol), 1.0) if pc else cx.base
            cells = []
            for t in range(3):
                q = paired(S_, B_, [b for b in pb["ids"] if terc[b] == t])
                cells.append(f"{ci(q['d_acc'], q['d_acc_lo'], q['d_acc_hi'])} ({q['n']})" if q else "— (0)")
            L.append(f"| {key} | {pol} | {'ctrl' if pc else 'baseline'} | " + " | ".join(cells) + " |")
    # A4: ranking
    L += ["", "### A4. Which tokens does grounding depend on?  Roles ranked by ΔAcc(set − ctrl) under gather", "",
          "Most negative first = deleting this role costs most beyond deleting as many random background tokens.", ""]
    L += header(["rank", "role", "n", "ΔAcc set−ctrl", "ΔmIoU set−ctrl", "ΔAcc set−base", "reindex ΔAcc set−ctrl"])
    ranked = sorted([k for k in CTRL if (k, "gather") in res and res[(k, "gather")][0]],
                    key=lambda k: res[(k, "gather")][0]["d_acc"])
    for i, k in enumerate(ranked, 1):
        pc, pb = res[(k, "gather")]
        rr = res.get((k, "reindex"), (None, None))[0]
        L.append(f"| {i} | {k} | {pc['n']} | {ci(pc['d_acc'], pc['d_acc_lo'], pc['d_acc_hi'])} | "
                 f"{ci(pc['d_miou'], pc['d_miou_lo'], pc['d_miou_hi'])} | {ci(pb['d_acc'], pb['d_acc_lo'], pb['d_acc_hi'])} | "
                 f"{ci(rr['d_acc'], rr['d_acc_lo'], rr['d_acc_hi']) if rr else '—'} |")
    for k in CTRL:
        if k not in ranked:
            L.append(na_row(["—", k], 7, NA + " (set or control missing)"))
    L += ["", "Roles without a control, gather, ranked by ΔAcc(set − baseline):", ""]
    L += header(["role", "n", "deleted frac", "ΔAcc set−base", "ΔmIoU set−base", "reindex ΔAcc set−base"])
    noc = [k for k in LORO if k not in CTRL]
    for k in sorted([k for k in noc if (k, "gather") in res], key=lambda k: res[(k, "gather")][1]["d_acc"]):
        pb = res[(k, "gather")][1]
        rb = res.get((k, "reindex"), (None, None))[1]
        S_ = cx.outcome(given_tag(f"loro_{k}", "gather"), 1.0)
        L.append(f"| {k} | {pb['n']} | {f3(1 - mean_of(S_, pb['ids'], 'kept_frac'))} | "
                 f"{ci(pb['d_acc'], pb['d_acc_lo'], pb['d_acc_hi'])} | {ci(pb['d_miou'], pb['d_miou_lo'], pb['d_miou_hi'])} | "
                 f"{ci(rb['d_acc'], rb['d_acc_lo'], rb['d_acc_hi']) if rb else '—'} |")
    for k in noc:
        if (k, "gather") not in res:
            L.append(na_row([k], 6))
    L.append("")
    return L


# ----------------------------------------------------------------------------- B. scaffold vs content

def sec_b(cx: Ctx, out_rows: List[dict]) -> List[str]:
    L = ["## B. Scaffold vs content: blanking the target vs deleting it", "",
         "blank_<role>: the role's tokens stay in place (positions and order kept) with their LLM-input embedding "
         "replaced by the image mean; loro_<role>: the same tokens deleted.  Same samples (blank ∩ loro ∩ "
         "baseline).  recovered = (Acc_blank − Acc_loro) / (Acc_base − Acc_loro): 1 = blanking costs nothing (the "
         "tokens act as a position scaffold), 0 = blanking is as bad as deleting (their content matters).", ""]
    cols = ["role", "policy", "n", "Acc blank", "Acc loro", "Acc base", "mIoU blank", "mIoU loro", "mIoU base",
            "abs_dy_c blank", "abs_dy_c loro", "ΔAcc blank−loro", "ΔAcc blank−base", "recovered"]
    L += header(cols)
    for role in ("gall", "gcore"):
        for pol in POLS:
            name = f"blank_{role}"
            tag = given_tag(name, pol)
            Bk, Lo = cx.outcome(tag, 1.0), cx.outcome(given_tag(f"loro_{role}", pol), 1.0)
            ids = set(Bk or ()) & set(cx.base) & (set(Lo) if Lo else set(Bk or ()))
            if Bk is None or not ids:
                L.append(na_row([role, pol], len(cols)))
                out_rows.append(csv_row(cx, "B", name, "blank", pol, tag, 1.0))
                continue
            pb = paired(Bk, cx.base, ids)
            pl = paired(Bk, Lo, ids) if Lo else None
            ids = pb["ids"]
            if pl:
                den = pb["acc_b"] - pl["acc_b"]
                rec = (pb["acc_a"] - pl["acc_b"]) / den if abs(den) > 1e-12 else float("nan")
            else:
                rec = float("nan")
            L.append(f"| {role} | {pol} | {pb['n']} | {f3(pb['acc_a'])} | {f3(pl['acc_b']) if pl else NA} | "
                     f"{f3(pb['acc_b'])} | {f3(pb['miou_a'])} | {f3(pl['miou_b']) if pl else '—'} | {f3(pb['miou_b'])} | "
                     f"{f3(abs_mean_of(Bk, ids, 'dy_c'))} | {f3(abs_mean_of(Lo, ids, 'dy_c')) if Lo else '—'} | "
                     f"{ci(pl['d_acc'], pl['d_acc_lo'], pl['d_acc_hi']) if pl else '—'} | "
                     f"{ci(pb['d_acc'], pb['d_acc_lo'], pb['d_acc_hi'])} | {f3(rec)} |")
            out_rows.append(csv_row(cx, "B", name, "blank", pol, tag, 1.0, partner="loro" if pl else "baseline",
                                    partner_tag=given_tag(f"loro_{role}", pol) if pl else "none", pr=pl or pb, pb=pb,
                                    recovered=rec, abs_dy_c=abs_mean_of(Bk, ids, "dy_c")))
    L.append("")
    return L


# ----------------------------------------------------------------------------- C. repair

def rep_name(k: str, m: str, rl: str) -> str:
    return f"rep_{k}_{m}_{rl}"


def rep_tag(k: str, m: str, rl: str) -> str:
    return PIPE[m] + f"given-{rep_name(k, m, rl)}_kpid"


def budget_change(cx: Ctx, name: str, ref_name: Optional[str], O: dict, R: Optional[dict], ids) -> float:
    """mean |K_repair| - |K_reference|: from the set files when both are there, else from the kept_indices."""
    _, la = cx.set_lines(name)
    _, lb = cx.set_lines(ref_name) if ref_name else (None, {})
    v = [len(la[b]["keep"]) - len(lb[b]["keep"]) for b in ids if b in la and b in lb]
    if v:
        return float(np.mean(v))
    if R is None:
        return float("nan")
    return nmean([O[b]["n_kept"] - R[b]["n_kept"] for b in ids if b in R])


def sec_c(cx: Ctx, out_rows: List[dict]) -> List[str]:
    L = ["## C. Repair tests (official broken samples, gather)", "",
         "Official cell = <m>_kpid at the ratio (from --preds); broken = base-right and wrong there.  rep_base re-runs "
         "the official keep-set through the same drop point (divprune: encoder stage, fastv: late2, ivcprune: "
         "late16 -- without IVC-Prune's early KV pruning); agreement = share of common samples with the same "
         "right/wrong outcome, mean |ΔIoU|.  P(fixed) = share of rep_base-wrong samples that are right after the "
         "repair (reference = the official cell when rep_base is not there yet); fixpos = the REINDEX official set "
         "run with gather, P(fixed) among the reindex-broken samples.  Δ size(K) = mean kept-budget change of the "
         "repair vs its reference set.", "", "### C1. Does the drop-point pipeline reproduce the official run?", ""]
    c1 = ["method", "ratio", "official n", "broken", "rep_base n", "agree", "mean abs ΔIoU", "Acc rep_base",
          "Acc official (same)"]
    L += header(c1)
    c2 = ["method", "ratio", "repair", "reference", "n (ref wrong)", "P(fixed)", "ΔmIoU vs ref", "Δ size(K)", "n_added",
          "n_removed"]
    L2 = ["", "### C2. P(fixed) per repair", ""] + header(c2)
    for m in METHODS:
        for rl, r in REP_R.items():
            O = cx.outcome(f"{m}_kpid", r, "official")
            RB = cx.outcome(rep_tag("base", m, rl), r)
            broken = sorted(b for b in (O or {}) if b in cx.base_right and not O[b]["right"])
            if O is None:
                L.append(na_row([m, f"{r:.3g}"], len(c1), NA + " (official cell)"))
            elif RB is None:
                L.append(f"| {m} | {r:.3g} | {len(O)} | {len(broken)} | " + NA + " | | | | |")
            else:
                c = sorted(set(RB) & set(O))
                agree = float(np.mean([RB[b]["right"] == O[b]["right"] for b in c])) if c else float("nan")
                dio = float(np.mean([abs(RB[b]["iou"] - O[b]["iou"]) for b in c])) if c else float("nan")
                L.append(f"| {m} | {r:.3g} | {len(O)} | {len(broken)} | {len(RB)} | {f3(agree)} | {f3(dio)} | "
                         f"{f3(mean_of(RB, c, 'right'))} | {f3(mean_of(O, c, 'right'))} |")
            if RB is None:
                out_rows.append(csv_row(cx, "C", rep_name("base", m, rl), "repair", "gather", rep_tag("base", m, rl), r,
                                        layer=OFFICIAL_LAYER[m], n_broken_official=len(broken)))
            else:
                pr = paired(RB, O) if O else None
                c = pr["ids"] if pr else []
                out_rows.append(csv_row(cx, "C", rep_name("base", m, rl), "repair", "gather", rep_tag("base", m, rl), r,
                                        layer=OFFICIAL_LAYER[m], partner="official", partner_tag=f"{m}_kpid", pr=pr,
                                        n_broken_official=len(broken),
                                        agree=float(np.mean([RB[b]["right"] == O[b]["right"] for b in c])) if c else float("nan"),
                                        mean_abs_diou=float(np.mean([abs(RB[b]["iou"] - O[b]["iou"]) for b in c])) if c else float("nan")))
            ref, ref_lab, ref_name = (RB, "rep_base", rep_name("base", m, rl)) if RB else (O, "official", None)
            for k in REPAIRS + ("fixpos",):
                name, tag = rep_name(k, m, rl), rep_tag(k, m, rl)
                RK = cx.outcome(tag, r)
                if k == "fixpos":
                    R_, lab, rn = cx.outcome(m, r, "official"), f"official {m} (reindex)", None
                else:
                    R_, lab, rn = ref, ref_lab, ref_name
                if RK is None or R_ is None:
                    L2.append(na_row([m, f"{r:.3g}", k], len(c2), NA + (" (reference cell)" if RK is not None else "")))
                    out_rows.append(csv_row(cx, "C", name, "repair", "gather", tag, r, layer=OFFICIAL_LAYER[m]))
                    continue
                pool = sorted(b for b in set(RK) & set(R_) if b in cx.base_right and not R_[b]["right"])
                p, lo, hi = rate_ci([RK[b]["right"] for b in pool], pool)
                dm = nmean([RK[b]["iou"] - R_[b]["iou"] for b in pool]) if pool else float("nan")
                dk = budget_change(cx, name, rn, RK, R_, pool)
                na_, nr_ = cx.line_mean(name, "n_added", set(pool)), cx.line_mean(name, "n_removed", set(pool))
                L2.append(f"| {m} | {r:.3g} | {k} | {lab} | {len(pool)} | {ci(p, lo, hi)} | {fs(dm)} | {fs(dk)} | "
                          f"{f3(na_)} | {f3(nr_)} |")
                out_rows.append(csv_row(cx, "C", name, "repair", "gather", tag, r, layer=OFFICIAL_LAYER[m],
                                        partner=lab, partner_tag=(m if k == "fixpos" else (rep_tag("base", m, rl) if RB else f"{m}_kpid")),
                                        pr=paired(RK, R_, pool), n_ref_wrong=len(pool), p_fixed=p, p_fixed_lo=lo,
                                        p_fixed_hi=hi, d_budget=dk, n_added=na_, n_removed=nr_))
    L += L2 + [""]
    return L


# ----------------------------------------------------------------------------- D. transplant

def ss_decomp(Y: np.ndarray):
    """One observation per cell of an a x b x c design -> ({term: SS}, total SS); residual = 3-way interaction."""
    a, b, c = Y.shape
    m = Y.mean()
    A, B, C = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean((0, 1))
    AB, AC, BC = Y.mean(2), Y.mean(1), Y.mean(0)
    ss = {"selection": b * c * ((A - m) ** 2).sum(), "layer": a * c * ((B - m) ** 2).sum(),
          "policy": a * b * ((C - m) ** 2).sum(),
          "selection x layer": c * ((AB - A[:, None] - B[None, :] + m) ** 2).sum(),
          "selection x policy": b * ((AC - A[:, None] - C[None, :] + m) ** 2).sum(),
          "layer x policy": a * ((BC - B[:, None] - C[None, :] + m) ** 2).sum()}
    tot = float(((Y - m) ** 2).sum())
    ss["residual (3-way)"] = tot - sum(ss.values())
    return {k: float(v) for k, v in ss.items()}, tot


def complete_design(avail: Dict[tuple, Optional[dict]], levels: List[list]):
    """Drop the factor level with the most missing cells until every remaining combination is available."""
    levels = [list(l) for l in levels]
    while True:
        miss = [k for k in itertools.product(*levels) if avail.get(k) is None]
        if not miss:
            return levels
        cnt = Counter((i, k[i]) for k in miss for i in range(3))
        (i, lv), _ = max(cnt.items(), key=lambda t: (t[1], -t[0][0]))
        levels[i].remove(lv)
        if len(levels[i]) < 2:
            return None


def sec_d(cx: Ctx, out_rows: List[dict]) -> List[str]:
    r = 1 / 9
    L = ["## D. Transplant: selection x drop layer x position policy (official 1/9 keep-sets)", "",
         "set_<m>9 = the official 1/9 kept set of <m>_kpid, dropped at LLM layer 0 (encoder stage) / 2 / 8 / 16 under "
         "gather and reindex.  Δ vs source = paired difference with the official <m>_kpid 1/9 cell.", ""]
    cols = ["set", "layer", "policy", "n", "Acc", "mIoU", "Acc source (same)", "ΔAcc vs source"]
    L += header(cols)
    avail = {}
    for m in METHODS:
        name = f"set_{SHORT[m]}9"
        src = cx.outcome(f"{m}_kpid", r, "official")
        for layer in TRANSPLANT_LAYERS:
            for pol in POLS:
                tag = given_tag(name, pol, layer)
                O = cx.outcome(tag, r)
                avail[(m, layer, pol)] = O
                if O is None:
                    L.append(na_row([name, str(layer), pol], len(cols)))
                    out_rows.append(csv_row(cx, "D", name, "transplant", pol, tag, r, layer=layer))
                    continue
                pr = paired(O, src)
                L.append(f"| {name} | {layer} | {pol} | {len(O)} | {f3(mean_of(O, list(O), 'right'))} | "
                         f"{f3(mean_of(O, list(O), 'iou'))} | {f3(pr['acc_b']) if pr else NA} | "
                         f"{ci(pr['d_acc'], pr['d_acc_lo'], pr['d_acc_hi']) if pr else '—'} |")
                out_rows.append(csv_row(cx, "D", name, "transplant", pol, tag, r, layer=layer,
                                        partner="official" if pr else "", partner_tag=f"{m}_kpid" if pr else "", pr=pr,
                                        official_pipeline=int(layer == OFFICIAL_LAYER[m] and pol == "gather")))
    L += ["", "### D2. Sum-of-squares decomposition of per-cell Acc / mIoU", ""]
    lv = complete_design(avail, [list(METHODS), list(TRANSPLANT_LAYERS), list(POLS)])
    if lv is None:
        L.append(f"{NA}: fewer than 2 levels per factor with a complete design "
                 f"({sum(v is not None for v in avail.values())} of {len(avail)} transplant cells present).")
    else:
        ids = set(cx.base)
        for k in itertools.product(*lv):
            ids &= set(avail[k])
        ids = sorted(ids)
        if not ids:
            L.append(f"{NA}: the complete design has no common samples.")
        else:
            L.append(f"Design: selection {lv[0]} x layer {lv[1]} x policy {lv[2]}; per-cell values over the same "
                     f"{len(ids)} samples; one value per cell, so the residual is the 3-way interaction.")
            L += [""] + header(["term", "SS (Acc)", "share (Acc)", "SS (mIoU)", "share (mIoU)"])
            dec = []
            for k in ("right", "iou"):
                Y = np.array([[[mean_of(avail[(m, l, p)], ids, k) for p in lv[2]] for l in lv[1]] for m in lv[0]])
                dec.append(ss_decomp(Y))
            for term in dec[0][0]:
                L.append(f"| {term} | {dec[0][0][term]:.5f} | {f3(dec[0][0][term] / dec[0][1]) if dec[0][1] > 0 else '—'} | "
                         f"{dec[1][0][term]:.5f} | {f3(dec[1][0][term] / dec[1][1]) if dec[1][1] > 0 else '—'} |")
            L.append(f"| total | {dec[0][1]:.5f} | 1.000 | {dec[1][1]:.5f} | 1.000 |")
    L += ["", "### D3. Same keep-set through the drop-point pipeline vs the official run (gather, 1/9)", "",
          "ivcprune row = effect of IVC-Prune's early KV pruning (late16-given keeps the full KV of the first 16 "
          "layers); fastv / divprune rows check that the pipeline reproduces the official run (expected ≈ 0).", ""]
    L += header(["method", "given cell", "n", "Acc given", "Acc official", "ΔAcc given−official", "ΔmIoU"])
    for m in METHODS:
        tag = given_tag(f"set_{SHORT[m]}9", "gather", OFFICIAL_LAYER[m])
        pr = paired(cx.outcome(tag, r), cx.outcome(f"{m}_kpid", r, "official"))
        if pr is None:
            L.append(na_row([m, tag], 7))
            continue
        L.append(f"| {m} | {tag} | {pr['n']} | {f3(pr['acc_a'])} | {f3(pr['acc_b'])} | "
                 f"{ci(pr['d_acc'], pr['d_acc_lo'], pr['d_acc_hi'])} | {ci(pr['d_miou'], pr['d_miou_lo'], pr['d_miou_hi'])} |")
    L.append("")
    return L


# ----------------------------------------------------------------------------- E. keep-only, progressive, realloc

def sec_e(cx: Ctx, out_rows: List[dict], official_methods: Sequence[str]) -> List[str]:
    r9 = 1 / 9
    L = ["## E. Keep-only, progressive deletion, budget reallocation", "",
         "### E1. Keep-only (only_*): budget ceil(N/9), named roles kept, filled with random bg", "",
         "Each partner compared on the common samples of the set and that partner; kept frac = mean actual "
         "|K| / N (> 1/9 when the roles exceed the budget; over_budget = share of such samples).", ""]
    cols = ["set", "policy", "partner", "n", "Acc set", "Acc partner", "ΔAcc", "mIoU set", "mIoU partner", "ΔmIoU",
            "kept frac", "over_budget"]
    L += header(cols)
    for name in ONLY:
        for pol in POLS:
            tag = given_tag(name, pol)
            O = cx.outcome(tag, r9)
            if O is None:
                L.append(na_row([name, pol], len(cols)))
                out_rows.append(csv_row(cx, "E", name, "only", pol, tag, r9))
                continue
            kf, ob = mean_of(O, list(O), "kept_frac"), cx.line_mean(name, "over_budget", set(O))
            pb = paired(O, cx.base)
            partners = [("baseline", "none", cx.base)] + [(f"{m}{kp(pol)} 1/9", f"{m}{kp(pol)}",
                                                           cx.outcome(f"{m}{kp(pol)}", r9, "official"))
                                                          for m in official_methods]
            for lab, ptag, B in partners:
                pr = paired(O, B)
                if pr is None:
                    L.append(na_row([name, pol, lab], len(cols)))
                    continue
                L.append(f"| {name} | {pol} | {lab} | {pr['n']} | {f3(pr['acc_a'])} | {f3(pr['acc_b'])} | "
                         f"{ci(pr['d_acc'], pr['d_acc_lo'], pr['d_acc_hi'])} | {f3(pr['miou_a'])} | {f3(pr['miou_b'])} | "
                         f"{ci(pr['d_miou'], pr['d_miou_lo'], pr['d_miou_hi'])} | {f3(kf)} | {f3(ob)} |")
            extra = {}
            for m in official_methods:
                q = paired(O, cx.outcome(f"{m}{kp(pol)}", r9, "official"))
                extra[f"d_acc_vs_{m}"] = q["d_acc"] if q else float("nan")
            out_rows.append(csv_row(cx, "E", name, "only", pol, tag, r9, partner="baseline", partner_tag="none",
                                    pr=pb, pb=pb, kept_frac=kf, over_budget=ob, **extra))
    # E2 progressive
    L += ["", "### E2. Progressive deletion (gather): Acc / mIoU vs deleted fraction", "",
          "far = farthest from the GT centre deleted first, near = nearest first (the target included), rand = "
          "uniform.  Set and baseline over the same samples.", ""]
    cols = ["order", "deleted", "n", "Acc", "Acc base", "ΔAcc vs base", "mIoU", "mIoU base", "kept frac"]
    L += header(cols)
    prog = {}
    for order in ("far", "near", "rand"):
        for pct in PROG:
            name, r = f"prog_{order}_{pct}", 1 - pct / 100
            tag = given_tag(name, "gather")
            O = cx.outcome(tag, r)
            prog[(order, pct)] = O
            if O is None:
                L.append(na_row([order, f"{pct}%"], len(cols)))
                out_rows.append(csv_row(cx, "E", name, "prog", "gather", tag, r))
                continue
            pb = paired(O, cx.base)
            kf = mean_of(O, list(O), "kept_frac")
            L.append(f"| {order} | {pct}% | {pb['n']} | {f3(pb['acc_a'])} | {f3(pb['acc_b'])} | "
                     f"{ci(pb['d_acc'], pb['d_acc_lo'], pb['d_acc_hi'])} | {f3(pb['miou_a'])} | {f3(pb['miou_b'])} | {f3(kf)} |")
            out_rows.append(csv_row(cx, "E", name, "prog", "gather", tag, r, partner="baseline", partner_tag="none",
                                    pr=pb, pb=pb, kept_frac=kf))
    L += ["", "Acc matrix (order x deleted fraction, each cell on its own samples):", ""]
    L += header(["order"] + [f"{p}%" for p in PROG])
    for order in ("far", "near", "rand"):
        L.append(f"| {order} | " + " | ".join(f3(mean_of(prog[(order, p)], list(prog[(order, p)]), "right"))
                                              if prog[(order, p)] else NA for p in PROG) + " |")
    L += ["", "Paired contrasts at each deleted fraction (far − rand = value of the far background; near − rand):", ""]
    L += header(["contrast"] + [f"{p}%" for p in PROG])
    for o in ("far", "near"):
        cells = []
        for p in PROG:
            q = paired(prog[(o, p)], prog[("rand", p)])
            cells.append(f"{ci(q['d_acc'], q['d_acc_lo'], q['d_acc_hi'])} ({q['n']})" if q else NA)
        L.append(f"| {o} − rand | " + " | ".join(cells) + " |")
    # E3 realloc
    L += ["", "### E3. Budget reallocation (gather, 1/9): missing GT edge -> core -> row anchors swapped in for kept bg",
          "", "Partners: the official <m>_kpid 1/9 cell, and the same official keep-set through the same drop-point "
          "pipeline (transplant set, isolates the reallocation from the pipeline).", ""]
    cols = ["method", "partner", "n", "Acc realloc", "Acc partner", "ΔAcc", "ΔmIoU", "mean n_swapped",
            "mean n_missing_g"]
    L += header(cols)
    for m in METHODS:
        name = f"realloc_{m}"
        tag = PIPE[m] + f"given-{name}_kpid"
        O = cx.outcome(tag, r9)
        if O is None:
            L.append(na_row([m], len(cols)))
            out_rows.append(csv_row(cx, "E", name, "realloc", "gather", tag, r9, layer=OFFICIAL_LAYER[m]))
            continue
        nsw, nmg = cx.line_mean(name, "n_swapped", set(O)), cx.line_mean(name, "n_missing_g", set(O))
        first = None
        for lab, B in ((f"official {m}_kpid", cx.outcome(f"{m}_kpid", r9, "official")),
                       ("same-pipeline transplant", cx.outcome(given_tag(f"set_{SHORT[m]}9", "gather", OFFICIAL_LAYER[m]), r9))):
            pr = paired(O, B)
            if pr is None:
                L.append(na_row([m, lab], len(cols)))
                continue
            first = first or pr
            L.append(f"| {m} | {lab} | {pr['n']} | {f3(pr['acc_a'])} | {f3(pr['acc_b'])} | "
                     f"{ci(pr['d_acc'], pr['d_acc_lo'], pr['d_acc_hi'])} | {ci(pr['d_miou'], pr['d_miou_lo'], pr['d_miou_hi'])} | "
                     f"{f3(nsw)} | {f3(nmg)} |")
        out_rows.append(csv_row(cx, "E", name, "realloc", "gather", tag, r9, layer=OFFICIAL_LAYER[m],
                                partner="official" if first else "", partner_tag=f"{m}_kpid" if first else "",
                                pr=first, n_swapped=nsw, n_missing_g=nmg))
    L.append("")
    return L


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="official root (baseline + official method cells)")
    ap.add_argument("--roles-preds", required=True, help="intervention root (given-* / late<k>-given-* tags)")
    ap.add_argument("--split", required=True); ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--sets", default=None, help="directory of the set files (scripts/make_role_sets.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--official-methods", nargs="+", default=list(METHODS),
                    help="official 1/9 cells the keep-only sets are compared with")
    a = ap.parse_args(argv)
    cx = Ctx(a.preds, a.roles_preds, a.split, a.model, a.sets)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    body = []
    body += sec_a(cx, rows)
    body += sec_b(cx, rows)
    body += sec_c(cx, rows)
    body += sec_d(cx, rows)
    body += sec_e(cx, rows, a.official_methods)
    n_av = sum(r["available"] for r in rows)
    L = [f"# Role interventions (P2-P4) -- {a.model}", "",
         f"Population: {len(cx.pop)} single-image single-box samples with a baseline ({len(cx.base_right)} right; "
         f"{cx.skipped} skipped for a grid mismatch).  Intervention cells available: {n_av} of {len(rows)} "
         f"(set x policy [x layer]); missing ones are marked '{NA}'.  Roots: official {a.preds}, interventions "
         f"{a.roles_preds}.", ""]
    L += body
    md = out / f"intervention_{a.model}.md"
    md.write_text("\n".join(L), encoding="utf-8")
    keys = CSV_KEYS + [k for k in dict.fromkeys(k for r in rows for k in r) if k not in CSV_KEYS]
    with open(out / f"intervention_cells_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)
    print(f"[intervention] {n_av}/{len(rows)} cells available -> {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
