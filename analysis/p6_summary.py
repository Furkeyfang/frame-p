"""Summary of the P6 GT-free add-on runs: image-frame anchors and predicted-box refill (scripts/make_role_sets.py,
families anchor / refill; slurm/plans/roles_p6.plan) plus the keep-all position controls (roles_p7.plan).

python -m analysis.p6_summary --preds $E/preds/v2 --roles-preds $E/preds/v2_roles --split $E/data/v2_dev.jsonl \
    --sets $E/sets --model qwen2.5-vl-7b --out $E/reports/p6

Two prediction roots: --preds holds the baseline (tag none, retain 1) and the official cells (<m>_kpid = gather,
<m> = reindex; random: random_kpid_s0 / random_s0); --roles-preds holds the intervention cells
<pipe>given-<set>[_kpid], <pipe> = PIPE[m] of scripts/make_role_sets.py ('' encoder stage, 'late<k>-' = drop at LLM
layer k).  Ratios 1/9 (retain0.111111) and 1/18 (retain0.0555556).  Sets: anc_{top,lr,rnd}_<m>_<r> (both
policies), anc_base_<m>_<r> (NEEDS_BASE methods only, both policies), rf_{edge,box,rnd}_<m>_<r> (gather only);
keep-all controls given-all_keep at layers 0 / 2 / 8 / 16, both policies, retain 1.

Population: single-image single-box samples with an error-free baseline whose token grid matches
n_visual_tokens_full (as analysis/token_anatomy.py; the P6 SETS are built on every single-image sample, the accuracy
here is over the single-box ones only).  right = fate 'right' (IoU >= 0.5, analysis.token_anatomy.fate), mIoU = mean
IoU of the first box.  Rows with an error are left out of a cell (no measurement).

Reference ("base") for method m, ratio r, policy p: the same-pipeline anc_base cell when m is in NEEDS_BASE (the
late<k> methods and visionzip, whose official cell given-K does not reproduce), else the official cell (encoder-stage
given-K reproduces it exactly).  Every set is built from the official GATHER row's kept_indices, so for a non-
NEEDS_BASE method under reindex the official reindex cell is only a valid base where its kept_indices equal the
gather row's: samples where they differ are dropped from that row and counted (K check).

Every row of the anchor / refill tables is over ONE sample set: population ∩ base cell ∩ every available add-on cell
of the row ∩ the lines of every existing set file of the row (∩ the K check), so a cell that is still being written
shrinks n of its whole row (compare n with 'set n').  Δ = paired difference vs base with a paired bootstrap 95% CI
over samples (1000 resamples, seed 0); fixed = base wrong -> add-on right, broken = base right -> add-on wrong;
placebo-corrected = Δ(add-on) − Δ(rnd) = per-sample add-on − rnd, same bootstrap.

Placebo matching (make_role_sets.py): anc_rnd swaps anc_top's QUOTA q = n_anchor random tokens, while anc_top swaps
only the anchors missing from K (<= q), so rnd swaps at least as many tokens as top ("quota-matched"; if swaps hurt by
themselves top − rnd is biased in top's favour); anc_lr has its own quota ceil(gh / 2), unrelated to rnd's ("not
count-matched").  rf_rnd swaps exactly rf_edge's n_swapped ("count-matched"); rf_box swaps a different k ("not
count-matched").  The mean n_swapped of every arm over the row's samples is reported (from the set files).

Pooled over methods: the unweighted mean of the per-method Δ, CI by a stratified bootstrap (samples resampled within
each method cell, cells as strata; as specified) and, next to it, a cluster bootstrap (bench_ids resampled once and
the same draw applied to every method cell, which keeps the cross-method correlation of per-sample difficulty).  A
cell that is not there yet is reported as "not available".

Outputs <out>/p6_<model>.md and <out>/p6_cells_<model>.csv (one row per cell, available or not, plus pooled rows).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from analysis.aggregate import load_preds
from analysis.token_anatomy import fate, token_grid
from eval.schema import load_samples
from scripts.make_role_sets import NEEDS_BASE, P6_METHODS, P6_R, PIPE, gather_tag

POLS = ("gather", "reindex")
NA = "not available"
N_BOOT, SEED = 1000, 0
RL = {"1_9": "1/9", "1_18": "1/18"}
FAM = {"anchor": dict(prefix="anc", addons=("top", "lr", "rnd"), pols=POLS),
       "refill": dict(prefix="rf", addons=("edge", "box", "rnd"), pols=("gather",))}
PLACEBO = "rnd"
# how the placebo's swap count relates to each add-on's (see the module docstring)
MATCH = {"top": "quota-matched", "lr": "not count-matched", "edge": "count-matched", "box": "not count-matched"}
MATCH_SHORT = {"quota-matched": "quota", "not count-matched": "unmatched", "count-matched": "matched"}
KEEPALL_LAYERS = (0, 2, 8, 16)
STRATA = ("right", "imprecise", "wrong_location", "distractor", "collapse", "other")
CSV_KEYS = ["section", "family", "method", "ratio", "policy", "addon", "set", "tag", "src", "cell_exists",
            "available", "layer", "base_tag", "base_src", "n", "set_n", "swaps", "acc", "miou", "acc_base",
            "miou_base", "acc_official", "acc_official_n", "base_k_mismatch", "base_k_unchecked", "d_acc", "d_acc_lo",
            "d_acc_hi", "d_miou", "d_miou_lo", "d_miou_hi", "fixed", "broken", "placebo_tag", "placebo_match",
            "plc_d", "plc_lo", "plc_hi", "cl_lo", "cl_hi", "n_methods", "n_ci_pos", "n_ci_neg"]


# ----------------------------------------------------------------------------- helpers

def kp(pol: str) -> str:
    return "_kpid" if pol == "gather" else ""


def official_tag(m: str, pol: str) -> str:
    return gather_tag(m) if pol == "gather" else ("random_s0" if m == "random" else m)


def set_name(fam: str, a: str, m: str, rl: str) -> str:
    return f"{FAM[fam]['prefix']}_{a}_{m}_{rl}"


def given_tag(m: str, name: str, pol: str) -> str:
    return f"{PIPE[m]}given-{name}{kp(pol)}"


def ref_cell(m: str, rl: str, pol: str):
    """-> (tag, root, label) of the reference cell of (m, r, policy)."""
    if m in NEEDS_BASE:
        return given_tag(m, f"anc_base_{m}_{rl}", pol), "roles", "anc_base"
    return official_tag(m, pol), "official", "official"


def keepall_tag(layer: int, pol: str) -> str:
    return ("" if layer == 0 else f"late{layer}-") + "given-all_keep" + kp(pol)


def find_ratio(by_r: Dict[float, dict], r: float) -> Optional[dict]:
    for k, v in (by_r or {}).items():
        if abs(k - r) < 1e-4:
            return v
    return None


def boot(vecs: Sequence[Sequence[float]], n_boot: int = N_BOOT, seed: int = SEED):
    """Unweighted mean over cells of the per-cell mean, with a stratified bootstrap 95% CI (samples resampled within
    each cell).  One cell = the ordinary paired bootstrap over samples.  -> (mean, lo, hi)"""
    vecs = [np.asarray(v, dtype=float) for v in vecs if len(v)]
    if not vecs:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    acc = np.zeros(n_boot)
    for v in vecs:
        acc += v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    acc /= len(vecs)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    return float(np.mean([v.mean() for v in vecs])), float(lo), float(hi)


def boot_cluster(cells, n_boot: int = N_BOOT, seed: int = SEED):
    """cells = [(bench_ids, per-sample values)].  Cluster bootstrap: the union of bench_ids is resampled once per
    replicate and the same draw (multiplicity weights) is applied to every cell; replicate = unweighted mean over
    cells of the weighted cell mean (replicates where a cell draws no sample are discarded).  -> (mean, lo, hi)"""
    cells = [(list(i), np.asarray(v, dtype=float)) for i, v in cells if len(v)]
    if not cells:
        return float("nan"), float("nan"), float("nan")
    uni = sorted(set().union(*[set(i) for i, _ in cells]))
    pos = {b: k for k, b in enumerate(uni)}
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(uni)))
    for t in range(n_boot):
        W[t] = np.bincount(rng.integers(0, len(uni), len(uni)), minlength=len(uni))
    acc, valid = np.zeros(n_boot), np.ones(n_boot, dtype=bool)
    for ids, v in cells:
        val, mask = np.zeros(len(uni)), np.zeros(len(uni))
        idx = [pos[b] for b in ids]
        val[idx], mask[idx] = v, 1.0
        s, c = W @ val, W @ mask
        valid &= c > 0
        acc += np.where(c > 0, s / np.maximum(c, 1.0), 0.0)
    acc /= len(cells)
    lo, hi = np.percentile(acc[valid], [2.5, 97.5]) if valid.any() else (float("nan"), float("nan"))
    return float(np.mean([v.mean() for _, v in cells])), float(lo), float(hi)


def ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and not math.isfinite(v))


def f3(v) -> str:
    return f"{v:.3f}" if ok(v) else "—"


def f1(v) -> str:
    return f"{v:.1f}" if ok(v) else "—"


def ci(t) -> str:
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]" if t and ok(t[0]) else "—"


def cir(t) -> str:
    return f"[{t[1]:+.3f}, {t[2]:+.3f}]" if t and ok(t[1]) else "—"


def header(cols: Sequence[str]) -> List[str]:
    return ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]


def md_row(cells: Sequence) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def contrast_label(a: str) -> str:
    return f"{a} − {PLACEBO}"


def contrast_col(a: str) -> str:
    return f"{a} − {PLACEBO} ({MATCH_SHORT[MATCH[a]]})"


# ----------------------------------------------------------------------------- data access

class Ctx:
    def __init__(self, preds, roles_preds, split, model: str, sets=None):
        self.model = model
        self.S = {s.bench_id: s for s in load_samples(split)
                  if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
        self.P = load_preds(Path(preds), model)
        self.Q = load_preds(Path(roles_preds), model) if roles_preds and Path(roles_preds).exists() else {}
        self.sets = Path(sets) if sets else None
        base = find_ratio(self.P.get("none", {}), 1.0)
        if not base:
            raise SystemExit("baseline (tag none, ratio 1) missing in --preds")
        self.skipped, pop = 0, []
        for b, p in base.items():
            s = self.S.get(b)
            if s is None or p.get("error"):
                continue
            g = None
            if p.get("visual_grids"):
                g = tuple(int(v) for v in p["visual_grids"][0][1:])
            else:
                try:
                    g = token_grid(s, model)
                except Exception:                    # unknown model grid: no check possible
                    g = None
            if g is not None and p.get("n_visual_tokens_full") not in (None, g[0] * g[1]):
                self.skipped += 1
                continue
            pop.append(b)
        self.pop = sorted(pop)
        self.popset = set(self.pop)
        self._cache: Dict[tuple, Optional[dict]] = {}
        self._sets: Dict[str, Optional[dict]] = {}
        self.base = self.outcome("none", 1.0, "official")

    def outcome(self, tag: str, r: float, src: str = "roles") -> Optional[Dict[str, dict]]:
        key = (src, tag, round(r, 5))
        if key not in self._cache:
            root = self.P if src == "official" else self.Q
            out = {}
            for b, p in (find_ratio(root.get(tag, {}), r) or {}).items():
                if b not in self.popset or p.get("error"):
                    continue
                fa, iou = fate(p, self.S[b])
                out[b] = dict(right=float(fa == "right"), iou=float(iou), fate=fa)
            self._cache[key] = out or None
        return self._cache[key]

    def kept(self, tag: str, r: float, b: str) -> Optional[frozenset]:
        """kept_indices of an official row (None when absent / error)."""
        p = (find_ratio(self.P.get(tag, {}), r) or {}).get(b)
        if not p or p.get("error") or not p.get("kept_indices"):
            return None
        return frozenset(int(i) for i in p["kept_indices"])

    def set_lines(self, name: str) -> Optional[Dict[str, dict]]:
        """{bench_id: line} of <sets>/<name>.jsonl without the keep list (None when there is no such file)."""
        if name not in self._sets:
            out = None
            path = self.sets / f"{name}.jsonl" if self.sets else None
            if path is not None and path.exists():
                out = {}
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            d = json.loads(line)
                            if "_meta" not in d:
                                d.pop("keep", None)
                                out[d["bench_id"]] = d
            self._sets[name] = out
        return self._sets[name]


# ----------------------------------------------------------------------------- one block (method x ratio x policy)

def block(cx: Ctx, fam: str, m: str, rl: str, pol: str) -> dict:
    r = P6_R[rl]
    addons = FAM[fam]["addons"]
    btag, bsrc, blab = ref_cell(m, rl, pol)
    B = cx.outcome(btag, r, bsrc)
    off_tag = official_tag(m, pol)
    OFF = cx.outcome(off_tag, r, "official")
    names = {a: set_name(fam, a, m, rl) for a in addons}
    tags = {a: given_tag(m, names[a], pol) for a in addons}
    O = {a: cx.outcome(tags[a], r) for a in addons}
    lines = {a: cx.set_lines(names[a]) for a in addons}
    ids = set(cx.pop)
    if B is not None:
        ids &= set(B)
    set_n = {a: len(set(lines[a]) & cx.popset) for a in addons if lines[a] is not None}
    for a in addons:
        if O[a] is not None:
            ids &= set(O[a])
        if lines[a] is not None:
            ids &= set(lines[a])
    # the sets come from the official GATHER row's K: the official reindex cell is a valid base only where it kept
    # the same tokens
    kcheck = None
    if pol == "reindex" and bsrc == "official" and B is not None:
        bad, unchk = set(), 0
        for x in ids:
            kr, kg = cx.kept(btag, r, x), cx.kept(gather_tag(m), r, x)
            if kr is None or kg is None:
                unchk += 1
            elif kr != kg:
                bad.add(x)
        ids -= bad
        kcheck = (len(bad), unchk)
    ids = sorted(ids) if B is not None else []
    res = dict(fam=fam, m=m, rl=rl, pol=pol, base_tag=btag, base_src=blab, base_ok=B is not None, names=names,
               tags=tags, ok={a: O[a] is not None for a in addons}, set_n=set_n, n=len(ids), ids=ids, st={},
               plc={}, off_tag=off_tag, kcheck=kcheck, swaps={})
    if not ids:
        return res
    b = np.array([B[x]["right"] for x in ids]); bi = np.array([B[x]["iou"] for x in ids])
    offi = [x for x in ids if x in OFF] if OFF else []
    res.update(acc_base=float(b.mean()), miou_base=float(bi.mean()),
               acc_official=float(np.mean([OFF[x]["right"] for x in offi])) if offi else None,
               acc_official_n=len(offi))
    for a in addons:
        if lines[a] is not None:
            sw = [lines[a][x].get("n_swapped") for x in ids]
            sw = [float(v) for v in sw if v is not None]
            if sw:
                res["swaps"][a] = float(np.mean(sw))
    bf = np.array([B[x]["fate"] if B[x]["fate"] in STRATA else "other" for x in ids])
    vec = {}
    for a in addons:
        if O[a] is None:
            continue
        x = np.array([O[a][i]["right"] for i in ids]); xi = np.array([O[a][i]["iou"] for i in ids])
        vec[a] = x
        d = x - b
        fx, br = (b == 0) & (x == 1), (b == 1) & (x == 0)
        res["st"][a] = dict(acc=float(x.mean()), miou=float(xi.mean()), d=boot([d]), d_vec=d,
                            dm=boot([xi - bi]), fixed=int(fx.sum()), broken=int(br.sum()),
                            strata={f: (int((fx & (bf == f)).sum()), int((br & (bf == f)).sum()),
                                        int((bf == f).sum())) for f in STRATA})
    if PLACEBO in vec:
        for a in addons:
            if a != PLACEBO and a in vec:
                p = vec[a] - vec[PLACEBO]
                res["plc"][a] = dict(t=boot([p]), vec=p)
    return res


def block_rows(res: dict, section: str) -> List[dict]:
    r = P6_R[res["rl"]]
    common = dict(section=section, family=res["fam"], method=res["m"], ratio=r, policy=res["pol"], layer="",
                  base_tag=res["base_tag"], base_src=res["base_src"])
    kc = res["kcheck"] or ("", "")
    out = []
    if section == "anchor":            # the refill rows share this base cell (gather); no duplicate base row there
        out.append(dict(common, addon="base",
                        set="" if res["base_src"] == "official" else f"anc_base_{res['m']}_{res['rl']}",
                        tag=res["base_tag"], src=res["base_src"], cell_exists=int(res["base_ok"]),
                        available=int(res["base_ok"] and res["n"] > 0), n=res["n"] if res["n"] else "",
                        acc=res.get("acc_base"), miou=res.get("miou_base"), acc_base=res.get("acc_base"),
                        miou_base=res.get("miou_base"), acc_official=res.get("acc_official"),
                        acc_official_n=res.get("acc_official_n", ""), base_k_mismatch=kc[0],
                        base_k_unchecked=kc[1]))
    for a, name in res["names"].items():
        st = res["st"].get(a)
        d = dict(common, addon=a, set=name, tag=res["tags"][a], src="roles", cell_exists=int(res["ok"][a]),
                 available=int(st is not None), n=res["n"] if st else "", set_n=res["set_n"].get(a, ""),
                 swaps=res["swaps"].get(a, ""), acc_base=res.get("acc_base"), miou_base=res.get("miou_base"),
                 acc_official=res.get("acc_official"), acc_official_n=res.get("acc_official_n", ""),
                 base_k_mismatch=kc[0], base_k_unchecked=kc[1])
        if st:
            d.update(acc=st["acc"], miou=st["miou"], d_acc=st["d"][0], d_acc_lo=st["d"][1], d_acc_hi=st["d"][2],
                     d_miou=st["dm"][0], d_miou_lo=st["dm"][1], d_miou_hi=st["dm"][2], fixed=st["fixed"],
                     broken=st["broken"])
            if res["fam"] == "refill":
                for f, (fx, br, nn) in st["strata"].items():
                    d.update({f"n_{f}": nn, f"fixed_{f}": fx, f"broken_{f}": br})
        if a != PLACEBO:
            d["placebo_match"] = MATCH[a]
        pc = res["plc"].get(a)
        if pc:
            d.update(placebo_tag=res["tags"][PLACEBO], plc_d=pc["t"][0], plc_lo=pc["t"][1], plc_hi=pc["t"][2])
        out.append(d)
    return out


# ----------------------------------------------------------------------------- sections

def _kcheck_str(res: dict) -> str:
    if res["kcheck"] is None:
        return "—"
    bad, unchk = res["kcheck"]
    parts = ([f"{bad} dropped"] if bad else []) + ([f"{unchk} unchecked"] if unchk else [])
    return ", ".join(parts) or "ok"


def _block_line(res: dict, cols) -> str:
    addons = FAM[res["fam"]]["addons"]
    head = [res["m"], RL[res["rl"]]] + ([res["pol"]] if res["fam"] == "anchor" else []) + [res["base_src"]]
    if not res["base_ok"]:
        return md_row(head + [f"{NA} (base {res['base_tag']})"] + [""] * (len(cols) - len(head) - 1))
    sn = "/".join(str(res["set_n"][a]) if a in res["set_n"] else "—" for a in addons)
    if not res["n"]:
        return md_row(head + ["0", sn, "no common samples"] + [""] * (len(cols) - len(head) - 3))
    st = res["st"]
    cells = head + [res["n"], sn, "/".join(f1(res["swaps"].get(a)) for a in addons), f3(res["acc_base"])]
    if res["fam"] == "anchor":
        ao = res.get("acc_official")
        cells.append(f"{f3(ao)} (n={res['acc_official_n']})" if ok(ao) else NA)
        cells.append(_kcheck_str(res))
    cells += [f3(st[a]["acc"]) if a in st else NA for a in addons]
    cells += [ci(st[a]["d"]) if a in st else NA for a in addons]
    cells += [f"{st[a]['fixed']}/{st[a]['broken']}" if a in st else NA for a in addons]
    cells += [ci(res["plc"][a]["t"]) if a in res["plc"] else NA for a in addons if a != PLACEBO]
    return md_row(cells)


def _miou_table(blocks: List[dict], title: str) -> List[str]:
    if not blocks:
        return []
    fam = blocks[0]["fam"]
    addons = FAM[fam]["addons"]
    L = [title, "", "Same rows / samples as the Acc table above; ΔmIoU = paired vs base, bootstrap 95% CI.", ""]
    cols = ["method", "ratio"] + (["policy"] if fam == "anchor" else []) + ["n", "mIoU base"] + \
        [f"mIoU {a}" for a in addons] + [f"ΔmIoU {a}" for a in addons]
    L += header(cols)
    for res in blocks:
        head = [res["m"], RL[res["rl"]]] + ([res["pol"]] if fam == "anchor" else [])
        if not res["base_ok"] or not res["n"]:
            L.append(md_row(head + [NA if not res["base_ok"] else "0"] + [""] * (len(cols) - len(head) - 1)))
            continue
        st = res["st"]
        L.append(md_row(head + [res["n"], f3(res["miou_base"])] +
                        [f3(st[a]["miou"]) if a in st else NA for a in addons] +
                        [ci(st[a]["dm"]) if a in st else NA for a in addons]))
    L.append("")
    return L


def sec_anchor(cx: Ctx, blocks: List[dict]) -> List[str]:
    L = ["## 1. Anchor add-on (anc_top / anc_lr vs the random-swap placebo anc_rnd), both policies", "",
         "|keep| = |K|: anc_top swaps the row-0 anchors missing from the official keep-set K (q = ceil(gw/4) evenly "
         "spaced, those already kept count) in for random K tokens outside row 0; anc_lr does the same with q = "
         "ceil(gh/2) left/right-column anchors.  anc_rnd = the placebo of anc_top: anc_top's QUOTA q of random tokens "
         "outside K and row 0 (not the number top actually swapped), removed by anc_top's rule -- so rnd swaps at "
         "least as many tokens as top (**top − rnd is quota-matched**; if swaps hurt by themselves it favours top) "
         "and **lr − rnd is not count-matched** (lr has its own quota); read 'swaps' (mean n_swapped per arm, "
         "top/lr/rnd) before reading a contrast.  base = anc_base (same pipeline, K unchanged) for "
         f"{', '.join(sorted(NEEDS_BASE))}; the official cell otherwise.  'Acc off.' = the official cell on the "
         "row's samples it has (n), equal to base for the encoder-stage pure-selection methods.  'K check' (reindex, "
         "official base only): samples whose official reindex kept_indices differ from the gather row the sets were "
         "built from are dropped.  f/b = fixed / broken vs base; 'set n' = top/lr/rnd set-file lines in the "
         "population (— = no file).", ""]
    cols = ["method", "ratio", "policy", "base", "n", "set n", "swaps", "Acc base", "Acc off.", "K check", "Acc top",
            "Acc lr", "Acc rnd", "Δ top", "Δ lr", "Δ rnd", "f/b top", "f/b lr", "f/b rnd", contrast_col("top"),
            contrast_col("lr")]
    L += header(cols)
    for res in blocks:
        L.append(_block_line(res, cols))
    L.append("")
    L += _miou_table(blocks, "### 1b. Anchor add-on: mIoU")
    return L


def sec_refill(cx: Ctx, blocks: List[dict]) -> List[str]:
    L = ["## 3. Refill add-on (gather): predicted-box border / whole box vs the random-swap placebo rf_rnd", "",
         "A second pass: the official prediction's first box B (GT-free) is used to swap missing tokens of B's border "
         "+ 1-cell ring (rf_edge) or of B's cells (rf_box) into the official keep-set, k = min(#missing, ceil(|K|/4)) "
         "random kept tokens outside B (+ margin) out.  rf_rnd = the placebo of rf_edge: exactly rf_edge's n_swapped "
         "random tokens outside K and rf_edge's targets (**edge − rnd is count-matched**); rf_box swaps its own k, so "
         "**box − rnd is not count-matched** (see 'swaps' = mean n_swapped edge/box/rnd).  n = samples with a refill "
         "set (a usable first box).  **Compute: refill needs a second forward pass of the compressed model on the "
         "refilled set, so its cost is ≈ 2× the compressed prefill (plus a second decode); the anchor add-on is "
         "free.**", ""]
    cols = ["method", "ratio", "base", "n", "set n", "swaps", "Acc base", "Acc edge", "Acc box", "Acc rnd", "Δ edge",
            "Δ box", "Δ rnd", "f/b edge", "f/b box", "f/b rnd", contrast_col("edge"), contrast_col("box")]
    L += header(cols)
    for res in blocks:
        L.append(_block_line(res, cols))
    L += ["", "### 3b. Fixed / broken by the BASE prediction's fate", "",
          "Cell = fixed/broken (stratum size).  A base-right sample can only break and a base-wrong one only be fixed.",
          ""]
    cols2 = ["method", "ratio", "add-on"] + list(STRATA)
    L += header(cols2)
    for res in blocks:
        for a in FAM["refill"]["addons"]:
            st = res["st"].get(a)
            if not st:
                L.append(md_row([res["m"], RL[res["rl"]], a, NA] + [""] * (len(STRATA) - 1)))
                continue
            L.append(md_row([res["m"], RL[res["rl"]], a] +
                            [f"{fx}/{br} ({nn})" for fx, br, nn in (st["strata"][f] for f in STRATA)]))
    L.append("")
    L += _miou_table(blocks, "### 3c. Refill add-on: mIoU")
    return L


def pooled(blocks: List[dict]) -> List[dict]:
    """-> one dict per (family, ratio, policy, contrast) over the methods available."""
    out = []
    keys = sorted({(b["fam"], b["rl"], b["pol"]) for b in blocks},
                  key=lambda k: (list(FAM).index(k[0]), list(P6_R).index(k[1]), POLS.index(k[2])))
    for fam, rl, pol in keys:
        bs = [b for b in blocks if (b["fam"], b["rl"], b["pol"]) == (fam, rl, pol)]
        addons = FAM[fam]["addons"]
        for kind, a in [("d", a) for a in addons] + [("plc", a) for a in addons if a != PLACEBO]:
            got = [(b["m"], b["st"][a]["d"], b["st"][a]["d_vec"], b["ids"]) if kind == "d" else
                   (b["m"], b["plc"][a]["t"], b["plc"][a]["vec"], b["ids"])
                   for b in bs if (a in b["st"] if kind == "d" else a in b["plc"])]
            label = f"Δ {a}" if kind == "d" else contrast_label(a)
            t = boot([g[2] for g in got])
            tc = boot_cluster([(g[3], g[2]) for g in got])
            out.append(dict(fam=fam, rl=rl, pol=pol, kind=kind, addon=a, label=label, t=t, tc=tc,
                            match=MATCH[a] if kind == "plc" else "", n_methods=len(got),
                            n_samples=sum(len(g[2]) for g in got),
                            pos=[g[0] for g in got if g[1][1] > 0], neg=[g[0] for g in got if g[1][2] < 0]))
    return out


def sec_pooled(P: List[dict]) -> List[str]:
    L = ["## 2. Pooled over methods (per ratio x policy)", "",
         "Unweighted mean over the available methods of the per-method paired Δ (vs base) and of the "
         "placebo-corrected Δ.  Stratified CI = samples resampled within method cells, cells as strata (as "
         "specified; it ignores that all method cells share the same samples, so under the usual positive "
         "cross-method correlation of per-sample difficulty it is too narrow).  Cluster CI = bench_ids resampled "
         "once, the same draw applied to every method cell.  'placebo' = how rnd's swap count relates to the add-on's "
         "(only edge − rnd is count-matched; see sections 1 / 3).  CI>0 / CI<0 = methods whose own 95% CI "
         "excludes 0.", ""]
    cols = ["family", "ratio", "policy", "contrast", "placebo", "methods", "samples", "pooled Δ [stratified 95% CI]",
            "cluster 95% CI", "#CI>0", "#CI<0", "methods CI>0", "methods CI<0"]
    L += header(cols)
    for p in P:
        if not p["n_methods"]:
            L.append(md_row([p["fam"], RL[p["rl"]], p["pol"], p["label"], p["match"] or "—", 0, 0, NA, "", "", "",
                             "", ""]))
            continue
        L.append(md_row([p["fam"], RL[p["rl"]], p["pol"], p["label"], p["match"] or "—", p["n_methods"],
                         p["n_samples"], ci(p["t"]), cir(p["tc"]), len(p["pos"]), len(p["neg"]),
                         ", ".join(p["pos"]) or "—", ", ".join(p["neg"]) or "—"]))
    L.append("")
    return L


def sec_keepall(cx: Ctx, rows: List[dict]) -> List[str]:
    L = ["## 4. Keep-all controls (all_keep, retain 1): zero-deletion floor per drop layer and policy", "",
         "Every token kept, run through the given pipeline at layer k (0 = encoder stage; 2 = fastv / dart, 16 = "
         "ivcprune drop points; 8 = in between; s2prune drops at layer 1, not covered).  Δ = paired vs the "
         "uncompressed baseline (none, retain 1).  Under reindex the M-RoPE ids of the whole sequence are replaced by "
         "0..L'-1 on all three axes, so this is the accuracy lost to the position scheme alone (the reindex floor); "
         "gather keeps the original ids and should match the baseline.", ""]
    cols = ["layer", "policy", "tag", "n", "Acc", "Acc none", "ΔAcc [95% CI]", "mIoU", "mIoU none", "ΔmIoU [95% CI]",
            "f/b"]
    L += header(cols)
    for layer in KEEPALL_LAYERS:
        for pol in POLS:
            tag = keepall_tag(layer, pol)
            O = cx.outcome(tag, 1.0)
            d = dict(section="keepall", family="keepall", method="", ratio=1.0, policy=pol, addon="all_keep",
                     set="all_keep", tag=tag, src="roles", cell_exists=int(O is not None), available=0, layer=layer,
                     base_tag="none", base_src="official")
            ids = sorted(set(O or ()) & set(cx.base or ()))
            if not ids:
                L.append(md_row([layer, pol, tag, NA] + [""] * (len(cols) - 4)))
                rows.append(d)
                continue
            x = np.array([O[i]["right"] for i in ids]); b = np.array([cx.base[i]["right"] for i in ids])
            xi = np.array([O[i]["iou"] for i in ids]); bi = np.array([cx.base[i]["iou"] for i in ids])
            t, tm = boot([x - b]), boot([xi - bi])
            fx, br = int(((b == 0) & (x == 1)).sum()), int(((b == 1) & (x == 0)).sum())
            L.append(md_row([layer, pol, tag, len(ids), f3(x.mean()), f3(b.mean()), ci(t), f3(xi.mean()),
                             f3(bi.mean()), ci(tm), f"{fx}/{br}"]))
            d.update(available=1, n=len(ids), acc=float(x.mean()), miou=float(xi.mean()), acc_base=float(b.mean()),
                     miou_base=float(bi.mean()), d_acc=t[0], d_acc_lo=t[1], d_acc_hi=t[2], d_miou=tm[0],
                     d_miou_lo=tm[1], d_miou_hi=tm[2], fixed=fx, broken=br)
            rows.append(d)
    L.append("")
    return L


def sec_summary(P: List[dict]) -> List[str]:
    L = ["## 5. Summary", ""]
    plc = [p for p in P if p["kind"] == "plc" and p["n_methods"]]
    if not plc:
        return L + ["No add-on vs placebo comparison is available yet (cells still running or missing).", ""]

    def desc(p):
        return (f"{FAM[p['fam']]['prefix']}_{p['addon']} at {RL[p['rl']]} {p['pol']} ({p['t'][0]:+.3f} "
                f"[{p['t'][1]:+.3f}, {p['t'][2]:+.3f}], cluster {cir(p['tc'])}, {len(p['pos'])}/{p['n_methods']} "
                f"methods individually above placebo, {len(p['neg'])} below)")

    def short(p):
        return f"{FAM[p['fam']]['prefix']}_{p['addon']} at {RL[p['rl']]} {p['pol']}"

    def verdict(p):          # both the stratified and the cluster CI must exclude 0
        if p["t"][1] > 0 and ok(p["tc"][1]) and p["tc"][1] > 0:
            return "beat"
        if p["t"][2] < 0 and ok(p["tc"][2]) and p["tc"][2] < 0:
            return "below"
        return "flat"

    txt = (f"Placebo-corrected effects (add-on − random-swap placebo, pooled over methods) were computed for "
           f"{len(plc)} add-on x ratio x policy combinations; a combination counts as beating (or falling below) the "
           f"placebo only when both its stratified and its cluster pooled 95% CI exclude 0.  ")
    groups = [("count-matched", "Count-matched placebo (rf_edge vs rf_rnd)"),
              ("quota-matched", "Quota-matched placebo (anc_top vs anc_rnd; rnd swaps at least as many tokens as top, "
                                "so a positive contrast may partly reflect rnd's extra swaps)"),
              ("not count-matched", "Not count-matched, indicative only (anc_lr / rf_box vs rnd: different swap "
                                    "counts)")]
    for key, title in groups:
        ps = [p for p in plc if p["match"] == key]
        if not ps:
            continue
        beat = [desc(p) for p in ps if verdict(p) == "beat"]
        below = [desc(p) for p in ps if verdict(p) == "below"]
        flat = [short(p) for p in ps if verdict(p) == "flat"]
        s = f"{title}: "
        s += ("above placebo " + "; ".join(beat) + ". ") if beat else "none above placebo. "
        if below:
            s += "Below placebo " + "; ".join(below) + ". "
        if flat:
            s += f"Not distinguishable: {', '.join(flat)}. "
        txt += s + " "
    rnd = [p for p in P if p["kind"] == "d" and p["addon"] == PLACEBO and p["n_methods"]]
    hurt = [f"{p['fam']} {RL[p['rl']]} {p['pol']}" for p in rnd if p["t"][2] < 0]
    if rnd:
        txt += ("The random-swap placebo itself costs accuracy vs base (stratified CI < 0) at " + ", ".join(hurt) +
                ", which is where the swap-count mismatch matters most."
                if hurt else "The random-swap placebo itself is not distinguishable from base anywhere.")
    txt += ("  Refill effects are bought with a second forward pass (≈ 2× compressed prefill); reindex numbers sit "
            "on the reindex zero-deletion floor of section 4 (cancelled by the same-pipeline base).")
    return L + [txt, ""]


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
    cx = Ctx(a.preds, a.roles_preds, a.split, a.model, a.sets)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    anc = [block(cx, "anchor", m, rl, pol) for m in P6_METHODS for rl in P6_R for pol in POLS]
    rf = [block(cx, "refill", m, rl, "gather") for m in P6_METHODS for rl in P6_R]
    rows: List[dict] = []
    for res in anc:
        rows += block_rows(res, "anchor")
    for res in rf:
        rows += block_rows(res, "refill")
    P = pooled(anc + rf)
    for p in P:
        rows.append(dict(section="pooled", family=p["fam"], method="pooled", ratio=P6_R[p["rl"]], policy=p["pol"],
                         addon=p["label"], available=int(p["n_methods"] > 0), n=p["n_samples"],
                         placebo_match=p["match"], n_methods=p["n_methods"], n_ci_pos=len(p["pos"]),
                         n_ci_neg=len(p["neg"]), cl_lo=p["tc"][1], cl_hi=p["tc"][2],
                         **({"d_acc": p["t"][0], "d_acc_lo": p["t"][1], "d_acc_hi": p["t"][2]} if p["kind"] == "d"
                            else {"plc_d": p["t"][0], "plc_lo": p["t"][1], "plc_hi": p["t"][2]})))
    body = sec_anchor(cx, anc) + sec_pooled(P) + sec_refill(cx, rf)
    body += sec_keepall(cx, rows)
    body += sec_summary(P)
    # distinct prediction cells (a base cell is shared by its add-on rows / the refill rows)
    cells = {}
    for r in rows:
        if r["section"] == "pooled":
            continue
        key = (r["src"], r["tag"], round(float(r["ratio"]), 5))
        cells[key] = max(cells.get(key, 0), int(r["cell_exists"]))
    n_av = sum(cells.values())
    L = [f"# P6 GT-free add-ons: anchors, refill, keep-all controls -- {a.model}", "",
         f"Population: {len(cx.pop)} single-image single-box samples with a baseline "
         f"({int(sum(o['right'] for o in (cx.base or {}).values()))} right; {cx.skipped} skipped for a grid mismatch)."
         f"  Prediction cells present: {n_av} of {len(cells)} planned; missing ones are marked '{NA}'.  Roots: "
         f"official {a.preds}, interventions {a.roles_preds}; sets {a.sets or '—'}.", "",
         "Each anchor / refill row is over one sample set (population ∩ base ∩ every available add-on cell ∩ the set "
         "files' lines; a cell still being written shrinks n of its row).  Δ = paired vs base, bootstrap 95% CI over "
         "samples (1000, seed 0); placebo-corrected = Δ(add-on) − Δ(rnd); only edge − rnd uses a count-matched "
         "placebo (top − rnd: quota-matched; lr − rnd, box − rnd: not count-matched).  Policies: gather keeps the "
         "original M-RoPE ids (tag suffix _kpid); reindex renumbers the whole sequence 0..L'-1 on all three axes and "
         "loses accuracy even without deletion (section 4), which the same-pipeline base cancels.", ""]
    md = out / f"p6_{a.model}.md"
    md.write_text("\n".join(L + body), encoding="utf-8")
    keys = CSV_KEYS + [k for k in dict.fromkeys(k for r in rows for k in r) if k not in CSV_KEYS]
    with open(out / f"p6_cells_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    print(f"[p6] {n_av}/{len(cells)} prediction cells present -> {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
