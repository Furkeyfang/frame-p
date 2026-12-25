"""Row / side profile of the official keep-sets (CPU only): E5, E5b, E0-CPU, E6-CPU.

python -m analysis.row_profile --preds $E/preds/v2 --split $E/data/v2_dev.jsonl --model qwen2.5-vl-7b \
    --model-path $E/models/Qwen2.5-VL-7B-Instruct --out $E/reports/e5

Read-only on the predictions, the split and the model's config.json / tokenizer (no weights, no GPU).

Population: single-image single-box samples of --split with an error-free baseline (tag none, retain 1) whose token
grid (visual_grids[0][1:], else token_anatomy.token_grid) matches n_visual_tokens_full; right = fate 'right'
(IoU >= 0.5), base-right = right without compression.  Official cells: tag <m> (reindex) / <m>_kpid (gather) of every
method of GROUPS (random: random_s<k> / random_kpid_s<k>; E5 and E6 use seed 0, E5b every seed of --random-seeds) at
the ratios 1/3, 2/9, 1/9, 1/18 (retain files matched to 1e-4).  A row enters its cell when it has no error and its
keep-set lies on the baseline grid.  K = kept_indices (for the multi-stage methods pdrop / sparsevlm the LAST stage;
their first stage, stage_kept[0], is profiled as the extra row '<m> [stage 1]', never pooled), G = GT tokens
(token_roles g_edge U g_core), R0 / LR / C0 / CL = row 0 / last row / column 0 / last column of the (gh, gw) grid.

E5 (side profile).  Per (sample, cell): kept fraction kf = |K| / N; side rate = kept fraction of the side; enrichment
= side rate / kf (1 = uniform); row 0 bg / last row bg = kept fraction of R0 \\ G (LR \\ G) / kept fraction of all
non-GT tokens (nan when either set is empty or no non-GT token is kept); # row 0 = |K n R0| (gw = row length);
mean y / mean x = mean of (r + 0.5) / gh and (c + 0.5) / gw over the kept tokens (0 = top / left; a uniform keep
gives 0.5); decile profile: row r lies in decile floor(10 (r + 0.5) / gh) (columns alike), decile enrichment = kept
fraction of the decile's tokens / kf (nan for a decile with no row on that grid; mean over the samples that have it).
Per cell: mean over samples with the bootstrap 95% CI over samples (p6_summary.boot, 1000 resamples, seed 0).
Groups: text-attention scoring (fastv, sparsevlm, pdrop), other LLM-layer (dart, s2prune, ivcprune), encoder-stage
(vispruner, visionzip, divprune, cdpruner), reference (grid, random); group value = unweighted mean over the group's
cells with a bootstrap clustered by sample (p6_summary.boot_cluster); row 0 − last row and col 0 − last col are
per-sample differences of the enrichments.

E5b (row-0 coverage at fixed target recall).  Base-right samples of each cell; recall = |K n G| / |G| in the bins
[0, .25), [.25, .5), [.5, .75), [.75, 1), {1}; coverage x = kept fraction of R0 \\ G (sample left out when G covers
all of row 0).  High / low coverage: split at the cell's median of x -- high = x > median, or high = x >= median
when that leaves the smaller group larger (ties at the median); recorded per cell; a cell with constant x adds
nothing.  Effect = Mantel-Haenszel risk difference P(right | high) − P(right | low) over the strata (cell, recall bin)
(weight n_high n_low / (n_high + n_low)), and the threshold-free pooled within-stratum OLS slope of right on x
(Σ_s cov_s / Σ_s var_s: ΔP(right) from none to all of R0 \\ G kept); 95% CI = bootstrap clustered by sample (all
pooled cells resampled with one draw of samples, 1000 replicates, seed 0, percentiles over the replicates where the
estimate exists).  Subsets: all samples / GT box not touching row 0.  Control: the same with the last row (LR \\ G;
subset GT not touching the last row); and the reindex cells.  Pools: the three method groups, the ten pruning methods
(all ratios, and per ratio), grid, random (all seeds).  A descriptive table gives P(right) by recall bin x coverage
bin (0, (0, 1/3], (1/3, 2/3], (2/3, 1]) for the pruning methods pooled.

E0-CPU (IVC-Prune's position-only tokens).  Image-token M-RoPE ids (t, h, w) = (s, s + r, s + c), s = number of
tokens before the first <|image_pad|> of the harness prompt (Qwen25VL.build_messages + the processor's chat
template; the image precedes the text, so s is the same for every sample: counted over the population), verified
against transformers' Qwen2_5_VLModel.get_rope_index on every grid of the population; rotary inv_freq = theta^(-2i /
head_dim) (theta = rope_theta, head_dim = hidden_size / num_attention_heads from config.json).  Scores: mean cos /
mean sin of the un-sectioned (3, N, head_dim) rotation over the 3 axes and all head dims (mrope_section is reported
but does not enter), at three precisions -- 'float64' exact; 'harness' = eval/models/qwen25vl._ivc_scores on the
adapter's bf16 rotary output (cos / sin cast to bf16, mean in float); 'official' = ivcp_select's bf16 mean of those
values (mean cast to bf16; many ties) -- each checked against transformers' Qwen2_5_VLRotaryEmbedding (+ _ivc_scores).
IVC sets = top round(N * (0.2 * ratio)) by cos and by sin (eval/methods/ivcprune.py), scores rounded to 1e-9, ties
to the lower flat index (the order the official cells' torch.topk shows on tied bf16 scores).  Shares of the sets
in row 0 / column 0 / the top-left quadrant ((r + 0.5) / gh < 0.5 and (c + 0.5) / gw < 0.5) / the border, against
the same regions' share of the grid.  Consistency with the official cells ivcprune_kpid / ivcprune (ratio = the
row's retain): the union of the official-precision sets inside kept_indices (exact reconstruction); a tie-aware
check that does not assume the tie order (t = the n-th largest official score: every token scoring > t kept and at
least n tokens scoring >= t kept), per ranking; the harness- and float64-precision sets inside kept_indices.

E6-CPU (resize vs grid).  Paired on the common samples: Acc@0.5 = mean right, mIoU = mean IoU (fate; nan -> 0),
Δ resize − grid / grid_kpid with the paired bootstrap 95% CI (p6_summary.boot); tokens = n_visual_tokens_full of
the resize row vs |K| of the grid row.  Row 0 in the uniform grid: from the code (eval/methods/baselines.
uniform_grid_indices with n_keep = max(1, ceil(N ratio)) on every population grid and ratio) and from the stored
kept_indices; only if some samples lack row 0 are samples with vs without row 0 compared within image-grid strata
(Mantel-Haenszel risk difference, cluster bootstrap).

Outputs <out>/row_profile_<model>.md (answer summary, then one section per experiment) and
<out>/row_profile_<model>.csv (one row per table line; column 'section').
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis.p6_summary import boot, boot_cluster, ci, f3, find_ratio, header, md_row, ok
from analysis.token_anatomy import fate, token_grid
from analysis.token_roles import ROLES, role_map
from eval.schema import load_samples, read_jsonl

GROUPS = {"text-attention": ("fastv", "sparsevlm", "pdrop"), "other LLM-layer": ("dart", "s2prune", "ivcprune"),
          "encoder-stage": ("vispruner", "visionzip", "divprune", "cdpruner"), "reference": ("grid", "random")}
METHODS = [m for ms in GROUPS.values() for m in ms]
GROUP_OF = {m: g for g, ms in GROUPS.items() for m in ms}
PRUNING = [m for m in METHODS if GROUP_OF[m] != "reference"]
RATIOS = {"1/3": 1 / 3, "2/9": 2 / 9, "1/9": 1 / 9, "1/18": 1 / 18}
POLS = ("gather", "reindex")
MULTI_STAGE = ("pdrop", "sparsevlm")
SIDES = ("top", "bottom", "left", "right")
SIDE_TXT = {"top": "row 0", "bottom": "last row", "left": "col 0", "right": "last col"}
N_DEC = 10
REC_EDGES = (0.25, 0.5, 0.75, 1.0)
REC_NAMES = ("[0,.25)", "[.25,.5)", "[.5,.75)", "[.75,1)", "1")
COV_NAMES = ("0", "(0,1/3]", "(1/3,2/3]", "(2/3,1]")
REGIONS = ("row0", "col0", "topleft", "border")
IVC_SETS = ("cos", "sin", "union")
IVC_PRECISIONS = ("official", "harness")
DEFAULT_PREFIX = 15        # tokens before the first <|image_pad|> of the Qwen2.5-VL harness prompt (verified 2026-10-28)
DEFAULT_THETA, DEFAULT_HEAD_DIM = 1_000_000.0, 128
N_BOOT, SEED = 1000, 0
FEATS = (["kf", "n_kept", "gh", "gw"] + [f"rate_{k}" for k in SIDES] + [f"enr_{k}" for k in SIDES]
         + ["enr_top_bg", "enr_bottom_bg", "n_row0", "mean_y", "mean_x"]
         + [f"{a}_{q}_d{d}" for a in ("row", "col") for q in ("kf", "enr") for d in range(N_DEC)]
         + ["recall", "cov_top", "cov_bottom", "touch_top", "touch_bottom", "d_tb", "d_lr", "right", "iou"])
FI = {k: i for i, k in enumerate(FEATS)}
NAN = float("nan")


# ----------------------------------------------------------------------------- formatting

def f2(v) -> str:
    return f"{v:.2f}" if ok(v) and math.isfinite(v) else "—"


def eci(t) -> str:
    """'m [lo, hi]' with 2 decimals (enrichments)."""
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]" if t and ok(t[0]) and math.isfinite(t[0]) else "—"


def sci(t) -> str:
    """signed 'm [lo, hi]' with 2 decimals."""
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]" if t and ok(t[0]) and math.isfinite(t[0]) else "—"


def pct(v) -> str:
    return f"{100 * v:.1f}%" if ok(v) and math.isfinite(v) else "—"


def sig(t) -> str:
    if not t or not ok(t[1]) or not math.isfinite(t[1]):
        return "no estimate"
    return "CI > 0" if t[1] > 0 else ("CI < 0" if t[2] < 0 else "CI includes 0")


# ----------------------------------------------------------------------------- data access

def cell_tag(m: str, pol: str, seed: int = 0) -> str:
    if m == "random":
        return f"random_kpid_s{seed}" if pol == "gather" else f"random_s{seed}"
    return f"{m}_kpid" if pol == "gather" else m


def load_tag(root: Path, model: str, tag: str) -> Dict[float, Dict[str, dict]]:
    """{retain: {bench_id: pred}} of one tag directory (empty when absent)."""
    out: Dict[float, Dict[str, dict]] = {}
    for f in sorted((Path(root) / model / tag).glob("retain*.jsonl")):
        out[float(f.stem.replace("retain", ""))] = {p["bench_id"]: p for p in read_jsonl(f)}
    return out


def grid_of(p: dict, s, model: str) -> Optional[Tuple[int, int]]:
    if p.get("visual_grids"):
        return tuple(int(v) for v in p["visual_grids"][0][1:])
    try:
        return token_grid(s, model)
    except KeyError:
        return None


class Pop:
    """Population (sorted bench_ids), token grids, GT masks and base-right set; tag files are read lazily and
    cached."""

    def __init__(self, preds, split, model: str):
        self.root, self.model = Path(preds), model
        self.S = {s.bench_id: s for s in load_samples(split)
                  if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
        self._tags: Dict[str, Dict[float, Dict[str, dict]]] = {}
        base = find_ratio(self.tag("none"), 1.0)
        if not base:
            raise SystemExit("baseline (tag none, ratio 1) missing in --preds")
        self.grid, self.G, self.base_right = {}, {}, set()
        self.skipped = 0
        for b, p in base.items():
            s = self.S.get(b)
            if s is None or p.get("error"):
                continue
            g = grid_of(p, s, model)
            if g is None or p.get("n_visual_tokens_full") not in (None, g[0] * g[1]):
                self.skipped += 1
                continue
            self.grid[b] = g
            self.G[b] = np.isin(role_map(s, *g), [ROLES["g_edge"], ROLES["g_core"]])
            if fate(p, s)[0] == "right":
                self.base_right.add(b)
        self.pop = sorted(self.grid)
        self.sid = {b: i for i, b in enumerate(self.pop)}

    def tag(self, tag: str) -> Dict[float, Dict[str, dict]]:
        if tag not in self._tags:
            self._tags[tag] = load_tag(self.root, self.model, tag)
        return self._tags[tag]

    def cell(self, tag: str, r: float) -> Optional[Dict[str, dict]]:
        return find_ratio(self.tag(tag), r)

    def mask(self, b: str, p: dict, ki) -> Optional[np.ndarray]:
        """(gh, gw) kept mask of the index list ki on b's baseline grid, or None (missing / off-grid)."""
        gh, gw = self.grid[b]
        n = gh * gw
        if not ki or p.get("n_visual_tokens_full") not in (None, n) or max(ki) >= n or min(ki) < 0:
            return None
        K = np.zeros(n, dtype=bool)
        K[np.asarray(ki, dtype=int)] = True
        return K.reshape(gh, gw)


# ----------------------------------------------------------------------------- per-sample features

@lru_cache(maxsize=None)
def deciles(n: int) -> np.ndarray:
    """decile of each of n rows (or columns): floor(10 (i + 0.5) / n)."""
    return np.floor(N_DEC * (np.arange(n) + 0.5) / n).astype(int)


def side_features(K: np.ndarray, G: np.ndarray) -> Dict[str, float]:
    """E5 / E5b features of one (gh, gw) kept mask K with GT mask G (see the module docstring)."""
    gh, gw = K.shape
    kf = float(K.mean())
    f: Dict[str, float] = {"kf": kf, "n_kept": float(K.sum()), "gh": float(gh), "gw": float(gw)}
    for k, v in (("top", K[0]), ("bottom", K[-1]), ("left", K[:, 0]), ("right", K[:, -1])):
        f[f"rate_{k}"] = float(v.mean())
        f[f"enr_{k}"] = f[f"rate_{k}"] / kf if kf > 0 else NAN
    f["d_tb"] = f["enr_top"] - f["enr_bottom"]
    f["d_lr"] = f["enr_left"] - f["enr_right"]
    bg = ~G
    bgr = float(K[bg].mean()) if bg.any() else NAN
    for k, row in (("top", 0), ("bottom", gh - 1)):
        m = bg[row]
        f[f"enr_{k}_bg"] = float(K[row][m].mean()) / bgr if m.any() and ok(bgr) and bgr > 0 else NAN
    f["n_row0"] = float(K[0].sum())
    rr, cc = np.nonzero(K)
    f["mean_y"] = float(((rr + 0.5) / gh).mean()) if len(rr) else NAN
    f["mean_x"] = float(((cc + 0.5) / gw).mean()) if len(cc) else NAN
    for a, lab in ((deciles(gh), "row"), (deciles(gw), "col")):
        for d in range(N_DEC):
            sel = a == d
            v = (float(K[sel].mean()) if lab == "row" else float(K[:, sel].mean())) if sel.any() else NAN
            f[f"{lab}_kf_d{d}"] = v
            f[f"{lab}_enr_d{d}"] = v / kf if ok(v) and kf > 0 else NAN
    f["recall"] = float(K[G].mean()) if G.any() else NAN
    for k, row in (("top", 0), ("bottom", gh - 1)):
        m = ~G[row]
        f[f"cov_{k}"] = float(K[row][m].mean()) if m.any() else NAN
        f[f"touch_{k}"] = float(G[row].any())
    return f


# ----------------------------------------------------------------------------- cells

def make_cell(pop: Pop, pol: str, m: str, rl: str, r: float, seed: int = 0, stage: int = 0) -> dict:
    """One official cell: ids (sorted bench_ids) and X (len(ids), len(FEATS)) feature rows; stage 1 = stage_kept[0]."""
    tag = cell_tag(m, pol, seed)
    c = dict(policy=pol, method=m, group=GROUP_OF[m], rl=rl, ratio=r, seed=seed, stage=stage, tag=tag, ids=[],
             X=np.zeros((0, len(FEATS))), n_err=0, n_invalid=0, available=False)
    rows = pop.cell(tag, r)
    if rows is None:
        return c
    ids, X = [], []
    for b in pop.pop:
        p = rows.get(b)
        if p is None:
            continue
        if p.get("error"):
            c["n_err"] += 1
            continue
        ki = p.get("kept_indices") if stage == 0 else (p.get("stage_kept") or [None])[0]
        K = pop.mask(b, p, ki)
        if K is None:
            c["n_invalid"] += 1
            continue
        fa, iou = fate(p, pop.S[b])
        f = side_features(K, pop.G[b])
        f.update(right=float(fa == "right"), iou=float(iou))
        ids.append(b)
        X.append([f[k] for k in FEATS])
    if ids:
        c.update(ids=ids, X=np.asarray(X, dtype=float), available=True)
    return c


def col(c: dict, k: str) -> np.ndarray:
    return c["X"][:, FI[k]]


def label(c: dict) -> str:
    s = c["method"] + (" [stage 1]" if c["stage"] else "")
    return s + (f" s{c['seed']}" if c["method"] == "random" and c["seed"] else "")


def build_cells(pop: Pop, seeds: Sequence[int]) -> List[dict]:
    cells = []
    for pol in POLS:
        for m in METHODS:
            for rl, r in RATIOS.items():
                for seed in (seeds if m == "random" else (0,)):
                    for st in ((0, 1) if m in MULTI_STAGE else (0,)):
                        cells.append(make_cell(pop, pol, m, rl, r, seed, st))
    return cells


def finite(c: dict, k: str):
    """(ids, values) of c restricted to finite values of feature k."""
    v = col(c, k)
    m = np.isfinite(v)
    return [b for b, keep in zip(c["ids"], m) if keep], v[m]


def boot1(c: dict, k: str, n_boot: int = N_BOOT):
    _, v = finite(c, k)
    return boot([v], n_boot, SEED) if len(v) else (NAN, NAN, NAN)


def bootc(cells: Sequence[dict], k: str, n_boot: int = N_BOOT):
    return boot_cluster([finite(c, k) for c in cells], n_boot, SEED)


# ----------------------------------------------------------------------------- E5

E5_COLS = ["group", "method", "ratio", "n", "kept", "row 0", "last row", "col 0", "last col", "row 0 bg",
           "last row bg", "# row 0 / gw", "mean y", "mean x"]


def e5_rows(cells: List[dict], pol: str, n_boot: int = N_BOOT) -> List[dict]:
    out = []
    for c in cells:
        if c["policy"] != pol or c["seed"] != 0 or not c["available"]:
            continue
        d = dict(section="E5_cell", policy=pol, group=c["group"], method=label(c), tag=c["tag"], ratio=c["ratio"],
                 rl=c["rl"], stage=c["stage"], n=len(c["ids"]), n_err=c["n_err"], n_invalid=c["n_invalid"])
        for k in SIDES:
            t = boot1(c, f"enr_{k}", n_boot)
            d.update({f"enr_{k}": t[0], f"enr_{k}_lo": t[1], f"enr_{k}_hi": t[2]})
        for k in ["kf", "enr_top_bg", "enr_bottom_bg", "n_row0", "gw", "gh", "mean_y", "mean_x"] + \
                [f"{a}_{q}_d{i}" for a in ("row", "col") for q in ("kf", "enr") for i in range(N_DEC)]:
            v = col(c, k)
            d[k] = float(np.nanmean(v)) if np.isfinite(v).any() else NAN
        out.append(d)
    return out


def e5_table(rows: List[dict]) -> List[str]:
    L = header(E5_COLS)
    for d in rows:
        L.append(md_row([d["group"], d["method"], d["rl"], d["n"], f3(d["kf"])]
                        + [eci((d[f"enr_{k}"], d[f"enr_{k}_lo"], d[f"enr_{k}_hi"])) for k in SIDES]
                        + [f2(d["enr_top_bg"]), f2(d["enr_bottom_bg"]), f"{f2(d['n_row0'])} / {f2(d['gw'])}",
                           f3(d["mean_y"]), f3(d["mean_x"])]))
    return L + [""]


def group_rows(cells: List[dict], n_boot: int = N_BOOT) -> List[dict]:
    out = []
    for pol in POLS:
        for g in GROUPS:
            for rl in list(RATIOS) + ["all"]:
                cs = [c for c in cells if c["policy"] == pol and c["group"] == g and c["seed"] == 0
                      and c["stage"] == 0 and c["available"] and (rl == "all" or c["rl"] == rl)]
                d = dict(section="E5_group", policy=pol, group=g, rl=rl, cells=len(cs))
                for k in [f"enr_{s}" for s in SIDES] + ["d_tb", "d_lr", "mean_y", "mean_x"]:
                    t = bootc(cs, k, n_boot) if cs else (NAN, NAN, NAN)
                    d.update({k: t[0], f"{k}_lo": t[1], f"{k}_hi": t[2]})
                out.append(d)
    return out


def tri(d: dict, k: str):
    return d[k], d[f"{k}_lo"], d[f"{k}_hi"]


def group_table(rows: List[dict]) -> List[str]:
    cols = ["policy", "group", "ratio", "cells", "row 0", "last row", "col 0", "last col", "row 0 − last row",
            "col 0 − last col", "mean y", "mean x"]
    L = header(cols)
    for d in rows:
        if not d["cells"]:
            continue
        L.append(md_row([d["policy"], d["group"], d["rl"], d["cells"]]
                        + [eci(tri(d, f"enr_{s}")) for s in SIDES]
                        + [sci(tri(d, "d_tb")), sci(tri(d, "d_lr")), eci(tri(d, "mean_y")), eci(tri(d, "mean_x"))]))
    return L + [""]


def decile_table(rows: List[dict], axis: str) -> List[str]:
    L = header(["group", "method", "ratio"] + [f"d{i}" for i in range(N_DEC)])
    for d in rows:
        L.append(md_row([d["group"], d["method"], d["rl"]] + [f2(d[f"{axis}_enr_d{i}"]) for i in range(N_DEC)]))
    return L + [""]


def verdict(d: dict) -> str:
    """'top-left' / 'bottom' / ... from the CIs of row 0 − last row and col 0 − last col."""
    tb, lr = tri(d, "d_tb"), tri(d, "d_lr")
    v = "top" if ok(tb[1]) and tb[1] > 0 else ("bottom" if ok(tb[2]) and tb[2] < 0 else "neither top nor bottom")
    h = "left" if ok(lr[1]) and lr[1] > 0 else ("right" if ok(lr[2]) and lr[2] < 0 else "")
    return v + ("-" + h if h and v in ("top", "bottom") else (f", {h}" if h else ""))


def e5_text(groups: List[dict], rows_g: List[dict]) -> str:
    G = {(d["policy"], d["group"], d["rl"]): d for d in groups}
    parts = []
    for g in GROUPS:
        d = G.get(("gather", g, "all"))
        if not d or not d["cells"]:
            continue
        parts.append(f"{g} ({d['cells']} gather cells, 4 ratios): row 0 ×{eci(tri(d, 'enr_top'))}, last row "
                     f"×{eci(tri(d, 'enr_bottom'))}, col 0 ×{eci(tri(d, 'enr_left'))}, last col "
                     f"×{eci(tri(d, 'enr_right'))}, mean kept height {f3(d['mean_y'])} (0 = top) -> {verdict(d)}")
    ta = [d for d in rows_g if d["group"] == "text-attention" and d["rl"] == "1/9" and not d["stage"]]
    per = "; ".join(f"{d['method']} row 0 ×{f2(d['enr_top'])} / last row ×{f2(d['enr_bottom'])} / mean y "
                    f"{f3(d['mean_y'])}" for d in ta)
    s = "Side enrichment (side keep rate / overall keep rate; 1 = uniform): " + "; ".join(parts) + "."
    if per:
        s += f"  Text-attention methods at 1/9 (gather): {per}."
    return s


# ----------------------------------------------------------------------------- E5b

def recall_bin(x: np.ndarray) -> np.ndarray:
    """[0, .25) -> 0, [.25, .5) -> 1, [.5, .75) -> 2, [.75, 1) -> 3, 1 -> 4."""
    return np.digitize(x, REC_EDGES)


def split_high(x: np.ndarray):
    """Median split of x -> (hi 0/1 array, median, rule) or None when x is constant.  rule '>': high = x > median;
    '>=': high = x >= median, used only when it leaves the smaller of the two groups larger."""
    x = np.asarray(x, dtype=float)
    if not len(x):
        return None
    med = float(np.median(x))
    a, b = x > med, x >= med
    ka, kb = min(a.sum(), (~a).sum()), min(b.sum(), (~b).sum())
    if max(ka, kb) == 0:
        return None
    return ((a if ka >= kb else b).astype(int), med, ">" if ka >= kb else ">=")


def strat_effect(sid, strat, x, y, hi, n_boot: int = N_BOOT, seed: int = SEED, chunk: int = 100) -> dict:
    """Within-stratum effect of a coverage x (and its high / low split hi in {0, 1}) on a 0/1 outcome y.
    mh = Mantel-Haenszel risk difference Σ_s w_s (p_hi,s − p_lo,s) / Σ_s w_s, w_s = n_hi,s n_lo,s / (n_hi,s + n_lo,s);
    slope = Σ_s cov_s(x, y) / Σ_s var_s(x) (pooled within-stratum OLS slope).  95% CIs: bootstrap clustered by sid
    (multiplicity weights on the distinct sids, the same draw for every row of a sid), percentiles over the
    replicates where the estimate exists.  -> dict(n, n_hi, n_lo, p_hi, p_lo, n_samples, strata_mh, strata_slope,
    mh=(est, lo, hi), slope=(est, lo, hi))"""
    sid, strat = np.asarray(sid, dtype=int), np.asarray(strat, dtype=int)
    x, y, hi = (np.asarray(v, dtype=float) for v in (x, y, hi))
    out = dict(n=len(y), n_hi=int((hi == 1).sum()), n_lo=int((hi == 0).sum()),
               p_hi=float(y[hi == 1].mean()) if (hi == 1).any() else NAN,
               p_lo=float(y[hi == 0].mean()) if (hi == 0).any() else NAN, n_samples=len(set(sid.tolist())),
               strata_mh=0, strata_slope=0, mh=(NAN, NAN, NAN), slope=(NAN, NAN, NAN))
    if not len(y):
        return out
    o = np.argsort(strat, kind="stable")
    sid, strat, x, y, hi = sid[o], strat[o], x[o], y[o], hi[o]
    starts = np.flatnonzero(np.r_[True, strat[1:] != strat[:-1]])
    h1, h0 = (hi == 1).astype(float), (hi == 0).astype(float)
    cols = [h1, h1 * y, h0, h0 * y, np.ones_like(x), x, y, x * x, x * y]

    def stats(w):
        n1, s1, n0, s0, sw, sx, sy, sxx, sxy = (np.add.reduceat(w * v, starts, axis=1) for v in cols)
        with np.errstate(divide="ignore", invalid="ignore"):
            both = (n1 > 0) & (n0 > 0)
            wm = np.where(both, n1 * n0 / np.where(both, n1 + n0, 1.0), 0.0)
            dd = np.where(both, s1 / np.where(both, n1, 1.0) - s0 / np.where(both, n0, 1.0), 0.0)
            sws = np.where(sw > 0, sw, 1.0)
            cov = np.where(sw > 0, sxy - sx * sy / sws, 0.0)
            var = np.where(sw > 0, sxx - sx * sx / sws, 0.0)
            var = np.where(var > 1e-12, var, 0.0)
            cov = np.where(var > 0, cov, 0.0)
            tw, tv = wm.sum(1), var.sum(1)
            mh = np.where(tw > 0, (wm * dd).sum(1) / np.where(tw > 0, tw, 1.0), np.nan)
            sl = np.where(tv > 0, cov.sum(1) / np.where(tv > 0, tv, 1.0), np.nan)
        return mh, sl, int(both[0].sum()), int((var[0] > 0).sum())

    mh0, sl0, out["strata_mh"], out["strata_slope"] = stats(np.ones((1, len(y))))
    uniq, inv = np.unique(sid, return_inverse=True)
    rng = np.random.default_rng(seed)
    MH, SL = [], []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        draws = rng.integers(0, len(uniq), (b, len(uniq))) + np.arange(b)[:, None] * len(uniq)
        Wc = np.bincount(draws.ravel(), minlength=b * len(uniq)).reshape(b, len(uniq)).astype(float)
        mh, sl, _, _ = stats(Wc[:, inv])
        MH.append(mh); SL.append(sl)
    for key, est, reps in (("mh", mh0[0], np.concatenate(MH)), ("slope", sl0[0], np.concatenate(SL))):
        reps = reps[np.isfinite(reps)]
        if np.isfinite(est) and len(reps):
            lo, hi_ = np.percentile(reps, [2.5, 97.5])
            out[key] = (float(est), float(lo), float(hi_))
    return out


def e5b_cell(pop: Pop, c: dict, side: str, subset: str):
    """Base-right rows of cell c with a finite coverage of the side (subset 'notouch': GT box not touching it)
    -> (sids, recall bins, x, y, split) or None."""
    if not c["available"]:
        return None
    x, rec, y = col(c, f"cov_{side}"), col(c, "recall"), col(c, "right")
    touch = col(c, f"touch_{side}")
    m = np.array([b in pop.base_right for b in c["ids"]]) & np.isfinite(x) & np.isfinite(rec)
    if subset == "notouch":
        m &= touch == 0
    if not m.any():
        return None
    sids = np.array([pop.sid[b] for b, k in zip(c["ids"], m) if k])
    sp = split_high(x[m])
    return sids, recall_bin(rec[m]), x[m], y[m], sp


def pooled_effect(parts, n_boot: int, seed: int) -> dict:
    """parts = e5b_cell results; strata = (cell, recall bin); cells with a constant coverage are dropped."""
    sid, st, x, y, hi = [], [], [], [], []
    used = 0
    for i, p in enumerate(parts):
        if p is None or p[4] is None:
            continue
        used += 1
        sid.append(p[0]); st.append(i * len(REC_NAMES) + p[1]); x.append(p[2]); y.append(p[3]); hi.append(p[4][0])
    if not used:
        r = strat_effect([], [], [], [], [], n_boot, seed)
    else:
        r = strat_effect(np.concatenate(sid), np.concatenate(st), np.concatenate(x), np.concatenate(y),
                         np.concatenate(hi), n_boot, seed)
    r["cells"] = used
    return r


def e5b_pools(cells: List[dict], pol: str) -> List[Tuple[str, List[dict]]]:
    cs = [c for c in cells if c["policy"] == pol and c["stage"] == 0 and c["available"]]
    pools = [(g, [c for c in cs if c["group"] == g]) for g in GROUPS if g != "reference"]
    pools.append(("pruning methods (10)", [c for c in cs if c["method"] in PRUNING]))
    for rl in RATIOS:
        pools.append((f"pruning methods, {rl}", [c for c in cs if c["method"] in PRUNING and c["rl"] == rl]))
    pools.append(("grid", [c for c in cs if c["method"] == "grid"]))
    seeds = sorted({c["seed"] for c in cs if c["method"] == "random"})
    pools.append((f"random (seeds {','.join(map(str, seeds))})", [c for c in cs if c["method"] == "random"]))
    return pools


E5B_COLS = ["policy", "pool", "cells", "n", "samples", "n high / low", "P(right) high / low", "strata",
            "Δ high − low (MH) [95% CI]", "slope [95% CI]"]


def e5b_section(pop: Pop, cells: List[dict], n_boot: int, seed: int, csv_rows: List[dict]):
    L, res = [], {}
    sub_txt = {"all": "all base-right samples", "notouch": "GT box not touching that row"}
    for side in ("top", "bottom"):
        for subset in ("all", "notouch"):
            L += [f"### {SIDE_TXT[side]} coverage, {sub_txt[subset]}", ""] + header(E5B_COLS)
            for pol in POLS:
                for name, cs in e5b_pools(cells, pol):
                    r = pooled_effect([e5b_cell(pop, c, side, subset) for c in cs], n_boot, seed)
                    res[(side, subset, pol, name)] = r
                    csv_rows.append(dict(section="E5b_pool", side=side, subset=subset, policy=pol, pool=name,
                                         cells=r["cells"], n=r["n"], samples=r["n_samples"], n_high=r["n_hi"],
                                         n_low=r["n_lo"], p_high=r["p_hi"], p_low=r["p_lo"],
                                         strata=r["strata_mh"], mh=r["mh"][0], mh_lo=r["mh"][1], mh_hi=r["mh"][2],
                                         slope=r["slope"][0], slope_lo=r["slope"][1], slope_hi=r["slope"][2]))
                    L.append(md_row([pol, name, r["cells"], r["n"], r["n_samples"], f"{r['n_hi']} / {r['n_lo']}",
                                     f"{f3(r['p_hi'])} / {f3(r['p_lo'])}", r["strata_mh"], ci(r["mh"]),
                                     ci(r["slope"])]))
            L.append("")
    return L, res


def e5b_cells_section(pop: Pop, cells: List[dict], n_boot: int, seed: int, csv_rows: List[dict]) -> List[str]:
    cols = ["cell", "ratio", "n", "median x", "rule", "n high / low", "P(right) high / low",
            "Δ high − low (MH) [95% CI]", "slope [95% CI]"]
    L = header(cols)
    for side in ("top", "bottom"):
        for subset in ("all", "notouch"):
            for c in cells:
                if c["stage"] or not c["available"]:
                    continue
                p = e5b_cell(pop, c, side, subset)
                r = pooled_effect([p], n_boot, seed)
                sp = p[4] if p is not None else None
                csv_rows.append(dict(section="E5b_cell", side=side, subset=subset, policy=c["policy"],
                                     group=c["group"], method=label(c), tag=c["tag"], ratio=c["ratio"], rl=c["rl"],
                                     n=r["n"], median=sp[1] if sp else NAN, rule=sp[2] if sp else "constant",
                                     n_high=r["n_hi"], n_low=r["n_lo"], p_high=r["p_hi"], p_low=r["p_lo"],
                                     mh=r["mh"][0], mh_lo=r["mh"][1], mh_hi=r["mh"][2], slope=r["slope"][0],
                                     slope_lo=r["slope"][1], slope_hi=r["slope"][2]))
                if side == "top" and subset == "all" and c["policy"] == "gather":
                    L.append(md_row([f"{c['tag']}", c["rl"], r["n"], f2(sp[1]) if sp else "—",
                                     sp[2] if sp else "constant", f"{r['n_hi']} / {r['n_lo']}",
                                     f"{f3(r['p_hi'])} / {f3(r['p_lo'])}", ci(r["mh"]), ci(r["slope"])]))
    return L + [""]


def coverage_bins(x: np.ndarray) -> np.ndarray:
    """0 -> 0, (0, 1/3] -> 1, (1/3, 2/3] -> 2, (2/3, 1] -> 3."""
    return np.where(x <= 0, 0, np.digitize(x, [1 / 3 + 1e-12, 2 / 3 + 1e-12], right=False) + 1)


def e5b_descriptive(pop: Pop, cells: List[dict], csv_rows: List[dict]) -> List[str]:
    L = []
    for side in ("top", "bottom"):
        for pol in POLS:
            cs = [c for c in cells if c["policy"] == pol and c["stage"] == 0 and c["method"] in PRUNING]
            parts = [p for p in (e5b_cell(pop, c, side, "all") for c in cs) if p is not None]
            if not parts:
                continue
            rb = np.concatenate([p[1] for p in parts]); x = np.concatenate([p[2] for p in parts])
            y = np.concatenate([p[3] for p in parts])
            cb = coverage_bins(x)
            L += [f"P(right) [n], {pol}, pruning methods pooled (all ratios), {SIDE_TXT[side]} coverage "
                  f"(kept fraction of the non-GT tokens of {SIDE_TXT[side]}):", ""]
            L += header(["target recall"] + [f"coverage {n}" for n in COV_NAMES])
            for i, rn in enumerate(REC_NAMES):
                row = [rn]
                for j, cn in enumerate(COV_NAMES):
                    m = (rb == i) & (cb == j)
                    row.append(f"{y[m].mean():.3f} [{int(m.sum())}]" if m.sum() >= 10 else f"— [{int(m.sum())}]")
                    csv_rows.append(dict(section="E5b_bins", side=side, policy=pol, recall_bin=rn, coverage_bin=cn,
                                         n=int(m.sum()), p_right=float(y[m].mean()) if m.any() else NAN))
                L.append(md_row(row))
            L.append("")
    return L


def e5b_text(res: dict) -> str:
    def g(side, subset, pol, pool):
        r = res.get((side, subset, pol, pool))
        return f"{ci(r['mh'])} ({sig(r['mh'])}; slope {ci(r['slope'])})" if r and ok(r["mh"][0]) else "no estimate"
    rnd = next((k[3] for k in res if k[3].startswith("random")), "random")
    P = "pruning methods (10)"
    return (f"Base-right samples, within (cell, target-recall bin): P(right) of high minus low coverage of the non-GT "
            f"row-0 tokens, pruning methods pooled, gather: {g('top', 'all', 'gather', P)}; GT not touching row 0: "
            f"{g('top', 'notouch', 'gather', P)}.  Last-row control (gather): {g('bottom', 'all', 'gather', P)}; "
            f"GT not touching the last row: {g('bottom', 'notouch', 'gather', P)}.  Reindex, row 0: "
            f"{g('top', 'all', 'reindex', P)}; last row: {g('bottom', 'all', 'reindex', P)}.  Random cells "
            f"(coverage independent of content), gather row 0: {g('top', 'all', 'gather', rnd)}; last row: "
            f"{g('bottom', 'all', 'gather', rnd)}.")


# ----------------------------------------------------------------------------- E0-CPU: IVC-Prune position tokens

def rope_image_ids(s: int, gh: int, gw: int) -> np.ndarray:
    """(3, gh*gw) M-RoPE (t, h, w) ids of a single image's tokens in raster order after an s-token text prefix."""
    r, c = np.divmod(np.arange(gh * gw), gw)
    return np.stack([np.full(gh * gw, s), s + r, s + c]).astype(np.int64)


def inv_freq(theta: float, head_dim: int, dtype=np.float64) -> np.ndarray:
    return (1.0 / (dtype(theta) ** (np.arange(0, head_dim, 2).astype(dtype) / dtype(head_dim)))).astype(dtype)


def to_bf16(x) -> np.ndarray:
    """Round float32 values to bfloat16 (round to nearest, ties to even), returned as float32."""
    b = np.ascontiguousarray(np.asarray(x, dtype=np.float32)).view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return b.astype(np.uint32).view(np.float32)


@lru_cache(maxsize=None)
def ivc_scores(s: int, gh: int, gw: int, theta: float = DEFAULT_THETA, head_dim: int = DEFAULT_HEAD_DIM,
               precision: str = "float64"):
    """Mean cos / mean sin of the un-sectioned (3, N, head_dim) rotation over the 3 axes and the head dims
    (emb = cat(freqs, freqs): the mean over head_dim entries is the mean over the head_dim / 2 frequencies).
    precision: 'float64' exact; 'harness' = eval/models/qwen25vl._ivc_scores on the adapter's rotary output (angles
    and cos / sin in float32, cast to bf16 = the hidden dtype, then .float().mean; the mean is taken in float64 here,
    float32 on the GPU); 'official' = ivcp_select's bf16 mean of the same bf16 values (mean cast to bf16).
    -> (cos, sin), each (gh*gw,) float64."""
    pos = rope_image_ids(s, gh, gw)
    if precision == "float64":
        ang = pos.astype(np.float64)[:, :, None] * inv_freq(theta, head_dim)[None, None, :]
        return np.cos(ang).mean(axis=(0, 2)), np.sin(ang).mean(axis=(0, 2))
    ang = (pos.astype(np.float32)[:, :, None] * inv_freq(theta, head_dim, np.float32)[None, None, :]).astype(np.float32)
    out = []
    for fn in (np.cos, np.sin):
        v = to_bf16(fn(ang)).astype(np.float64).mean(axis=(0, 2))
        if precision == "official":
            v = to_bf16(v.astype(np.float32)).astype(np.float64)
        out.append(v)
    return tuple(out)


def n_ivc(n: int, ratio: float) -> int:
    """IVC tokens per ranking: round(n * (0.2 * ratio)) (eval/methods/ivcprune.IVCPrune.ivc_frac)."""
    return int(round(n * (0.2 * float(ratio))))


def top_n(score: np.ndarray, n: int) -> np.ndarray:
    """flat indices of the n largest scores (rounded to 1e-9; ties -> lower index), sorted."""
    if n <= 0:
        return np.zeros(0, dtype=int)
    o = np.argsort(-np.round(score, 9), kind="stable")
    return np.sort(o[:n])


def ivc_sets(s: int, gh: int, gw: int, ratio: float, theta: float = DEFAULT_THETA, head_dim: int = DEFAULT_HEAD_DIM,
             precision: str = "official") -> Dict[str, np.ndarray]:
    """IVC tokens (flat indices) by cos, by sin and their union at the given score precision."""
    cs, sn = ivc_scores(s, gh, gw, theta, head_dim, precision)
    n = n_ivc(gh * gw, ratio)
    a, b = top_n(cs, n), top_n(sn, n)
    return {"cos": a, "sin": b, "union": np.union1d(a, b)}


def bf16_check(score_bf: np.ndarray, n: int, K: np.ndarray) -> bool:
    """Is the flat kept mask K consistent with SOME top-n choice among tied bf16 scores?  (t = the n-th largest
    score: every token scoring > t kept and at least n tokens scoring >= t kept.)"""
    if n <= 0:
        return True
    t = np.sort(score_bf)[::-1][n - 1]
    return bool(K[score_bf > t].all() and K[score_bf >= t].sum() >= n)


@lru_cache(maxsize=None)
def region_masks(gh: int, gw: int) -> Dict[str, np.ndarray]:
    r, c = np.divmod(np.arange(gh * gw), gw)
    return {"row0": r == 0, "col0": c == 0, "topleft": ((r + 0.5) / gh < 0.5) & ((c + 0.5) / gw < 0.5),
            "border": (r == 0) | (r == gh - 1) | (c == 0) | (c == gw - 1)}


def e0_shares(pop: Pop, s: int, theta: float, head_dim: int, csv_rows: List[dict]) -> Tuple[List[str], dict]:
    cols = ["ratio", "precision", "set", "n tokens (mean)"] + [f"{r} (uniform)" for r in REGIONS] + \
        ["row 0 covered", "mean y", "mean x"]
    L, res = header(cols), {}
    for rl, r in RATIOS.items():
        for prec in IVC_PRECISIONS:
            for name in IVC_SETS:
                acc = {k: [] for k in list(REGIONS) + [f"u_{k}" for k in REGIONS] + ["n", "cov0", "y", "x"]}
                for b in pop.pop:
                    gh, gw = pop.grid[b]
                    X = ivc_sets(s, gh, gw, r, theta, head_dim, prec)[name]
                    if not len(X):
                        continue
                    R = region_masks(gh, gw)
                    rr, cc = np.divmod(X, gw)
                    acc["n"].append(len(X))
                    for k in REGIONS:
                        acc[k].append(R[k][X].mean()); acc[f"u_{k}"].append(R[k].mean())
                    acc["cov0"].append(R["row0"][X].sum() / gw)
                    acc["y"].append(((rr + 0.5) / gh).mean()); acc["x"].append(((cc + 0.5) / gw).mean())
                d = {k: float(np.mean(v)) if v else NAN for k, v in acc.items()}
                res[(rl, prec, name)] = d
                csv_rows.append(dict(section="E0_share", rl=rl, ratio=r, precision=prec, set=name,
                                     n_samples=len(acc["n"]), n_tokens=d["n"], **{f"share_{k}": d[k] for k in REGIONS},
                                     **{f"uniform_{k}": d[f"u_{k}"] for k in REGIONS}, row0_covered=d["cov0"],
                                     mean_y=d["y"], mean_x=d["x"]))
                L.append(md_row([rl, prec, name, f2(d["n"])] + [f"{pct(d[k])} ({pct(d['u_' + k])})" for k in REGIONS]
                                + [pct(d["cov0"]), f3(d["y"]), f3(d["x"])]))
    return L + [""], res


def e0_check(pop: Pop, s: int, theta: float, head_dim: int, csv_rows: List[dict]) -> Tuple[List[str], dict]:
    cols = ["tag", "ratio", "n", "official set ⊆ kept", "bf16 tie-aware check cos / sin", "harness set ⊆ kept",
            "harness set share kept", "float64 set ⊆ kept", "IVC share of |K|", "kept row-0 tokens that are IVC"]
    L, res = header(cols), {}
    for tag in ("ivcprune_kpid", "ivcprune"):
        for rl, r in RATIOS.items():
            rows = pop.cell(tag, r)
            if rows is None:
                L.append(md_row([tag, rl, "not available"] + [""] * (len(cols) - 3)))
                continue
            acc = {k: [] for k in ("off", "bfc", "bfs", "har", "harf", "f64", "share", "row0")}
            for b in pop.pop:
                p = rows.get(b)
                if p is None or p.get("error"):
                    continue
                gh, gw = pop.grid[b]
                K = pop.mask(b, p, p.get("kept_indices"))
                if K is None:
                    continue
                Kf = K.reshape(-1)
                rr = float(p.get("retain") or r)
                n = n_ivc(gh * gw, rr)
                U = {pr: ivc_sets(s, gh, gw, rr, theta, head_dim, pr)["union"] for pr in IVC_PRECISIONS + ("float64",)}
                cb, sb = ivc_scores(s, gh, gw, theta, head_dim, "official")
                acc["off"].append(float(Kf[U["official"]].all()))
                acc["bfc"].append(float(bf16_check(cb, n, Kf))); acc["bfs"].append(float(bf16_check(sb, n, Kf)))
                acc["har"].append(float(Kf[U["harness"]].all()))
                acc["harf"].append(float(Kf[U["harness"]].mean()) if len(U["harness"]) else NAN)
                acc["f64"].append(float(Kf[U["float64"]].all()))
                acc["share"].append(len(U["official"]) / Kf.sum())
                k0 = np.flatnonzero(Kf[:gw])
                acc["row0"].append(float(np.isin(k0, U["official"]).mean()) if len(k0) else NAN)
            d = {k: (float(np.nanmean(v)) if np.isfinite(v).any() else NAN) for k, v in acc.items()}
            d["n"] = len(acc["off"])
            res[(tag, rl)] = d
            csv_rows.append(dict(section="E0_check", tag=tag, rl=rl, ratio=r, n=d["n"], official_subset=d["off"],
                                 bf16_cos_ok=d["bfc"], bf16_sin_ok=d["bfs"], harness_subset=d["har"],
                                 harness_frac_kept=d["harf"], float64_subset=d["f64"], ivc_share_of_kept=d["share"],
                                 row0_kept_ivc=d["row0"]))
            L.append(md_row([tag, rl, d["n"], pct(d["off"]), f"{pct(d['bfc'])} / {pct(d['bfs'])}", pct(d["har"]),
                             pct(d["harf"]), pct(d["f64"]), pct(d["share"]), pct(d["row0"])]))
    return L + [""], res


def rotary_config(model_path: Optional[str]) -> dict:
    """theta, head_dim, mrope_section from <model_path>/config.json (defaults when absent)."""
    d = dict(theta=DEFAULT_THETA, head_dim=DEFAULT_HEAD_DIM, mrope_section=None, src="defaults")
    p = Path(model_path) / "config.json" if model_path else None
    if p is not None and p.exists():
        cfg = json.loads(p.read_text(encoding="utf-8"))
        tc = cfg.get("text_config") or cfg
        d.update(theta=float(tc.get("rope_theta", cfg.get("rope_theta", DEFAULT_THETA))),
                 head_dim=int(tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"]),
                 mrope_section=(tc.get("rope_scaling") or cfg.get("rope_scaling") or {}).get("mrope_section"),
                 src=str(p))
    return d


def derive_prefix(model_path: str, samples) -> dict:
    """Tokens before the first <|image_pad|> of the harness prompt, per sample (Qwen25VL.build_messages + the
    processor's chat template, as eval/models/qwen25vl._prepare) -> dict(prefix, counts, ids, cfg)."""
    from transformers import AutoConfig, AutoProcessor
    from eval.models.qwen25vl import Qwen25VL
    proc = AutoProcessor.from_pretrained(model_path)
    cfg = AutoConfig.from_pretrained(model_path)
    ad = Qwen25VL(model_path, device="cpu")
    counts, ids0 = Counter(), None
    for s in samples:
        multi = (s.n_targets or len(s.answers)) != 1 or s.is_no_target
        txt = proc.apply_chat_template(ad.build_messages(s, multi), tokenize=False, add_generation_prompt=True)
        ids = proc.tokenizer(txt)["input_ids"]
        counts[ids.index(cfg.image_token_id)] += 1
        if ids0 is None:
            ids0 = ids
    return dict(prefix=counts.most_common(1)[0][0], counts=dict(counts), ids=ids0, cfg=cfg)


def check_rope(cfg, ids: List[int], prefix: int, grids) -> dict:
    """transformers' get_rope_index on the harness prompt ids (the single <|image_pad|> at position prefix expanded
    to gh*gw tokens, image_grid_thw (1, 2 gh, 2 gw)) for every grid: the image ids must equal
    rope_image_ids(prefix, gh, gw).  -> dict(n_grids, n_bad)."""
    import types
    import torch
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    me = types.SimpleNamespace(config=cfg)
    m = int(cfg.vision_config.spatial_merge_size)
    bad = 0
    for gh, gw in sorted(set(grids)):
        seq = ids[:prefix] + [cfg.image_token_id] * (gh * gw) + ids[prefix + 1:]
        pos, _ = Qwen2_5_VLModel.get_rope_index(me, torch.tensor([seq]), torch.tensor([[1, m * gh, m * gw]]))
        bad += int(not np.array_equal(pos[:, 0, prefix:prefix + gh * gw].numpy(), rope_image_ids(prefix, gh, gw)))
    return dict(n_grids=len(set(grids)), n_bad=bad)


def check_rotary(cfg, prefix: int, grids, theta: float, head_dim: int) -> dict:
    """Agreement of ivc_scores with transformers' Qwen2_5_VLRotaryEmbedding, over every grid: float64 vs the float32
    rotary + _ivc_scores (max |Δ|); 'harness' vs the bf16 rotary output (x in bf16, as the adapter) + _ivc_scores
    (max |Δ|); 'official' vs the bf16 mean of that bf16 output on this CPU (share of tokens equal)."""
    import torch
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding
    from eval.models.qwen25vl import _ivc_scores
    rot = Qwen2_5_VLRotaryEmbedding(getattr(cfg, "text_config", cfg))
    d = dict(f64=0.0, harness=0.0, official_eq=0.0, official_n=0)
    for gh, gw in sorted(set(grids)):
        n = gh * gw
        pos = torch.tensor(rope_image_ids(prefix, gh, gw))[:, None, :]
        idx = torch.arange(n)
        for x, prec in ((torch.zeros(1, dtype=torch.float32), "float64"),
                        (torch.zeros(1, dtype=torch.bfloat16), "harness")):
            cos, sin = rot(x, pos)
            c, s_ = _ivc_scores(cos, sin, idx)
            rc, rs = ivc_scores(prefix, gh, gw, theta, head_dim, prec)
            key = "f64" if prec == "float64" else "harness"
            d[key] = max(d[key], float(np.abs(c - rc).max()), float(np.abs(s_ - rs).max()))
            if prec == "harness":
                oc = cos[:, 0].mean(dim=(0, 2)).float().numpy()
                os_ = sin[:, 0].mean(dim=(0, 2)).float().numpy()
                rc, rs = ivc_scores(prefix, gh, gw, theta, head_dim, "official")
                d["official_eq"] += float((oc == rc).sum() + (os_ == rs).sum())
                d["official_n"] += 2 * n
    d["official_eq"] = d["official_eq"] / max(1, d["official_n"])
    return d


def e0_verify(pop: Pop, model_path: Optional[str], prefix_arg: Optional[int], rc: dict) -> Tuple[int, List[str], dict]:
    grids = [pop.grid[b] for b in pop.pop]
    info = dict(prefix_src="--text-prefix" if prefix_arg is not None else "default, not verified", rope=None,
                rotary=None, counts=None)
    prefix = prefix_arg if prefix_arg is not None else DEFAULT_PREFIX
    if model_path:
        try:
            d = derive_prefix(model_path, [pop.S[b] for b in pop.pop])
            info["counts"] = d["counts"]
            if prefix_arg is None:
                prefix, info["prefix_src"] = d["prefix"], "tokenizer + chat template"
            info["rope"] = check_rope(d["cfg"], d["ids"], prefix, grids)
            info["rotary"] = check_rotary(d["cfg"], prefix, grids, rc["theta"], rc["head_dim"])
        except Exception as e:                     # transformers / model files missing: report, keep the default
            info["error"] = f"{type(e).__name__}: {e}"
    rt = info["rotary"]
    L = [f"- Text prefix s = {prefix} tokens ({info['prefix_src']}"
         + (f"; tokens before <|image_pad|> per sample: {info['counts']}" if info["counts"] else "") + ").",
         f"- Rotary config ({rc['src']}): theta = {rc['theta']:g}, head_dim = {rc['head_dim']}, mrope_section = "
         f"{rc['mrope_section']} (does not enter the score: mean over the un-sectioned 3 x head_dim rotation, as "
         f"_ivc_scores and the official ivcp_select).",
         "- get_rope_index: " + (f"{info['rope']['n_grids'] - info['rope']['n_bad']} / {info['rope']['n_grids']} "
                                 f"population grids give image ids (t, h, w) = (s, s + r, s + c)" if info["rope"]
                                 else "not run") + ".",
         "- Rotary: " + (f"float64 vs Qwen2_5_VLRotaryEmbedding (float32) + _ivc_scores max |Δ| = {rt['f64']:.1e}; "
                         f"harness precision vs its bf16 output + _ivc_scores max |Δ| = {rt['harness']:.1e}; official "
                         f"precision vs the bf16 mean on this CPU: {pct(rt['official_eq'])} of the scores equal"
                         if rt else "not run") + "."]
    if info.get("error"):
        L.append(f"- Verification failed: {info['error']}; s = {prefix} is NOT verified.")
    return prefix, L + [""], info


def e0_text(prefix: int, shares: dict, check: dict) -> str:
    d = shares.get(("1/9", "official", "union"))
    c = check.get(("ivcprune_kpid", "1/9"))
    s = "IVC position-only tokens"
    if d:
        s += (f" at 1/9 (official bf16 scores, union of the cos / sin sets, {f2(d['n'])} tokens per sample): "
              f"{pct(d['row0'])} in row 0 (grid share {pct(d['u_row0'])}), {pct(d['col0'])} in column 0 "
              f"({pct(d['u_col0'])}), {pct(d['topleft'])} in the top-left quadrant ({pct(d['u_topleft'])}), "
              f"{pct(d['border'])} on the border ({pct(d['u_border'])}); mean height {f3(d['y'])}, mean x "
              f"{f3(d['x'])}; {pct(d['cov0'])} of row 0 is an IVC token")
    sets = [f"{k}: row 0 {pct(shares[('1/9', 'official', k)]['row0'])}, top-left "
            f"{pct(shares[('1/9', 'official', k)]['topleft'])}, mean y {f3(shares[('1/9', 'official', k)]['y'])}"
            for k in ("cos", "sin") if ("1/9", "official", k) in shares]
    if sets:
        s += f" (by ranking -- {'; '.join(sets)})"
    if c and c["n"]:
        s += (f".  ivcprune_kpid 1/9 ({c['n']} samples): the reconstructed official set (bf16, ties -> lower index) "
              f"lies inside kept_indices on {pct(c['off'])}, the tie-aware bf16 check passes {pct(c['bfc'])} / "
              f"{pct(c['bfs'])} (cos / sin), the harness-precision set (_ivc_scores) on {pct(c['har'])}; IVC tokens "
              f"are {pct(c['share'])} of the keep-set and {pct(c['row0'])} of its row-0 tokens")
    return s + f" (s = {prefix})."


# ----------------------------------------------------------------------------- E6-CPU

def outcomes(pop: Pop, tag: str, r: float) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """{bench_id: (right, iou, n_tokens)}: tokens = |kept_indices| when stored, else n_visual_tokens_full."""
    rows = pop.cell(tag, r)
    if rows is None:
        return None
    out = {}
    for b in pop.pop:
        p = rows.get(b)
        if p is None or p.get("error"):
            continue
        fa, iou = fate(p, pop.S[b])
        ki = p.get("kept_indices")
        nt = float(len(ki)) if ki else float(p.get("n_visual_tokens_full") or NAN)
        out[b] = (float(fa == "right"), float(iou), nt)
    return out or None


def grid_code_check(pop: Pop) -> dict:
    """uniform_grid_indices (n_keep = max(1, ceil(N ratio))) on every population grid and ratio: how many omit
    row 0 / the last row / column 0 / the last column."""
    from eval.methods.baselines import uniform_grid_indices
    miss = Counter()
    combos = 0
    for gh, gw in sorted({pop.grid[b] for b in pop.pop}):
        for r in RATIOS.values():
            k = max(1, int(math.ceil(gh * gw * r)))
            idx = np.asarray(uniform_grid_indices(gh, gw, k))
            rr, cc = np.divmod(idx, gw)
            combos += 1
            miss["row0"] += int(not (rr == 0).any()); miss["last row"] += int(not (rr == gh - 1).any())
            miss["col0"] += int(not (cc == 0).any()); miss["last col"] += int(not (cc == gw - 1).any())
    return dict(combos=combos, **miss)


def e6_section(pop: Pop, cells: List[dict], n_boot: int, seed: int, csv_rows: List[dict]) -> Tuple[List[str], str]:
    cols = ["ratio", "comparison", "n", "tokens resize / grid", "Acc resize", "Acc grid", "Δ Acc [95% CI]",
            "mIoU resize", "mIoU grid", "Δ mIoU [95% CI]"]
    L = ["### Resize vs uniform grid (paired)", ""] + header(cols)
    summ = []
    for rl, r in RATIOS.items():
        RZ = outcomes(pop, "resize", r)
        for gt in ("grid", "grid_kpid"):
            GR = outcomes(pop, gt, r)
            if not RZ or not GR:
                L.append(md_row([rl, f"resize − {gt}", "not available"] + [""] * (len(cols) - 3)))
                continue
            ids = sorted(set(RZ) & set(GR))
            a = np.array([RZ[b] for b in ids]); g = np.array([GR[b] for b in ids])
            da, dm = boot([a[:, 0] - g[:, 0]], n_boot, seed), boot([a[:, 1] - g[:, 1]], n_boot, seed)
            csv_rows.append(dict(section="E6_acc", rl=rl, ratio=r, comparison=f"resize − {gt}", n=len(ids),
                                 tokens_a=float(np.nanmean(a[:, 2])), tokens_b=float(np.nanmean(g[:, 2])),
                                 acc_a=float(a[:, 0].mean()), acc_b=float(g[:, 0].mean()), d_acc=da[0],
                                 d_acc_lo=da[1], d_acc_hi=da[2], miou_a=float(a[:, 1].mean()),
                                 miou_b=float(g[:, 1].mean()), d_miou=dm[0], d_miou_lo=dm[1], d_miou_hi=dm[2]))
            L.append(md_row([rl, f"resize − {gt}", len(ids), f"{f2(np.nanmean(a[:, 2]))} / {f2(np.nanmean(g[:, 2]))}",
                             f3(a[:, 0].mean()), f3(g[:, 0].mean()), ci(da), f3(a[:, 1].mean()), f3(g[:, 1].mean()),
                             ci(dm)]))
            summ.append(f"{rl} resize − {gt} {ci(da)}")
    L.append("")
    gc = grid_code_check(pop)
    csv_rows.append(dict(section="E6_grid_code", **gc))
    L += [f"Code (eval/methods/baselines.uniform_grid_indices): rows = linspace(0, h − 1, ·) and columns = "
          f"linspace(0, w − 1, ·) both start at 0, and the thinning step keeps the first and the last index, so "
          f"token 0 (row 0, column 0) is always kept.  Over the {gc['combos']} (population grid, ratio) "
          f"combinations, grids without row 0: {gc['row0']}, without the last row: {gc['last row']}, without "
          f"column 0: {gc['col0']}, without the last column: {gc['last col']}.", ""]
    gcols = ["tag", "ratio", "n", "≥ 1 row-0 token", "token 0 kept", "# row 0 / gw", "≥ 1 last-row token",
             "≥ 1 col-0 token", "≥ 1 last-col token", "row 0 enrichment"]
    L += header(gcols)
    vary = []
    for c in cells:
        if c["method"] != "grid" or c["stage"] or not c["available"]:
            continue
        X = c["X"]
        has0 = X[:, FI["rate_top"]] > 0
        rows = pop.cell(c["tag"], c["ratio"])
        t0 = np.mean([0 in (rows[b].get("kept_indices") or []) for b in c["ids"]])
        d = dict(section="E6_grid_row0", tag=c["tag"], rl=c["rl"], ratio=c["ratio"], n=len(c["ids"]),
                 has_row0=float(has0.mean()), token0=float(t0), n_row0=float(X[:, FI["n_row0"]].mean()),
                 gw=float(X[:, FI["gw"]].mean()), has_last=float((X[:, FI["rate_bottom"]] > 0).mean()),
                 has_col0=float((X[:, FI["rate_left"]] > 0).mean()),
                 has_lastcol=float((X[:, FI["rate_right"]] > 0).mean()), enr_top=float(X[:, FI["enr_top"]].mean()))
        csv_rows.append(d)
        L.append(md_row([c["tag"], c["rl"], d["n"], pct(d["has_row0"]), pct(d["token0"]),
                         f"{f2(d['n_row0'])} / {f2(d['gw'])}", pct(d["has_last"]), pct(d["has_col0"]),
                         pct(d["has_lastcol"]), f2(d["enr_top"])]))
        if not has0.all():
            vary.append((c, has0))
    L.append("")
    if not vary:
        L += ["Every grid cell keeps at least one row-0 token on every sample, so a with / without row 0 comparison "
              "at fixed image size is not applicable.", ""]
    else:
        L += header(["tag", "ratio", "n", "without row 0", "strata", "Δ with − without (MH) [95% CI]"])
        for c, has0 in vary:
            gk = {g: i for i, g in enumerate(sorted({(int(a), int(b)) for a, b in c["X"][:, [FI["gh"], FI["gw"]]]}))}
            st = np.array([gk[(int(a), int(b))] for a, b in c["X"][:, [FI["gh"], FI["gw"]]]])
            r = strat_effect([pop.sid[b] for b in c["ids"]], st, has0.astype(float), col(c, "right"),
                             has0.astype(int), n_boot, seed)
            csv_rows.append(dict(section="E6_grid_with_without", tag=c["tag"], rl=c["rl"], n=r["n"],
                                 n_without=r["n_lo"], strata=r["strata_mh"], mh=r["mh"][0], mh_lo=r["mh"][1],
                                 mh_hi=r["mh"][2]))
            L.append(md_row([c["tag"], c["rl"], r["n"], r["n_lo"], r["strata_mh"], ci(r["mh"])]))
        L.append("")
    txt = (f"Resize vs grid (Δ Acc@0.5): {'; '.join(summ) or 'not available'}.  The uniform grid keeps row 0 on "
           f"{'every' if not vary else 'not every'} sample (code: {gc['row0']} of {gc['combos']} grid x ratio "
           f"combinations without row 0).")
    return L, txt


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="official root (baseline + official method cells)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--model-path", default=None, help="model dir (config.json, tokenizer) for E0's s / rotary checks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--text-prefix", type=int, default=None, help="override s (default: tokenizer, else 15)")
    ap.add_argument("--random-seeds", type=int, nargs="*", default=[0, 1, 2], help="random cells used by E5b")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args(argv)
    seeds = sorted(set([0] + list(a.random_seeds)))
    pop = Pop(a.preds, a.split, a.model)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cells = build_cells(pop, seeds)
    rows: List[dict] = []

    rg = e5_rows(cells, "gather", a.n_boot); rr = e5_rows(cells, "reindex", a.n_boot)
    rows += rg + rr
    groups = group_rows(cells, a.n_boot)
    rows += groups
    sec5 = (["## E5. Side enrichment of the official keep-sets", "",
             "Entries: mean over samples of (side keep rate / overall keep rate) [bootstrap 95% CI]; 1 = uniform.  "
             "'row 0 bg' / 'last row bg' use the non-GT tokens only.  mean y / x: mean normalised position of the "
             "kept tokens (0 = top / left).  '[stage 1]' = first-stage keep-set of a multi-stage method.", "",
             "### Gather (tag <m>_kpid)", ""] + e5_table(rg) + ["### Reindex (tag <m>)", ""] + e5_table(rr)
            + ["### Group means (unweighted over the group's cells; bootstrap clustered by sample)", ""]
            + group_table(groups)
            + ["### Row-decile enrichment, gather (decile 0 = top; kept fraction of the decile / overall)", ""]
            + decile_table(rg, "row")
            + ["### Column-decile enrichment, gather (decile 0 = left)", ""] + decile_table(rg, "col"))

    sec5b, res5b = e5b_section(pop, cells, a.n_boot, SEED, rows)
    sec5b = (["## E5b. Row-0 coverage and staying right at fixed target recall", "",
              "Base-right samples; coverage = kept fraction of the side's non-GT tokens; high / low = above / at or "
              "below the cell's median (ties: see the docstring); Δ = Mantel-Haenszel P(right) difference within "
              "(cell, target-recall bin) strata; slope = pooled within-stratum OLS slope of right on coverage (from "
              "none to the whole row kept); CIs: bootstrap clustered by sample (1000, seed 0).", ""] + sec5b
             + e5b_descriptive(pop, cells, rows)
             + ["### Per cell, gather, row 0, all base-right samples", ""]
             + e5b_cells_section(pop, cells, a.n_boot, SEED, rows))

    rc = rotary_config(a.model_path)
    prefix, ver, info = e0_verify(pop, a.model_path, a.text_prefix, rc)
    rows.append(dict(section="E0_verify", prefix=prefix, prefix_src=info["prefix_src"], theta=rc["theta"],
                     head_dim=rc["head_dim"], mrope_section=str(rc["mrope_section"]),
                     rope_grids=(info["rope"] or {}).get("n_grids"), rope_bad=(info["rope"] or {}).get("n_bad"),
                     rotary_max_cos=(info["rotary"] or {}).get("max_cos"),
                     rotary_max_sin=(info["rotary"] or {}).get("max_sin"), error=info.get("error", "")))
    sh_L, shares = e0_shares(pop, prefix, rc["theta"], rc["head_dim"], rows)
    ck_L, check = e0_check(pop, prefix, rc["theta"], rc["head_dim"], rows)
    sec0 = (["## E0-CPU. Where IVC-Prune's position-only tokens fall", ""] + ver
            + ["Share of the IVC tokens per region (in brackets: the region's share of the grid); 'row 0 covered' = "
               "|IVC n row 0| / gw.", ""] + sh_L
            + ["Consistency with the official cells: IVC = union of the cos / sin sets; 'official set' = official "
               "(bf16) precision with ties to the lower index; the tie-aware check accepts any tie order; the "
               "harness set (_ivc_scores precision) is what ctx.extra['ivc_cos' / 'ivc_sin'] ranks on the GPU.", ""]
            + ck_L)

    sec6, t6 = e6_section(pop, cells, a.n_boot, SEED, rows)
    sec6 = ["## E6-CPU. Resize vs grid, and row 0 in the uniform grid", ""] + sec6

    L = [f"# Row / side profile of the official keep-sets -- {a.model}", "",
         f"Population: {len(pop.pop)} single-image single-box samples with a baseline ({len(pop.base_right)} right; "
         f"{pop.skipped} skipped for a grid mismatch).  Cells available: "
         f"{sum(c['available'] for c in cells)} of {len(cells)} (incl. stage-1 rows and random seeds {seeds}); "
         f"missing: {', '.join(sorted({c['tag'] + ' ' + c['rl'] for c in cells if not c['available']})) or 'none'}.  "
         f"Root: {a.preds}.", "", "## Answer summary", "",
         f"- E5: {e5_text(groups, rg)}", f"- E5b: {e5b_text(res5b)}", f"- E0-CPU: {e0_text(prefix, shares, check)}",
         f"- E6-CPU: {t6}", ""]
    md = out / f"row_profile_{a.model}.md"
    md.write_text("\n".join(L + sec5 + sec5b + sec0 + sec6), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"row_profile_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    print("\n".join(L))
    print(f"-> {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
