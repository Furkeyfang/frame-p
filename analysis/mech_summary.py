"""Summary of the row-0 mechanism experiments: E0-E3 (scripts/
make_role_sets.py family "mech"; slurm/plans/roles_p9.plan), E7 (scripts/make_xarch_sets.py; e7_xarch.plan), E8
(family "strip"; roles_p10.plan) and a ViT-window check of the P5 top / bottom pair.

python -m analysis.mech_summary --preds $E/preds/v2 --roles-preds $E/preds/v2_roles --split $E/data/v2_dev.jsonl \
    --sets $E/sets --model qwen2.5-vl-7b --out $E/reports/mech [--n-layers 28]

Two prediction roots: --preds holds the baseline (tag none, retain 1) and the official cells (gather_tag(m) = <m>_kpid,
random_kpid_s0 for random); --roles-preds holds the intervention cells <pipe>given-<set>_kpid (gather only; <pipe> =
PIPE[m] for the strip sets, '' for every other set).  E0-E3, E7 and the P5 / P8 references run at nominal 1/9
(retain0.111111), E8 at 1/9 and 1/18 (retain0.0555556).  --sets (optional) is the directory of the set files; their
per-line bookkeeping (k, n_match, n_short, add_short, k0, kL, n_removed, n_added) is reported as means over each
cell's samples, E2 computes the exposure of its blocked keys from them, E7 its within-budget subsets, and E8 reads k0 /
kL from them (else from the official cell's kept_indices: k0 = kept tokens of row 0, kL = of the last row).
--n-layers (default 28) only labels the E2 layer ranges [0, L//2) / [L//2, L).  E0-E3, E8 and X are on --model; E7 on
the models of E7 (qwen3-vl-8b, internvl3.5-8b), each from its own <root>/<model> directories.

Population, outcomes, geometry: analysis.intervention_summary.Ctx -- single-image single-box samples with an
error-free baseline whose token grid matches n_visual_tokens_full; rows with an error are left out of their cell;
right = fate 'right' (IoU >= 0.5), mIoU = mean IoU of the first box.  dy / dx = signed centre shift of the predicted
box relative to the BASELINE prediction of the same sample in token cells (dy > 0 = down, dx > 0 = right), |dy| /
|dx| their mean absolute values, log h/h0 / log w/w0 = mean log ratio of box height / width to the baseline box (all
over the samples where both boxes exist).  Failure types = analysis.token_anatomy.fate (eval.metrics.classify):
imprecise (0.1 <= IoU < 0.5), wrong_location, distractor (IoU >= 0.5 with a distractor), collapse (no parsable box),
other; shares among the cell's wrong samples.  (analysis/failure_attribution.py's cause classifier needs the
role_anatomy feature rows and the repair cells of an official method, so it does not apply to keep-only sets.)
'logged ops' = what the pred rows record of the given-set operations (given_ops / given_added, top level or under
'extra'): rows with given_ops, mean n_pos_src / n_copy_src, rows with an order, the block summaries, mean added tokens.

Cell tables: each cell over its own samples.  Every comparison A − B is paired on the intersection of the samples of
the cells involved (sorted bench_id order), Δ = mean(A) − mean(B) with the paired bootstrap 95% CI of
analysis.p6_summary.boot (1000 resamples, seed 0); fixed = B wrong -> A right, broken = B right -> A wrong, net =
fixed − broken (= n Δ); kept B → A = mean kept tokens (kept_indices) of B and of A on those samples.  Every contrast is
also stratified by the GT box's first token row (row of its first token in raster order: 0 / 1-2 / 3-5 / >= 6), the
row-0 stratum being the samples whose GT box touches row 0 and '>= 1' the others.  A cell that is not there yet is
reported as "not available".  A reading that needs a matched subset says 'not resolved' when the subset has fewer
than MIN_MATCHED = 30 paired samples.

Share of the row-0 gain kept by a cell X: on the samples of X, top = only_gall_top and rndgw = only_gall_rndgw,
(Acc X − Acc rndgw) / (Acc top − Acc rndgw), the ratio of the paired means with a paired bootstrap 95% CI (samples
resampled jointly, replicates with a zero denominator dropped); 1 = X keeps the whole gain of row 0 over as many
random tokens, 0 = none.  Reading (from the CIs of X − top and X − rndgw on those samples): '≈ top' (not below top,
above rndgw), '≈ rndgw' (below top, not above rndgw), 'between', 'above top', 'below rndgw', 'not resolved'; flagged
when top − rndgw itself has no CI above 0 there.  With one reference cell missing the other comparison alone is made,
on X ∩ top (or X ∩ rndgw), without share or reading (code 'na'); the strata of a gain row are always taken on the
samples of that row.  Interactions (A − B) − (C − D) are per-sample differences of differences on the samples of all
four cells, same bootstrap.

E0 coverage vs location (TOPKEEP = only_gall_top's keep, RNDGWKEEP = only_gall_rndgw's; k = |row 0 minus GT|):
   top − rndgw, divgw − rndgw, ivcgw − rndgw, top − divgw, top − ivcgw (divgw / ivcgw = GT + k VisPruner-diverse /
   IVC reference tokens + rndgw's own non-row-0 random fill); 2x2 {random fill, diverse fill} x {no row 0, row 0} =
   rndgw, top, divfill, divfilltop: row-0 gain under each fill, the fill effects and the interaction (divfilltop −
   divfill) − (top − rndgw).  divfill = GT + max(B, |GT| + k) − |GT| diverse tokens outside row 0 (decision D1), so
   every E0 cell keeps max(B, |GT| + k) tokens unless an add has fewer candidates than n (divfill line add_short > 0,
   reported) or a fill runs short; each contrast and the interaction are also given on the count-matched samples
   (the guard; expected to be all): those on which every E0 cell present keeps the same number of tokens (the pred
   row's kept_indices, else the set line's |keep| + min(add n, |C|)).  Reading (on the count-matched
   samples): position-specific when top − divgw and divfilltop − divfill both have a CI above 0; consistent with
   coverage when neither does and divgw − rndgw has a CI above 0.
E1 position ids / order / content (keep = TOPKEEP, only R0' = row 0 minus GT manipulated): each e1 cell vs top and
   vs rndgw with the share of the row-0 gain kept; (toprev − rndgwrev) − (top − rndgw); bottomfirst − bottom;
   bottom − rndgw.  A factor is 'needed' when one of its cells reads ≈ rndgw / between / below rndgw.
E2 attention path (keep TOPKEEP, keys R0', queries image / text, layers [0, L) / [0, L//2) / [L//2, L)): each e2
   cell vs top and vs rndgw, and vs e3_noop (below).  Placebo e2_<q>_rndgw (decision D2) = RNDGWKEEP with its k extras
   X blocked for the same query class on [0, L) (G + k blocked + fill, as TOPKEEP is G + k blocked R0' + fill; line
   n_short = k − |X|, 0 unless fewer than k non-row-0 non-GT tokens exist).  Placebo-corrected effect per sample:
   (e2_<q>_all − top) − (e2_<q>_rndgw − rndgw), on the samples of all four cells and on the count-matched placebo
   lines (e2_<q>_rndgw lines with n_short == 0, k = 0 no-op lines included).  Both terms are hooked − unhooked (the
   hooked e2 cell against the unhooked cell of its own keep), so a kernel noise of the hooked path that does not
   depend on the keep cancels in it; it is deliberately not also given with e3_noop in place of top: that removes
   the noise from the first term only and leaves minus its effect on RNDGWKEEP in (no hooked no-op of RNDGWKEEP
   exists), i.e. (e2_<q>_all − e3_noop) − (e2_<q>_rndgw − rndgw) = corrected effect − (e3_noop − top).  A path q is
   named when, on its count-matched lines, e2_<q>_all reads ≈ rndgw / between / below rndgw with the row-0
   gain established and the corrected effect has a CI below 0; not resolved without such set lines or with fewer
   than MIN_MATCHED of them.  Exposure (image arm): a blocked key can only change the image queries that follow it,
   so per line exposure = kept image tokens outside the keys that come after the first key in the sequence (raster
   order of the kept tokens for these sets, a line's order field otherwise; 0 without keys), computed from the
   e2_img_all (R0' on TOPKEEP) and e2_img_rndgw (X on RNDGWKEEP) set lines (e2_txt_* when absent; the same keep and
   keys).  R0' precedes every image token, X lies inside the image, so the image placebo is causally weaker; the
   image-arm correction is therefore also given by terciles of the placebo's exposure (edges = quantiles 1/3, 2/3
   over the count-matched lines with keys; T1 = e <= e1, T2 = e1 < e <= e2, T3 = e > e2), with both arms' mean
   exposure per tercile, and a named image path is flagged when the T3 correction has no CI below 0.  The text
   queries follow every image token, so the text arm is causally matched.  lo − hi per query class; img_all −
   txt_all; e2_<q>_rndgw − rndgw (the placebo's own effect).  Also reported (not stratified): per-key exposure =
   the mean over a line's keys of the kept image tokens outside the keys after that key.
E3 absorption depth: e3_k<k> = R0' masked for every query from layer k on (= deleted at layer k): vs top and rndgw,
   share of the gain kept by depth; each also vs e3_noop.
Kernel no-op (decision D3): e3_noop = TOPKEEP + an empty block on every layer: hooked (explicit mask) but masking
   nothing, so e3_noop − top measures the bf16 / kernel noise of the hooked path against the unhooked
   given-only_gall_top_kpid.  Mismatch rate = share of the common samples whose first predicted box (None without a
   parsable box) differs between the two cells, with a bootstrap 95% CI (also the share with a different raw_text);
   Δ Acc noop − top with fixed / broken.  Every TOPKEEP E2 / E3 cell X is compared with top AND with e3_noop (same
   keep, same hooked path: X − e3_noop is free of that noise), and the E2 / E3 readings are flagged when e3_noop −
   top has a CI excluding 0: the gain readings (X − top, X − rndgw, share of the gain) compare a hooked cell with
   unhooked ones and carry the noise; the E2 flag adds that the placebo-corrected effect cancels it (above).
E8 strip row 0 from official keep-sets (method m in P6_METHODS, r in 1/9, 1/18; gather): strip_top / strip_rnd /
   strip_bot / strip_rndb vs base, strip_top − strip_rnd (key), strip_bot − strip_rndb, strip_top − strip_bot, and the
   count-matched (strip_top − strip_rnd) − (strip_bot − strip_rndb) (each arm against its own count-matched random
   control; strip_top − strip_bot removes k0 vs kL tokens).  Base: the official cell gather_tag(m) (--preds) for the
   encoder-stage pure-selection methods (divprune, vispruner, cdpruner, random: given-K reproduces it), the
   same-pipeline cell <PIPE[m]>given-anc_base_<m>_<r>_kpid (--roles-preds) for NEEDS_BASE.  Also stratified by k0
   terciles (edges = population quantiles 1/3, 2/3 of k0 of that method and ratio; T1 = k0 <= e1, T2 = e1 < k0 <= e2,
   T3 = k0 > e2) and k0 > 0 (on k0 = 0 strip_top is K itself).  Reading (removing row 0 must hurt clearly
   more than removing random tokens AND than removing the last row): a method x ratio relies on row 0 when
   strip_top − strip_rnd and strip_top − strip_bot both have a CI below 0 (flagged when the count-matched interaction
   does not); 'not row-0 specific' when only strip_top − strip_rnd does; 'not resolved' when strip_bot is missing.
X  ViT-window check: the Qwen2.5-VL ViT attends within 4 x 4-token windows tiled from the top-left and padded at the
   bottom / right, so the last token row lies in a full window only when gh % 4 == 0.  top − bottom (P5
   only_gall_top / only_gall_bottom), top − e1_bottom, bottom − only_gall, top − only_gall, each on gh % 4 == 0 and
   != 0 with the difference between the strata (independent bootstrap of the two strata).
E7 other models (decision D6; sets of scripts/make_xarch_sets.py, decision D5): Qwen3-VL-8B control only_gall_q3 (GT
   + fill to B), variant only_gall_q3_top (+ row 0), placebo only_gall_q3_rndgw (+ as many random tokens outside row 0
   and GT); InternVL3.5-8B control only_gall_ivl, variants only_gall_ivl_<V> for V = imgtop (row 0 of the top tile
   row), thumbtop (thumbnail row 0), tiletop (row 0 of every tile), each with its placebo only_gall_ivl_<V>_rnd (+ as
   many random tokens outside G and every tile's / the thumbnail's row 0).  Cells <roles-preds>/<model>/given-<set>_kpid
   /retain0.111111.jsonl, baseline <preds>/<model>/none/retain1.jsonl (only these files are read).  Population: the
   single-image single-box samples of --split with an error-free baseline row of that model.  Outcomes as above, but
   dy / dx = signed centre shift vs the model's baseline box in units of the image height / width (token grids differ
   across models and InternVL is tiled), log h/h0, log w/w0 as above; kept = |kept_indices| of the pred row.
   Contrasts per variant: V − control and V − placebo, on all common samples and on the within-budget subset (both
   sets of the pair keep exactly B tokens: set line |keep| (+ add) = its budget, else the pred row's kept count =
   max(1, ceil(N / 9))).  Reading per variant: row-0 specific when V − placebo has a CI above 0; 'more tokens, not
   row 0' when only V − control does; 'below its placebo' when V − placebo has a CI below 0; else no measurable
   effect.  The Qwen2.5-VL-7B pair of the same rule (top − only_gall, top − rndgw) is quoted for reference.

Outputs <out>/mech_<model>.md (answer summary with the data status, then one section per experiment: tables and 2-3
sentences), <out>/mech_cells_<model>.csv (one row per table line and stratum, available or not) and
<out>/mech_e2_exposure_<model>.csv (one row per population sample with E2 set lines: k, keys, exposure and per-key
exposure of both image-arm lines, the exposure tercile, n_short, and right of top / rndgw / e2_<q>_all /
e2_<q>_rndgw with the per-sample corrected effect of both query classes where the four cells exist).
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from analysis.intervention_summary import Ctx, find_ratio
from analysis.p6_summary import N_BOOT, NA, SEED, boot, ci, f3, header, md_row
from analysis.p8_summary import crow, cs, dci, missing, na_line, pair, pct, two
from analysis.role_anatomy import _box, nmean
from analysis.token_anatomy import fate
from analysis.token_roles import gt_cells
from eval.schema import read_jsonl
from scripts.make_role_sets import NEEDS_BASE, P6_METHODS, P6_R, PIPE, gather_tag

R9 = 1 / 9
RL = {"1_9": "1/9", "1_18": "1/18"}
TOP, RNDGW, OG, BOT5 = "only_gall_top", "only_gall_rndgw", "only_gall", "only_gall_bottom"
E0_SETS = ["only_gall_divgw", "only_gall_ivcgw", "only_gall_divfill", "only_gall_divfilltop"]
E0_CONTRASTS = [(TOP, RNDGW), ("only_gall_divgw", RNDGW), ("only_gall_ivcgw", RNDGW), (TOP, "only_gall_divgw"),
                (TOP, "only_gall_ivcgw"), ("only_gall_divfill", RNDGW), ("only_gall_divfilltop", TOP),
                ("only_gall_divfilltop", "only_gall_divfill")]
E1_SETS = ["e1_toplast", "e1_topposmid", "e1_topposlast", "e1_topcopylast", "e1_topcopymid", "e1_toprev",
           "e1_rndgwrev", "e1_bottom", "e1_bottomfirst"]
E1_CONTRASTS = [("e1_bottomfirst", "e1_bottom"), ("e1_bottom", RNDGW), ("e1_toprev", "e1_rndgwrev")]
E1_FACTORS = (("sequence order", ("e1_toplast",)), ("position ids", ("e1_topposmid", "e1_topposlast")),
              ("content", ("e1_topcopylast", "e1_topcopymid")))
E2_Q = {"img": "image", "txt": "text"}
E2_SETS = [f"e2_{q}_{s}" for q in E2_Q for s in ("all", "lo", "hi")]          # TOPKEEP cells (gain table)
E2_PLC = {q: f"e2_{q}_rndgw" for q in E2_Q}                                 # count-matched placebos (D2)
NOOP = "e3_noop"                                                            # kernel no-op (D3)
E2_CONTRASTS = [("e2_img_lo", "e2_img_hi"), ("e2_txt_lo", "e2_txt_hi"), ("e2_img_all", "e2_txt_all")] + \
    [(E2_PLC[q], RNDGW) for q in E2_Q] + [(x, NOOP) for x in E2_SETS]
E3_K = (0, 2, 8, 16)
E3_SETS = [f"e3_k{k}" for k in E3_K]
E3_CONTRASTS = [(x, NOOP) for x in E3_SETS]
# E7 (D5 / D6): model -> (control, [(variant, set, placebo)]), cells in the e7 plan's order
E7 = {"qwen3-vl-8b": ("only_gall_q3", [("top", "only_gall_q3_top", "only_gall_q3_rndgw")]),
      "internvl3.5-8b": ("only_gall_ivl", [(v, f"only_gall_ivl_{v}", f"only_gall_ivl_{v}_rnd")
                                           for v in ("imgtop", "thumbtop", "tiletop")])}
E7_WHAT = {"only_gall_q3": "GT + random fill to B", "only_gall_q3_top": "GT + row 0 + fill",
           "only_gall_q3_rndgw": "GT + k random tokens outside row 0 + fill outside row 0",
           "only_gall_ivl": "GT (every tile and the thumbnail) + random fill to B",
           "only_gall_ivl_imgtop": "GT + row 0 of the top tile row + fill",
           "only_gall_ivl_thumbtop": "GT + thumbnail row 0 + fill",
           "only_gall_ivl_tiletop": "GT + row 0 of every tile + fill"}
for _v in ("imgtop", "thumbtop", "tiletop"):
    E7_WHAT[f"only_gall_ivl_{_v}_rnd"] = f"placebo of {_v}: GT + k_V random tokens outside every top row + fill"
E7_BOOK = ("budget", "over_budget", "n_added", "k", "n_short")
STRIP = ("top", "bot", "rnd", "rndb")
E8_CONTRASTS = [("top", "base"), ("rnd", "base"), ("bot", "base"), ("rndb", "base"), ("top", "rnd"),
                ("bot", "rndb"), ("top", "bot")]
E8_DD = "(strip_top − strip_rnd) − (strip_bot − strip_rndb)"
FAIL = ("imprecise", "wrong_location", "distractor", "collapse")
BOOK = ("k", "n_match", "n_short", "add_short", "k0", "kL", "n_removed", "n_added")
ROW_STRATA = (("row 0", lambda r: r == 0), ("rows 1-2", lambda r: 1 <= r <= 2), ("rows 3-5", lambda r: 3 <= r <= 5),
              ("rows >= 6", lambda r: r >= 6), ("rows >= 1", lambda r: r >= 1))
ROW_COLS = ["row 0 (touches row 0)", "rows 1-2", "rows 3-5", "rows ≥ 6", "rows ≥ 1 (does not touch)"]
LOSE = ("rnd", "between", "below_rnd")
KEEP = ("top", "above_top")
CODE_TXT = {"top": "≈ top", "rnd": "≈ rndgw", "between": "between", "above_top": "above top",
            "below_rnd": "below rndgw", "unresolved": "not resolved", "na": "no reading"}
MIN_MATCHED = 30
CM, PM = "count-matched", "matched placebo"           # suffixes of the matched-subset rows (E0 / E2)
STRIP_WHAT = {"top": "K − K ∩ row 0 + k0 random", "rnd": "K − k0 random outside rows 0 / last + k0 random",
              "bot": "K − K ∩ last row + kL random", "rndb": "K − kL random outside rows 0 / last + kL random"}
Arm = Tuple[str, str, Optional[dict]]                 # (label, tag, outcome dict or None)


def what_of(name: str, L: int) -> str:
    """One-line description of a set of this module."""
    h = L // 2
    d = {TOP: "GT + row 0 + random fill (P5)", RNDGW: "GT + k random non-row-0 tokens + non-row-0 fill (P8)",
         OG: "GT + random fill (P4)", BOT5: "GT + last row + random fill (P5)",
         "only_gall_divgw": "GT + k VisPruner-diverse tokens + rndgw's fill",
         "only_gall_ivcgw": "GT + k IVC reference tokens + rndgw's fill",
         "only_gall_divfill": "GT + diverse tokens outside row 0 to rndgw's size max(B, |GT| + k)",
         "only_gall_divfilltop": "GT + row 0 + diverse fill to B outside row 0",
         "e1_toplast": "order: R0' moved to the end of the image span", "e1_topposmid": "ids: R0' gets the mid row's",
         "e1_topposlast": "ids: R0' gets the last row's", "e1_topcopylast": "content: R0' := the last row's",
         "e1_topcopymid": "content: R0' := the mid row's", "e1_toprev": "order: top's keep reversed",
         "e1_rndgwrev": "order: rndgw's keep reversed", "e1_bottom": "GT + last row + non-row-0 fill",
         "e1_bottomfirst": "e1_bottom with LR' first in the sequence",
         NOOP: f"kernel no-op: TOPKEEP + an empty block on [0, {L}) (hooked, masks nothing)"}
    for q, qn in E2_Q.items():
        for s, rg in (("all", f"[0, {L})"), ("lo", f"[0, {h})"), ("hi", f"[{h}, {L})")):
            d[f"e2_{q}_{s}"] = f"{qn} queries blind to R0', layers {rg}"
        d[E2_PLC[q]] = f"placebo: RNDGWKEEP, {qn} queries blind to its k extras X, [0, {L})"
    for k in E3_K:
        d[f"e3_k{k}"] = f"R0' masked for all queries from layer {k} (deleted at {k})"
    d.update(E7_WHAT)
    return d.get(name, "")


def lab(name: str) -> str:
    return name[len("only_gall_"):] if name.startswith("only_gall_") else name


def gtag(name: str, pipe: str = "") -> str:
    return f"{pipe}given-{name}_kpid"


def arm(cx: Ctx, name: str, r: float = R9, pipe: str = "") -> Arm:
    t = gtag(name, pipe)
    return lab(name), t, cx.outcome(t, r)


def fbn(p: dict) -> str:
    return f"{p['fixed']} / {p['broken']} / {p['fixed'] - p['broken']:+d}"


def f2s(v: float) -> str:
    return f"{v:+.2f}" if v is not None and math.isfinite(v) else "—"


def f2u(v: float) -> str:
    return f"{v:.2f}" if v is not None and math.isfinite(v) else "—"


def boot_ratio(num, den, n_boot: int = N_BOOT, seed: int = SEED):
    """mean(num) / mean(den) over the same samples with a paired bootstrap 95% CI (samples resampled jointly,
    default_rng(seed); replicates whose mean(den) is 0 are dropped).  nan when mean(den) is 0.  -> (ratio, lo, hi)"""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    nan = (float("nan"),) * 3
    if not len(num) or abs(den.mean()) < 1e-12:
        return nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    a, b = num[idx].mean(axis=1), den[idx].mean(axis=1)
    good = np.abs(b) > 1e-12
    if not good.any():
        return nan
    lo, hi = np.percentile(a[good] / b[good], [2.5, 97.5])
    return float(num.mean() / den.mean()), float(lo), float(hi)


def boot_two(v1, v2, n_boot: int = N_BOOT, seed: int = SEED):
    """mean(v1) − mean(v2) of two independent groups with a 95% CI (each group resampled within itself, one
    default_rng(seed)).  -> (diff, lo, hi)"""
    v1, v2 = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
    if not len(v1) or not len(v2):
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    a = v1[rng.integers(0, len(v1), (n_boot, len(v1)))].mean(axis=1)
    b = v2[rng.integers(0, len(v2), (n_boot, len(v2)))].mean(axis=1)
    lo, hi = np.percentile(a - b, [2.5, 97.5])
    return float(v1.mean() - v2.mean()), float(lo), float(hi)


def acc_vec(O: dict, ids) -> np.ndarray:
    return np.array([O[b]["right"] for b in ids], dtype=float)


def above(t) -> bool:
    return bool(t and math.isfinite(t[1]) and t[1] > 0)


def below(t) -> bool:
    return bool(t and math.isfinite(t[2]) and t[2] < 0)


def full(g: Optional[dict]) -> bool:
    """A gain result with both references (share and reading available)."""
    return bool(g and g["full"])


def small(p: Optional[dict]) -> bool:
    return p is not None and p["n"] < MIN_MATCHED


# ----------------------------------------------------------------------------- per-cell statistics

def cell_stats(O: Optional[dict]) -> Optional[dict]:
    """Acc, mIoU, geometry vs the baseline prediction, mean kept tokens and failure-type shares among the wrong
    samples of one cell (its own samples)."""
    if not O:
        return None
    ids = sorted(O)
    wrong = [O[b]["fate"] for b in ids if not O[b]["right"]]
    c = Counter(wrong)
    nw = len(wrong)
    d = dict(n=len(ids), acc=float(np.mean([O[b]["right"] for b in ids])),
             miou=float(np.mean([O[b]["iou"] for b in ids])), kept=nmean([O[b]["n_kept"] for b in ids]),
             dy=nmean([O[b]["dy_c"] for b in ids]), dx=nmean([O[b]["dx_c"] for b in ids]),
             ady=nmean([abs(O[b]["dy_c"]) for b in ids]), adx=nmean([abs(O[b]["dx_c"]) for b in ids]),
             dlh=nmean([O[b]["dlog_h"] for b in ids]), dlw=nmean([O[b]["dlog_w"] for b in ids]), n_wrong=nw)
    for f in FAIL:
        d[f"fail_{f}"] = c[f] / nw if nw else float("nan")
    d["fail_other"] = (nw - sum(c[f] for f in FAIL)) / nw if nw else float("nan")
    return d


def book_txt(cx: Ctx, name: Optional[str], ids, fields: Sequence[str] = BOOK, nd: int = 1) -> Tuple[str, dict]:
    """Means of the `fields` of the set file's lines over ids, nd decimals ('—' without a set file or field)."""
    if not name:
        return "—", {}
    _, lines = cx.set_lines(name)
    out = {}
    for f in fields:
        v = [float(lines[b][f]) for b in ids if b in lines and lines[b].get(f) is not None]
        if v:
            out[f] = float(np.mean(v))
    return (", ".join(f"{k} {v:.{nd}f}" for k, v in out.items()) or "—"), out


def _field(p: dict, k: str):
    return p[k] if k in p else (p.get("extra") or {}).get(k)


def ops_txt(cx: Ctx, tag: str, r: float, src: str = "roles") -> str:
    """What the pred rows of a cell record of the given-set operations (module docstring)."""
    pm = find_ratio((cx.P if src == "official" else cx.Q).get(tag, {}), r)
    rs = [p for b, p in (pm or {}).items() if b in cx.base_p and not p.get("error")]
    if not rs:
        return "—"
    ops = [o for o in (_field(p, "given_ops") for p in rs) if isinstance(o, dict)]
    added = [a for a in (_field(p, "given_added") for p in rs) if isinstance(a, (list, tuple))]
    if not ops and not added:
        return "none logged"
    parts = [f"{len(ops)}/{len(rs)} rows"]
    for k in ("n_pos_src", "n_copy_src"):
        v = [float(o.get(k) or 0) for o in ops]
        if any(v):
            parts.append(f"{k[2:]} {np.mean(v):.1f}")
    n_ord = sum(bool(o.get("order")) for o in ops)
    if n_ord:
        parts.append(f"order {n_ord}")
    kinds, nk = Counter(), []
    for o in ops:
        for b in o.get("block") or o.get("blocks") or []:
            if isinstance(b, dict):
                lo, hi = (b.get("layers") or [b.get("lo"), b.get("hi")])[:2]
                q, n = b.get("queries"), b.get("n_keys")
            elif isinstance(b, (list, tuple)) and len(b) >= 4:
                q, lo, hi, n = b[:4]
            else:
                continue
            kinds[f"{q} [{lo}, {hi})"] += 1
            if n is not None:
                nk.append(float(n))
    if kinds:
        parts.append("block " + ", ".join(kinds) + (f" keys {np.mean(nk):.1f}" if nk else ""))
    if added:
        parts.append(f"added {np.mean([len(a) for a in added]):.1f}")
    return "; ".join(parts)


CELL_COLS = ["cell", "what", "n", "set bookkeeping (mean)", "kept", "Acc", "mIoU", "dy", "dx", "|dy|", "|dx|",
             "log h/h0", "log w/w0", "wrong: imprecise / wrong_loc / distractor / collapse / other", "logged ops"]


def cell_table(cx: Ctx, section: str, table: str, cells, rows: List[dict]) -> List[str]:
    """cells: (label, what, tag, ratio, src, set name or None).  One row per cell over its own samples."""
    L = header(CELL_COLS)
    for label, what, tag, r, src, name in cells:
        O = cx.base if tag == "none" else cx.outcome(tag, r, src)
        st = cell_stats(O)
        d = dict(section=section, table=table, kind="cell", label=label, stratum="all", a_tag=tag, ratio=r,
                 available=int(st is not None))
        if st is None:
            rows.append(d)
            L.append(na_line([label, what], missing(a=(tag, O)), len(CELL_COLS)))
            continue
        bt, bk = book_txt(cx, name, O)
        ops = "—" if tag == "none" else ops_txt(cx, tag, r, src)
        d.update({f"cell_{k}": v for k, v in st.items()}, **{f"set_{k}": v for k, v in bk.items()}, logged_ops=ops)
        rows.append(d)
        fails = " / ".join(pct(st[f"fail_{f}"]) for f in FAIL + ("other",))
        L.append(md_row([label, what, st["n"], bt, f"{st['kept']:.1f}" if math.isfinite(st["kept"]) else "—",
                         f3(st["acc"]), f3(st["miou"]), f2s(st["dy"]), f2s(st["dx"]), f2u(st["ady"]), f2u(st["adx"]),
                         f2s(st["dlh"]), f2s(st["dlw"]), f"{fails} (n = {st['n_wrong']})", ops]))
    return L


# ----------------------------------------------------------------------------- contrasts, strata, gain shares

CCOLS = ["contrast", "n", "Acc A", "Acc B", "Δ A − B [95% CI]", "fixed / broken / net", "ΔmIoU [95% CI]",
         "dy B → A", "|dy| B → A", "|dx| B → A", "kept B → A"]


def contrast(section: str, table: str, A: Arm, B: Arm, rows: List[dict], label: Optional[str] = None, ids=None,
             lead: Sequence = (), show: Optional[str] = None, na: Optional[str] = None,
             **extra) -> Tuple[Optional[dict], str]:
    """A − B paired on the common samples (∩ ids): -> (pair result or None, md line = lead + CCOLS); label names the
    csv row, show (default label) the md row, na (default: the missing cells) the reason when there is no result."""
    label = label or f"{A[0]} − {B[0]}"
    show = show or label
    p = pair(A[2], B[2], ids)
    kx = {} if p is None else dict(net=p["fixed"] - p["broken"],
                                   n_kept_a=nmean([A[2][b]["n_kept"] for b in p["ids"]]),
                                   n_kept_b=nmean([B[2][b]["n_kept"] for b in p["ids"]]))
    rows.append(crow(section, table, label, p, kind="contrast", stratum="all", a_tag=A[1], b_tag=B[1], **kx,
                     **extra))
    if p is None:
        why = missing(a=(A[1], A[2]), b=(B[1], B[2])) if not (A[2] and B[2]) or not na else na
        return None, na_line(list(lead) + [show], why, len(lead) + len(CCOLS))
    return p, md_row(list(lead) + [show, p["n"], f3(p["acc_a"]), f3(p["acc_b"]), dci(p), fbn(p), ci(p["dm"]),
                                   two(p["dy_b"], p["dy_a"], signed=True), two(p["ady_b"], p["ady_a"]),
                                   two(p["adx_b"], p["adx_a"]), two(kx["n_kept_b"], kx["n_kept_a"])])


def row_strata(cx: Ctx) -> List[Tuple[str, set]]:
    """ROW_STRATA over the population: first token row of the GT box = box_cells row r1 (clamped to the grid)."""
    if not hasattr(cx, "_r1"):
        cx._r1 = {b: min(int(gt_cells(cx.S[b], *cx.grid[b])[0]), cx.grid[b][0] - 1) for b in cx.pop}
    return [(nm, {b for b, r in cx._r1.items() if f(r)}) for nm, f in ROW_STRATA]


def strata_line(section: str, table: str, label: str, A: Arm, B: Arm, strata, rows: List[dict], ids=None,
                lead: Sequence = (), show: Optional[str] = None, post: Sequence = (), na: Optional[str] = None,
                **extra) -> str:
    """'Δ [CI] (n)' of A − B in every stratum (∩ ids); one csv row per stratum.  md line = lead + [show or label] +
    post + one column per stratum; na (subset unknown: pass ids = set()) replaces the columns by that reason."""
    cells = []
    for nm, sids in strata:
        sel = sids if ids is None else (set(sids) & set(ids))
        p = pair(A[2], B[2], sel)
        rows.append(crow(section, table, label, p, kind="strata", stratum=nm, a_tag=A[1], b_tag=B[1],
                         **({} if p is None else dict(net=p["fixed"] - p["broken"])), **extra))
        cells.append(f"{ci(p['d'])} ({p['n']})" if p else "— (0)")
    head = list(lead) + [show or label] + list(post)
    if not (A[2] and B[2]) or na:
        return na_line(head, missing(a=(A[1], A[2]), b=(B[1], B[2])) if not (A[2] and B[2]) else na,
                       len(head) + len(strata))
    return md_row(head + cells)


def gain(X: Arm, T: Arm, R: Arm, ids=None) -> Optional[dict]:
    """X vs top (T) and vs rndgw (R) on the samples X shares with every reference cell present (∩ ids), the share of
    the row-0 gain X keeps and the reading (module docstring).  With one reference missing: the other comparison
    alone (full False, no share, code 'na'); None without X, without both references or without common samples."""
    refs = [Y for Y in (T, R) if Y[2]]
    if not X[2] or not refs:
        return None
    c = set(X[2])
    for Y in refs:
        c &= set(Y[2])
    if ids is not None:
        c &= set(ids)
    c = sorted(c)
    if not c:
        return None
    nan = float("nan")
    x = acc_vec(X[2], c)
    t, r = (acc_vec(Y[2], c) if Y[2] else None for Y in (T, R))
    fl = t is not None and r is not None
    g = dict(ids=c, n=len(c), full=fl, subset="X ∩ top ∩ rndgw" if fl else ("X ∩ top" if T[2] else "X ∩ rndgw"),
             acc_x=float(x.mean()), acc_t=nan if t is None else float(t.mean()),
             acc_r=nan if r is None else float(r.mean()), vs_top=pair(X[2], T[2], c), vs_rnd=pair(X[2], R[2], c),
             gain=pair(T[2], R[2], c), share=boot_ratio(x - r, t - r) if fl else (nan,) * 3)
    if not fl:
        gone = R[1] if T[2] else T[1]
        g.update(gain_ok=False, code="na", missing=gone,
                 reading=f"no share or reading (missing: {gone}; X − {'top' if T[2] else 'rndgw'} only)")
        return g
    td, rd = g["vs_top"]["d"], g["vs_rnd"]["d"]
    if above(td):
        code, txt = "above_top", "above top"
    elif below(rd):
        code, txt = "below_rnd", "below rndgw"
    elif below(td) and above(rd):
        code, txt = "between", "between rndgw and top"
    elif below(td):
        code, txt = "rnd", "≈ rndgw (below top, not above rndgw)"
    elif above(rd):
        code, txt = "top", "≈ top (not below top, above rndgw)"
    else:
        code, txt = "unresolved", "not resolved (CIs include 0 vs both)"
    g["gain_ok"] = above(g["gain"]["d"])
    g["code"], g["reading"] = code, txt + ("" if g["gain_ok"] else "; row-0 gain not established here")
    return g


GCOLS = ["cell", "what", "n", "Acc rndgw", "Acc top", "Acc X", "X − top [95% CI]", "f / b / net vs top",
         "X − rndgw [95% CI]", "f / b / net vs rndgw", "share of the row-0 gain kept [95% CI]", "reading"]


def gain_table(cx: Ctx, section: str, table: str, names: Sequence[str], T: Arm, R: Arm, rows: List[dict], L_: int,
               strata, subsets: Optional[Dict[str, Tuple[Optional[set], str]]] = None,
               suffix: str = PM) -> Tuple[List[str], List[str], Dict]:
    """-> (gain table lines, strata table lines for X − top and X − rndgw, {name: gain result}).  subsets: {name:
    (ids or None, note)} adds a row '<X> (<suffix>)' on those samples (None = subset unknown: not available, note),
    stored as res[(name, suffix)]."""
    L = header(GCOLS)
    S = header(["contrast"] + ROW_COLS)
    res = {}
    todo = [(nm, None, None, "") for nm in names] + [(nm, ids, note, suffix) for nm, (ids, note) in
                                                     (subsets or {}).items()]
    for nm, ids, note, suf in todo:
        X = arm(cx, nm)
        tail = f" ({suf})" if suf else ""
        g = None if suf and ids is None else gain(X, T, R, ids if suf else None)
        res[(nm, suf) if suf else nm] = g
        for which, B, key in (("top", T, "vs_top"), ("rndgw", R, "vs_rnd")):
            p = g[key] if g else None
            gx = {} if p is None else dict(net=p["fixed"] - p["broken"], reading=g["code"], gain_ok=int(g["gain_ok"]))
            if p is not None and g["full"]:
                gx.update(share=g["share"][0], share_lo=g["share"][1], share_hi=g["share"][2])
            sub = (g["subset"] if g else "") + (f", {suf}" if suf else "")
            rows.append(crow(section, table, f"{X[0]} − {which}{tail}", p, kind="gain", stratum="all", a_tag=X[1],
                             b_tag=B[1], subset=sub, **gx))
            unk = f"{NA} ({note})" if suf and ids is None else None
            S.append(strata_line(section, table + "-strata", f"{X[0]} − {which}{tail}", X, B, strata, rows,
                                 ids=g["ids"] if g else (set() if suf else None), na=unk, subset=sub))
        if g is None:
            why = (f"{NA} ({note})" if suf and ids is None and X[2] and (T[2] or R[2]) else
                   missing(a=(X[1], X[2]), t=(T[1], T[2]), r=(R[1], R[2])))
            L.append(na_line([X[0] + tail, what_of(nm, L_)], why, len(GCOLS)))
            continue
        sh, vt, vr = g["share"], g["vs_top"], g["vs_rnd"]
        L.append(md_row([X[0] + tail, what_of(nm, L_), g["n"] if g["full"] else f"{g['n']} ({g['subset']})",
                         f3(g["acc_r"]), f3(g["acc_t"]), f3(g["acc_x"]), dci(vt), fbn(vt) if vt else "—", dci(vr),
                         fbn(vr) if vr else "—",
                         f"{pct(sh[0])} [{pct(sh[1])}, {pct(sh[2])}]" if math.isfinite(sh[0]) else "—",
                         g["reading"]]))
    return L, S, res


def did(A: Arm, B: Arm, C: Arm, D: Arm, ids=None) -> Optional[dict]:
    """(A − B) − (C − D) per sample on the samples of all four cells (∩ ids): Δ of each pair and of the
    difference of differences with the paired bootstrap."""
    if not all(x[2] for x in (A, B, C, D)):
        return None
    c = set(A[2]) & set(B[2]) & set(C[2]) & set(D[2])
    if ids is not None:
        c &= set(ids)
    c = sorted(c)
    if not c:
        return None
    a, b, cc, d = (acc_vec(x[2], c) for x in (A, B, C, D))
    return dict(n=len(c), ids=c, ab=boot([a - b]), cd=boot([cc - d]), dd=boot([(a - b) - (cc - d)]))


DCOLS = ["interaction", "n", "A − B [95% CI]", "C − D [95% CI]", "(A − B) − (C − D) [95% CI]"]


def did_line(section: str, table: str, label: str, A: Arm, B: Arm, C: Arm, D: Arm, rows: List[dict], ids=None,
             lead: Sequence = (), show: Optional[str] = None, na: Optional[str] = None, **extra):
    """(A − B) − (C − D) (∩ ids): -> (did result or None, md line = lead + DCOLS); label names the csv row, show
    (default label) the md row, na the reason when ids is a subset that is not known (pass ids = set())."""
    r = did(A, B, C, D, ids)
    d = dict(section=section, table=table, kind="interaction", label=label, stratum="all",
             available=int(r is not None), a_tag=A[1], b_tag=B[1], c_tag=C[1], d_tag=D[1], **extra)
    if r:
        d.update(n=r["n"], d_ab=r["ab"][0], d_ab_lo=r["ab"][1], d_ab_hi=r["ab"][2], d_cd=r["cd"][0],
                 d_cd_lo=r["cd"][1], d_cd_hi=r["cd"][2], d_acc=r["dd"][0], d_acc_lo=r["dd"][1], d_acc_hi=r["dd"][2])
    rows.append(d)
    head = list(lead) + [show or label]
    if r is None:
        gone = [x for x in (A, B, C, D) if not x[2]]
        why = missing(a=(A[1], A[2]), b=(B[1], B[2]), c=(C[1], C[2]), d=(D[1], D[2])) if gone or not na else na
        return None, na_line(head, why, len(lead) + len(DCOLS))
    return r, md_row(head + [r["n"], ci(r["ab"]), ci(r["cd"]), ci(r["dd"])])


def line_size(line: dict, N: int) -> int:
    """Final keep size of a given-set line on an N-token image: |keep| + min(add n, |C|), C = all minus keep minus
    the add's exclude (eval/methods/given.py)."""
    keep = {int(i) for i in line.get("keep") or []}
    a = line.get("add")
    if not a:
        return len(keep)
    return len(keep) + min(int(a.get("n") or 0), N - len(keep | {int(i) for i in a.get("exclude") or []}))


def kept_sizes(cx: Ctx, name: str, O: dict) -> Dict[str, float]:
    """Kept tokens per sample of the given-set cell of `name`: the pred row's (kept_indices), else the set line's."""
    _, lines = cx.set_lines(name)
    out = {}
    for b, o in O.items():
        if math.isfinite(o["n_kept"]):
            out[b] = float(o["n_kept"])
        elif b in lines:
            out[b] = float(line_size(lines[b], cx.grid[b][0] * cx.grid[b][1]))
    return out


def count_matched(cx: Ctx, arms: Dict[str, Arm]) -> Tuple[Optional[set], str]:
    """Samples on which every present cell of `arms` ({set name: arm}) that has the sample keeps the same number of
    tokens (kept_sizes); a sample with no known size in one of them is left out.  -> (ids, text), (None, reason) with
    fewer than two cells present."""
    have = {n: a for n, a in arms.items() if a[2]}
    if len(have) < 2:
        return None, "not computable with fewer than two E0 cells present"
    sizes = {n: kept_sizes(cx, n, a[2]) for n, a in have.items()}
    uni = set().union(*[set(a[2]) for a in have.values()])
    ok, unknown = set(), 0
    for b in uni:
        v = [sizes[n].get(b) for n, a in have.items() if b in a[2]]
        if any(x is None for x in v):
            unknown += 1
        elif len(set(v)) == 1:
            ok.add(b)
    return ok, (f"{len(ok)} of {len(uni)} samples keep the same number of tokens in every E0 cell present"
                + (f", {unknown} without a known size" if unknown else ""))


def add_short_txt(cx: Ctx, name: str = "only_gall_divfill") -> str:
    """How many population lines of the set file have add_short > 0 (an add with fewer candidates than n)."""
    _, lines = cx.set_lines(name)
    ls = [l for b, l in lines.items() if b in cx.base_p and l.get("add_short") is not None]
    if not ls:
        return f"{name} add_short unknown (no set lines with add_short)"
    return (f"{name} add short on {sum(float(l['add_short']) > 0 for l in ls)} of {len(ls)} lines (mean add_short "
            f"{np.mean([float(l['add_short']) for l in ls]):.2f})")


def share_txt(g: Optional[dict]) -> str:
    if not g or not math.isfinite(g["share"][0]):
        return NA
    s = g["share"]
    return f"{pct(s[0])} [{pct(s[1])}, {pct(s[2])}]"


# ----------------------------------------------------------------------------- E0

def sec_e0(cx: Ctx, rows: List[dict], strata, L_: int) -> Tuple[List[str], str]:
    L = ["## E0. Coverage or location: can as many diverse / IVC tokens replace row 0?", "",
         "Encoder stage, keep-only at the nominal budget B = ceil(N / 9) (retain0.111111), gather.  k = |row 0 minus "
         "GT| (the tokens top adds to the GT box).  divgw / ivcgw add k tokens chosen online (VisPruner diverse "
         "tokens with important ratio 0 / IVC reference tokens, alternately the best mean-cos and mean-sin M-RoPE "
         "rotation) to the GT box plus rndgw's own random fill outside row 0; divfill / divfilltop fill with "
         "diverse tokens outside row 0 instead of random ones, without / with row 0 (divfill adds max(B, |GT| + k) − "
         "|GT| of them, as many tokens as rndgw keeps).", "",
         "### E0a. Cells", ""]
    names = [TOP, RNDGW] + E0_SETS
    L += cell_table(cx, "E0", "E0a", [("none (baseline)", "uncompressed", "none", 1.0, "official", None)] +
                    [(lab(n), what_of(n, L_), gtag(n), R9, "roles", n) for n in names], rows)
    A = {n: arm(cx, n) for n in names}
    mt, mtxt = count_matched(cx, A)
    mtxt += f"; {add_short_txt(cx)}"
    mna = None if mt is not None else f"{NA} ({mtxt})"
    L += ["", "### E0b. Contrasts", "",
          "A − B paired on the samples of both cells.  fixed / broken / net = B wrong → A right / B right → A wrong / "
          f"fixed − broken.  ({CM}) = the same contrast on the samples where every E0 cell present keeps the same "
          f"number of tokens (every E0 cell keeps max(B, |GT| + k) unless an add or a fill is short; the guard): "
          f"{mtxt}.", ""]
    L += header(CCOLS)
    res, S = {}, header(["contrast"] + ROW_COLS)
    for suf in ("", CM):
        for a, b in E0_CONTRASTS:
            lb = f"{lab(a)} − {lab(b)}" + (f" ({suf})" if suf else "")
            ids = (mt if mt is not None else set()) if suf else None
            p, line = contrast("E0", "E0b", A[a], A[b], rows, label=lb, ids=ids, na=mna if suf else None,
                               subset=suf or "all")
            res[(a, b, suf) if suf else (a, b)] = p
            L.append(line)
            S.append(strata_line("E0", "E0b-strata", lb, A[a], A[b], strata, rows, ids=ids, na=mna if suf else None,
                                 subset=suf or "all"))
    L += ["", "### E0c. Share of the row-0 gain reproduced by as many diverse / IVC tokens", "",
          "On the samples of X, top and rndgw (all samples): share = (Acc X − Acc rndgw) / (Acc top − Acc rndgw) with "
          "a paired bootstrap CI; reading from the CIs of X − top and X − rndgw.", ""]
    G, _, gres = gain_table(cx, "E0", "E0c", ["only_gall_divgw", "only_gall_ivcgw"], A[TOP], A[RNDGW], rows, L_,
                             strata)
    L += G
    L += ["", "### E0d. 2 x 2: {random, diverse} fill x {no row 0, row 0}", "",
          "Row-0 gain under each fill and its interaction, per sample on the samples of all four cells (all / "
          f"{CM}).", ""]
    L += header(DCOLS)
    inter = {}
    for suf in ("", CM):
        lb = "(divfilltop − divfill) − (top − rndgw)" + (f" ({suf})" if suf else "")
        inter[suf], line = did_line("E0", "E0d", lb, A["only_gall_divfilltop"], A["only_gall_divfill"], A[TOP],
                                    A[RNDGW], rows, ids=(mt if mt is not None else set()) if suf else None,
                                    na=mna if suf else None, subset=suf or "all")
        L.append(line)
    L += ["", "### E0e. Contrasts by the GT box's first token row", "",
          "Δ A − B [95% CI] (n) within each stratum; the row-0 column is the samples whose GT box touches row 0 "
          "(E0c's X − top / X − rndgw strata on the samples of X, top and rndgw: csv table E0c-strata).", ""]
    L += S + [""]
    txt, bullet = e0_text(res, gres, inter, mtxt)
    return L + [txt, ""], bullet


def e0_text(res, gres, inter, mtxt: str) -> Tuple[str, str]:
    """E0 rule on the count-matched samples: position-specific when top − divgw and divfilltop − divfill
    both have a CI above 0; coverage when neither does and divgw − rndgw has one."""
    DG, DF, DFT = "only_gall_divgw", "only_gall_divfill", "only_gall_divfilltop"
    if not any(v for k, v in res.items()):
        s = "Not available yet: no E0 contrast (cells of only_gall_top, only_gall_rndgw and the E0 sets needed)."
        return s, "E0 (coverage vs location): " + s
    tr, dg, td = res.get((TOP, RNDGW)), res.get((DG, RNDGW)), res.get((TOP, DG))
    ig, ti = res.get(("only_gall_ivcgw", RNDGW)), res.get((TOP, "only_gall_ivcgw"))
    dft = res.get((DFT, DF))
    mtr, mdg, mtd, mdft = (res.get((a, b, CM)) for a, b in ((TOP, RNDGW), (DG, RNDGW), (TOP, DG), (DFT, DF)))
    im = inter.get(CM)
    s1 = (f"Row 0 vs as many random non-GT tokens outside row 0: top − rndgw = {cs(tr)}.  As many diverse tokens: "
          f"divgw − rndgw = {cs(dg)}, top − divgw = {cs(td)} (share of the row-0 gain reproduced "
          f"{share_txt(gres.get(DG))}); as many IVC reference tokens: ivcgw − rndgw = {cs(ig)}, "
          f"top − ivcgw = {cs(ti)} (share {share_txt(gres.get('only_gall_ivcgw'))}).")
    s2 = (f"divfill is sized as rndgw, so the 2 x 2 {{rndgw, top, divfill, divfilltop}} is count-matched by "
          f"construction; it is read on the count-matched samples ({mtxt}): there row 0 adds divfilltop − divfill = "
          f"{cs(mdft)} on a diverse fill (all samples: {cs(dft)}), "
          f"top − rndgw = {cs(mtr)}, top − divgw = {cs(mtd)}, divgw − rndgw = {cs(mdg)}" +
          (f"; the interaction (divfilltop − divfill) − (top − rndgw) = {ci(im['dd'])} on n = {im['n']}"
           if im else "; the interaction is not available") + ".")
    if mtd is None or mdft is None:
        gone = [nm for nm, p in (("top − divgw", mtd), ("divfilltop − divfill", mdft)) if p is None]
        verdict = f"not resolved ({' and '.join(gone)} not available on the count-matched samples)"
    elif small(mtd) or small(mdft):
        verdict = (f"not resolved (count-matched n = {mtd['n']} / {mdft['n']} for top − divgw / divfilltop − "
                   f"divfill, fewer than {MIN_MATCHED})")
    elif above(mtd["d"]) and above(mdft["d"]):
        verdict = "position-specific: row 0 beats as many diverse tokens and still helps on a diverse fill"
    elif not above(mtd["d"]) and not above(mdft["d"]) and mdg is None:
        verdict = "not resolved (divgw − rndgw, which the coverage reading needs, is not available)"
    elif not above(mtd["d"]) and not above(mdft["d"]) and above(mdg["d"]) and not small(mdg):
        verdict = ("consistent with coverage: as many diverse tokens are not measurably worse than row 0 and row 0 "
                   "adds nothing measurable on a diverse fill")
    else:
        verdict = "mixed / not resolved by the available cells"
    s3 = f"Reading (decision rule, count-matched samples): {verdict}."
    bullet = (f"E0 (coverage vs location): {verdict}; count-matched: top − divgw {dci(mtd)}, divfilltop − divfill "
              f"{dci(mdft)}, top − rndgw {dci(mtr)} (n = {mdft['n'] if mdft else 0}; all samples: top − rndgw "
              f"{dci(tr)}, divfilltop − divfill {dci(dft)}).")
    return " ".join([s1, s2, s3]), bullet


# ----------------------------------------------------------------------------- E1 / E2 / E3

def sec_gainfam(cx: Ctx, rows: List[dict], strata, L_: int, sec: str, title: str, intro: str, names: Sequence[str],
                contrasts: Sequence[Tuple[str, str]], inters: Sequence[tuple] = (),
                matched: Optional[Dict[str, Tuple[Optional[set], str]]] = None, note: str = "",
                extra: Sequence[str] = (), inter_title: str = ""):
    """Shared layout of E1-E3: cells (top, rndgw, names, extra), gain table of names vs top / rndgw, contrasts (a, b)
    with strata, interactions, strata.  matched: {cell name: (ids or None, note)} adds, on those samples, a gain row
    of that cell (suffix PM; gres key (name, PM)).  inters: (key, label, (a, b, c, d), m) = (a − b) − (c − d) per
    sample, on all samples (m None) or on matched[m]'s samples (not available while those are unknown).  extra:
    cells of the cell table that are not in the gain table.  -> (lines, gain results, contrast results {(a, b)},
    interaction results {key})"""
    matched = matched or {}
    L = [f"## {sec}. {title}", "", intro, "", f"### {sec}a. Cells", ""]
    allc = [TOP, RNDGW] + list(names) + [x for x in extra if x not in names]
    A = {n: arm(cx, n) for n in allc}
    L += cell_table(cx, sec, f"{sec}a", [(lab(n), what_of(n, L_), gtag(n), R9, "roles", n) for n in allc], rows)
    L += ["", f"### {sec}b. Each cell vs top and vs rndgw, share of the row-0 gain kept", "",
          "On the samples of X, top and rndgw (X ∩ top, X − top only, while rndgw is missing); f / b / net = fixed / "
          "broken / net vs the reference." + (f"  {note}" if note else ""), ""]
    G, GS, gres = gain_table(cx, sec, f"{sec}b", names, A[TOP], A[RNDGW], rows, L_, strata, subsets=matched)
    L += G
    cres, S, ires = {}, header(["contrast"] + ROW_COLS), {}
    if contrasts:
        L += ["", f"### {sec}c. Contrasts", "", "A − B paired on the samples of both cells.", ""] + header(CCOLS)
        for a, b in contrasts:
            lb = f"{lab(a)} − {lab(b)}"
            p, line = contrast(sec, f"{sec}c", A[a], A[b], rows, label=lb, subset="all")
            cres[(a, b)] = p
            L.append(line)
            S.append(strata_line(sec, f"{sec}c-strata", lb, A[a], A[b], strata, rows, subset="all"))
    if inters:
        L += ["", inter_title, ""] + header(DCOLS)
        for key, lb, (a, b, c, d), mk in inters:
            ids, why = matched[mk] if mk else (None, "")
            na = f"{NA} ({why})" if mk and ids is None else None
            ids = (set() if ids is None else ids) if mk else None
            ires[key], line = did_line(sec, f"{sec}c", lb, A[a], A[b], A[c], A[d], rows, ids=ids, na=na,
                                       subset=PM if mk else "all")
            L.append(line)
    L += ["", f"### {sec}d. By the GT box's first token row", "", "Δ A − B [95% CI] (n) within each stratum "
          "(X − top / X − rndgw on the samples of their row of the gain table: X ∩ top ∩ rndgw, or X ∩ top while "
          "rndgw is missing).", ""]
    L += GS + S[2:] + [""]
    return L, gres, cres, ires


def pending(gres, what: str) -> Optional[str]:
    """None when some cell has a full gain result; else the 'not available / not resolved yet' sentence, with the
    one-reference comparisons (X − top or X − rndgw) of the cells that have them."""
    if any(full(g) for g in gres.values()):
        return None
    got = [(n, g) for n, g in gres.items() if g and isinstance(n, str)]
    if not got:
        return f"Not available yet: no {what} cell together with top and rndgw."
    parts = [f"{lab(n)} − {'top' if g['vs_top'] else 'rndgw'} {dci(g['vs_top'] or g['vs_rnd'])} (n = {g['n']})"
             for n, g in got]
    return (f"Not resolved yet: the share of the row-0 gain needs top and rndgw (missing: {got[0][1]['missing']}); "
            f"so far " + "; ".join(parts) + ".")


def e1_text(gres, cres, inter) -> Tuple[str, str]:
    s = pending(gres, "e1")
    if s:
        return s, "E1 (ids / order / content): " + s
    facs = []
    for fac, cells in E1_FACTORS:
        got = [(c, gres[c]) for c in cells if full(gres.get(c))]
        if not got:
            facs.append((fac, "not available", ""))
            continue
        det = ", ".join(f"{lab(c)} keeps {share_txt(g)} ({g['reading']})" for c, g in got)
        if not all(g["gain_ok"] for _, g in got):
            v = "not resolved (row-0 gain not established)"
        elif any(g["code"] in LOSE for _, g in got):
            v = "needed"
        elif all(g["code"] in KEEP for _, g in got):
            v = "not needed"
        else:
            v = "not resolved"
        facs.append((fac, v, det))
    s1 = "What the row-0 gain needs -- " + "; ".join(f"{fac}: {v}" + (f" ({det})" if det else "")
                                                     for fac, v, det in facs) + "."
    bf, br = cres.get(("e1_bottomfirst", "e1_bottom")), cres.get(("e1_bottom", RNDGW))
    s2 = (f"Moving the last row to the front of the sequence: bottomfirst − bottom = {cs(bf)}; bottom − rndgw = "
          f"{cs(br)}; reversing the order: (toprev − rndgwrev) − (top − rndgw) = "
          f"{ci(inter['dd']) + ' on n = ' + str(inter['n']) if inter else NA}.")
    bullet = "E1 (ids / order / content): " + "; ".join(f"{fac} {v}" for fac, v, _ in facs) + \
        f"; bottomfirst − bottom {dci(bf)}."
    return " ".join([s1, s2]), bullet


def placebo_matched(cx: Ctx, q: str) -> Tuple[Optional[set], str]:
    """Count-matched placebo lines of query class q: the population samples whose e2_<q>_rndgw set line has n_short
    == 0 (the placebo blocks exactly k tokens; k = 0 no-op lines included).  -> (ids, text), or (None, reason) without
    set lines carrying k and n_short."""
    name = E2_PLC[q]
    _, lines = cx.set_lines(name)
    ls = [(b, float(l["k"]), float(l["n_short"])) for b, l in lines.items()
          if b in cx.base_p and l.get("k") is not None and l.get("n_short") is not None]
    if not ls:
        return None, f"no {name} set lines with k and n_short"
    k, ns = np.array([x[1] for x in ls]), np.array([x[2] for x in ls])
    ids = {b for b, kk, sh in ls if sh == 0}
    return ids, (f"{q}: {len(ids)} of {len(ls)} {name} lines count-matched (n_short = 0); the placebo blocks "
                 f"{np.mean(k - ns):.1f} tokens for k = {np.mean(k):.1f} on average, k = 0 on "
                 f"{int((k == 0).sum())} lines")


def exposure(line: dict) -> Tuple[int, int, float]:
    """-> (|keys|, exposure, per-key exposure) of a block set line: keys = the union of its block entries' keys;
    exposure = kept tokens outside the keys that follow the first key in the sequence (the line's order, else the
    keep in raster order); per-key exposure = the mean over the keys of the kept tokens outside the keys that follow
    that key (reported only; 0, 0, nan without keys)."""
    keys = {int(i) for e in line.get("block") or [] for i in (e.get("keys") or [])}
    if not keys:
        return 0, 0, float("nan")
    seq = [int(i) for i in (line.get("order") or sorted(int(i) for i in line.get("keep") or []))]
    after, per = 0, []                          # non-key tokens seen from the end of the sequence
    for t in reversed(seq):
        if t in keys:
            per.append(after)
        else:
            after += 1
    return len(keys), per[-1], float(np.mean(per))


def e2_exposure(cx: Ctx) -> Tuple[Dict[str, dict], str]:
    """Per population sample with both image-arm set lines (e2_img_all / e2_img_rndgw, else the e2_txt_* lines: the
    same keep and keys): k, |keys| and exposure of both arms, n_short.  -> ({bench_id: row}, source text)."""
    src, got = [], {}
    for side, names in (("all", ("e2_img_all", "e2_txt_all")), ("plc", (E2_PLC["img"], E2_PLC["txt"]))):
        for nm in names:
            _, lines = cx.set_lines(nm)
            ls = {b: l for b, l in lines.items() if b in cx.base_p}
            if ls:
                got[side] = ls
                src.append(nm)
                break
    if len(got) < 2:
        return {}, "no e2 set lines of both arms (e2_img_all / e2_txt_all and e2_img_rndgw / e2_txt_rndgw)"
    out = {}
    for b in sorted(set(got["all"]) & set(got["plc"])):
        la, lp = got["all"][b], got["plc"][b]
        ka, ea, pa = exposure(la)
        kq, eq, pq = exposure(lp)
        out[b] = dict(k=la.get("k", lp.get("k")), keys_all=ka, keys_plc=kq, exp_all=ea, exp_plc=eq, kexp_all=pa,
                      kexp_plc=pq, n_short=lp.get("n_short"))
    return out, " / ".join(src) + " set lines"


def tercile_strata(v: Dict[str, float]) -> Tuple[List[Tuple[str, set]], str]:
    """T1 / T2 / T3 of v by its quantiles 1/3, 2/3 (T1 = v <= e1, T2 = e1 < v <= e2, T3 = v > e2) -> (strata, edges)."""
    if not v:
        return [(nm, set()) for nm in ("T1", "T2", "T3")], "—"
    e1, e2 = (float(x) for x in np.quantile(np.array(list(v.values())), [1 / 3, 2 / 3]))
    return [("T1", {b for b, x in v.items() if x <= e1}), ("T2", {b for b, x in v.items() if e1 < x <= e2}),
            ("T3", {b for b, x in v.items() if x > e2})], f"{e1:.3g} / {e2:.3g}"


def exp_stats(v) -> str:
    v = np.asarray(list(v), dtype=float)
    if not len(v):
        return "—"
    return f"mean {v.mean():.1f}, median {np.median(v):.1f}, range {v.min():.0f}-{v.max():.0f}"


EXP_LB = "(e2_img_all − top) − (e2_img_rndgw − rndgw)"


def sec_e2_exposure(rows: List[dict], A: Dict[str, Arm], ex: Dict[str, dict], src: str,
                    pm: Dict[str, Tuple[Optional[set], str]]) -> Tuple[List[str], dict]:
    """E2e: exposure of both image-arm lines and the image-arm corrected effect by terciles of the placebo's exposure
    over the count-matched lines with placebo keys.  -> (lines, {'strata': [(name, ids)], 'edges', 'res': {name: did
    result or None}})"""
    L = ["### E2e. Exposure of the image queries to the blocked keys", "",
         "Exposure = kept image tokens outside the keys that follow the first blocked key in the sequence (raster "
         "order of the kept tokens), per set line; R0' (e2_img_all, TOPKEEP) precedes every image token, X "
         "(e2_img_rndgw, RNDGWKEEP) lies inside the image, so fewer image queries can read the placebo's keys.  "
         "Terciles of the placebo's exposure over the count-matched placebo lines (n_short = 0) with keys; "
         "per-sample values in mech_e2_exposure_<model>.csv.", ""]
    if not ex:
        rows.append(dict(section="E2", table="E2e", kind="interaction", label=EXP_LB, stratum="all with keys",
                         available=0, subset="exposure"))
        return L + [f"{NA} ({src}).", ""], dict(strata=[], edges="—", res={})
    ids_m = pm.get("e2_img_all", (None, ""))[0]
    wk = {b: e for b, e in ex.items() if e["keys_plc"] > 0 and (ids_m is None or b in ids_m)}
    lower = sum(1 for e in wk.values() if e["exp_plc"] < e["exp_all"])
    L += [f"Lines ({src}): {len(ex)}; with placebo keys{' and count-matched' if ids_m is not None else ''}: "
          f"{len(wk)}.  Exposure of R0' (e2_img_all): {exp_stats(e['exp_all'] for e in wk.values())}; of X "
          f"(e2_img_rndgw): {exp_stats(e['exp_plc'] for e in wk.values())}; X is less exposed than R0' on {lower} "
          f"of {len(wk)} lines.  Per-key exposure (image queries after each key, mean over the keys; reported, not "
          f"stratified): R0' {exp_stats(e['kexp_all'] for e in wk.values())}; X "
          f"{exp_stats(e['kexp_plc'] for e in wk.values())}.", ""]
    st, edges = tercile_strata({b: float(e["exp_plc"]) for b, e in wk.items()})
    cols = ["stratum", "placebo exposure edges", "n lines", "mean exposure R0' / X", "e2_img_all − top [95% CI]",
            "e2_img_rndgw − rndgw [95% CI]", f"{EXP_LB} [95% CI]"]
    L += header(cols)
    res = {}
    Xa, Xp = A["e2_img_all"], A[E2_PLC["img"]]
    for nm, sids in [("all with keys", set(wk))] + st:
        r = did(Xa, A[TOP], Xp, A[RNDGW], sids)
        res[nm] = r
        ea = nmean([wk[b]["exp_all"] for b in sids]) if sids else float("nan")
        ep = nmean([wk[b]["exp_plc"] for b in sids]) if sids else float("nan")
        d = dict(section="E2", table="E2e", kind="interaction", label=EXP_LB, stratum=nm, available=int(r is not None),
                 subset="exposure", n_lines=len(sids), exp_edges=edges, mean_exp_all=ea, mean_exp_plc=ep,
                 a_tag=Xa[1], b_tag=A[TOP][1], c_tag=Xp[1], d_tag=A[RNDGW][1])
        if r:
            d.update(n=r["n"], d_ab=r["ab"][0], d_ab_lo=r["ab"][1], d_ab_hi=r["ab"][2], d_cd=r["cd"][0],
                     d_cd_lo=r["cd"][1], d_cd_hi=r["cd"][2], d_acc=r["dd"][0], d_acc_lo=r["dd"][1],
                     d_acc_hi=r["dd"][2])
        rows.append(d)
        cells = [nm, "—" if nm == "all with keys" else edges, len(sids), f"{f2u(ea)} / {f2u(ep)}"]
        if r is None:
            gone = [x for x in (Xa, A[TOP], Xp, A[RNDGW]) if not x[2]]
            why = (f"{NA} (missing: {', '.join(x[1] for x in gone)})" if gone else f"{NA} (no common samples)")
            L.append(na_line(cells, why, len(cols)))
        else:
            L.append(md_row(cells + [f"{ci(r['ab'])} (n = {r['n']})", ci(r["cd"]), ci(r["dd"])]))
    return L + [""], dict(strata=st, edges=edges, res=res)


def noop_flag(nz: Optional[dict], corrected: bool = False) -> str:
    """'' unless e3_noop − top has a CI excluding 0; then the flag appended to the E2 / E3 readings.  It is limited to
    the gain readings (hooked X vs the unhooked top / rndgw); corrected=True (E2) adds that the placebo-corrected
    effect, hooked − unhooked in both terms, cancels the keep-independent part of the noise (module docstring)."""
    p = (nz or {}).get("p")
    if not p or not (above(p["d"]) or below(p["d"])):
        return ""
    s = (f" [flag: the kernel no-op itself differs from top (e3_noop − top = {ci(p['d'])}), so the gain readings "
         f"(X − top, X − rndgw, share of the gain: a hooked cell vs unhooked ones) include the hooked path's kernel "
         f"noise; X − e3_noop (same keep, same hooked path) is free of it")
    if corrected:
        s += ("; the placebo-corrected effect (e2_<q>_all − top) − (e2_<q>_rndgw − rndgw) is hooked − unhooked in "
              "both terms and cancels its keep-independent part, so it is the noise-matched reading")
    return s + "]"


def e2_text(gres, cres, ires, L_: int, pm: Dict[str, Tuple[Optional[set], str]], ex_r: dict,
            nz: Optional[dict]) -> Tuple[str, str]:
    """Path q named when, on its count-matched placebo lines, e2_<q>_all loses the row-0 gain (≈ rndgw / between /
    below rndgw, gain established) and (e2_<q>_all − top) − (e2_<q>_rndgw − rndgw) has a CI below 0; a named image
    path is flagged when the correction of the highest placebo-exposure tercile T3 has none (module docstring)."""
    s = pending(gres, "e2")
    if s:
        return s, "E2 (attention path): " + s
    parts, paths, unres = [], [], []
    for q, nm in E2_Q.items():
        a, plc = f"e2_{q}_all", E2_PLC[q]
        g, gm = gres.get(a), gres.get((a, PM))
        c_all, c_m = ires.get((q, "all")), ires.get((q, PM))
        ids, note = pm.get(a, (None, f"no {plc} set lines with k and n_short"))
        lh = cres.get((f"e2_{q}_lo", f"e2_{q}_hi"))
        parts.append(f"blocking the {nm} queries' attention to R0' in all layers keeps {share_txt(g)} of the gain "
                     f"({g['reading'] if g else NA}), {q}_all − noop = {cs(cres.get((a, NOOP)))}; placebo-corrected "
                     f"({q}_all − top) − ({q}_rndgw − rndgw) = "
                     f"{ci(c_m['dd']) + ' on n = ' + str(c_m['n']) if c_m else NA} on the count-matched lines "
                     f"({note}; all samples {ci(c_all['dd']) if c_all else NA}); {q}_lo − {q}_hi = {cs(lh)} "
                     f"(> 0 = blocking the upper half "
                     f"[{L_ // 2}, {L_}) costs more)")
        if ids is None:
            unres.append(f"{nm}: {note}")
        elif c_m is None or not full(gm):
            unres.append(f"{nm}: no count-matched comparison with top, rndgw and {plc}")
        elif c_m["n"] < MIN_MATCHED or small(gm):
            unres.append(f"{nm}: {min(c_m['n'], gm['n'])} count-matched placebo samples, fewer than {MIN_MATCHED}")
        elif gm["gain_ok"] and gm["code"] in LOSE and below(c_m["dd"]):
            paths.append(nm)
    s = "; ".join(parts) + f"; img_all − txt_all = {cs(cres.get(('e2_img_all', 'e2_txt_all')))}."
    er = ex_r.get("res") or {}
    if er:
        s += (f"  Image-arm correction by placebo-exposure tercile (edges {ex_r.get('edges', '—')}): " +
              ", ".join(f"{k} {ci(r['dd']) + ' (n = ' + str(r['n']) + ')' if r else NA}" for k, r in er.items()) +
              ".")
    t3 = er.get("T3")
    flag = ""
    if "image" in paths and not (t3 and below(t3["dd"])):
        flag = (" (image flagged: the correction has no CI below 0 in the highest placebo-exposure tercile T3"
                f"{' (' + ci(t3['dd']) + ')' if t3 else ', not available'}, so the image reading may reflect the "
                "placebo's lower exposure)")
    tail = f"; not resolved for {'; '.join(unres)}" if unres else ""
    if paths:
        verdict = (f"row 0 acts through the {' and '.join(paths)} path{'s' if len(paths) > 1 else ''} (count-matched "
                   f"placebo){flag}{tail}")
    elif len(unres) == 2:
        verdict = f"not resolved ({'; '.join(unres)})"
    else:
        verdict = f"no path whose blocking measurably loses the gain beyond a count-matched placebo{tail}"
    verdict += noop_flag(nz, corrected=True)
    return f"{s[0].upper()}{s[1:]} Reading: {verdict}.", f"E2 (attention path): {verdict}."


def sec_noop(cx: Ctx, rows: List[dict], strata) -> Tuple[List[str], Optional[dict], str]:
    """Kernel no-op e3_noop vs top (module docstring).  -> (lines, {'p': pair, 'box', 'text'} or None, bullet)"""
    T, Z = arm(cx, TOP), arm(cx, NOOP)
    L = ["### E3e. Kernel no-op: e3_noop vs top", "",
         "e3_noop = TOPKEEP with an empty block on every layer: the hooked path (explicit attention mask) masking "
         "nothing, against the unhooked given-only_gall_top_kpid.  box differs = share of the common samples whose "
         "first predicted box differs (None without a parsable box), in brackets the count; text differs = raw_text "
         "differs; bootstrap 95% CIs.", ""]
    cols = ["contrast", "n", "box differs [95% CI] (count)", "text differs [95% CI]", "Acc noop", "Acc top",
            "Δ noop − top [95% CI]", "fixed / broken / net", "ΔmIoU [95% CI]"]
    lb = "e3_noop − top"
    p = pair(Z[2], T[2])
    d = crow("E3", "E3e", lb, p, kind="contrast", stratum="all", a_tag=Z[1], b_tag=T[1], subset="all")
    rows.append(d)
    S = strata_line("E3", "E3e-strata", lb, Z, T, strata, rows)
    tail = ["", "By the GT box's first token row:", ""] + header(["contrast"] + ROW_COLS) + [S, ""]
    if p is None:
        why = missing(a=(Z[1], Z[2]), b=(T[1], T[2]))
        return (L + header(cols) + [na_line([lb], why, len(cols))] + tail,
                None, f"Kernel no-op (e3_noop vs top): {why}.")
    pz, pt = (find_ratio(cx.Q.get(t, {}), R9) for t in (Z[1], T[1]))
    bd = [float(_box(pz[b]) != _box(pt[b])) for b in p["ids"]]
    td = [float((pz[b].get("raw_text") or "") != (pt[b].get("raw_text") or "")) for b in p["ids"]]
    box, txt = boot([bd]), boot([td])
    d.update(net=p["fixed"] - p["broken"], box_diff=box[0], box_diff_lo=box[1], box_diff_hi=box[2],
             n_box_diff=int(sum(bd)), text_diff=txt[0], text_diff_lo=txt[1], text_diff_hi=txt[2])
    L += header(cols) + [md_row([lb, p["n"], f"{pct(box[0])} [{pct(box[1])}, {pct(box[2])}] ({int(sum(bd))})",
                                 f"{pct(txt[0])} [{pct(txt[1])}, {pct(txt[2])}]", f3(p["acc_a"]), f3(p["acc_b"]),
                                 dci(p), fbn(p), ci(p["dm"])])]
    s = (f"the hooked path alone changes the predicted box on {pct(box[0])} [{pct(box[1])}, {pct(box[2])}] of "
         f"{p['n']} samples ({int(sum(bd))}) and the raw text on {pct(txt[0])}; Δ Acc noop − top = {cs(p)}, fixed / "
         f"broken {p['fixed']} / {p['broken']}.")
    return L + tail + [s[0].upper() + s[1:], ""], dict(p=p, box=box, text=txt), f"Kernel no-op (e3_noop vs top): {s}"


def e3_text(gres, cres=None, nz: Optional[dict] = None) -> Tuple[str, str]:
    got = [(k, gres.get(f"e3_k{k}")) for k in E3_K]
    s = pending(gres, "e3")
    if s:
        return s, "E3 (absorption depth): " + s
    s1 = "Deleting R0' from layer k on keeps " + ", ".join(
        f"k = {k}: {share_txt(g)} ({CODE_TXT[g['code']] if g else NA})" for k, g in got) + " of the row-0 gain."
    s1 += "  Against the hooked no-op: " + ", ".join(
        f"k{k} − noop {dci((cres or {}).get((f'e3_k{k}', NOOP)))}" for k in E3_K) + "."
    kept = [k for k, g in got if g and g["gain_ok"] and g["code"] in KEEP]
    lost = [k for k, g in got if g and g["gain_ok"] and g["code"] in LOSE]
    if kept:
        v = f"absorbed by layer {min(kept)} (deleting from there on is not measurably worse than top)"
    elif lost:
        v = f"not absorbed by layer {max(lost)} (the gain is still lost when deleting from there on)"
    else:
        v = "not resolved by the available cells"
    v += noop_flag(nz)
    return f"{s1} Reading: {v}.", f"E3 (absorption depth): {v}."


# ----------------------------------------------------------------------------- E8

def strip_base(cx: Ctx, m: str, rl: str) -> Tuple[Arm, str]:
    r = P6_R[rl]
    if m in NEEDS_BASE:
        t = gtag(f"anc_base_{m}_{rl}", PIPE[m])
        return ("base", t, cx.outcome(t, r)), "anc_base"
    t = gather_tag(m)
    return ("base", t, cx.outcome(t, r, "official")), "official"


def strip_k(cx: Ctx, m: str, rl: str) -> Tuple[Dict[str, float], Dict[str, float], str]:
    """-> (k0, kL per sample, source): the strip set lines' k0 / kL, else kept_indices of the official gather row."""
    for x in STRIP:
        _, lines = cx.set_lines(f"strip_{x}_{m}_{rl}")
        k0 = {b: float(l["k0"]) for b, l in lines.items() if l.get("k0") is not None and b in cx.base_p}
        if k0:
            kl = {b: float(l["kL"]) for b, l in lines.items() if l.get("kL") is not None and b in cx.base_p}
            return k0, kl, f"strip_{x}_{m}_{rl} lines"
    pm = find_ratio(cx.P.get(gather_tag(m), {}), P6_R[rl]) or {}
    k0, kl = {}, {}
    for b in cx.pop:
        p = pm.get(b)
        if not p or p.get("error") or not p.get("kept_indices"):
            continue
        gh, gw = cx.grid[b]
        ki = np.asarray(p["kept_indices"], dtype=int)
        k0[b], kl[b] = float((ki < gw).sum()), float((ki >= (gh - 1) * gw).sum())
    return k0, kl, (f"{gather_tag(m)} kept_indices" if k0 else "—")


def k0_strata(k0: Dict[str, float]) -> Tuple[List[Tuple[str, set]], str]:
    st, edges = tercile_strata(k0)
    return st + [("k0 > 0", {b for b, v in k0.items() if v > 0})], edges


def strip_book(cx: Ctx, m: str, rl: str) -> Tuple[Optional[dict], str]:
    """Bookkeeping of the four strip set files of (m, rl): lines, short lines (n_added < n_removed), _meta extras."""
    out, txt = {}, []
    for x in STRIP:
        meta, lines = cx.set_lines(f"strip_{x}_{m}_{rl}")
        if not lines and meta is None:
            continue
        ls = [l for b, l in lines.items() if b in cx.base_p]
        sh = sum(1 for l in ls if l.get("n_added") is not None and l.get("n_removed") is not None
                 and l["n_added"] < l["n_removed"])
        rem = nmean([l.get("n_removed", float("nan")) for l in ls]) if ls else float("nan")
        out[x] = dict(n=len(ls), short=sh, removed=rem)
        mt = ", ".join(f"{k} {v}" for k, v in (meta or {}).items()
                       if k in ("skipped", "n_short", "short", "n_add_short") and v not in (None, {}, 0))
        txt.append(f"{x}: {len(ls)} lines, removed {rem:.1f}, short {sh}" + (f" ({mt})" if mt else ""))
    return (out or None), "; ".join(txt) or "—"


def sec_e8(cx: Ctx, rows: List[dict], strata) -> Tuple[List[str], str]:
    L = ["## E8. Do official keep-sets rely on row 0?", "",
         "Gather, each method in its official pipeline (PIPE), ratios 1/9 and 1/18.  K = the official gather row's "
         "kept set; strip_top removes K ∩ row 0 (k0 tokens) and adds as many random tokens outside K ∪ row 0 ∪ last "
         "row; strip_rnd removes as many random K tokens outside row 0 and the last row; strip_bot / strip_rndb the "
         "same for the last row (kL).  Budget unchanged.  Base: the official cell (divprune / vispruner / cdpruner "
         "/ random; given-K reproduces it) or the same-pipeline anc_base cell (NEEDS_BASE methods).  k0 / kL = mean "
         "kept tokens of row 0 / the last row over the population samples, from the strip set lines (else from "
         "the official cell's kept_indices).", "", "### E8a. Keep-set bookkeeping", ""]
    bcols = ["method", "ratio", "base", "k0 / kL source", "n", "mean k0", "mean kL", "share k0 > 0", "set files"]
    L += header(bcols)
    con, strat, kstr, cells_md, res = header(["method", "ratio"] + CCOLS), header(
        ["method", "ratio", "contrast"] + ROW_COLS), header(
        ["method", "ratio", "contrast", "k0 edges", "T1 (low k0)", "T2", "T3 (high k0)", "k0 > 0"]), [], {}
    dds = header(["method", "ratio"] + DCOLS)
    for m in P6_METHODS:
        for rl, r in P6_R.items():
            B, kind = strip_base(cx, m, rl)
            arms = {x: (f"strip_{x}", gtag(f"strip_{x}_{m}_{rl}", PIPE[m]),
                        cx.outcome(gtag(f"strip_{x}_{m}_{rl}", PIPE[m]), r)) for x in STRIP}
            arms["base"] = B
            k0, kl, src = strip_k(cx, m, rl)
            bk, btxt = strip_book(cx, m, rl)
            ids0 = sorted(k0)
            rows.append(dict(section="E8", table="E8a", kind="book", label=f"bookkeeping {m} {rl}", stratum="all",
                             method=m, ratio=r, available=int(bool(k0)), n=len(ids0), base_kind=kind, base_tag=B[1],
                             k_source=src, mean_k0=nmean([k0[b] for b in ids0]) if ids0 else "",
                             mean_kL=nmean([kl[b] for b in ids0 if b in kl]) if ids0 else "",
                             share_k0_pos=float(np.mean([k0[b] > 0 for b in ids0])) if ids0 else "", set_files=btxt))
            L.append(md_row([m, RL[rl], f"{kind} ({B[1]}{'' if B[2] else ', missing'})", src, len(ids0),
                             f"{nmean([k0[b] for b in ids0]):.2f}" if ids0 else "—",
                             f"{nmean([kl[b] for b in ids0 if b in kl]):.2f}" if ids0 and kl else "—",
                             pct(float(np.mean([k0[b] > 0 for b in ids0]))) if ids0 else "—", btxt]))
            have = [x for x in STRIP if arms[x][2]]
            if have:
                cells_md += cell_table(cx, "E8", "E8b", [(f"{m} {RL[rl]} {a[0]}", kind if x == "base" else
                                                          STRIP_WHAT[x], a[1], r,
                                                          "official" if (x == "base" and kind == "official")
                                                          else "roles", None if x == "base" else
                                                          f"strip_{x}_{m}_{rl}")
                                                         for x, a in [("base", B)] + [(x, arms[x]) for x in STRIP]],
                                       rows)[2:]
            kst, edges = k0_strata(k0)
            lead = (m, RL[rl])
            for a, b in E8_CONTRASTS:
                A_, B_ = arms[a], arms[b]
                show = f"{A_[0]} − {B_[0]}"
                label = f"{show} {m} {rl}"
                p, line = contrast("E8", "E8c", A_, B_, rows, label=label, lead=lead, show=show, method=m, ratio=r,
                                   base_kind=kind)
                res[(m, rl, a, b)] = p
                if have:
                    con.append(line)
                    strat.append(strata_line("E8", "E8d", label, A_, B_, strata, rows, lead=lead, show=show,
                                             method=m, ratio=r))
                    kstr.append(strata_line("E8", "E8e", label, A_, B_, kst, rows, lead=lead, show=show,
                                            post=(edges,), method=m, ratio=r, k0_edges=edges))
            res[(m, rl, "dd")], line = did_line("E8", "E8c-inter", f"{E8_DD} {m} {rl}", arms["top"], arms["rnd"],
                                                arms["bot"], arms["rndb"], rows, lead=lead, show=E8_DD, method=m,
                                                ratio=r)
            if have:
                dds.append(line)
            if not have:
                con.append(na_line([m, RL[rl]], f"{NA} (no strip cell: {gtag(f'strip_*_{m}_{rl}', PIPE[m])})",
                                   len(CCOLS) + 2))
    none_yet = ["No strip cell is available yet."]
    L += ["", "### E8b. Cells (method x ratio with at least one strip cell)", ""]
    L += (header(CELL_COLS) + cells_md) if cells_md else none_yet
    L += ["", "### E8c. Contrasts", "", "A − B paired on the samples of both cells; key = strip_top − strip_rnd "
          "(row 0 vs as many random kept tokens outside row 0 and the last row), last-row control strip_bot − "
          "strip_rndb, row 0 vs last row strip_top − strip_bot (k0 vs kL tokens removed).", ""] + con
    L += ["", "Row-0 excess over its random control vs last-row excess over its own (count-matched within each "
          "pair), per sample on the samples of all four strip cells:", ""] + (dds if len(dds) > 2 else none_yet)
    L += ["", "### E8d. By the GT box's first token row", ""] + (strat if len(strat) > 2 else none_yet)
    L += ["", "### E8e. By k0 tercile", "", "Edges = population quantiles 1/3, 2/3 of k0 for the method and ratio "
          "(T1 = k0 ≤ e1, T2 = e1 < k0 ≤ e2, T3 = k0 > e2; an empty tercile when edges coincide); k0 > 0 = the "
          "samples where strip_top changes K.", ""] + (kstr if len(kstr) > 2 else none_yet) + [""]
    txt, bullet = e8_text(res)
    return L + [txt, ""], bullet


def e8_text(res) -> Tuple[str, str]:
    keys = [(m, rl) for m in P6_METHODS for rl in P6_R if res.get((m, rl, "top", "rnd"))]
    if not keys:
        s = "Not available yet: no strip_top / strip_rnd pair."
        return s, "E8 (official methods and row 0): " + s
    rely, border, nolast, none_, neg = [], [], [], [], []
    for m, rl in keys:
        p, tb, dd = res[(m, rl, "top", "rnd")], res.get((m, rl, "top", "bot")), res.get((m, rl, "dd"))
        item = f"{m} {RL[rl]} top − rnd {dci(p)}, top − bot {dci(tb)}"
        if not below(p["d"]):
            (neg if above(p["d"]) else none_).append(item)
        elif tb is None:
            nolast.append(item)
        elif below(tb["d"]):
            rely.append(item + ("" if dd and below(dd["dd"]) else
                                f"; count-matched {E8_DD} = {ci(dd['dd'])} does not exclude 0" if dd else
                                f"; count-matched {E8_DD} {NA}"))
        else:
            border.append(item)
    grp = [("rely on row 0 (top − rnd and top − bot CIs below 0)", rely),
           ("not row-0 specific (top − rnd CI below 0, top − bot not)", border),
           ("not resolved (top − rnd CI below 0, strip_bot missing)", nolast),
           ("top − rnd includes 0", none_), ("top − rnd above 0", neg)]
    s1 = (f"Removing row 0 vs as many random kept tokens (strip_top − strip_rnd) and vs the last row (strip_top − "
          f"strip_bot), {len(keys)} method x ratio cells -- " +
          "; ".join(f"{t}: {len(g)} ({' | '.join(g)})" for t, g in grp if g) + ".")
    if rely:
        v = ("some official methods rely on the row-0 tokens they keep (removing them hurts more than removing as "
             "many random kept tokens and more than removing the last row)")
    elif border:
        v = ("not row-0 specific: removing row 0 hurts more than removing as many random kept tokens, but not "
             "measurably more than removing the last row")
    elif nolast:
        v = ("not resolved: removing row 0 hurts more than removing as many random kept tokens, but the last-row "
             "control strip_bot is missing")
    else:
        v = ("no evidence that the official methods rely on their row-0 tokens (removing them is not measurably "
             "worse than removing as many random kept tokens)")
    n_tr = len(rely) + len(border) + len(nolast)
    return f"{s1} Reading (decision rule): {v}.", (
        f"E8 (official methods and row 0): {v}; top − rnd CI < 0 in {n_tr}/{len(keys)}, of which top − bot CI < 0 "
        f"too in {len(rely)}.")


# ----------------------------------------------------------------------------- X: ViT-window check

def sec_x(cx: Ctx, rows: List[dict], strata) -> Tuple[List[str], str]:
    L = ["## X. Vision-encoder window check: does the top / bottom asymmetry depend on gh % 4?", "",
         "The Qwen2.5-VL ViT attends within 4 x 4-token windows tiled from the top-left and padded at the bottom / "
         "right, so the last token row sits in a full window only when gh % 4 == 0 (row 0 always does).  If the "
         "row-0 vs last-row gap came from this asymmetry it should shrink when gh % 4 == 0.  Gather, 1/9; "
         "difference = (gh % 4 == 0) − (gh % 4 != 0), two independent groups, bootstrap within each.", ""]
    g0 = {b for b in cx.pop if cx.grid[b][0] % 4 == 0}
    g1 = set(cx.pop) - g0
    L += [f"Population: {len(g0)} samples with gh % 4 == 0, {len(g1)} with gh % 4 != 0.", ""]
    A = {n: arm(cx, n) for n in (TOP, BOT5, OG, "e1_bottom")}
    cols = ["contrast", "all [95% CI] (n)", "gh % 4 == 0", "gh % 4 != 0", "difference [95% CI]"]
    L += header(cols)
    S = header(["contrast"] + ROW_COLS)
    res = {}
    for a, b in ((TOP, BOT5), (TOP, "e1_bottom"), (BOT5, OG), (TOP, OG)):
        label = f"{lab(a)} − {lab(b)}"
        pa = pair(A[a][2], A[b][2])
        rows.append(crow("X", "X", label, pa, kind="contrast", stratum="all", a_tag=A[a][1], b_tag=A[b][1]))
        if pa is None:
            rows.append(dict(section="X", table="X", kind="interaction", label=label, stratum="gh%4 difference",
                             available=0, a_tag=A[a][1], b_tag=A[b][1]))
            L.append(na_line([label], missing(a=(A[a][1], A[a][2]), b=(A[b][1], A[b][2])), len(cols)))
            S.append(strata_line("X", "X-strata", label, A[a], A[b], strata, rows))
            continue
        ps = []
        for nm, ids in (("gh % 4 == 0", g0), ("gh % 4 != 0", g1)):
            p = pair(A[a][2], A[b][2], ids)
            ps.append(p)
            rows.append(crow("X", "X", label, p, kind="strata", stratum=nm, a_tag=A[a][1], b_tag=A[b][1]))
        v = [acc_vec(A[a][2], p["ids"]) - acc_vec(A[b][2], p["ids"]) if p else [] for p in ps]
        dd = boot_two(*v)
        res[(a, b)] = (pa, ps, dd)
        rows.append(dict(section="X", table="X", kind="interaction", label=label, stratum="gh%4 difference",
                         available=int(ok_t(dd)), a_tag=A[a][1], b_tag=A[b][1], d_acc=dd[0], d_acc_lo=dd[1],
                         d_acc_hi=dd[2], n=sum(p["n"] for p in ps if p)))
        L.append(md_row([label, f"{ci(pa['d'])} ({pa['n']})"] +
                        [f"{ci(p['d'])} ({p['n']})" if p else "— (0)" for p in ps] + [ci(dd) if ok_t(dd) else "—"]))
        S.append(strata_line("X", "X-strata", label, A[a], A[b], strata, rows))
    L += ["", "By the GT box's first token row:", ""] + S + [""]
    tb = res.get((TOP, BOT5))
    if tb is None:
        s = "Not available yet: given-only_gall_top_kpid and given-only_gall_bottom_kpid are needed."
        return L + [s, ""], "X (ViT window confound): " + s
    pa, (p0, p1), dd = tb
    if ok_t(dd) and dd[2] < 0:
        v = ("the top / bottom gap shrinks when the last row fills a ViT window (consistent with a vision-encoder "
             "confound)")
    elif ok_t(dd) and dd[1] > 0:
        v = ("the top / bottom gap is larger when the last row fills a ViT window (opposite to the window confound, "
             "which therefore does not explain it)")
    else:
        v = "no evidence that the top / bottom gap depends on whether the last row fills a ViT window"
    s = (f"top − bottom = {cs(pa)} overall, {ci(p0['d']) if p0 else '—'} on gh % 4 == 0 and "
         f"{ci(p1['d']) if p1 else '—'} on gh % 4 != 0 (difference {ci(dd) if ok_t(dd) else '—'}); reading: {v}.")
    return L + [s, ""], f"X (ViT window confound): {v}; top − bottom {dci(pa)}."


def ok_t(t) -> bool:
    return bool(t) and all(isinstance(x, float) and math.isfinite(x) for x in t)


# ----------------------------------------------------------------------------- E7: other models

def read_cell(root, model: str, tag: str, r: float) -> Optional[Dict[str, dict]]:
    """{bench_id: row} of <root>/<model>/<tag>/retain<r:g>.jsonl; None without a root or that file."""
    path = Path(root) / model / tag / f"retain{r:g}.jsonl" if root else None
    if path is None or not path.exists():
        return None
    return {p["bench_id"]: p for p in read_jsonl(path)}


def x_outcome(p: dict, s, pb: dict, base: bool = False) -> dict:
    """E7 outcome of one row vs the model's baseline row pb: right, iou, fate, dy_c / dx_c = signed centre shift of the
    first box in units of the image height / width, dlog_h / dlog_w, n_kept = |kept_indices| (N for the baseline
    without them), kept_frac, n_full = N."""
    fa, iou = fate(p, s)
    bc, bu = _box(p), _box(pb)
    nan = float("nan")
    g = dict(dy_c=nan, dx_c=nan, dlog_h=nan, dlog_w=nan)
    if bc is not None and bu is not None:
        W, H = s.widths[0], s.heights[0]
        g["dx_c"] = ((bc[0] + bc[2]) - (bu[0] + bu[2])) / 2 / W
        g["dy_c"] = ((bc[1] + bc[3]) - (bu[1] + bu[3])) / 2 / H
        hc, hu, wc, wu = bc[3] - bc[1], bu[3] - bu[1], bc[2] - bc[0], bu[2] - bu[0]
        g["dlog_h"] = math.log(hc / hu) if hc > 0 and hu > 0 else nan
        g["dlog_w"] = math.log(wc / wu) if wc > 0 and wu > 0 else nan
    N, ki = p.get("n_visual_tokens_full"), p.get("kept_indices")
    nk = float(len(ki)) if ki else (float(N) if base and N else nan)
    return dict(right=float(fa == "right"), iou=float(iou), fate=fa, n_kept=nk, n_full=N,
                kept_frac=nk / N if N and math.isfinite(nk) else nan, **g)


class XModel:
    """E7 cells of one model: population = the single-image single-box samples of --split (cx.S) with an error-free
    baseline row <preds>/<model>/none/retain1.jsonl; outcome(tag) = {bench_id: x_outcome} of the error-free population
    rows of <roles>/<model>/<tag>/retain0.111111.jsonl (None without such rows)."""

    def __init__(self, cx: Ctx, preds, roles, model: str):
        self.model, self.roles, self.S = model, roles, cx.S
        base = read_cell(preds, model, "none", 1.0) or {}
        self.base_p = {b: p for b, p in base.items() if b in cx.S and not p.get("error")}
        self.base = {b: x_outcome(p, cx.S[b], p, True) for b, p in self.base_p.items()} or None
        self._c: Dict[str, Optional[dict]] = {}

    def outcome(self, tag: str) -> Optional[dict]:
        if tag not in self._c:
            rows = read_cell(self.roles, self.model, tag, R9) or {}
            out = {b: x_outcome(p, self.S[b], self.base_p[b]) for b, p in rows.items()
                   if b in self.base_p and not p.get("error")}
            self._c[tag] = out or None
        return self._c[tag]


def f3s(v: float) -> str:
    return f"{v:+.3f}" if v is not None and math.isfinite(v) else "—"


def f3u(v: float) -> str:
    return f"{v:.3f}" if v is not None and math.isfinite(v) else "—"


def x_size(cx: Ctx, name: str, o: dict, b: str) -> Tuple[float, float]:
    """(kept tokens, budget B) of sample b in the cell of set `name`: the set line's |keep| (+ add) and budget, else
    the pred row's kept count and max(1, ceil(N / 9))."""
    _, lines = cx.set_lines(name)
    ln = lines.get(b)
    if ln is not None:
        N = int(ln.get("n_full") or o.get("n_full") or 0)
        return float(line_size(ln, N)), float(ln.get("budget") or max(1, math.ceil(N / 9)))
    N = o.get("n_full")
    return o["n_kept"], (float(max(1, math.ceil(N / 9))) if N else float("nan"))


def within_budget(cx: Ctx, A: Arm, an: str, B: Arm, bn: str) -> Tuple[Optional[set], str]:
    """Common samples of A and B on which both keep exactly B tokens (x_size).  -> (ids, text); (None, '') without
    both cells."""
    if not (A[2] and B[2]):
        return None, ""
    common = set(A[2]) & set(B[2])
    ok = set()
    for b in common:
        sa, sb = x_size(cx, an, A[2][b], b), x_size(cx, bn, B[2][b], b)
        if sa[0] == sa[1] and sb[0] == sb[1]:
            ok.add(b)
    return ok, f"{len(ok)} of {len(common)} common samples keep exactly B tokens in both cells"


XCOLS = ["model", "contrast", "subset", "n", "Acc A", "Acc B", "Δ A − B [95% CI]", "fixed / broken / net",
         "ΔmIoU [95% CI]", "dy B → A", "dx B → A", "|dy| B → A", "|dx| B → A", "log h/h0 B → A", "log w/w0 B → A",
         "kept B → A"]


def x_contrast(rows: List[dict], model: str, A: Arm, B: Arm, subset: str, ids=None, na: Optional[str] = None):
    """A − B of two E7 cells (∩ ids) -> (pair or None, md line of XCOLS); geometry in image units."""
    lb = f"{A[0]} − {B[0]}"
    p = pair(A[2], B[2], ids)
    m = (lambda O, k: nmean([O[b][k] for b in p["ids"]])) if p else None
    kx = {} if p is None else dict(
        net=p["fixed"] - p["broken"], dx_a=m(A[2], "dx_c"), dx_b=m(B[2], "dx_c"), dlh_a=m(A[2], "dlog_h"),
        dlh_b=m(B[2], "dlog_h"), dlw_a=m(A[2], "dlog_w"), dlw_b=m(B[2], "dlog_w"), n_kept_a=m(A[2], "n_kept"),
        n_kept_b=m(B[2], "n_kept"))
    rows.append(crow("E7", "E7b", f"{lb} {model}", p, kind="contrast", stratum="all", subset=subset, model=model,
                     a_tag=A[1], b_tag=B[1], **kx))
    head = [model, lb, subset]
    if p is None:
        why = missing(a=(A[1], A[2]), b=(B[1], B[2])) if not (A[2] and B[2]) or not na else na
        return None, na_line(head, why, len(XCOLS))
    t = lambda a, b, sg=True: f"{(f3s if sg else f3u)(b)} → {(f3s if sg else f3u)(a)}"
    return p, md_row(head + [p["n"], f3(p["acc_a"]), f3(p["acc_b"]), dci(p), fbn(p), ci(p["dm"]),
                             t(p["dy_a"], p["dy_b"]), t(kx["dx_a"], kx["dx_b"]), t(p["ady_a"], p["ady_b"], False),
                             t(p["adx_a"], p["adx_b"], False), t(kx["dlh_a"], kx["dlh_b"]), t(kx["dlw_a"], kx["dlw_b"]),
                             two(kx["n_kept_b"], kx["n_kept_a"])])


def e7_reading(pc: Optional[dict], pr: Optional[dict]) -> str:
    """Reading of one variant from V − control (pc) and V − placebo (pr), all samples (module docstring)."""
    if pr is None:
        return (f"not resolved: placebo missing (V − control {dci(pc)})" if pc else NA)
    if above(pr["d"]):
        return "row-0 specific (beats as many random tokens outside the top rows)"
    if below(pr["d"]):
        return "below its placebo"
    if pc and above(pc["d"]):
        return "more tokens help, but not measurably more than as many random ones (not row-0 specific)"
    return "no measurable effect of the top row"


XCELL = ["model", "cell", "what", "n", "set bookkeeping (mean)", "kept", "Acc", "mIoU", "dy", "dx", "|dy|", "|dx|",
         "log h/h0", "log w/w0", "wrong: imprecise / wrong_loc / distractor / collapse / other"]


def sec_e7(cx: Ctx, rows: List[dict], preds, roles) -> Tuple[List[str], str]:
    L = ["## E7. Is the row-0 effect specific to Qwen2.5-VL? (Qwen3-VL-8B, InternVL3.5-8B)", "",
         "Encoder stage, keep-only at the nominal budget B = ceil(N / 9) (retain0.111111), gather, each model on its "
         "own tokens (scripts/make_xarch_sets.py).  Control = GT + random fill to B; variant V = GT + the top row(s) "
         "+ fill; placebo = GT + as many random tokens outside every top row (k = V's extra tokens outside GT) + fill "
         "outside the top rows (V and its placebo keep max(B, |GT| + k) tokens).  dy / dx = signed centre shift vs "
         "the model's uncompressed prediction in units of the image height / width (dy > 0 = down); kept = "
         "|kept_indices|.  within budget = the common samples on which both cells keep exactly B tokens (set lines' "
         "|keep| and budget).", "", "### E7a. Cells", ""]
    C = header(XCELL)
    K = ["", "### E7b. Contrasts", "", "V − control and V − placebo per variant, on all common samples and on the "
         "within-budget subset; A − B paired, fixed / broken = B wrong → A right / B right → A wrong.", ""] + \
        header(XCOLS)
    reads, bullets = [], []
    for model, (ctl, variants) in E7.items():
        xm = XModel(cx, preds, roles, model)
        names = [ctl] + [x for _, v, p in variants for x in (v, p)]
        A = {n: (lab(n), gtag(n), xm.outcome(gtag(n))) for n in names}
        cells = [("none (baseline)", "uncompressed", "none", xm.base, None)] + \
            [(lab(n), E7_WHAT[n], gtag(n), A[n][2], n) for n in names]
        for label, what, tag, O, nm in cells:
            st = cell_stats(O)
            d = dict(section="E7", table="E7a", kind="cell", label=f"{label} {model}", stratum="all", model=model,
                     a_tag=tag, ratio=1.0 if tag == "none" else R9, available=int(st is not None))
            if st is None:
                rows.append(d)
                why = (f"{NA} (missing: {model}/none under --preds)" if tag == "none" else
                       f"{NA} (missing: {model}/{tag})")
                C.append(na_line([model, label, what], why, len(XCELL)))
                continue
            bt, bk = book_txt(cx, nm, O, E7_BOOK, 2)
            d.update({f"cell_{k}": v for k, v in st.items()}, **{f"set_{k}": v for k, v in bk.items()})
            rows.append(d)
            fails = " / ".join(pct(st[f"fail_{f}"]) for f in FAIL + ("other",))
            C.append(md_row([model, label, what, st["n"], bt, f"{st['kept']:.1f}" if math.isfinite(st["kept"])
                             else "—", f3(st["acc"]), f3(st["miou"]), f3s(st["dy"]), f3s(st["dx"]), f3u(st["ady"]),
                             f3u(st["adx"]), f2s(st["dlh"]), f2s(st["dlw"]), f"{fails} (n = {st['n_wrong']})"]))
        for vname, v, plc in variants:
            res = {}
            for other in (ctl, plc):
                wb, wtxt = within_budget(cx, A[v], v, A[other], other)
                for subset, ids in (("all", None), ("within budget", wb if wb is not None else set())):
                    na = f"{NA} ({wtxt})" if subset != "all" and wb is not None and not wb else None
                    res[(other, subset)], line = x_contrast(rows, model, A[v], A[other], subset, ids, na)
                    K.append(line)
            pc, pr = res[(ctl, "all")], res[(plc, "all")]
            rd = e7_reading(pc, pr)
            wc, wr = res[(ctl, "within budget")], res[(plc, "within budget")]
            reads.append(f"{model} {vname}: {rd} -- {lab(v)} − {lab(plc)} = {cs(pr)} (within budget {dci(wr)}), "
                         f"{lab(v)} − {lab(ctl)} = {cs(pc)} (within budget {dci(wc)})")
            bullets.append(f"{model} {vname}: {rd}" + (f" ({lab(v)} − placebo {dci(pr)}, − control {dci(pc)})"
                                                       if pr else ""))
    T, O_, R = arm(cx, TOP), arm(cx, OG), arm(cx, RNDGW)
    ref = (f"Qwen2.5-VL-7B under the same rule (--model cells): top − only_gall = {cs(pair(T[2], O_[2]))}, top − "
           f"rndgw = {cs(pair(T[2], R[2]))}.")
    L += C + K + ["", "Reading per variant (V − placebo, all samples): " + "; ".join(reads) + ".  " + ref, ""]
    if not any(r["available"] for r in rows if r["section"] == "E7" and r["kind"] == "contrast"):
        return L, ("E7 (other models): Not available yet: no E7 pair (given-only_gall_q3*_kpid / "
                   "given-only_gall_ivl*_kpid under --roles-preds).")
    return L, "E7 (other models): " + "; ".join(bullets) + "."


# ----------------------------------------------------------------------------- main

def write_exposure(path: Path, cx: Ctx, ex: Dict[str, dict], exr: dict, pm) -> None:
    """mech_e2_exposure_<model>.csv: one row per sample of e2_exposure (module docstring)."""
    A = {n: arm(cx, n) for n in [TOP, RNDGW] + [f"e2_{q}_all" for q in E2_Q] + list(E2_PLC.values())}
    terc = {b: nm for nm, ids in exr.get("strata") or [] for b in ids}
    ids_m = pm.get("e2_img_all", (None, ""))[0]
    rv = lambda n, b: A[n][2][b]["right"] if A[n][2] and b in A[n][2] else None
    fields = ["bench_id", "k", "n_keys_all", "n_keys_rndgw", "exposure_all", "exposure_rndgw", "key_exposure_all",
              "key_exposure_rndgw", "exposure_tercile", "n_short", "matched", "right_top", "right_rndgw"]
    for q in E2_Q:
        fields += [f"right_e2_{q}_all", f"right_{E2_PLC[q]}", f"corrected_{q}"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        for b, e in ex.items():
            d = dict(bench_id=b, k=e["k"], n_keys_all=e["keys_all"], n_keys_rndgw=e["keys_plc"],
                     exposure_all=e["exp_all"], exposure_rndgw=e["exp_plc"],
                     key_exposure_all=None if math.isnan(e["kexp_all"]) else e["kexp_all"],
                     key_exposure_rndgw=None if math.isnan(e["kexp_plc"]) else e["kexp_plc"],
                     exposure_tercile=terc.get(b, ""),
                     n_short=e["n_short"], matched="" if ids_m is None else int(b in ids_m),
                     right_top=rv(TOP, b), right_rndgw=rv(RNDGW, b))
            for q in E2_Q:
                v = [rv(f"e2_{q}_all", b), rv(TOP, b), rv(E2_PLC[q], b), rv(RNDGW, b)]
                d.update({f"right_e2_{q}_all": v[0], f"right_{E2_PLC[q]}": v[2],
                          f"corrected_{q}": None if None in v else (v[0] - v[1]) - (v[2] - v[3])})
            w.writerow({k: ("" if v is None else v) for k, v in d.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="official root (baseline + official method cells)")
    ap.add_argument("--roles-preds", required=True, help="intervention root (<pipe>given-* tags)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--sets", default=None, help="directory of the set files (scripts/make_role_sets.py)")
    ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--n-layers", type=int, default=28, help="decoder layers (labels the E2 layer ranges)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    roles = a.roles_preds if Path(a.roles_preds).exists() else None
    cx = Ctx(a.preds, roles, a.split, a.model, a.sets)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    st = row_strata(cx)
    Lh = a.n_layers
    b0, s0 = sec_e0(cx, rows, st, Lh)
    b1, g1, c1, i1 = sec_gainfam(
        cx, rows, st, Lh, "E1", "Position ids, sequence order or content?",
        "Encoder stage, 1/9, gather; keep = only_gall_top's (TOPKEEP) unless stated, only R0' = row 0 minus GT "
        "manipulated: its position ids taken from the mid / last row (pos_src), its LLM-input embeddings copied from "
        "the mid / last row (copy_src), or its place in the sequence moved to the end of the image span (order; own "
        "ids and embeddings kept).  toprev / rndgwrev reverse the whole keep of top / rndgw; bottom = GT + last row + "
        "fill outside row 0, bottomfirst the same keep with LR' = last row minus GT first in the sequence.",
        E1_SETS, E1_CONTRASTS, inters=[("rev", "(toprev − rndgwrev) − (top − rndgw)",
                                        ("e1_toprev", "e1_rndgwrev", TOP, RNDGW), None)],
        inter_title="Reversal vs the row-0 gain, per sample on the samples of all four cells:")
    t1, s1 = e1_text(g1, c1, i1.get("rev"))
    b1 += [t1, ""]
    pm = {f"e2_{q}_all": placebo_matched(cx, q) for q in E2_Q}
    inters2 = []
    for q in E2_Q:
        xa, xp = f"e2_{q}_all", E2_PLC[q]
        lb = f"({xa} − top) − ({xp} − rndgw)"
        inters2 += [((q, "all"), lb, (xa, TOP, xp, RNDGW), None), ((q, PM), f"{lb} ({PM})", (xa, TOP, xp, RNDGW), xa)]
    b2, g2, c2, i2 = sec_gainfam(
        cx, rows, st, Lh, "E2", "Which attention path carries row 0?",
        f"Keep = TOPKEEP, keys = R0' (sorted); in the decoder layers named the attention of the query class to the "
        f"keys is masked (-inf before softmax) in the prefill and every decode step; position ids unchanged.  image = "
        f"kept visual tokens outside the keys, text = every non-visual position (prompt, special and generated "
        f"tokens).  lo = [0, {Lh // 2}), hi = [{Lh // 2}, {Lh}), all = [0, {Lh}).  Placebo e2_<q>_rndgw = "
        f"RNDGWKEEP with its k random non-row-0 extras X blocked for the same query class on [0, {Lh}) (G + k "
        f"blocked + fill, as TOPKEEP is G + k blocked R0' + fill); placebo-corrected effect per sample = "
        f"(e2_<q>_all − top) − (e2_<q>_rndgw − rndgw); both terms are hooked − unhooked, so the keep-independent "
        f"kernel noise of the hooked path cancels in it (not given with e3_noop in place of top: that would cancel it "
        f"in the first term only and leave minus its effect on RNDGWKEEP in).  ({PM}) rows: on the samples whose "
        f"e2_<q>_rndgw set line has n_short = 0 (the placebo blocks exactly k tokens); the path reading uses them.  "
        f"Every TOPKEEP cell is also compared with e3_noop (same keep, same hooked path: free of that noise; E3e).",
        E2_SETS, E2_CONTRASTS, inters=inters2, matched=pm, extra=list(E2_PLC.values()) + [NOOP],
        note=f"({PM}) = on the count-matched placebo lines of that query class "
             f"({'; '.join(n for _, n in pm.values())}).",
        inter_title="Placebo-corrected effect, per sample on the samples of all four cells (all samples, "
                    "count-matched placebo lines):")
    ex, exsrc = e2_exposure(cx)
    bx2, exr = sec_e2_exposure(rows, {n: arm(cx, n) for n in (TOP, RNDGW, "e2_img_all", E2_PLC["img"])}, ex, exsrc,
                               pm)
    b2 += bx2
    b3, g3, c3, _ = sec_gainfam(
        cx, rows, st, Lh, "E3", "How early is row 0 absorbed?",
        f"Keep = TOPKEEP; R0' masked for every query (image and text) from decoder layer k to {Lh} -- the same as "
        f"deleting R0' at layer k (visible in layers < k, also to the decode steps).  k = 0 deletes R0' outright.  "
        f"Each cell is also compared with the kernel no-op e3_noop (E3c, E3e).",
        E3_SETS, E3_CONTRASTS, extra=[NOOP])
    bn, nz, sn = sec_noop(cx, rows, st)
    b3 += bn
    t3, s3 = e3_text(g3, c3, nz)
    b3 += [t3, ""]
    t2, s2 = e2_text(g2, c2, i2, Lh, pm, exr, nz)
    b2 += [t2, ""]
    b7, s7 = sec_e7(cx, rows, a.preds, roles)
    b8, s8 = sec_e8(cx, rows, st)
    bx, sx = sec_x(cx, rows, st)
    secs = ("E0", "E1", "E2", "E3", "E7", "E8", "X")
    main_rows = [r for r in rows if r.get("kind") in ("contrast", "gain", "interaction")]
    status = []
    for s in secs:
        rs = [r for r in main_rows if r["section"] == s]
        k = sum(r["available"] for r in rs)
        status.append(f"{s} {k}/{len(rs)}")
    with_data = [s for s in secs if any(r["available"] for r in main_rows if r["section"] == s)]
    n_av = sum(r["available"] for r in rows)
    L = [f"# Row-0 mechanism: E0-E3, E7, E8 and the ViT-window check -- {a.model}", "",
         f"Population: {len(cx.pop)} single-image single-box samples with a baseline ({len(cx.base_right)} right; "
         f"{cx.skipped} skipped for a grid mismatch).  Roots: official {a.preds}, interventions {a.roles_preds}; sets "
         f"{a.sets or '—'}; decoder layers {Lh}.  Table lines available: {n_av} of {len(rows)}; missing cells are "
         f"marked '{NA}' (jobs may still be running).", "",
         "Every comparison A − B is paired on the samples both cells have (sorted bench_id order); Δ = paired "
         "difference of Acc@0.5 with a bootstrap 95% CI over samples (1000 resamples, seed 0); fixed = B wrong → A "
         "right, broken = B right → A wrong, net = fixed − broken; dy / dx in token cells vs the baseline "
         "prediction (dy > 0 = down; E7: in units of the image height / width).", "",
         "## Answer summary", "",
         f"- Data status (comparisons available / listed, without cell tables and strata): {', '.join(status)}; "
         f"sections with data: {', '.join(with_data) or 'none'}.",
         f"- {s0}", f"- {s1}", f"- {s2}", f"- {s3}", f"- {sn}", f"- {s7}", f"- {s8}", f"- {sx}", ""]
    md = out / f"mech_{a.model}.md"
    md.write_text("\n".join(L + b0 + b1 + b2 + b3 + b7 + b8 + bx), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"mech_cells_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    write_exposure(out / f"mech_e2_exposure_{a.model}.csv", cx, ex, exr, pm)
    print(f"[mech] {n_av}/{len(rows)} table lines available; sections with data: {', '.join(with_data) or 'none'} "
          f"-> {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
