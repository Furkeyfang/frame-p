"""Keep-sets for the role-intervention experiments P2-P10.

python -m scripts.make_role_sets --preds $E/preds/v2 --split $E/data/v2_dev.jsonl --model qwen2.5-vl-7b \
    --sets-out $E/sets --splits-out $E/data/subsets [--families loro ctrl ...] [--seed 0] [--plans-out slurm/plans]
    [--n-layers 28] [--strip-methods divprune ...] [--strip-ratios 1_9 1_18]
python -m scripts.make_role_sets --plans-only --sets-out $E/sets --plans-out slurm/plans     (plans from set headers,
                                                                                            estimates where missing)
CPU only.  Each set is <sets-out>/<set>.jsonl, run as method "given-<set>" (eval/methods/given.py):
    line 1  {"_meta": {"set", "family", "nominal_ratio", "policy_hint", "n", ...}}
    then    {"bench_id", "keep": sorted flat token indices, "n_full": N, "nominal_ratio", ["blank"], [bookkeeping]}

Population (P2-P5): single-image, single-box samples with an uncompressed prediction (tag none, ratio 1).  Token grid:
the baseline row's visual_grids, else analysis.token_anatomy.token_grid; rows whose n_visual_tokens_full disagrees are
skipped.  P6 (anchor, refill) and keepall use their own GT-free population p6_population: EVERY single-image sample of the split
with a baseline row and a matching grid -- no-target and multi-target samples included, no condition on s.answers.
Roles: analysis.token_roles.role_map (G = g_edge + g_core).  Random draws are seeded per sample like RandomPrune:
default_rng(seed * 1_000_003 + crc32(bench_id) % 1_000_003), a fresh generator per (set, sample).

Families (nominal ratio passed to run.py; it only names the output file):
  loro       loro_<role>: keep everything but the role (before / after: every token before the first / after the
             last GT token in raster order)                                                         [1, both]
  ctrl       ctrl_<role>: delete as many tokens as loro_<role> does, uniformly from bg; if bg is too small, then from
             b_img, a_col, a_row (never from the role itself); ctrl_short = tokens not taken from bg [1, both]
  blank      blank_gall / blank_gcore: keep all, the role's LLM-input embeddings = the image mean  [1, both]
  only       budget B = ceil(N / 9): keep the named roles entirely (over_budget when they exceed B), fill up to B with
             random bg tokens; only when bg runs out b_img -> a_col -> a_row -> r1 -> d (fill_short = tokens not
             from bg)                                                                              [1/9, both]
  frame      only_gall_<top|bottom|lr|above>: the only_gall rule (whole GT box, budget ceil(N / 9), random bg fill, same
             tiers) with one extra frame kept entirely, even where it overlaps other roles: top = token row 0,
             bottom = the last row, lr = first and last columns, above = the full row r1-1 just above the GT box
             (row 0 when the box starts at row 0; that line carries above_fallback = 1)            [1/9, both]
  prog       delete fraction f of N (keep ceil(N (1 - f)), the same rounding as Compressor.n_keep): far = farthest
             from the GT box centre first (Chebyshev distance in cells, random ties), near = nearest first (the
             target included), rand = uniform                                                      [1 - f, gather]
  transplant set_<m>9: the official 1/9 kept set of <m>_kpid                                       [1/9, both]
  repair     on <m>_kpid's broken samples (baseline right, compressed wrong; fate IoU >= 0.5) at 2/9 and 1/9:
             rep_base (official set), rep_addg (add every missing GT token, remove as many random kept bg ->
             b_img -> a_col -> a_row tokens), rep_addedge (the same for g_edge only), rep_deld (drop the kept d
             tokens; samples without one excluded); rep_fixpos = the REINDEX tag <m>'s set on ITS broken samples,
             run with gather                                                                       [r, gather]
  realloc    realloc_<m>: <m>_kpid's 1/9 set with k = |missing GT| random kept bg -> b_img -> a_col -> a_row
             tokens replaced by missing g_edge -> g_core -> a_row tokens                           [1/9, gather]
  GT-FREE families (P6, deployable add-ons): they read only the official GATHER prediction row of <m> (tag
  <m>_kpid, random_kpid_s0 for random: kept_indices, predicted boxes) plus the token grid and image size -- never
  s.answers, distractor_boxes or a role, and the population does not depend on them either (P6Item objects carry no
  role fields; _meta population = "p6_single_image").  m in P6_METHODS, r in 1/9 (_1_9) and 1/18 (_1_18); K = the
  official set.
  anchor     anc_top_<m>_<r>: q = ceil(gw / 4) tokens of row 0 at evenly spaced columns (0 and gw - 1 included);
             anc_lr_<m>_<r>: q = ceil(gh / 2) tokens at evenly spaced rows, alternately in column 0 and gw - 1.
             The anchors missing from K are swapped in for as many random K tokens outside the anchor row / columns
             (|keep| = |K|; anchors already kept count towards q; if the pool runs short: top = the two corners
             first, lr = (0, left), the last right-column anchor, the last row, then the rest).
             anc_base_<m>_<r>: K itself (same-pipeline control) for the methods whose official cell given-K does not
             reproduce: the late<k> methods and visionzip (its official port also merges the dropped tokens into
             the contextual targets' LLM-input embeddings, ctx.extra["embed_override"], which kept_indices does not
             record; divprune / vispruner / cdpruner / random are pure selection).
             anc_rnd_<m>_<r> (placebo of anc_top): anc_top's quota q = n_anchor (ceil(gw / 4), at least 2) random
             tokens outside K and outside row 0, swapped in for random K tokens outside row 0 (anc_top's removal
             rule, |keep| = |K|, capped by that pool); lines carry n_swapped and anc_top's n_swapped_top  [r, both]
  refill     a second pass on the official prediction's FIRST box B (samples without a usable box -- none, not 4
             finite numbers, or zero area once clipped to the image, e.g. entirely off-image -- are skipped and
             counted in _meta.skipped no_kept / no_box / empty_box): rf_edge_<m>_<r> targets the border cells of
             box_cells(B) plus a 1-cell ring outside it (border first), rf_box_<m>_<r> every cell of box_cells(B);
             k = min(#targets missing from K, ceil(|K| / 4)) missing targets are swapped in for k random K tokens
             outside B's rectangle + 1-cell margin (|keep| = |K|; k is capped by that pool).  Lines carry n_swapped,
             n_target_missing, box_area_frac.  rf_rnd_<m>_<r> (placebo of rf_edge, the same samples): rf_edge's
             n_swapped random tokens outside K and outside B's rectangle + 1-cell margin (so outside rf_edge's
             targets and rf_box's cells), removed by rf_edge's rule; lines carry n_swapped and n_swapped_edge
             (n_swapped < n_swapped_edge only if that pool is short)                                [r, gather]
  keepall    all_keep: keep = every token, on the P6 population (GT-free) minus samples whose baseline row has an
             error (counted in _meta.skipped baseline_error); run as given- and late2/8/16-given-
             (always_apply: the compressed path runs even at ratio 1, so reindex renumbers the full sequence
             0..L'-1 on all three M-RoPE axes and gather reproduces the baseline ids)              [1, both]
  dissect    P8 mechanism dissections (GT roles allowed; the loro / only population).  Lines carry n_added / n_deleted.
             Frame (encoder stage, only_gall's budget ceil(N / 9) and fill rule, whole GT box kept)   [1/9, both]:
               only_gall_<tok0|corners|topmid|left|right>: GT + token 0 / the two row-0 corners / row 0 without its
               corners / column 0 / column gw - 1, kept entirely; only_gall_topblank: GT + row 0 with the row-0
               tokens outside the GT box blanked ("blank"; same keep as only_gall_top); placebos of only_gall_top,
               k = |row 0 minus GT| (= gw unless the box reaches row 0, n_match): only_gall_bimgrnd = k random
               tokens of the image border outside row 0 -- b_img first (n_bimg), then, since role priority turns the
               border cells in the box's rows / columns / ring into a_row / a_col / r1, the other non-GT border
               cells of the bottom row and columns 0 / gw - 1, distractor (d) cells last (n_border_d) --
               only_gall_rndgw = k random non-GT tokens
               outside row 0; both capped by the pool (_meta n_short = lines with n_added < n_match).  The fill of
               every dissect frame set never takes a row-0 token (row 0 enters only as named), so tok0 / corners /
               topmid / left / right / bimgrnd / rndgw keep exactly their named part of row 0.
             Before / after (ratio 1, encoder stage)                                              [1, gather]:
               loro_before_keep0 / loro_before_keeptok0: delete the before tokens except row 0 / token 0;
               blank_before: keep all, blank the before tokens; ctrl_before / ctrl_after: delete |before| / |after|
               random non-GT tokens (uniform over all non-GT tokens; n_in_role = how many fall in the role itself;
               both from one permutation per sample, rng_for(bench_id, seed) as in ctrl, so the shorter deletion is
               a prefix of the longer one -- common random numbers, nested draws);
               loro_before_near / loro_before_far: delete k = min(floor(|before| / 2), 3 gw) before tokens (disjoint
               halves): the last k in raster order (nearest rows to the target's first row) vs the first k (top of
               the image); samples with |before| < gw are skipped (_meta.skipped before_lt_gw).  Lines carry
               n_row0_deleted; far deletes all of row 0 and near none of it unless |before| < 2 gw (_meta row0_mixed
               = such samples; stratify or drop them when reading near vs far as distance alone).
             Repair placebos and break rates (the repair family's pipelines and ratios)          [r, gather]:
               rep_rndswap_<m>_<r>: rep_addedge's samples and removed tokens (the same draws), with as many random
               unkept non-GT tokens swapped in as rep_addedge adds (n_added_edge); rep_addedge_all_<m>_<r> /
               rep_addg_all_<m>_<r>: the addedge / addg construction on EVERY population sample with an official set
               (lines carry base_fate and off_fate, so break rates on base-right samples can be measured).
  Not in the --families default (name them explicitly): mech and strip.
  mech       P9 row-0 mechanism E0-E3 (GT roles allowed; the loro / only population; keep-only 1/9, gather only).  The
             operation fields add / order / pos_src / copy_src / block are applied online by eval/methods/given.py.
             G = GT tokens, B = max(1, ceil(N / 9)), R0 = row 0, R0' = R0 minus G (raster order), k = |R0'|, LR /
             LR' = the last row (minus G), mid_r = gh // 2, L = --n-layers (28).  TOPKEEP = only_gall_top's keep (frame),
             RNDGWKEEP = only_gall_rndgw's keep (dissect), token for token (the same rng_for(bench_id, seed) draws), so
             the cells pair sample for sample with given-only_gall_top_kpid / given-only_gall_rndgw_kpid.  Every line
             carries k, gh, gw (mid_r where used); lines with k = 0 stay (no-op manipulation: empty pos_src / copy_src /
             keys, raster order).
             E0 coverage vs location: RNDGWKEEP = G U X U F (X = only_gall_rndgw's k random non-row-0 non-GT tokens,
               F = its fill to B outside row 0, G and X).  only_gall_divgw / only_gall_ivcgw = G U F (rndgw's own fill,
               the same draw; fill_short = rndgw's) + add {rule div / ivc, n = k, exclude []}: k tokens chosen online
               among all the others (row 0 and X included; n_match = k), so they differ from only_gall_rndgw only in
               how the k extras are chosen.  only_gall_divfill = G + add {div, n = max(B, |G| + k) - |G|, exclude R0};
               only_gall_divfilltop = G U R0 + add {div, n = max(0, B - |G U R0|), exclude R0}.  An add with fewer
               than n candidates (outside keep U exclude) takes them all: divfill lines carry add_short = n minus the
               candidates if positive, else 0 (_meta add_short = lines with add_short > 0; divfilltop is never short,
               B <= N).  Final sizes: divfill = only_gall_rndgw's = |G| + min(max(B - |G|, k), N - |G U R0|) (X and
               F are drawn from divfill's candidates, outside G U R0), divfilltop = only_gall_top's = max(B, |G U R0|),
               both = max(B, |G| + k) unless short (|G U R0| = |G| + k).  The count-matched E0 2 x 2 {random, diverse}
               x {no row 0, row 0} is only_gall_rndgw / only_gall_top / divfill / divfilltop; interaction =
               (divfilltop - divfill) - (top - rndgw).
             E1 (keep = TOPKEEP unless stated; only R0' is touched, never a GT token): e1_toplast order = TOPKEEP minus
               R0', then R0' (raster order each); e1_topposmid / e1_topposlast pos_src = [c, mid_r gw + c] /
               [c, (gh - 1) gw + c] for c in R0'; e1_topcopylast / e1_topcopymid copy_src = [c, (gh - 1) gw + c] /
               [c, mid_r gw + c]; e1_toprev order = TOPKEEP reversed; e1_rndgwrev = RNDGWKEEP, order reversed;
               e1_bottom = G U LR + a random fill to B outside row 0 and the named tokens (ONLY_FILL_TIERS; budget,
               over_budget, fill_short, kL = |LR'|), e1_bottomfirst = its keep, order = LR', then the rest.
             E2 (keep = TOPKEEP): e2_<img|txt>_<all|lo|hi> block {keys R0', queries image / text, layers [0, L) /
               [0, L // 2) / [L // 2, L)}.  Count-matched placebos e2_img_rndgw / e2_txt_rndgw = RNDGWKEEP with its
               extras X blocked (layers [0, L), the same keys in both arms; |X| = rndgw's n_added = k unless fewer
               than k non-row-0 non-GT tokens exist: line n_short = k - |X|, _meta n_short = lines with n_short > 0;
               G + |X| blocked + fill, as TOPKEEP is G + k blocked + fill), the placebo of (e2_*_all - top) being
               (e2_*_rndgw - rndgw).  The image arm's placebo is causally weaker: R0' precedes every image token, X
               is read only by the kept image tokens after it (the summary reports and stratifies by that exposure).
             E3 absorption depth: e3_k<0|2|8|16> = TOPKEEP + block {keys R0', queries all, layers [k, L)} (= deleting
               R0' at layer k).  Kernel no-op: e3_noop = TOPKEEP + block {keys [], queries all, layers [0, L)}, hooked
               on every layer and masking nothing (the bf16 / kernel noise of the hooked path against the unhooked
               given-only_gall_top_kpid).  _meta n_layers = L, as for E2                            [1/9, gather]
  strip      E8 (GT-free: the P6 population and the official gather set K of fam_anchor; m in P6_METHODS, r in 1/9
             (_1_9) and 1/18 (_1_18)): R0 / LR = row 0 / the last row, pool_add = tokens outside K U R0 U LR.
             strip_top_<m>_<r> removes K n R0 (k0 tokens), strip_bot_<m>_<r> K n LR (kL tokens), strip_rnd_<m>_<r> /
             strip_rndb_<m>_<r> min(k0 / kL, |K minus (R0 U LR)|) random tokens of K minus (R0 U LR); each adds as
             many random pool_add tokens (capped by the pool: _meta n_short = lines with n_added < n_removed).  One
             generator per (set, sample): the pool_add permutation first (the four arms add prefixes of one
             permutation), then rnd / rndb's removal permutation (nested as well).  Lines carry k0, kL, n_removed,
             n_added, gh, gw; _meta skipped no_kept (no official row) / gh_lt_2 (R0 = LR) / empty_keep (nothing
             left; only possible when pool_add is empty, gh = 2).  Pipeline PIPE[m] + given-, as anchor; controls for
             the summary: the official cell for divprune / vispruner / cdpruner / random, anc_base_<m>_<r> for
             NEEDS_BASE.  Every set is built; --strip-methods (default all) / --strip-ratios (default 1_9) choose the
             cells of roles_p10.plan                                                               [r, gather]
Repair sets also get a split subset <splits-out>/<set>.jsonl (their samples' split lines, verbatim).  run.py runs a
given set on its own samples only, so the lanes keep the full split.
Pipelines (official drop point, Qwen2.5-VL-7B, 28 layers): encoder stage -> given-<set> (visionzip divprune vispruner
cdpruner random), late1- s2prune (S2Prune.layer = 1), late2- fastv / dart (layer=2 defaults), late16- ivcprune
(ivcprune.OFFICIAL_LAYER[28]).  late<k>-given does not gather the earlier layers' KV cache as the official s2prune /
ivcprune do, and given- does not redo VisionZip's contextual merge, hence anc_base for those five.  Transplant sets
run at layers 0 / 2 / 8 / 16.
Outputs also <sets-out>/PLAN_LINES.txt (chain_slurm3 spec per cell group) and, with --plans-out, the Slurm plans
roles_p2.plan (loro ctrl blank repair), roles_p3.plan (transplant), roles_p4.plan (only prog realloc),
roles_p5.plan (frame), roles_p6.plan (anchor refill), roles_p7.plan (keepall), roles_p8.plan (dissect),
roles_p9.plan (mech), roles_p10.plan (strip); p8-p10 on the single-box split $E/data/v2_dev_singlebox.jsonl.  With
--families only the plans of the requested families are (re)written.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from analysis.aggregate import load_preds
from analysis.token_anatomy import token_grid, fate, box_cells
from analysis.token_roles import ROLES, role_map, role_indices
from eval.schema import load_samples

FAMILIES = ["loro", "ctrl", "blank", "only", "prog", "transplant", "repair", "realloc", "frame", "anchor", "refill",
            "keepall", "dissect"]                   # the --families default
OPT_FAMILIES = ["mech", "strip"]                    # P9 / P10: built (and their plans written) only when named
ALL_FAMILIES = FAMILIES + OPT_FAMILIES
P6_FAMILIES = {"anchor", "refill", "keepall", "strip"}       # built on the GT-free population p6_population()
METHODS = ["ivcprune", "fastv", "divprune"]
# official drop point on Qwen2.5-VL-7B (28 layers): "" = encoder stage (given-<set>), "late<k>-" = LLM layer k
PIPE = {"visionzip": "", "divprune": "", "vispruner": "", "cdpruner": "", "random": "",
        "s2prune": "late1-", "fastv": "late2-", "dart": "late2-", "ivcprune": "late16-"}
P6_METHODS = ["visionzip", "divprune", "vispruner", "cdpruner", "s2prune", "dart", "fastv", "ivcprune", "random"]
P6_R = {"1_9": 1 / 9, "1_18": 1 / 18}
ANCHOR = ["top", "lr"]
ANCHOR_SETS = ANCHOR + ["rnd"]           # rnd = placebo of top (random non-row-0 tokens, same quota / removal rule)
# anc_base (K unchanged) where given-K / late<k>-given-K is not the official cell's pipeline (see the docstring)
NEEDS_BASE = {m for m in P6_METHODS if PIPE[m]} | {"visionzip"}
REFILL = ["edge", "box"]
REFILL_SETS = REFILL + ["rnd"]           # rnd = placebo of edge (as many random non-target tokens as edge swaps)
KEEPALL_LAYERS = [0, 2, 8, 16]           # all_keep runs as given- (0) and late<k>-given- (k)
SHORT = {"ivcprune": "ivc", "fastv": "fastv", "divprune": "divprune"}
LORO = {"gcore": ["g_core"], "gedge": ["g_edge"], "gall": ["g_edge", "g_core"], "r1": ["r1"], "d": ["d"],
        "arow": ["a_row"], "acol": ["a_col"], "bimg": ["b_img"], "bg": ["bg"], "before": None, "after": None}
CTRL = ["gcore", "gedge", "gall", "r1", "d", "arow", "acol"]
ONLY = {"only_gall": ["g_edge", "g_core"], "only_gall_r1": ["g_edge", "g_core", "r1"],
        "only_gall_arc": ["g_edge", "g_core", "a_row", "a_col"], "only_gall_bimg": ["g_edge", "g_core", "b_img"],
        "only_gcore": ["g_core"], "only_gedge": ["g_edge"]}
FRAME = ["top", "bottom", "lr", "above"]      # only_gall_<x>: GT box + the named frame tokens
# dissect (P8): frame dissection only_gall_<x>, before / after decomposition, repair placebos rep_<x>_<m>_<r>
DIS_FRAME = ["tok0", "corners", "topmid", "left", "right", "topblank", "bimgrnd", "rndgw"]
DIS_BA = ["loro_before_keep0", "loro_before_keeptok0", "blank_before", "ctrl_before", "ctrl_after",
          "loro_before_near", "loro_before_far"]
DIS_REP = ["rndswap", "addedge_all", "addg_all"]
# mech (P9, row-0 mechanism E0-E3; GT roles allowed) and strip (P10 = E8, GT-free); module docstring
MECH_E0 = ["only_gall_divgw", "only_gall_ivcgw", "only_gall_divfill", "only_gall_divfilltop"]
MECH_E1 = ["e1_toplast", "e1_topposmid", "e1_topposlast", "e1_topcopylast", "e1_topcopymid", "e1_toprev",
           "e1_rndgwrev", "e1_bottom", "e1_bottomfirst"]
E2_QUERIES = {"img": "image", "txt": "text"}
E2_SPANS = ["all", "lo", "hi"]                   # layers [0, L) / [0, L // 2) / [L // 2, L)
E2_PLACEBO = [f"e2_{q}_rndgw" for q in E2_QUERIES]   # count-matched placebos: RNDGWKEEP's k extras blocked
MECH_E2 = [f"e2_{q}_{s}" for q in E2_QUERIES for s in E2_SPANS] + E2_PLACEBO
E3_K = [0, 2, 8, 16]                             # e3_k<k>: row 0 minus GT deleted at LLM layer k
MECH_E3 = [f"e3_k{k}" for k in E3_K] + ["e3_noop"]     # e3_noop: an empty block on every layer (kernel no-op)
MECH = MECH_E0 + MECH_E1 + MECH_E2 + MECH_E3
N_LAYERS = 28                                    # Qwen2.5-VL-7B decoder layers (--n-layers)
STRIP = ["top", "bot", "rnd", "rndb"]            # strip_<arm>_<m>_<r>
PROG = [25, 50, 75, 90]
RATIO_STR = {1.0: "1", 1 / 9: "0.1111111111", 2 / 9: "0.2222222222",     # retain{r:g} -> retain1 / 0.111111 / 0.222222
             1 / 18: "0.0555555556"}                                      #                          / 0.0555556
REP_R = {"2_9": 2 / 9, "1_9": 1 / 9}
TRANSPLANT_LAYERS = [0, 2, 8, 16]
REMOVE_TIERS = ["bg", "b_img", "a_col", "a_row"]
ONLY_FILL_TIERS = ["bg", "b_img", "a_col", "a_row", "r1", "d"]   # keep-only fill: bg first, then these (fill_short)
N_POP_EST, N_REP_EST = 1019, 250        # plan balancing when a set file is not there yet (--plans-only)


def rng_for(bench_id: str, seed: int) -> np.random.Generator:
    return np.random.default_rng(seed * 1_000_003 + zlib.crc32(bench_id.encode()) % 1_000_003)


def ratio_str(r: float) -> str:
    for k, v in RATIO_STR.items():
        if abs(k - r) < 1e-9:
            return v
    return f"{r:g}"


def find_ratio(by_r: Dict[float, dict], r: float) -> Optional[dict]:
    for k, v in by_r.items():
        if abs(k - r) < 1e-4:
            return v
    return None


class Item:
    """One population sample: grid, role map and the role index sets."""

    def __init__(self, s, gh: int, gw: int):
        self.s, self.bid, self.gh, self.gw, self.N = s, s.bench_id, gh, gw, gh * gw
        self.R = role_map(s, gh, gw)
        self.Rf = self.R.reshape(-1)
        self.idx = {name: np.flatnonzero(self.Rf == code) for name, code in ROLES.items()}
        self.G = role_indices(self.R, ["g_edge", "g_core"])
        r1, r2, c1, c2 = box_cells(s.answers[0], s.widths[0], s.heights[0], gh, gw)
        self.centre = ((r1 + r2) / 2.0, (c1 + c2) / 2.0)

    def roles(self, names: Sequence[str]) -> np.ndarray:
        return role_indices(self.R, names)


def take_tiers(item: Item, pool_mask: np.ndarray, k: int, rng, tiers=REMOVE_TIERS, exclude=()):
    """Up to k random tokens of pool_mask, tier by tier (role order `tiers`, skipping `exclude`).
    -> (chosen indices, number taken outside the first tier)."""
    chosen: List[int] = []
    outside = 0
    for ti, t in enumerate(tiers):
        if t in exclude or len(chosen) >= k:
            continue
        cand = item.idx[t][pool_mask[item.idx[t]]]
        cand = rng.permutation(cand)[:k - len(chosen)]
        chosen += cand.tolist()
        if ti > 0:
            outside += len(cand)
    return np.array(sorted(chosen), dtype=int), outside


def row(item: Item, keep, ratio: float, **extra) -> dict:
    keep = sorted(int(i) for i in keep)
    d = {"bench_id": item.bid, "keep": keep, "n_full": item.N, "nominal_ratio": ratio}
    for k, v in extra.items():
        d[k] = [int(i) for i in v] if isinstance(v, (list, np.ndarray)) else v
    return d


def all_but(item: Item, drop) -> np.ndarray:
    m = np.ones(item.N, dtype=bool)
    m[np.asarray(drop, dtype=int)] = False
    return np.flatnonzero(m)


def loro_drop(item: Item, key: str) -> np.ndarray:
    if key == "before":
        return np.arange(int(item.G[0]))
    if key == "after":
        return np.arange(int(item.G[-1]) + 1, item.N)
    return item.roles(LORO[key])


# ----------------------------------------------------------------------------- families

def fam_loro(items, seed):
    out = {}
    for key in LORO:
        rows = []
        for it in items:
            keep = all_but(it, loro_drop(it, key))
            if len(keep):
                rows.append(row(it, keep, 1.0, n_deleted=it.N - len(keep)))
        out[f"loro_{key}"] = dict(family="loro", nominal_ratio=1.0, policy_hint="both", rows=rows)
    return out


def fam_ctrl(items, seed):
    out = {}
    for key in CTRL:
        rows = []
        for it in items:
            k = len(loro_drop(it, key))
            rng = rng_for(it.bid, seed)
            dele, outside = take_tiers(it, np.ones(it.N, dtype=bool), k, rng, exclude=set(LORO[key]))
            keep = all_but(it, dele)
            if len(keep):
                rows.append(row(it, keep, 1.0, n_deleted=len(dele), ctrl_short=outside,
                                ctrl_missing=k - len(dele)))
        out[f"ctrl_{key}"] = dict(family="ctrl", nominal_ratio=1.0, policy_hint="both", rows=rows)
    return out


def fam_blank(items, seed):
    out = {}
    for name, roles in (("blank_gall", ["g_edge", "g_core"]), ("blank_gcore", ["g_core"])):
        rows = [row(it, np.arange(it.N), 1.0, blank=it.roles(roles)) for it in items]
        out[name] = dict(family="blank", nominal_ratio=1.0, policy_hint="both", rows=rows)
    return out


def fam_only(items, seed):
    out = {}
    for name, roles in ONLY.items():
        rows = []
        for it in items:
            B = max(1, math.ceil(it.N / 9))
            named = it.roles(roles)
            fill, short = np.array([], dtype=int), 0
            if len(named) < B:
                pool = np.ones(it.N, dtype=bool); pool[named] = False
                fill, short = take_tiers(it, pool, B - len(named), rng_for(it.bid, seed), tiers=ONLY_FILL_TIERS,
                                         exclude=set(roles))
            keep = np.concatenate([named, fill])
            if len(keep):
                rows.append(row(it, keep, 1 / 9, budget=B, over_budget=int(len(named) > B), fill_short=short))
        out[name] = dict(family="only", nominal_ratio=1 / 9, policy_hint="both", rows=rows)
    return out


def frame_tokens(it: Item, kind: str):
    """Flat indices of the extra frame of only_gall_<kind>, and whether the 'above' row fell back to row 0."""
    g = np.arange(it.N).reshape(it.gh, it.gw)
    if kind == "top":
        return g[0].copy(), False
    if kind == "bottom":
        return g[-1].copy(), False
    if kind == "lr":
        return np.concatenate([g[:, 0], g[:, -1]]), False
    r1 = int(it.G.min()) // it.gw                        # first GT row
    return g[max(r1 - 1, 0)].copy(), r1 == 0


def frame_keep(it: Item, kind: str, rng):
    """only_gall_<kind>'s keep (fam_frame; the fill drawn from rng, which is used only when the named part is under
    budget).  -> (keep: named then fill, line fields budget / over_budget / fill_short [/ above_fallback])."""
    roles = ["g_edge", "g_core"]
    B = max(1, math.ceil(it.N / 9))
    extra_idx, fb = frame_tokens(it, kind)
    named = np.union1d(it.roles(roles), extra_idx)
    fill, short = np.array([], dtype=int), 0
    if len(named) < B:
        pool = np.ones(it.N, dtype=bool); pool[named] = False
        fill, short = take_tiers(it, pool, B - len(named), rng, tiers=ONLY_FILL_TIERS, exclude=set(roles))
    ex = dict(above_fallback=int(fb)) if kind == "above" else {}
    return np.concatenate([named, fill]), dict(budget=B, over_budget=int(len(named) > B), fill_short=short, **ex)


def fam_frame(items, seed):
    out = {}
    for kind in FRAME:
        rows = []
        for it in items:
            keep, ex = frame_keep(it, kind, rng_for(it.bid, seed))
            rows.append(row(it, keep, 1 / 9, **ex))
        out[f"only_gall_{kind}"] = dict(family="frame", nominal_ratio=1 / 9, policy_hint="both", rows=rows)
    return out


def n_keep_frac(N: int, pct_del: int) -> int:
    return max(1, -(-N * (100 - pct_del) // 100))        # ceil(N (1 - f)) in exact integer arithmetic


def fam_prog(items, seed):
    out = {}
    for order in ("far", "near", "rand"):
        for pct in PROG:
            rows = []
            for it in items:
                rng = rng_for(it.bid, seed)
                n_del = it.N - n_keep_frac(it.N, pct)
                if order == "rand":
                    dele = rng.permutation(it.N)[:n_del]
                else:
                    r, c = np.divmod(np.arange(it.N), it.gw)
                    dist = np.maximum(np.abs(r - it.centre[0]), np.abs(c - it.centre[1]))
                    tie = rng.random(it.N)
                    sgn = -1.0 if order == "far" else 1.0
                    dele = np.lexsort((tie, sgn * dist))[:n_del]          # primary key last
                rows.append(row(it, all_but(it, dele), 1 - pct / 100))
            out[f"prog_{order}_{pct}"] = dict(family="prog", nominal_ratio=1 - pct / 100, policy_hint="gather",
                                              rows=rows)
    return out


def official_kept(P, tag: str, r: float, it: Item):
    pm = find_ratio(P.get(tag, {}), r)
    p = pm.get(it.bid) if pm else None
    if not p or p.get("error") or not p.get("kept_indices"):
        return None, None
    if p.get("n_visual_tokens_full") != it.N or max(p["kept_indices"]) >= it.N:
        return None, None
    return np.array(sorted(set(int(i) for i in p["kept_indices"])), dtype=int), p


def fam_transplant(items, seed, P):
    out = {}
    for m in METHODS:
        rows = []
        for it in items:
            K, _ = official_kept(P, f"{m}_kpid", 1 / 9, it)
            if K is not None:
                rows.append(row(it, K, 1 / 9, source=f"{m}_kpid"))
        out[f"set_{SHORT[m]}9"] = dict(family="transplant", nominal_ratio=1 / 9, policy_hint="both", rows=rows,
                                       method=m, source_tag=f"{m}_kpid")
    return out


def swap_in(it: Item, K: np.ndarray, add: np.ndarray, rng):
    """Add `add` (not kept) and remove as many random kept tokens bg -> b_img -> a_col -> a_row.
    -> (new keep, n_added, n_removed)."""
    kept = np.zeros(it.N, dtype=bool); kept[K] = True
    rem, _ = take_tiers(it, kept, len(add), rng)
    kept[rem] = False
    kept[add] = True
    return np.flatnonzero(kept), len(add), len(rem)


def fam_repair(items, seed, P, base_fate):
    out = {}
    for m in METHODS:
        for rl, r in REP_R.items():
            sets = {k: [] for k in ("base", "addg", "addedge", "deld", "fixpos")}
            for it in items:
                if base_fate.get(it.bid) != "right":
                    continue
                K, p = official_kept(P, f"{m}_kpid", r, it)
                if K is not None and fate(p, it.s)[0] != "right":
                    kept = np.zeros(it.N, dtype=bool); kept[K] = True
                    sets["base"].append(row(it, K, r))
                    miss_g = it.G[~kept[it.G]]
                    keep, na, nr = swap_in(it, K, miss_g, rng_for(it.bid, seed))
                    sets["addg"].append(row(it, keep, r, n_added=na, n_removed=nr))
                    miss_e = it.idx["g_edge"][~kept[it.idx["g_edge"]]]
                    keep, na, nr = swap_in(it, K, miss_e, rng_for(it.bid, seed))
                    sets["addedge"].append(row(it, keep, r, n_added=na, n_removed=nr))
                    kd = it.idx["d"][kept[it.idx["d"]]]
                    if len(kd) and len(kd) < len(K):
                        sets["deld"].append(row(it, all_but_kept(it, K, kd), r, n_removed=len(kd)))
                K2, p2 = official_kept(P, m, r, it)
                if K2 is not None and fate(p2, it.s)[0] != "right":
                    sets["fixpos"].append(row(it, K2, r, source=m))
            for k, rows in sets.items():
                out[f"rep_{k}_{m}_{rl}"] = dict(family="repair", nominal_ratio=r, policy_hint="gather", rows=rows,
                                                method=m, source_tag=m if k == "fixpos" else f"{m}_kpid",
                                                subset=True)
    return out


def all_but_kept(it: Item, K: np.ndarray, drop: np.ndarray) -> np.ndarray:
    kept = np.zeros(it.N, dtype=bool); kept[K] = True; kept[drop] = False
    return np.flatnonzero(kept)


def fam_realloc(items, seed, P):
    out = {}
    for m in METHODS:
        rows = []
        for it in items:
            K, _ = official_kept(P, f"{m}_kpid", 1 / 9, it)
            if K is None:
                continue
            rng = rng_for(it.bid, seed)
            kept = np.zeros(it.N, dtype=bool); kept[K] = True
            k = int((~kept[it.G]).sum())
            rem, _ = take_tiers(it, kept, k, rng)
            adds: List[int] = []
            for t in ("g_edge", "g_core", "a_row"):
                cand = it.idx[t][~kept[it.idx[t]]]
                adds += rng.permutation(cand)[:len(rem) - len(adds)].tolist()
            kept[rem] = False; kept[np.asarray(adds, dtype=int)] = True
            rows.append(row(it, np.flatnonzero(kept), 1 / 9, n_missing_g=k, n_swapped=len(adds)))
        out[f"realloc_{m}"] = dict(family="realloc", nominal_ratio=1 / 9, policy_hint="gather", rows=rows, method=m,
                                   source_tag=f"{m}_kpid")
    return out


# ----------------------------------------------------------------------------- dissect (P8, GT roles allowed)

def dissect_extra(it: Item, kind: str, rng):
    """-> (flat indices kept entirely besides the GT box, blank indices, extra line fields) of only_gall_<kind>.
    Placebos only: n_match = |row 0 minus GT|, the number of tokens only_gall_top adds to the GT box; bimgrnd also
    n_bimg / n_border_d = how many of its tokens are b_img / distractor border cells (module docstring)."""
    g = np.arange(it.N).reshape(it.gh, it.gw)
    row0, none = g[0].copy(), np.array([], dtype=int)
    if kind == "tok0":
        return np.array([0]), none, {}
    if kind == "corners":
        return np.unique([0, it.gw - 1]), none, {}
    if kind == "topmid":
        return row0[1:-1], none, {}
    if kind == "left":
        return g[:, 0].copy(), none, {}
    if kind == "right":
        return g[:, -1].copy(), none, {}
    if kind == "topblank":
        return row0, np.setdiff1d(row0, it.G), {}
    k = len(np.setdiff1d(row0, it.G))
    ok = np.ones(it.N, dtype=bool); ok[row0] = False; ok[it.G] = False       # outside row 0 and the GT box
    if kind == "bimgrnd":
        border = np.zeros(it.N, dtype=bool); border[g[-1]] = True; border[g[:, 0]] = True; border[g[:, -1]] = True
        border &= ok
        isd = np.zeros(it.N, dtype=bool); isd[it.idx["d"]] = True
        isb = np.zeros(it.N, dtype=bool); isb[it.idx["b_img"]] = True
        got: List[np.ndarray] = []
        for tier in (isb & ok, border & ~isb & ~isd, border & isd):      # b_img, other border, border distractors
            got.append(rng.permutation(np.flatnonzero(tier))[:k - sum(len(x) for x in got)])
        return (np.sort(np.concatenate(got)).astype(int), none,
                dict(n_match=k, n_bimg=len(got[0]), n_border_d=len(got[2])))
    return np.sort(rng.permutation(np.flatnonzero(ok))[:k]), none, dict(n_match=k)          # rndgw


def dissect_parts(it: Item, kind: str, rng):
    """only_gall_<kind>'s parts (fam_dissect_frame; rng = rng_for(bench_id, seed): placebo draw first, then the fill,
    one generator).  -> (named = G U extra sorted, extra = dissect_extra's tokens, fill = the non-row-0 random fill
    outside named, line fields budget / over_budget / fill_short / n_added [+ extra])."""
    roles = ["g_edge", "g_core"]
    B = max(1, math.ceil(it.N / 9))
    extra, blank, ex = dissect_extra(it, kind, rng)
    named = np.union1d(it.G, extra).astype(int)
    fill, short = np.array([], dtype=int), 0
    if len(named) < B:
        pool = np.ones(it.N, dtype=bool); pool[:it.gw] = False; pool[named] = False   # no row-0 fill
        fill, short = take_tiers(it, pool, B - len(named), rng, tiers=ONLY_FILL_TIERS, exclude=set(roles))
    if kind == "topblank":
        ex["blank"] = blank
    return named, np.asarray(extra, dtype=int), fill, dict(budget=B, over_budget=int(len(named) > B),
                                                           fill_short=short, n_added=len(named) - len(it.G), **ex)


def dissect_keep(it: Item, kind: str, rng):
    """only_gall_<kind>'s keep (dissect_parts).  -> (keep: named then fill, line fields)."""
    named, _, fill, ex = dissect_parts(it, kind, rng)
    return np.concatenate([named, fill]), ex


def fam_dissect_frame(items, seed):
    out = {}
    for kind in DIS_FRAME:
        rows = []
        for it in items:
            keep, ex = dissect_keep(it, kind, rng_for(it.bid, seed))
            rows.append(row(it, keep, 1 / 9, **ex))
        out[f"only_gall_{kind}"] = dict(family="dissect", nominal_ratio=1 / 9, policy_hint="both", rows=rows)
        if kind in ("bimgrnd", "rndgw"):
            out[f"only_gall_{kind}"]["n_short"] = sum(r["n_added"] < r["n_match"] for r in rows)
    return out


def fam_dissect_ba(items, seed):
    sets = {k: [] for k in DIS_BA}
    short = mixed = 0
    for it in items:
        before, after = np.arange(int(it.G[0])), np.arange(int(it.G[-1]) + 1, it.N)
        nb = len(before)
        for key, drop in (("loro_before_keep0", before[before >= it.gw]), ("loro_before_keeptok0", before[1:])):
            sets[key].append(row(it, all_but(it, drop), 1.0, n_deleted=len(drop), n_before=nb))
        sets["blank_before"].append(row(it, np.arange(it.N), 1.0, blank=before, n_before=nb))
        non_g = all_but(it, it.G)
        for key, ref in (("ctrl_before", before), ("ctrl_after", after)):
            dele = rng_for(it.bid, seed).permutation(non_g)[:len(ref)]
            sets[key].append(row(it, all_but(it, dele), 1.0, n_deleted=len(dele),
                                 n_in_role=int(np.isin(dele, ref).sum())))
        if nb < it.gw:
            short += 1
            continue
        k = min(nb // 2, 3 * it.gw)
        mixed += nb - k < it.gw or k < it.gw               # near reaches row 0 / far leaves part of it
        for key, drop in (("loro_before_near", before[nb - k:]), ("loro_before_far", before[:k])):
            sets[key].append(row(it, all_but(it, drop), 1.0, n_deleted=k, n_before=nb,
                                 n_row0_deleted=int((drop < it.gw).sum())))
    out = {}
    for key, rows in sets.items():
        out[key] = dict(family="dissect", nominal_ratio=1.0, policy_hint="gather", rows=rows)
        if key in ("loro_before_near", "loro_before_far"):
            out[key]["skipped"] = dict(before_lt_gw=short)
            out[key]["row0_mixed"] = mixed
    return out


def fam_dissect_rep(items, seed, P, base_fate):
    out = {}
    for m in METHODS:
        for rl, r in REP_R.items():
            sets = {k: [] for k in DIS_REP}
            for it in items:
                K, p = official_kept(P, f"{m}_kpid", r, it)
                if K is None:
                    continue
                kept = np.zeros(it.N, dtype=bool); kept[K] = True
                bf, of = base_fate.get(it.bid), fate(p, it.s)[0]
                miss_e = it.idx["g_edge"][~kept[it.idx["g_edge"]]]
                for key, miss in (("addg_all", it.G[~kept[it.G]]), ("addedge_all", miss_e)):
                    keep, na, nr = swap_in(it, K, miss, rng_for(it.bid, seed))
                    sets[key].append(row(it, keep, r, n_added=na, n_removed=nr, base_fate=bf, off_fate=of))
                if bf == "right" and of != "right":            # rep_addedge's samples (fam_repair)
                    rng = rng_for(it.bid, seed)
                    rem, _ = take_tiers(it, kept, len(miss_e), rng)   # rep_addedge's removal: swap_in's draws
                    isg = np.zeros(it.N, dtype=bool); isg[it.G] = True
                    add = rng.permutation(np.flatnonzero(~kept & ~isg))[:len(miss_e)]
                    new = kept.copy(); new[rem] = False; new[add] = True
                    sets["rndswap"].append(row(it, np.flatnonzero(new), r, n_added=len(add), n_removed=len(rem),
                                               n_added_edge=len(miss_e)))
            for k, rows in sets.items():
                out[f"rep_{k}_{m}_{rl}"] = dict(family="dissect", nominal_ratio=r, policy_hint="gather", rows=rows,
                                                method=m, source_tag=f"{m}_kpid", subset=k == "rndswap")
    return out


def fam_dissect(items, seed, P, base_fate):
    out = fam_dissect_frame(items, seed)
    out.update(fam_dissect_ba(items, seed))
    out.update(fam_dissect_rep(items, seed, P, base_fate))
    return out


# ----------------------------------------------------------------------------- mech (P9, row-0 mechanism E0-E3)

def _py(x):
    """x with numpy integers / arrays and tuples turned into plain ints and lists (JSON-ready), recursively."""
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_py(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    return x


def mrow(it: Item, keep, ops=None, **extra) -> dict:
    """A 1/9 set line: row() plus the given-set operation fields `ops` (add / order / pos_src / copy_src / block,
    eval/methods/given.py) and bookkeeping fields, all JSON-ready."""
    d = row(it, keep, 1 / 9)
    d.update(_py(ops or {}))
    d.update(_py(extra))
    return d


def fam_mech(items, seed, n_layers: int = N_LAYERS):
    """P9 row-0 mechanism sets E0-E3 (module docstring).  TOPKEEP / RNDGWKEEP are only_gall_top's / only_gall_rndgw's
    keeps token for token (frame_keep / dissect_parts with rng_for(bench_id, seed)); E0's divgw / ivcgw fill and the
    e2_*_rndgw keys are RNDGWKEEP's own fill / extras (the same draw); e1_bottom's fill uses a fresh
    rng_for(bench_id, seed).  Every line carries k = |row 0 minus GT|, gh, gw."""
    L = int(n_layers)
    if L <= max(E3_K):
        raise ValueError(f"--n-layers {L}: e3_k{max(E3_K)} needs more than {max(E3_K)} decoder layers")
    roles = ["g_edge", "g_core"]
    sets = {k: [] for k in MECH}
    n_short = n_add_short = 0
    for it in items:
        gh, gw, N, G = it.gh, it.gw, it.N, it.G
        B = max(1, math.ceil(N / 9))
        isg = np.zeros(N, dtype=bool); isg[G] = True
        g = np.arange(N).reshape(gh, gw)
        R0, LR = g[0].copy(), g[-1].copy()
        R0p, LRp = R0[~isg[R0]], LR[~isg[LR]]                       # row 0 / last row minus GT, raster order
        k, mid_r = len(R0p), gh // 2
        geo = dict(k=k, gh=gh, gw=gw)
        # RNDGWKEEP = G U X U F: X = rndgw's k random non-row-0 non-GT tokens, F = its fill (outside row 0, G and X)
        rnamed, rx, rfill, rex = dissect_parts(it, "rndgw", rng_for(it.bid, seed))
        rk = np.sort(np.concatenate([rnamed, rfill]))
        # E0: G + rndgw's fill F + k online div / IVC tokens in place of X; div fill x row 0, divfill sized as rndgw
        for rule in ("div", "ivc"):
            sets[f"only_gall_{rule}gw"].append(mrow(it, np.concatenate([G, rfill]),
                                                    dict(add=dict(rule=rule, n=k, exclude=[])),
                                                    budget=B, fill_short=rex["fill_short"], n_match=k, **geo))
        gr = np.union1d(G, R0)                          # |G U R0| = |G| + k
        n_div = max(B, len(gr)) - len(G)
        a_short = max(0, n_div - (N - len(gr)))         # divfill's candidates: outside G U R0
        n_add_short += a_short > 0
        sets["only_gall_divfill"].append(mrow(it, G, dict(add=dict(rule="div", n=n_div, exclude=R0)),
                                              budget=B, add_short=a_short, **geo))
        sets["only_gall_divfilltop"].append(mrow(it, gr, dict(add=dict(rule="div", n=max(0, B - len(gr)), exclude=R0)),
                                                 budget=B, **geo))
        # E1: one manipulation of R0' at a time on TOPKEEP
        top, _ = frame_keep(it, "top", rng_for(it.bid, seed))         # only_gall_top's generator
        top = np.sort(top)
        rest = top[~np.isin(top, R0p)]
        mid_t, last_t = mid_r * gw + R0p, (gh - 1) * gw + R0p
        sets["e1_toplast"].append(mrow(it, top, dict(order=np.concatenate([rest, R0p])), **geo))
        sets["e1_topposmid"].append(mrow(it, top, dict(pos_src=np.stack([R0p, mid_t], 1)), mid_r=mid_r, **geo))
        sets["e1_topposlast"].append(mrow(it, top, dict(pos_src=np.stack([R0p, last_t], 1)), **geo))
        sets["e1_topcopylast"].append(mrow(it, top, dict(copy_src=np.stack([R0p, last_t], 1)), **geo))
        sets["e1_topcopymid"].append(mrow(it, top, dict(copy_src=np.stack([R0p, mid_t], 1)), mid_r=mid_r, **geo))
        sets["e1_toprev"].append(mrow(it, top, dict(order=top[::-1]), **geo))
        sets["e1_rndgwrev"].append(mrow(it, rk, dict(order=rk[::-1]), **geo))
        named = np.union1d(G, LR)
        pool = np.ones(N, dtype=bool); pool[:gw] = False; pool[named] = False
        fill_b, short_b = take_tiers(it, pool, max(0, B - len(named)), rng_for(it.bid, seed), tiers=ONLY_FILL_TIERS,
                                     exclude=set(roles))
        bot = np.sort(np.concatenate([named, fill_b]))
        bex = dict(budget=B, over_budget=int(len(named) > B), fill_short=short_b, kL=len(LRp))
        sets["e1_bottom"].append(mrow(it, bot, None, **bex, **geo))
        sets["e1_bottomfirst"].append(mrow(it, bot, dict(order=np.concatenate([LRp, bot[~np.isin(bot, LRp)]])),
                                           **bex, **geo))
        # E2: attention of the image / text queries to R0' blocked on all / early / late layers; count-matched
        # placebo on RNDGWKEEP: its k extras X blocked (X plays R0''s part: G + k blocked + fill; img and txt alike)
        spans = dict(all=[0, L], lo=[0, L // 2], hi=[L // 2, L])
        for q, qn in E2_QUERIES.items():
            for s in E2_SPANS:
                sets[f"e2_{q}_{s}"].append(mrow(it, top, dict(block=[dict(keys=R0p, queries=qn, layers=spans[s])]),
                                                **geo))
        n_short += len(rx) < k
        for q, qn in E2_QUERIES.items():
            sets[f"e2_{q}_rndgw"].append(mrow(it, rk, dict(block=[dict(keys=np.sort(rx), queries=qn,
                                                                          layers=[0, L])]),
                                              n_short=k - len(rx), **geo))
        # E3: R0' deleted at layer k (block "all" on [k, L): visible below k, also to the decode steps); e3_noop:
        # an empty block on every layer (the hooked path's explicit mask, masking nothing)
        for kk in E3_K:
            sets[f"e3_k{kk}"].append(mrow(it, top, dict(block=[dict(keys=R0p, queries="all", layers=[kk, L])]),
                                          **geo))
        sets["e3_noop"].append(mrow(it, top, dict(block=[dict(keys=[], queries="all", layers=[0, L])]), **geo))
    out = {}
    for name, rows in sets.items():
        exp = "E0" if name in MECH_E0 else name[:2].upper()
        out[name] = dict(family="mech", nominal_ratio=1 / 9, policy_hint="gather", rows=rows, exp=exp)
        if exp in ("E2", "E3"):
            out[name]["n_layers"] = L
        if name in E2_PLACEBO:
            out[name]["n_short"] = int(n_short)
        if name == "only_gall_divfill":
            out[name]["add_short"] = int(n_add_short)
    return out


# ----------------------------------------------------------------------------- GT-free families (P6)
# The P6 code takes P6Item objects (no role fields): only bid / gh / gw / N / W / H and the official prediction row are
# read -- never s.answers / s.distractor_boxes.

class P6Item:
    """One P6 sample: id, token grid and image size only."""

    def __init__(self, bid: str, gh: int, gw: int, W: float, H: float):
        self.bid, self.gh, self.gw, self.N, self.W, self.H = bid, gh, gw, gh * gw, float(W), float(H)


def gather_tag(m: str) -> str:
    return "random_kpid_s0" if m == "random" else f"{m}_kpid"


def even_spaced(n: int, q: int) -> np.ndarray:
    """q (at least 2 when n > 1) evenly spaced integers in [0, n - 1], both ends included, deduplicated."""
    q = min(n, max(q, min(n, 2)))
    return np.unique(np.round(np.linspace(0, n - 1, q)).astype(int))


def anchor_tokens(it: P6Item, kind: str):
    """-> (anchor flat indices, ends first; mask of the protected row / columns K tokens are never removed from)."""
    g = np.arange(it.N).reshape(it.gh, it.gw)
    prot = np.zeros((it.gh, it.gw), dtype=bool)
    if kind == "top":
        cols = even_spaced(it.gw, math.ceil(it.gw / 4))
        order = [cols[0], cols[-1]] + list(cols[1:-1])
        toks = [int(g[0, c]) for c in order]
        prot[0] = True
    else:
        rows = even_spaced(it.gh, math.ceil(it.gh / 2))
        sides = [0 if i % 2 == 0 else it.gw - 1 for i in range(len(rows))]
        pairs = list(zip(rows, sides))
        # priority: (row 0, left), the last right-column anchor, the last row, then the rest in order -- so both
        # columns are covered from 2 swaps on, whatever the parity of q
        right = [i for i in range(len(pairs)) if pairs[i][1] == it.gw - 1]
        first = list(dict.fromkeys([0] + right[-1:] + [len(pairs) - 1]))
        pairs = [pairs[i] for i in first] + [pr for i, pr in enumerate(pairs) if i not in first]
        toks = [int(g[r, c]) for r, c in pairs]
        prot[:, 0] = True; prot[:, -1] = True
    return np.array(list(dict.fromkeys(toks)), dtype=int), prot.reshape(-1)


def equal_swap(it: P6Item, K: np.ndarray, add_order: np.ndarray, removable: np.ndarray, k: int, rng):
    """Swap in the first k tokens of add_order (all not in K) for k random K tokens of `removable` (a mask); k is
    capped by the pool.  -> (new keep, n swapped)."""
    kept = np.zeros(it.N, dtype=bool); kept[K] = True
    pool = np.flatnonzero(kept & removable)
    k = int(min(k, len(add_order), len(pool)))
    rem = rng.permutation(pool)[:k]
    kept[rem] = False
    kept[add_order[:k]] = True
    return np.flatnonzero(kept), k


def fam_anchor(items, seed, P):
    out = {}
    for m in P6_METHODS:
        tag = gather_tag(m)
        for rl, r in P6_R.items():
            sets = {k: [] for k in ANCHOR_SETS + (["base"] if m in NEEDS_BASE else [])}
            for it in items:
                K, _ = official_kept(P, tag, r, it)
                if K is None:
                    continue
                if "base" in sets:
                    sets["base"].append(row(it, K, r))
                kept = np.zeros(it.N, dtype=bool); kept[K] = True
                ns_kind = {}
                for kind in ANCHOR:
                    A, prot = anchor_tokens(it, kind)
                    miss = A[~kept[A]]
                    keep, ns = equal_swap(it, K, miss, ~prot, len(miss), rng_for(it.bid, seed))
                    ns_kind[kind] = ns
                    sets[kind].append(row(it, keep, r, n_anchor=len(A), n_anchor_missing=len(miss), n_swapped=ns))
                # placebo of anc_top: its quota q = n_anchor (= ceil(gw / 4) for gw >= 5) of random tokens outside K
                # and outside row 0, swapped in for random K tokens outside row 0 (anc_top's removal rule)
                A, prot = anchor_tokens(it, "top")
                rng = rng_for(it.bid, seed)
                add = rng.permutation(np.flatnonzero(~kept & ~prot))[:len(A)]
                keep, ns = equal_swap(it, K, add, ~prot, len(add), rng)
                sets["rnd"].append(row(it, keep, r, n_anchor=len(A), n_swapped=ns, n_swapped_top=ns_kind["top"]))
            for kind, rows in sets.items():
                out[f"anc_{kind}_{m}_{rl}"] = dict(family="anchor", nominal_ratio=r, policy_hint="both", rows=rows,
                                                   method=m, source_tag=tag, population="p6_single_image")
    return out


def pred_rect(p: dict, it: P6Item):
    """box_cells of the prediction's first box (original pixels; corners sorted, clipped to the image).
    -> (rect, area fraction, None), or (None, None, "no_box") without 4 finite numbers, (None, None, "empty_box")
    when the clipped box has zero width or height (entirely off-image, or degenerate)."""
    boxes = p.get("boxes") or []
    try:
        b = [float(v) for v in boxes[0]]
    except (TypeError, ValueError, IndexError):
        return None, None, "no_box"
    if len(b) != 4 or not all(math.isfinite(v) for v in b):
        return None, None, "no_box"
    W, H = it.W, it.H
    x1, x2 = sorted((min(max(b[0], 0.0), W), min(max(b[2], 0.0), W)))
    y1, y2 = sorted((min(max(b[1], 0.0), H), min(max(b[3], 0.0), H)))
    if x2 <= x1 or y2 <= y1:
        return None, None, "empty_box"
    r1, r2, c1, c2 = box_cells([x1, y1, x2, y2], W, H, it.gh, it.gw)
    r1, c1 = min(r1, it.gh - 1), min(c1, it.gw - 1)
    rect = (r1, max(r1, min(r2, it.gh - 1)), c1, max(c1, min(c2, it.gw - 1)))
    return rect, (x2 - x1) * (y2 - y1) / (W * H), None


def refill_targets(it: P6Item, rect, kind: str, rng):
    """-> (target flat indices in swap-in priority order, mask of B's rectangle + 1-cell margin)."""
    r1, r2, c1, c2 = rect
    rr, cc = np.divmod(np.arange(it.N), it.gw)
    inside = (rr >= r1) & (rr <= r2) & (cc >= c1) & (cc <= c2)
    near = (rr >= r1 - 1) & (rr <= r2 + 1) & (cc >= c1 - 1) & (cc <= c2 + 1)
    if kind == "box":
        return rng.permutation(np.flatnonzero(inside)), near
    border = inside & ((rr == r1) | (rr == r2) | (cc == c1) | (cc == c2))
    ring = near & ~inside
    return np.concatenate([rng.permutation(np.flatnonzero(border)), rng.permutation(np.flatnonzero(ring))]), near


def fam_refill(items, seed, P):
    out = {}
    for m in P6_METHODS:
        tag = gather_tag(m)
        for rl, r in P6_R.items():
            sets = {k: [] for k in REFILL_SETS}
            skipped = dict(no_kept=0, no_box=0, empty_box=0)
            for it in items:
                K, p = official_kept(P, tag, r, it)
                if K is None:
                    skipped["no_kept"] += 1
                    continue
                rect, area, why = pred_rect(p, it)
                if rect is None:
                    skipped[why] += 1
                    continue
                kept = np.zeros(it.N, dtype=bool); kept[K] = True
                edge = {}
                for kind in REFILL:
                    rng = rng_for(it.bid, seed)
                    T, near = refill_targets(it, rect, kind, rng)
                    miss = T[~kept[T]]
                    k = min(len(miss), math.ceil(0.25 * len(K)))
                    keep, ns = equal_swap(it, K, miss, ~near, k, rng)
                    if kind == "edge":
                        edge = dict(near=near, ns=ns)
                    sets[kind].append(row(it, keep, r, n_swapped=ns, n_target_missing=len(miss),
                                          n_target=len(T), box_area_frac=round(float(area), 6),
                                          pred_box_cells=list(rect)))
                # placebo of rf_edge: as many random tokens as rf_edge swapped in, from outside K and outside B's
                # rectangle + 1-cell margin (so outside rf_edge's targets and outside rf_box's cells: no token of the
                # predicted box region comes in), removed by rf_edge's rule (outside the rectangle + margin)
                rng = rng_for(it.bid, seed)
                add = rng.permutation(np.flatnonzero(~kept & ~edge["near"]))[:edge["ns"]]
                keep, ns = equal_swap(it, K, add, ~edge["near"], edge["ns"], rng)
                sets["rnd"].append(row(it, keep, r, n_swapped=ns, n_swapped_edge=edge["ns"],
                                       box_area_frac=round(float(area), 6), pred_box_cells=list(rect)))
            for kind, rows in sets.items():
                out[f"rf_{kind}_{m}_{rl}"] = dict(family="refill", nominal_ratio=r, policy_hint="gather", rows=rows,
                                                  method=m, source_tag=tag, skipped=dict(skipped),
                                                  population="p6_single_image")
    return out


def fam_keepall(items, seed, P):
    """all_keep: every token of every P6 sample whose baseline row (tag none, ratio 1) is error-free -- the
    position-policy control at zero deletion, compared against that baseline."""
    base = (P.get("none") or {}).get(1.0) or {}
    ok = [it for it in items if not (base.get(it.bid) or {}).get("error")]
    rows = [row(it, np.arange(it.N), 1.0) for it in ok]
    return {"all_keep": dict(family="keepall", nominal_ratio=1.0, policy_hint="both", rows=rows,
                             skipped=dict(baseline_error=len(items) - len(ok)), population="p6_single_image")}


def fam_strip(items, seed, P):
    """E8: the official gather set K with its row-0 (top) / last-row (bot) tokens, or as many random K tokens off
    both rows (rnd / rndb), swapped for random tokens outside K U row 0 U last row (module docstring).  One generator
    per (set, sample): the pool permutation first (the arms' added tokens are prefixes of one permutation), then the
    rnd / rndb removal permutation."""
    out = {}
    for m in P6_METHODS:
        tag = gather_tag(m)
        for rl, r in P6_R.items():
            sets = {k: [] for k in STRIP}
            skipped = dict(no_kept=0, gh_lt_2=0)
            empty = dict.fromkeys(STRIP, 0)
            for it in items:
                K, _ = official_kept(P, tag, r, it)
                if K is None:
                    skipped["no_kept"] += 1
                    continue
                if it.gh < 2:
                    skipped["gh_lt_2"] += 1
                    continue
                kept = np.zeros(it.N, dtype=bool); kept[K] = True
                band = np.zeros(it.N, dtype=int); band[:it.gw] = 1; band[it.N - it.gw:] = 2     # row 0 / last row
                pool_add, inner = np.flatnonzero(~kept & (band == 0)), np.flatnonzero(kept & (band == 0))
                k_top, k_bot = np.flatnonzero(kept & (band == 1)), np.flatnonzero(kept & (band == 2))
                k0, kL = len(k_top), len(k_bot)
                for arm in STRIP:
                    rng = rng_for(it.bid, seed)
                    perm = rng.permutation(pool_add)
                    if arm in ("top", "bot"):
                        rem = k_top if arm == "top" else k_bot
                    else:
                        rem = rng.permutation(inner)[:min(k0 if arm == "rnd" else kL, len(inner))]
                    add = perm[:len(rem)]
                    new = kept.copy(); new[rem] = False; new[add] = True
                    if not new.any():
                        empty[arm] += 1
                        continue
                    sets[arm].append(row(it, np.flatnonzero(new), r, k0=k0, kL=kL, n_removed=len(rem),
                                         n_added=len(add), gh=it.gh, gw=it.gw))
            for arm, rows in sets.items():
                out[f"strip_{arm}_{m}_{rl}"] = dict(family="strip", nominal_ratio=r, policy_hint="gather", rows=rows,
                                                    method=m, source_tag=tag,
                                                    skipped=dict(skipped, empty_keep=empty[arm]),
                                                    n_short=sum(x["n_added"] < x["n_removed"] for x in rows),
                                                    population="p6_single_image")
    return out


# ----------------------------------------------------------------------------- plan lines

def specs_for(name: str, meta: dict) -> List[str]:
    """chain_slurm3 specs ("method[:extra run.py args]", the method part without ':') for one set."""
    r = ratio_str(meta["nominal_ratio"])
    fam = meta["family"]
    kp = " --kpid on" if meta["policy_hint"] == "gather" else ""      # run.py: the last --kpid wins over chain's both
    if fam == "transplant":
        return [f"{'' if k == 0 else f'late{k}-'}given-{name}:--ratios {r}" for k in TRANSPLANT_LAYERS]
    if fam == "keepall":
        return [f"{'' if k == 0 else f'late{k}-'}given-{name}:--ratios {r}{kp}" for k in KEEPALL_LAYERS]
    if fam in ("repair", "realloc", "anchor", "refill", "strip"):
        return [f"{PIPE[meta['method']]}given-{name}:--ratios {r}{kp}"]
    if fam == "dissect":                       # the rep_* sets run in their method's pipeline, the rest encoder stage
        return [f"{PIPE[meta['method']] if meta.get('method') else ''}given-{name}:--ratios {r}{kp}"]
    return [f"given-{name}:--ratios {r}{kp}"]


PLAN_OF = {"loro": "roles_p2", "ctrl": "roles_p2", "blank": "roles_p2", "repair": "roles_p2",
           "transplant": "roles_p3", "only": "roles_p4", "prog": "roles_p4", "realloc": "roles_p4",
           "frame": "roles_p5", "anchor": "roles_p6", "refill": "roles_p6", "keepall": "roles_p7",
           "dissect": "roles_p8", "mech": "roles_p9", "strip": "roles_p10"}
LANE_PREFIX = {"roles_p2": "r_rp2", "roles_p3": "r_rp3", "roles_p4": "r_rp4", "roles_p5": "r_rp5", "roles_p6": "r_rp6",
               "roles_p7": "r_rp7", "roles_p8": "r_rp8", "roles_p9": "r_rp9", "roles_p10": "r_rp10"}
PLAN_HEAD = {"roles_p2": "P2 role interventions (LORO + controls + blank + repair)",
             "roles_p3": "P3 transplant: official 1/9 keep-sets x drop layer 0/2/8/16",
             "roles_p4": "P4 keep-only + progressive deletion + budget reallocation",
             "roles_p5": "P5 frame controls: GT box + one image-border / above-box row or column (keep-only 1/9)",
             "roles_p6": "P6 GT-free add-ons at equal budget on the official 1/9 and 1/18 sets: image-frame anchors "
                         "(top row / left-right columns, both policies; anc_base = K itself for the late<k> methods "
                         "and visionzip) + predicted-box refill (gather) + random placebos anc_rnd / rf_rnd",
             "roles_p7": "P7 keep-all control: all_keep (every token, ratio 1) at drop layer 0 / 2 / 8 / 16, both "
                         "policies (reindex cost at zero deletion)",
             "roles_p8": "P8 mechanism dissections on the single-box split ($E/data/v2_dev_singlebox.jsonl): frame "
                         "(GT + token 0 / corners / row 0 minus corners / left / right column / blanked row 0 / "
                         "count-matched random b_img and non-GT placebos, keep-only 1/9, both policies) + before / "
                         "after decomposition (ratio 1, gather) + repair placebo rep_rndswap and addedge / addg on "
                         "all samples (2/9, 1/9, gather)",
             "roles_p9": "P9 row-0 mechanism on the single-box split ($E/data/v2_dev_singlebox.jsonl), keep-only 1/9 "
                         "around only_gall_top, gather: E0 coverage vs location (GT + online VisPruner-diverse / IVC "
                         "tokens, diverse fill x row 0) + E1 sequence order / position ids / content of row 0 + E2 "
                         "attention blocks (image / text queries x all / early / late layers; count-matched placebo: "
                         "only_gall_rndgw with its k random extras blocked) + E3 deletion depth (row 0 blocked from "
                         "layer 0 / 2 / 8 / 16) + kernel no-op (an empty block on every layer)",
             "roles_p10": "P10 (E8) strip on the single-box split ($E/data/v2_dev_singlebox.jsonl): the official "
                          "gather sets with their row-0 / last-row tokens (or as many random kept tokens off both "
                          "rows) swapped for random tokens outside K and both rows, equal budget, the official "
                          "pipelines, gather (methods / ratios per --strip-methods / --strip-ratios)"}
PLAN_SPLIT = {"roles_p8": "$E/data/v2_dev_singlebox.jsonl", "roles_p9": "$E/data/v2_dev_singlebox.jsonl",
              "roles_p10": "$E/data/v2_dev_singlebox.jsonl"}      # default $E/data/v2_dev.jsonl


def write_plans(metas: Dict[str, dict], plans_out: Path, n_lanes: int = 4) -> Dict[str, List[dict]]:
    """Greedy longest-first lane balancing by sample-cells (samples x position policies); one cell = one spec x
    policy.  Specs are double-quoted in the lane line (they contain spaces; slurm/job.sbatch runs bash -c <line>).
    -> {plan: [{tag, specs, cells, load}]}"""
    jobs = defaultdict(list)
    for name, meta in metas.items():
        n = meta.get("n") or meta.get("n_est") or (N_REP_EST if meta["family"] == "repair" else N_POP_EST)
        for spec in specs_for(name, meta):
            pols = 1 if "--kpid on" in spec else 2
            jobs[PLAN_OF[meta["family"]]].append((n * pols, pols, spec))
    out = {}
    plans_out.mkdir(parents=True, exist_ok=True)
    for plan, js in sorted(jobs.items()):
        lanes = [dict(tag=f"{LANE_PREFIX[plan]}{chr(97 + i)}", specs=[], cells=0, load=0) for i in range(n_lanes)]
        for load, pols, spec in sorted(js, key=lambda t: (-t[0], t[2])):
            ln = min(lanes, key=lambda l: (l["load"], l["tag"]))
            ln["specs"].append(spec); ln["cells"] += pols; ln["load"] += load
        lines = [f"# {PLAN_HEAD[plan]} -- Qwen2.5-VL-7B v2 dev, given keep-sets from $E/sets "
                 f"(scripts/make_role_sets.py); {sum(l['cells'] for l in lanes)} cells, {n_lanes} lanes balanced by "
                 f"samples x policies",
                 "# cells per lane: " + ", ".join(f"{l['tag']} {l['cells']} ({l['load']} sample-runs)" for l in lanes)]
        for ln in lanes:
            if ln["specs"]:
                lines.append(f"GRIP_SETS=$E/sets scripts/chain_slurm3.sh qwen2.5-vl-7b $E/models/Qwen2.5-VL-7B-Instruct "
                             f"{PLAN_SPLIT.get(plan, '$E/data/v2_dev.jsonl')} $E/preds/v2_roles {ln['tag']} " + " ".join(f'"{x}"' for x in ln["specs"]))
        with open(plans_out / f"{plan}.plan", "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        out[plan] = lanes
    return out


def all_set_names(families) -> Dict[str, dict]:
    """Every set name with its static metadata (for --plans-only)."""
    m: Dict[str, dict] = {}
    if "loro" in families:
        m.update({f"loro_{k}": dict(family="loro", nominal_ratio=1.0, policy_hint="both") for k in LORO})
    if "ctrl" in families:
        m.update({f"ctrl_{k}": dict(family="ctrl", nominal_ratio=1.0, policy_hint="both") for k in CTRL})
    if "blank" in families:
        m.update({k: dict(family="blank", nominal_ratio=1.0, policy_hint="both") for k in ("blank_gall", "blank_gcore")})
    if "only" in families:
        m.update({k: dict(family="only", nominal_ratio=1 / 9, policy_hint="both") for k in ONLY})
    if "frame" in families:
        m.update({f"only_gall_{k}": dict(family="frame", nominal_ratio=1 / 9, policy_hint="both") for k in FRAME})
    if "prog" in families:
        m.update({f"prog_{o}_{p}": dict(family="prog", nominal_ratio=1 - p / 100, policy_hint="gather")
                  for o in ("far", "near", "rand") for p in PROG})
    for mm in METHODS:
        if "transplant" in families:
            m[f"set_{SHORT[mm]}9"] = dict(family="transplant", nominal_ratio=1 / 9, policy_hint="both", method=mm)
        if "repair" in families:
            for k in ("base", "addg", "addedge", "deld", "fixpos"):
                for rl, r in REP_R.items():
                    m[f"rep_{k}_{mm}_{rl}"] = dict(family="repair", nominal_ratio=r, policy_hint="gather", method=mm)
        if "realloc" in families:
            m[f"realloc_{mm}"] = dict(family="realloc", nominal_ratio=1 / 9, policy_hint="gather", method=mm)
    for mm in P6_METHODS:
        for rl, r in P6_R.items():
            if "anchor" in families:
                for k in ANCHOR_SETS + (["base"] if mm in NEEDS_BASE else []):
                    m[f"anc_{k}_{mm}_{rl}"] = dict(family="anchor", nominal_ratio=r, policy_hint="both", method=mm)
            if "refill" in families:
                for k in REFILL_SETS:
                    m[f"rf_{k}_{mm}_{rl}"] = dict(family="refill", nominal_ratio=r, policy_hint="gather", method=mm)
    if "keepall" in families:
        m["all_keep"] = dict(family="keepall", nominal_ratio=1.0, policy_hint="both")
    if "dissect" in families:
        m.update({f"only_gall_{k}": dict(family="dissect", nominal_ratio=1 / 9, policy_hint="both") for k in DIS_FRAME})
        m.update({k: dict(family="dissect", nominal_ratio=1.0, policy_hint="gather") for k in DIS_BA})
        for mm in METHODS:
            for k in DIS_REP:
                for rl, r in REP_R.items():
                    m[f"rep_{k}_{mm}_{rl}"] = dict(family="dissect", nominal_ratio=r, policy_hint="gather", method=mm,
                                                   **(dict(n_est=N_REP_EST) if k == "rndswap" else {}))
    if "mech" in families:
        m.update({k: dict(family="mech", nominal_ratio=1 / 9, policy_hint="gather") for k in MECH})
    if "strip" in families:
        for mm in P6_METHODS:
            for rl, r in P6_R.items():
                for k in STRIP:
                    m[f"strip_{k}_{mm}_{rl}"] = dict(family="strip", nominal_ratio=r, policy_hint="gather", method=mm)
    return m


def in_plan(meta: dict, strip_methods, strip_ratios) -> bool:
    """Whether a set's cells go into its plan: every set, except strip sets outside --strip-methods / --strip-ratios."""
    if meta["family"] != "strip":
        return True
    return meta["method"] in strip_methods and any(abs(meta["nominal_ratio"] - P6_R[rl]) < 1e-9
                                                   for rl in strip_ratios)


def read_header(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        d = json.loads(f.readline())
    return d.get("_meta")


# ----------------------------------------------------------------------------- main

def population(split: str, P, model: str):
    S = {s.bench_id: s for s in load_samples(split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    base = (P.get("none") or {}).get(1.0)
    if not base:
        raise SystemExit("baseline (tag none, ratio 1) missing in --preds")
    items, base_fate, skipped = [], {}, 0
    for bid, p in base.items():
        s = S.get(bid)
        if s is None or p.get("error"):
            continue
        gh, gw = tuple(p["visual_grids"][0][1:]) if p.get("visual_grids") else token_grid(s, model)
        if p.get("n_visual_tokens_full") not in (None, gh * gw):
            skipped += 1
            continue
        items.append(Item(s, gh, gw))
        base_fate[bid] = fate(p, s)[0]
    items.sort(key=lambda it: it.bid)
    return items, base_fate, skipped


def p6_population(split: str, P, model: str):
    """GT-free population of the P6 families: every single-image sample of the split with a baseline row (tag none,
    ratio 1) whose grid matches; nothing about s.answers / is_no_target / distractor_boxes is read.
    -> (P6Items sorted by bench_id, n skipped for a grid mismatch)"""
    S = {s.bench_id: s for s in load_samples(split) if len(s.image_paths) == 1}
    base = (P.get("none") or {}).get(1.0)
    if not base:
        raise SystemExit("baseline (tag none, ratio 1) missing in --preds")
    items, skipped = [], 0
    for bid, p in base.items():
        s = S.get(bid)
        if s is None:
            continue
        gh, gw = tuple(p["visual_grids"][0][1:]) if p.get("visual_grids") else token_grid(s, model)
        if p.get("n_visual_tokens_full") not in (None, gh * gw):
            skipped += 1
            continue
        items.append(P6Item(bid, gh, gw, s.widths[0], s.heights[0]))
    items.sort(key=lambda it: it.bid)
    return items, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds"); ap.add_argument("--split"); ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--sets-out", required=True); ap.add_argument("--splits-out")
    ap.add_argument("--families", nargs="+", default=FAMILIES, choices=ALL_FAMILIES,
                    help="default: every family except " + " / ".join(OPT_FAMILIES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-layers", type=int, default=N_LAYERS, help="decoder layers L of the mech block ranges")
    ap.add_argument("--strip-methods", nargs="+", default=P6_METHODS, choices=P6_METHODS,
                    help="strip methods whose cells go into roles_p10.plan (the sets are built for all)")
    ap.add_argument("--strip-ratios", nargs="+", default=["1_9"], choices=list(P6_R),
                    help="strip ratios whose cells go into roles_p10.plan (the sets are built for both)")
    ap.add_argument("--plans-out", default="slurm/plans", help="'' = do not write plan files")
    ap.add_argument("--plans-only", action="store_true", help="only (re)write PLAN_LINES.txt and the plans")
    a = ap.parse_args(argv)
    sets_out = Path(a.sets_out)
    metas: Dict[str, dict] = {}
    if a.plans_only:
        for name, meta in all_set_names(a.families).items():
            h = read_header(sets_out / f"{name}.jsonl")
            metas[name] = {**meta, **(h or {})}
    else:
        if not (a.preds and a.split and a.splits_out):
            ap.error("--preds, --split and --splits-out are required unless --plans-only")
        P = load_preds(Path(a.preds), a.model)
        items, base_fate, frames = [], {}, []
        if set(a.families) - P6_FAMILIES:          # the GT-role population is not touched for P6 / keepall alone
            items, base_fate, skipped = population(a.split, P, a.model)
            print(f"[sets] population: {len(items)} single-image single-box samples with a baseline "
                  f"({sum(v == 'right' for v in base_fate.values())} right); {skipped} skipped for a grid mismatch")
        if set(a.families) & P6_FAMILIES:
            frames, skipped6 = p6_population(a.split, P, a.model)
            print(f"[sets] P6 population: {len(frames)} single-image samples with a baseline (any number of GT "
                  f"boxes); {skipped6} skipped for a grid mismatch")
        built: Dict[str, dict] = {}
        for fam in a.families:
            if fam == "loro": built.update(fam_loro(items, a.seed))
            elif fam == "ctrl": built.update(fam_ctrl(items, a.seed))
            elif fam == "blank": built.update(fam_blank(items, a.seed))
            elif fam == "only": built.update(fam_only(items, a.seed))
            elif fam == "frame": built.update(fam_frame(items, a.seed))
            elif fam == "prog": built.update(fam_prog(items, a.seed))
            elif fam == "transplant": built.update(fam_transplant(items, a.seed, P))
            elif fam == "repair": built.update(fam_repair(items, a.seed, P, base_fate))
            elif fam == "realloc": built.update(fam_realloc(items, a.seed, P))
            elif fam == "anchor": built.update(fam_anchor(frames, a.seed, P))
            elif fam == "refill": built.update(fam_refill(frames, a.seed, P))
            elif fam == "keepall": built.update(fam_keepall(frames, a.seed, P))
            elif fam == "dissect": built.update(fam_dissect(items, a.seed, P, base_fate))
            elif fam == "mech": built.update(fam_mech(items, a.seed, a.n_layers))
            elif fam == "strip": built.update(fam_strip(frames, a.seed, P))
        split_lines = {}
        with open(a.split, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    split_lines[json.loads(line)["bench_id"]] = line if line.endswith("\n") else line + "\n"
        sets_out.mkdir(parents=True, exist_ok=True)
        splits_out = Path(a.splits_out); splits_out.mkdir(parents=True, exist_ok=True)
        print(f"{'set':28s} {'n':>5s} {'kept_frac':>9s} {'|blank|':>8s}")
        for name, d in built.items():
            rows = d.pop("rows")
            subset = d.pop("subset", False)
            meta = dict(set=name, n=len(rows), seed=a.seed, **d)
            metas[name] = meta
            with open(sets_out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"_meta": meta}) + "\n")
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            if subset:
                with open(splits_out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                    for r in rows:
                        f.write(split_lines[r["bench_id"]])
            kf = np.mean([len(r["keep"]) / r["n_full"] for r in rows]) if rows else float("nan")
            nb = np.mean([len(r.get("blank") or []) for r in rows]) if rows else 0.0
            print(f"{name:28s} {len(rows):5d} {kf:9.3f} {nb:8.1f}")
        for name, meta in all_set_names(ALL_FAMILIES).items():     # sets of other families built by an earlier call
            h = None if name in metas else read_header(sets_out / f"{name}.jsonl")
            if h:
                metas[name] = {**meta, **h}
        order = list(all_set_names(ALL_FAMILIES))
        metas = {k: metas[k] for k in sorted(metas, key=order.index)}
    sets_out.mkdir(parents=True, exist_ok=True)
    with open(sets_out / "PLAN_LINES.txt", "w", encoding="utf-8", newline="\n") as f:
        for name, meta in metas.items():
            for spec in specs_for(name, meta):
                f.write(spec + "\n")
    if a.plans_out:
        want = {PLAN_OF[f] for f in a.families}          # only the plans of the requested families are rewritten
        pmetas = {k: v for k, v in metas.items()
                  if PLAN_OF[v["family"]] in want and in_plan(v, a.strip_methods, a.strip_ratios)}
        for plan, lanes in write_plans(pmetas, Path(a.plans_out)).items():
            print(f"[plans] {a.plans_out}/{plan}.plan: " +
                  ", ".join(f"{l['tag']} {l['cells']} cells" for l in lanes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
