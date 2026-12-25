"""Role-level failure anatomy (P1 observational statistics): which ROLES of visual tokens (analysis/token_roles.py)
did a compressed run keep on the samples it got right versus the samples it broke, and how does the predicted box
move relative to the UNCOMPRESSED prediction?  Successor of analysis/token_anatomy.py (same population and groups).

python -m analysis.role_anatomy --preds preds/v2 --split data/v2_dev.jsonl --model qwen2.5-vl-7b --out reports/roles

Population: single-image, single-box samples; baseline = tag `none`, ratio 1.0.  Every compressed cell (tag x ratio)
with kept_indices is compared with the baseline on the same samples:
    kept = right (IoU >= 0.5) without and with compression;  broken = right without, wrong with;  hard = wrong without.
Token grid: visual_grids[0][1:] when stored, else token_anatomy.token_grid; rows whose grid disagrees with
n_visual_tokens_full are skipped.
InternVL (model name internvl*): tiled input, analysis/token_roles.py role_map_tiled.  The tile grid is re-derived per
sample from the original width / height (token_roles.tile_grid, max 12 tiles + thumbnail); rows whose
n_visual_tokens_full (or stored visual_grids (t, 16, 16)) disagrees with it are skipped and counted.  Role recalls,
gt_frac, shares, rows_del_before and the geometry outcomes are on the MOSAIC grid ((tile_rows*16) x (tile_cols*16)
cells over the resized image, one cell = W / (16 tile_cols) x H / (16 tile_rows) original pixels), n_del_* follow
the actual token order [tiles..., thumbnail]; th_recall_g_all / th_recall_bg / th_kept_frac describe the thumbnail
and are added to the section-1 tables.
Per (sample, cell) features: role_features() of the kept set (per-role recall, sequence-order counts), gt_frac,
budget share per role (share_<role> = |K & role| / |K|).  Outcomes, relative to the uncompressed prediction of the
same sample, in token-grid units (cell = W/gw x H/gh): dy_c, dx_c (signed centre shift, compressed - uncompressed),
dlog_h, dlog_w, iou_cu (IoU compressed vs uncompressed box); iou / iou_none / dIoU against the GT; fate; on_D (IoU >
0.5 with a distractor box); on_kept (share of the cells under the compressed box holding a kept token); snap_y /
snap_x (mean over the two edges of [distance to the nearest alive row/column] - [distance to the nearest dead one];
negative = edge on a surviving row/column); snap_y0 / snap_x0 = the same for the UNCOMPRESSED box against the same
kept set (control: how much snapping a box that never saw the compression shows by chance).
Outputs: <out>/role_features_<model>.csv and <out>/role_anatomy_<model>.md.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from analysis.aggregate import bootstrap_ci, load_preds
from analysis.token_anatomy import box_cells, fate, stratified_auc, token_grid
from analysis.token_roles import (ROLE_NAMES, TILE_SIDE, gt_cells, mosaic_seq_index, n_tiled_tokens, role_features,
                                  role_features_tiled, role_map, role_map_tiled, tile_grid)
from eval.metrics.iou import iou as box_iou
from eval.schema import load_samples

EXCL = ("late", "hyb-")                       # layer-wrapped / hybrid tags: kept out of every pooled statistic
AUC_FEATS = ["recall_g_edge", "recall_g_core", "recall_d", "recall_r1", "recall_a_row", "recall_a_col",
             "recall_b_img", "recall_bg", "rows_del_before"]
TH_FEATS = ["th_recall_g_all", "th_recall_bg", "th_kept_frac"]      # InternVL thumbnail (tiled models only)
OUTCOMES = ["dy_c", "|dy_c|", "|dx_c|", "on_kept", "on_D", "snap_y", "snap_x"]
CONTENT = ["gt_cover", "img_cover", "gt_proto_kept", "dis_proto_kept", "dis_gap", "gt_self_sim"]
GEOM = ["dy_c", "dx_c", "dlog_h", "dlog_w", "iou_cu", "on_D", "on_kept", "snap_y", "snap_x", "snap_y0", "snap_x0"]


# ----------------------------------------------------------------------------- small numpy helpers

def arr(fs, k: str) -> np.ndarray:
    if k.startswith("|"):
        return np.abs(arr(fs, k.strip("|")))
    return np.array([x.get(k, np.nan) for x in fs], dtype=float)


def nmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(x, y) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def terciles(x: np.ndarray) -> np.ndarray:
    return np.digitize(x, np.quantile(x, [1 / 3, 2 / 3]))


def lab(k: str) -> str:
    """markdown-safe column label (|x| -> abs_x)."""
    return "abs_" + k.strip("|") if k.startswith("|") else k


def f2(v) -> str:
    return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


# ----------------------------------------------------------------------------- per-row geometry

def _cells(box, W, H, gh, gw):
    r1, r2, c1, c2 = box_cells(box, W, H, gh, gw)
    r1, c1 = min(r1, gh - 1), min(c1, gw - 1)
    return r1, max(r1, min(r2, gh - 1)), c1, max(c1, min(c2, gw - 1))


def _snap(edges, alive: np.ndarray) -> float:
    """mean over edge indices of [dist to nearest alive line] - [dist to nearest dead line]; nan if all alive/dead."""
    ia, idd = np.flatnonzero(alive), np.flatnonzero(~alive)
    if len(ia) == 0 or len(idd) == 0:
        return float("nan")
    return float(np.mean([np.abs(ia - e).min() - np.abs(idd - e).min() for e in edges]))


def _box(p) -> Optional[List[float]]:
    if p.get("error") or not p.get("format_ok", True) or not p.get("boxes"):
        return None
    return list(p["boxes"][0])


def geometry(bc, bu, K: np.ndarray, s, gh: int, gw: int) -> Dict[str, float]:
    """bc / bu = compressed / uncompressed first box (or None); K = (gh, gw) kept mask."""
    g = {k: float("nan") for k in GEOM}
    W, H = s.widths[0], s.heights[0]
    cw, ch = W / gw, H / gh
    rows_alive, cols_alive = K.any(1), K.any(0)
    if bu is not None:
        r1, r2, c1, c2 = _cells(bu, W, H, gh, gw)
        g["snap_y0"], g["snap_x0"] = _snap((r1, r2), rows_alive), _snap((c1, c2), cols_alive)
    if bc is None:
        return g
    r1, r2, c1, c2 = _cells(bc, W, H, gh, gw)
    g["on_kept"] = float(K[r1:r2 + 1, c1:c2 + 1].mean())
    g["snap_y"], g["snap_x"] = _snap((r1, r2), rows_alive), _snap((c1, c2), cols_alive)
    g["on_D"] = float(any(box_iou(bc, d) > 0.5 for d in (s.distractor_boxes or [])))
    if bu is not None:
        g["dx_c"] = ((bc[0] + bc[2]) - (bu[0] + bu[2])) / 2 / cw
        g["dy_c"] = ((bc[1] + bc[3]) - (bu[1] + bu[3])) / 2 / ch
        hc, hu, wc, wu = bc[3] - bc[1], bu[3] - bu[1], bc[2] - bc[0], bu[2] - bu[0]
        g["dlog_h"] = math.log(hc / hu) if hc > 0 and hu > 0 else float("nan")
        g["dlog_w"] = math.log(wc / wu) if wc > 0 and wu > 0 else float("nan")
        g["iou_cu"] = box_iou(bc, bu)
    return g


# ----------------------------------------------------------------------------- feature table

def is_tiled(model: str) -> bool:
    return model.startswith("internvl")


def tiled_features(p, s, layout):
    """InternVL row: (role features, mosaic kept mask, mosaic gh, gw), or None when the stored token count / grids
    disagree with the re-derived tile layout (cols, rows, thumbnail)."""
    tc, tr, th = layout
    n = n_tiled_tokens(tc, tr, th)
    kept = p["kept_indices"]
    vg = p.get("visual_grids")
    if vg and (len(vg) != 1 or [int(v) for v in vg[0]] != [tc * tr + int(th), TILE_SIDE, TILE_SIDE]):
        return None
    if p.get("n_visual_tokens_full") != n or max(kept) >= n:
        return None
    gh, gw = tr * TILE_SIDE, tc * TILE_SIDE
    R, part = role_map_tiled(s, tc, tr, th)
    f = role_features_tiled(kept, R, part, tc, tr, gt_rc=gt_cells(s, gh, gw))
    f.update(tile_cols=float(tc), tile_rows=float(tr), thumbnail=float(th))
    K = np.zeros(n, dtype=bool); K[np.asarray(kept, dtype=int)] = True
    return f, K[mosaic_seq_index(tc, tr)], gh, gw


def build_rows(S, P, model: str, tags=None):
    base_p = {b: p for b, p in P["none"][1.0].items() if b in S}
    base = {b: fate(p, S[b]) for b, p in base_p.items()}
    grids, rows, skipped = {}, [], defaultdict(int)
    tiled = is_tiled(model)
    for tag in sorted(P):
        if tag == "none" or (tags and tag not in tags):
            continue
        for r, preds in sorted(P[tag].items()):
            for b, p in preds.items():
                if b not in base or p.get("error") or not p.get("kept_indices"):
                    continue
                s = S[b]
                if tiled:
                    if b not in grids:
                        grids[b] = tile_grid(s.widths[0], s.heights[0])
                    res = tiled_features(p, s, grids[b])
                    if res is None:
                        skipped[tag] += 1
                        continue
                    f, Km, gh, gw = res
                    add_row(rows, f, Km, p, base_p[b], base[b], s, b, tag, r, gh, gw)
                    continue
                if p.get("visual_grids"):
                    gh, gw = (int(v) for v in p["visual_grids"][0][1:])
                else:
                    if b not in grids:
                        try:
                            grids[b] = token_grid(s, model)
                        except KeyError:              # no grid rule for this model (e.g. InternVL tiles)
                            grids[b] = None
                    if grids[b] is None:
                        skipped[tag] += 1
                        continue
                    gh, gw = grids[b]
                kept = p["kept_indices"]
                if p.get("n_visual_tokens_full") != gh * gw or max(kept) >= gh * gw:
                    skipped[tag] += 1
                    continue
                R = role_map(s, gh, gw)
                f = role_features(kept, R, gt_rc=gt_cells(s, gh, gw))
                K = np.zeros(gh * gw, dtype=bool); K[np.asarray(kept, dtype=int)] = True
                add_row(rows, f, K.reshape(gh, gw), p, base_p[b], base[b], s, b, tag, r, gh, gw)
    return base, rows, skipped


def add_row(rows, f, K, p, p_base, base_fate, s, b, tag, r, gh, gw) -> None:
    """budget shares, group / fate and geometry for one (sample, cell); K = (gh, gw) kept mask of the grid the role
    recalls were computed on (the mosaic grid for InternVL)."""
    f["gt_frac"] = (f["n_g_edge"] + f["n_g_core"]) / f["n_full"]
    for name in ROLE_NAMES:
        rc = f[f"recall_{name}"]
        f[f"share_{name}"] = (0.0 if np.isnan(rc) else rc * f[f"n_{name}"]) / max(1.0, f["n_kept"])
    fa, iou_c = fate(p, s)
    bf, iou_b = base_fate
    grp = "hard" if bf != "right" else ("kept" if fa == "right" else "broken")
    f.update(geometry(_box(p), _box(p_base), K, s, gh, gw))
    f.update(bench_id=b, tag=tag, ratio=r, policy="gather" if p.get("keep_position_ids") else "reindex",
             group=grp, fate=fa, iou=iou_c, iou_none=iou_b, dIoU=iou_c - iou_b,
             size_bin=s.size_bin or "", bbox_ratio=s.bbox_ratio if s.bbox_ratio is not None else np.nan)
    rows.append(f)


def join_content(rows, path) -> None:
    """content-level features (mech/token_content.py), joined per (bench_id, tag, round(ratio, 5))."""
    C = {}
    with open(path, encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            C[(rec["bench_id"], rec["tag"], round(float(rec["ratio"]), 5))] = rec
    for f in rows:
        rec = C.get((f["bench_id"], f["tag"], round(f["ratio"], 5)))
        for k in CONTENT:
            f[k] = float(rec[k]) if rec and rec.get(k) not in (None, "", "nan") else np.nan


# ----------------------------------------------------------------------------- report sections

def sec1(cells, min_broken, feats, cell_feats=None):
    """cell_feats: columns of the per-cell table (default AUC_FEATS); feats: AUC columns of the pooled table."""
    cell_feats = AUC_FEATS if cell_feats is None else cell_feats
    L = ["## 1. Per cell: role recall, kept vs broken (base-right samples)", "",
         "Entries: mean over KEPT / mean over BROKEN (size-stratified AUC; < 0.5 = broken samples have lower values).",
         "", "| cell | policy | n | broken | " + " | ".join(cell_feats) + " |", "|---|---|---|---|" + "---|" * len(cell_feats)]
    passed = []
    for (tag, r), fs in sorted(cells.items(), key=lambda t: (t[0][0], -t[0][1])):
        fs = [x for x in fs if x["group"] != "hard"]
        br = np.array([x["group"] == "broken" for x in fs])
        if br.sum() < min_broken or (~br).sum() < min_broken:
            continue
        strata = terciles(arr(fs, "gt_frac"))
        cell = [f"{tag} {r:.3g}", fs[0]["policy"], str(len(fs)), f"{br.mean():.2f}"]
        for k in cell_feats:
            x = arr(fs, k)
            cell.append(f"{f2(nmean(x[~br]))} / {f2(nmean(x[br]))} ({f2(stratified_auc(x, br, strata))})")
        L.append("| " + " | ".join(cell) + " |")
        passed.append((tag, r, fs[0]["policy"], br, fs))
    L.append("")
    pool = defaultdict(list)
    for (tag, r, pol, br, fs) in passed:
        if not tag.startswith(EXCL):
            pool[(pol, r)].append((br, fs))
    L += ["Pooled over methods by policy x ratio (strata = cell x GT-size tercile, so methods are never compared with "
          "each other; cells passing the min-broken filter, late*/hyb-* excluded).  Outcome columns: mean KEPT / "
          "mean BROKEN.", "",
          "| policy | ratio | cells | n | broken | " + " | ".join(feats) + " | " + " | ".join(map(lab, OUTCOMES)) + " |",
          "|---|---|---|---|---|" + "---|" * (len(feats) + len(OUTCOMES))]
    for (pol, r), items in sorted(pool.items(), key=lambda t: (t[0][0], -t[0][1])):
        fs = [x for _, f in items for x in f]
        br = np.concatenate([b for b, _ in items])
        strata = np.concatenate([i * 3 + terciles(arr(f, "gt_frac")) for i, (_, f) in enumerate(items)])
        vals = [f2(stratified_auc(arr(fs, k), br, strata)) for k in feats]
        outs = []
        for k in OUTCOMES:
            x = arr(fs, k)
            outs.append(f"{f2(nmean(x[~br]))} / {f2(nmean(x[br]))}")
        L.append(f"| {pol} | {r:.3g} | {len(items)} | {len(fs)} | {br.mean():.2f} | " + " | ".join(vals + outs) + " |")
    L.append("")
    return L


def paired_values(rows):
    """-> {(contrast, policy): (values, bench_ids, n_ab, n_ba)} for the same-sample same-ratio method pairs."""
    grp = defaultdict(list)
    for f in rows:
        if f["group"] != "hard" and not f["tag"].startswith(EXCL):
            grp[(f["bench_id"], f["ratio"], f["policy"])].append(f)
    out = defaultdict(lambda: ([], []))
    for (b, r, pol), fs in grp.items():
        if len(fs) < 2:
            continue
        Rm = np.array([[x[f"recall_{n}"] for n in ROLE_NAMES] for x in fs], dtype=float)
        D = Rm[:, None, :] - Rm[None, :, :]                       # recall(a) - recall(b)
        close = np.abs(D) < 0.10
        close |= np.isnan(D)                                      # nan role: ignored
        brk = np.array([x["group"] == "broken" for x in fs])
        e = (brk[:, None] & ~brk[None, :]).astype(float) - (brk[None, :] & ~brk[:, None]).astype(float)
        offdiag = ~np.eye(len(fs), dtype=bool)
        for xi, name in enumerate(ROLE_NAMES):
            others = np.delete(close, xi, axis=2).all(2)
            cond = (D[:, :, xi] <= -0.25) & others & offdiag
            if cond.any():
                v, g = out[(name, pol)]
                v.extend(e[cond].tolist()); g.extend([b] * int(cond.sum()))
        rdb = np.array([x["rows_del_before"] for x in fs], dtype=float)
        cond = (rdb[:, None] - rdb[None, :] >= 2) & close.all(2) & offdiag
        if cond.any():
            v, g = out[("rows_del_before", pol)]
            v.extend(e[cond].tolist()); g.extend([b] * int(cond.sum()))
    return out


def sec2(rows):
    L = ["## 2. Same-sample, same-ratio paired comparison of methods", "",
         "Pairs (a, b) of methods on the same base-right sample, ratio and policy where a keeps >= 0.25 less of role X "
         "and every other role's recall differs by < 0.10 (nan roles ignored); for rows_del_before: a has >= 2 more "
         "dead rows above the target, all role recalls within 0.10.  excess = P(a broken & b kept) - P(b broken & a "
         "kept) (> 0: losing more of X breaks more often); 95% CI = bootstrap over samples (1000, seed 0).  "
         "late*/hyb-* excluded.", "",
         "| contrast | policy | pairs | samples | P(a brk, b ok) | P(b brk, a ok) | excess | 95% CI |",
         "|---|---|---|---|---|---|---|---|"]
    pv = paired_values(rows)
    for name in list(ROLE_NAMES) + ["rows_del_before"]:
        for pol in ("gather", "reindex"):
            if (name, pol) not in pv:
                L.append(f"| {name} | {pol} | 0 | 0 | — | — | — | — |")
                continue
            v, g = pv[(name, pol)]
            v = np.array(v)
            lo, hi = bootstrap_ci(v, g, n_boot=1000, seed=0)
            L.append(f"| {name} | {pol} | {len(v)} | {len(set(g))} | {(v > 0).mean():.3f} | {(v < 0).mean():.3f} | "
                     f"{v.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    L.append("")
    return L


CORE_BINS = [1e-9, 0.25, 0.5, 0.75]
CORE_NAMES = ["0", "(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1]", "no core"]     # no core: box <= 2 rows or cols


def sec3(rows):
    L = ["## 3. Marginal effects at fixed target retention", "",
         "Base-right samples, all non-late/hyb cells and ratios pooled; recall_g_core binned, then broken rate by "
         "terciles of the feature WITHIN the (policy, core bin) subset ('no core' = GT box spanning <= 2 token rows or columns, so every GT token is an edge token) (edges q1/q2 shown; x <= q1 -> T1, "
         "q1 < x <= q2 -> T2, x > q2 -> T3; ties can empty a tercile).  n in brackets, — when n < 10.", ""]
    fs_all = [f for f in rows if f["group"] != "hard" and not f["tag"].startswith(EXCL)]
    core = arr(fs_all, "recall_g_core")
    cbin = np.where(np.isnan(core), len(CORE_NAMES) - 1, np.digitize(np.nan_to_num(core), CORE_BINS, right=True))
    br_all = np.array([f["group"] == "broken" for f in fs_all])
    pol_all = np.array([f["policy"] for f in fs_all])
    for feat in ["recall_g_edge", "recall_a_row", "recall_d", "recall_r1"]:
        x_all = arr(fs_all, feat)
        L += [f"### {feat}", "", "| policy | recall_g_core | n | q1 / q2 | T1 (low) | T2 | T3 (high) |",
              "|---|---|---|---|---|---|---|"]
        for pol in ("gather", "reindex"):
            for i, nm in enumerate(CORE_NAMES):
                m = (pol_all == pol) & (cbin == i) & np.isfinite(x_all)
                if m.sum() == 0:
                    continue
                x, br = x_all[m], br_all[m]
                q1, q2 = np.quantile(x, [1 / 3, 2 / 3])
                t = np.digitize(x, [q1, q2], right=True)
                cells = []
                for k in range(3):
                    mk = t == k
                    cells.append(f"{br[mk].mean():.2f} [{int(mk.sum())}]" if mk.sum() >= 10 else f"— [{int(mk.sum())}]")
                L.append(f"| {pol} | {nm} | {int(m.sum())} | {q1:.2f} / {q2:.2f} | " + " | ".join(cells) + " |")
        L.append("")
    return L


def sec4(rows, min_n):
    cols = [f"recall_{n}" for n in ROLE_NAMES] + ["rows_del_before", "dy_c", "|dx_c|", "on_kept", "on_D", "snap_y"]
    L = ["## 4. Failure type x role matrix (broken samples; late*/hyb-* excluded)", "",
         f"Mean per broken sample; groups with n < {min_n} omitted.", "",
         "| policy | fate | n | " + " | ".join(map(lab, cols)) + " |", "|---|---|---|" + "---|" * len(cols)]
    by = defaultdict(list)
    for f in rows:
        if f["group"] == "broken" and not f["tag"].startswith(EXCL):
            by[(f["policy"], f["fate"])].append(f)
    for (pol, fa), fs in sorted(by.items()):
        if len(fs) < min_n:
            continue
        L.append(f"| {pol} | {fa} | {len(fs)} | " + " | ".join(f2(nmean(arr(fs, k))) for k in cols) + " |")
    L.append("")
    return L


def sec5(rows):
    L = ["## 5. Shift prediction from deleted rows above the target", "",
         "Under re-indexing, tokens deleted before the target in raster order lower its position ids, i.e. the "
         "target looks HIGHER in the image -> predicted direction dy_c < 0 (box moves up; expected Spearman < 0).  "
         "Gather keeps the original position ids and is the control (expected ~0).  'majority' = sign of the median "
         "dy_c over rows with |dy_c| >= 0.5 cell in that row of the table; 'agree' = share of those rows whose sign "
         "equals the majority, split by rows_del_before > 0 / = 0.  late*/hyb-* excluded.", "",
         "| policy | ratio | group | n | rho(rows_del_before, dy_c) | rho(n_del_before, dy_c) | median dy_c | "
         "majority | agree, rdb>0 [n] | agree, rdb=0 [n] |", "|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for f in rows:
        if f["group"] in ("broken", "kept") and not f["tag"].startswith(EXCL) and np.isfinite(f["dy_c"]):
            by[(f["policy"], f["ratio"], f["group"])].append(f)
    for (pol, r, g), fs in sorted(by.items(), key=lambda t: (t[0][0] != "reindex", t[0][0], -t[0][1], t[0][2])):
        dy, rdb, ndb = arr(fs, "dy_c"), arr(fs, "rows_del_before"), arr(fs, "n_del_before")
        big = np.abs(dy) >= 0.5
        maj = float(np.sign(np.median(dy[big]))) if big.any() else 0.0
        cells = []
        for m in (big & (rdb > 0), big & (rdb == 0)):
            cells.append(f"{(np.sign(dy[m]) == maj).mean():.2f} [{int(m.sum())}]" if m.sum() and maj else f"— [{int(m.sum())}]")
        L.append(f"| {pol} | {r:.3g} | {g} | {len(fs)} | {f2(spearman(rdb, dy))} | {f2(spearman(ndb, dy))} | "
                 f"{np.median(dy):+.2f} | {'up (-)' if maj < 0 else ('down (+)' if maj > 0 else '—')} | "
                 + " | ".join(cells) + " |")
    L.append("")
    return L


def sec6(cells):
    rc = [f"recall_{n}" for n in ROLE_NAMES]
    sh = [f"share_{n}" for n in ROLE_NAMES]
    L = ["## 6. Method level (all single-box samples of the cell)", "",
         "| policy | ratio | cell | n | Acc@0.5 | broken | " + " | ".join(rc) + " | on_kept | snap_y | snap_y0 |",
         "|---|---|---|---|---|---|" + "---|" * (len(rc) + 3)]
    lvl = []
    for (tag, r), fs in cells.items():
        ok = [x for x in fs if x["group"] != "hard"]
        acc = float(np.mean(arr(fs, "iou") >= 0.5))
        brk = float(np.mean([x["group"] == "broken" for x in ok])) if ok else float("nan")
        lvl.append(dict(policy=fs[0]["policy"], ratio=r, tag=tag, n=len(fs), acc=acc, broken=brk,
                        **{k: nmean(arr(fs, k)) for k in rc + sh + ["on_kept", "snap_y", "snap_y0"]}))
    lvl.sort(key=lambda t: (t["policy"], -t["ratio"], -t["acc"]))
    for t in lvl:
        L.append(f"| {t['policy']} | {t['ratio']:.3g} | {t['tag']} | {t['n']} | {t['acc']:.3f} | {f2(t['broken'])} | "
                 + " | ".join(f2(t[k]) for k in rc + ["on_kept", "snap_y", "snap_y0"]) + " |")
    L += ["", "Share of the kept budget spent per role (|K & role| / |K|):", "",
          "| policy | ratio | cell | " + " | ".join(sh) + " |", "|---|---|---|" + "---|" * len(sh)]
    for t in lvl:
        L.append(f"| {t['policy']} | {t['ratio']:.3g} | {t['tag']} | " + " | ".join(f"{t[k]:.3f}" for k in sh) + " |")
    L += ["", "Spearman across methods (same policy and ratio, >= 5 methods, late*/hyb-* excluded) between Acc@0.5 and "
          "each role's budget share:", "",
          "| policy | ratio | methods | " + " | ".join(sh) + " |", "|---|---|---|" + "---|" * len(sh)]
    for pol in ("gather", "reindex"):
        for r in sorted({t["ratio"] for t in lvl}, reverse=True):
            g = [t for t in lvl if t["policy"] == pol and t["ratio"] == r and not t["tag"].startswith(EXCL)]
            if len(g) >= 5:
                a = [t["acc"] for t in g]
                L.append(f"| {pol} | {r:.3g} | {len(g)} | " + " | ".join(f2(spearman(a, [t[k] for t in g])) for k in sh) + " |")
    L.append("")
    return L


def sec6_snap(rows):
    L = ["Edge snapping: share of rows with snap_y < 0 (edge on a surviving row) for the compressed box vs the "
         "uncompressed box against the same kept set (snap_y0, chance level); same for x.  late*/hyb-* excluded.", "",
         "| policy | ratio | group | n | P(snap_y<0) | P(snap_y0<0) | mean snap_y | mean snap_y0 | P(snap_x<0) | P(snap_x0<0) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for f in rows:
        if f["group"] in ("broken", "kept") and not f["tag"].startswith(EXCL):
            by[(f["policy"], f["ratio"], f["group"])].append(f)
    for (pol, r, g), fs in sorted(by.items(), key=lambda t: (t[0][0], -t[0][1], t[0][2])):
        sy, sy0, sx, sx0 = (arr(fs, k) for k in ("snap_y", "snap_y0", "snap_x", "snap_x0"))
        m = np.isfinite(sy) & np.isfinite(sy0)
        mx = np.isfinite(sx) & np.isfinite(sx0)
        if not m.any():
            continue
        L.append(f"| {pol} | {r:.3g} | {g} | {int(m.sum())} | {(sy[m] < 0).mean():.2f} | {(sy0[m] < 0).mean():.2f} | "
                 f"{sy[m].mean():+.2f} | {sy0[m].mean():+.2f} | "
                 f"{f2((sx[mx] < 0).mean() if mx.any() else float('nan'))} | "
                 f"{f2((sx0[mx] < 0).mean() if mx.any() else float('nan'))} |")
    L.append("")
    return L


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tags", nargs="*", default=None, help="default: every cell with kept_indices")
    ap.add_argument("--min-broken", type=int, default=15)
    ap.add_argument("--content", default=None, help="token_content_<model>.csv from mech/token_content.py (GPU)")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = {s.bench_id: s for s in load_samples(a.split)
         if not s.is_no_target and len(s.answers) == 1 and len(s.image_paths) == 1}
    P = load_preds(Path(a.preds), a.model)
    if "none" not in P or 1.0 not in P["none"]:
        print("baseline (tag none, ratio 1.0) missing"); return 1
    base, rows, skipped = build_rows(S, P, a.model, a.tags)
    if not rows:
        print("no cells with kept_indices"); return 1
    tiled = is_tiled(a.model)
    feats = list(AUC_FEATS) + (TH_FEATS if tiled else [])
    if a.content:
        join_content(rows, a.content)
        feats += CONTENT
    keys = list(dict.fromkeys(k for f in rows for k in f))
    with open(out / f"role_features_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)

    cells = defaultdict(list)
    for f in rows:
        cells[(f["tag"], f["ratio"])].append(f)
    L = [f"# Role-level failure anatomy -- {a.model}", "",
         f"{len(base)} single-box samples; {sum(v[0] == 'right' for v in base.values())} right without compression; "
         f"{len(cells)} compressed cells, {len(rows)} (sample, cell) rows.  "
         f"Rows skipped for a grid mismatch / unknown grid: {dict(skipped) or 'none'}.", "",
         "Roles (analysis/token_roles.py, priority order): " + ", ".join(ROLE_NAMES[1:]) + ", bg.  Geometry is "
         "relative to the uncompressed prediction, in token cells; dy_c > 0 = box moved down.  Cells with fewer than "
         f"{a.min_broken} broken or kept samples are skipped in the per-cell AUC table.", ""]
    if tiled:
        L += ["Tiled input (InternVL): tile grid re-derived per sample (token_roles.tile_grid, <= 12 tiles + "
              "thumbnail).  Roles, recalls, budget shares, gt_frac, rows_del_before and all geometry are on the MOSAIC "
              "grid ((tile_rows*16) x (tile_cols*16) cells over the resized image; 'token cell' = one mosaic cell); "
              "n_del_* follow the actual token order [tile_1 ... tile_k, thumbnail] (1-D RoPE, so a re-index shift "
              "is a sequence shift, not a 2-D one).  th_recall_g_all / th_recall_bg / th_kept_frac = the thumbnail's "
              "GT recall, bg recall and kept fraction (16 x 16 grid over the whole image).", ""]
    L += sec1(cells, a.min_broken, feats, AUC_FEATS + TH_FEATS if tiled else None)
    L += sec2(rows)
    L += sec3(rows)
    L += sec4(rows, a.min_broken)
    L += sec5(rows)
    L += sec6(cells)
    L += sec6_snap(rows)
    path = out / f"role_anatomy_{a.model}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:15]))
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
