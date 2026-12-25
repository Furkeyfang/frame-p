"""Token-level failure analysis: which visual tokens did a method keep on the samples it got right versus the samples it
broke?  (The box-level counterpart is analysis/error_anatomy.py.)

python -m analysis.token_anatomy --preds preds/v2 --split data/v2_dev.jsonl --model qwen2.5-vl-7b --out reports/tokens

Population: single-image, single-box samples.  Every compressed cell (method tag x ratio) that stored kept_indices is
compared with the uncompressed run on the same samples:
    kept   = right (IoU >= 0.5) without and with compression
    broken = right without compression, wrong with it      (the errors compression causes)
    hard   = wrong already without compression
Token features of the kept set K, on the uncompressed LLM token grid (Qwen smart_resize, checked against
n_visual_tokens_full; rows with another grid are skipped), with G = tokens overlapping the GT box:
    gt_recall      |K & G| / |G|                       gt_kept   |K & G|
    gt_enrich      (|K & G| / |K|) / (|G| / N)          share of the budget spent on the target, relative to uniform
    ring_recall    kept share of the 1-token ring just outside G
    gt_rows / gt_cols   share of G's rows / columns with a kept target token
    gt_top / gt_bottom / gt_left / gt_right   a kept target token in G's first / last row / column
    dis_recall     kept share of same-class distractor tokens (samples with annotated distractors)
    dis_minus_gt   dis_recall - gt_recall
    img_rows / img_cols  share of the image's rows / columns holding any kept token
The target's size drives both retention and difficulty, so every comparison is also made within GT-size terciles:
size-stratified AUC of each feature for "broken vs kept" (0.5 = no information; >0.5 = higher value -> more often
broken), pair-weighted over the terciles.  No model of the error is assumed.
With --content (mech/token_content.py, GPU) the content-level features (how well the kept tokens represent the
target's embeddings, how target-like the kept distractor tokens are) enter the same tables.
Outputs: <out>/token_anatomy_<model>.md and token_features_<model>.csv (one row per sample x cell).
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from analysis.aggregate import load_preds
from eval.metrics.failure import classify
from eval.models.coords import smart_resize_qwen
from eval.schema import load_samples

FEATURES = ["gt_recall", "gt_kept", "gt_enrich", "ring_recall", "gt_rows", "gt_cols", "gt_top", "gt_bottom",
            "gt_left", "gt_right", "dis_recall", "dis_minus_gt", "img_rows", "img_cols"]
GRID = {"qwen2.5-vl-7b": (28, 256 * 28 * 28, 1280 * 28 * 28), "qwen2.5-vl-3b": (28, 256 * 28 * 28, 1280 * 28 * 28),
        "qwen3-vl-8b": (32, 256 * 32 * 32, 1280 * 32 * 32)}


def token_grid(s, model: str):
    """LLM token grid of the uncompressed input (rows saved in an earlier version carry no visual_grids).  Qwen3-VL: the
    adapter's qwen_vl_utils step resizes to multiples of 28 first, then the Qwen3 processor to multiples of 32."""
    f, lo, hi = GRID[model]
    if model.startswith("qwen3"):
        h, w = smart_resize_qwen(s.heights[0], s.widths[0], factor=28, min_pixels=lo, max_pixels=hi)
        h, w = smart_resize_qwen(h, w, factor=32, min_pixels=4 * 32 * 32, max_pixels=16384 * 32 * 32)
    else:
        h, w = smart_resize_qwen(s.heights[0], s.widths[0], factor=f, min_pixels=lo, max_pixels=hi)
    return h // f, w // f


def box_cells(box, W, H, gh, gw):
    """(r1, r2, c1, c2) inclusive token rows / columns a box (original pixels) overlaps."""
    cw, ch = W / gw, H / gh
    x1, y1, x2, y2 = box
    c1, c2 = int(max(0, x1) // cw), min(int(max(0, x2 - 1e-6) // cw), gw - 1)
    r1, r2 = int(max(0, y1) // ch), min(int(max(0, y2 - 1e-6) // ch), gh - 1)
    return r1, max(r1, r2), c1, max(c1, c2)


def features(kept: List[int], s, gh: int, gw: int) -> Dict[str, float]:
    N = gh * gw
    K = np.zeros((gh, gw), dtype=bool)
    K.flat[np.asarray(kept, dtype=int)] = True
    W, H = s.widths[0], s.heights[0]
    r1, r2, c1, c2 = box_cells(s.answers[0], W, H, gh, gw)
    G = np.zeros_like(K); G[r1:r2 + 1, c1:c2 + 1] = True
    ring = np.zeros_like(K); ring[max(0, r1 - 1):r2 + 2, max(0, c1 - 1):c2 + 2] = True; ring &= ~G
    kg = K & G
    f = {"n_gt": float(G.sum()), "gt_frac": G.sum() / N, "n_kept": float(K.sum()),
         "gt_recall": kg.sum() / G.sum(), "gt_kept": float(kg.sum()),
         "gt_enrich": (kg.sum() / max(1, K.sum())) / (G.sum() / N),
         "ring_recall": (K & ring).sum() / ring.sum() if ring.any() else np.nan,
         "gt_rows": kg[r1:r2 + 1].any(1).mean(), "gt_cols": kg[:, c1:c2 + 1].any(0).mean(),
         "gt_top": float(kg[r1].any()), "gt_bottom": float(kg[r2].any()),
         "gt_left": float(kg[:, c1].any()), "gt_right": float(kg[:, c2].any()),
         "img_rows": K.any(1).mean(), "img_cols": K.any(0).mean()}
    D = np.zeros_like(K)
    for d in s.distractor_boxes or []:
        a1, a2, b1, b2 = box_cells(d, W, H, gh, gw)
        D[a1:a2 + 1, b1:b2 + 1] = True
    D &= ~G
    f["dis_recall"] = (K & D).sum() / D.sum() if D.any() else np.nan
    f["dis_minus_gt"] = f["dis_recall"] - f["gt_recall"] if D.any() else np.nan
    return f


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(feature of a broken sample > feature of a kept sample), ties count 1/2 (Mann-Whitney)."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    sv = allv[order]                                       # average ranks over ties
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def stratified_auc(x: np.ndarray, broken: np.ndarray, strata: np.ndarray):
    num, den = 0.0, 0.0
    for k in np.unique(strata):
        m = (strata == k) & ~np.isnan(x)
        p, n = x[m & broken], x[m & ~broken]
        if len(p) and len(n):
            num += auc(p, n) * len(p) * len(n); den += len(p) * len(n)
    return num / den if den else np.nan


def fate(p, s):
    r = classify(p.get("boxes") or [], s.answers, s.distractor_boxes, p.get("box_image_idx"), s.answer_image_idx,
                 format_ok=p.get("format_ok", True) and not p.get("error"))
    c = r["cls"]
    return ("right" if c in ("success", "partial_precise") else c), (0.0 if np.isnan(r["iou"]) else r["iou"])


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
    base = {b: fate(p, S[b]) for b, p in P["none"][1.0].items() if b in S}
    grids = {b: token_grid(S[b], a.model) for b in base}
    rows, skipped = [], defaultdict(int)
    for tag in sorted(P):
        if tag == "none" or (a.tags and tag not in a.tags):
            continue
        for r, preds in sorted(P[tag].items()):
            for b, p in preds.items():
                if b not in base or p.get("error") or not p.get("kept_indices"):
                    continue
                gh, gw = tuple(p["visual_grids"][0][1:]) if p.get("visual_grids") else grids[b]
                if p.get("n_visual_tokens_full") != gh * gw or max(p["kept_indices"]) >= gh * gw:
                    skipped[tag] += 1
                    continue
                fa, iou_c = fate(p, S[b])
                bf = base[b][0]
                grp = "hard" if bf != "right" else ("kept" if fa == "right" else "broken")
                f = features(p["kept_indices"], S[b], gh, gw)
                f.update(bench_id=b, tag=tag, ratio=r, policy="gather" if p.get("keep_position_ids") else "reindex",
                         group=grp, fate=fa, iou=iou_c, iou_none=base[b][1], size_bin=S[b].size_bin or "")
                rows.append(f)
    feats = list(FEATURES)
    if a.content:                     # content-level features: joined per (sample, cell)
        C = {}
        with open(a.content, encoding="utf-8") as fh:
            for rec in csv.DictReader(fh):
                C[(rec["bench_id"], rec["tag"], round(float(rec["ratio"]), 5))] = rec
        ckeys = ["gt_cover", "img_cover", "gt_proto_kept", "dis_proto_kept", "dis_gap", "gt_self_sim"]
        for f in rows:
            rec = C.get((f["bench_id"], f["tag"], round(f["ratio"], 5)))
            for k in ckeys:
                f[k] = float(rec[k]) if rec and rec[k] not in ("", "nan") else np.nan
        feats += ckeys
    if not rows:
        print("no cells with kept_indices"); return 1
    keys = list(rows[0].keys())
    with open(out / f"token_features_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    L = [f"# Token-level failure anatomy -- {a.model}", "",
         f"{len(base)} single-box samples; {sum(v[0] == 'right' for v in base.values())} right without compression.  "
         f"Cells skipped for a grid mismatch: {dict(skipped) or 'none'}.", "",
         "AUC = size-stratified P(feature of a BROKEN sample > feature of a KEPT sample) within GT-size terciles; "
         "< 0.5: broken samples have LOWER values (e.g. fewer target tokens kept).  Means are over all base-right samples.",
         ""]
    cells = defaultdict(list)
    for f in rows:
        cells[(f["tag"], f["ratio"])].append(f)

    def arr(fs, k):
        return np.array([x[k] for x in fs], dtype=float)

    # 1. per cell: broken rate, mean features kept vs broken, stratified AUC
    show = ["gt_recall", "gt_enrich", "ring_recall", "gt_rows", "gt_top", "gt_bottom", "dis_minus_gt", "img_rows"]
    L += ["## 1. Per cell: kept vs broken (base-right samples)", "",
          "| cell | n | broken | gt_recall kept / broken (AUC) | gt_enrich | ring_recall | gt_rows | gt_top | gt_bottom | dis-gt | img_rows | P(right \\| no GT token kept) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = []
    for (tag, r), fs in sorted(cells.items(), key=lambda t: (t[0][0], -t[0][1])):
        fs = [x for x in fs if x["group"] != "hard"]
        br = np.array([x["group"] == "broken" for x in fs])
        if br.sum() < a.min_broken or (~br).sum() < a.min_broken:
            continue
        gf = arr(fs, "gt_frac")
        strata = np.digitize(gf, np.quantile(gf, [1 / 3, 2 / 3]))
        cell = [f"{tag} {r:.3g}", str(len(fs)), f"{br.mean():.2f}"]
        aucs = {}
        for k in show:
            x = arr(fs, k)
            aucs[k] = stratified_auc(x, br, strata)
            m0, m1 = np.nanmean(x[~br]), np.nanmean(x[br])
            cell.append(f"{m0:.2f} / {m1:.2f} ({aucs[k]:.2f})")
        z = arr(fs, "gt_kept") == 0
        cell.append(f"{np.mean(~br[z]):.2f} (n={int(z.sum())})" if z.sum() else "—")
        L.append("| " + " | ".join(cell) + " |")
        summary.append((tag, r, fs[0]["policy"], br, fs, aucs))
    L.append("")

    # 2. pooled by policy and ratio: which feature separates broken from kept, across all methods
    L += ["## 2. Pooled over methods, by position policy and ratio (stratified AUC, broken vs kept)", "",
          "| policy | ratio | cells | n | broken | " + " | ".join(feats) + " |", "|---|---|---|---|---|" + "---|" * len(feats)]
    pool = defaultdict(list)
    for (tag, r, pol, br, fs, _) in summary:
        if tag.startswith(("late", "hyb-")):
            continue
        pool[(pol, r)].append((tag, br, fs))
    for (pol, r), items in sorted(pool.items(), key=lambda t: (t[0][0], -t[0][1])):
        fs = [x for _, _, f in items for x in f]
        br = np.concatenate([b for _, b, _ in items])
        gf = arr(fs, "gt_frac")
        # strata = cell x size tercile, so methods are never compared with each other
        cell_id = np.concatenate([np.full(len(f), i) for i, (_, _, f) in enumerate(items)])
        terc = np.concatenate([np.digitize(arr(f, "gt_frac"), np.quantile(arr(f, "gt_frac"), [1 / 3, 2 / 3])) for _, _, f in items])
        strata = cell_id * 3 + terc
        vals = [f"{stratified_auc(arr(fs, k), br, strata):.2f}" for k in feats]
        L.append(f"| {pol} | {r:.3g} | {len(items)} | {len(fs)} | {br.mean():.2f} | " + " | ".join(vals) + " |")
    L.append("")

    # 3. broken rate as a function of target-token recall (binned), by policy
    bins = [0, 1e-9, 0.25, 0.5, 0.75, 1.0 + 1e-9]
    names = ["0", "(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1]"]
    L += ["## 3. Broken rate by share of target tokens kept (pooled methods; n in brackets)", "",
          "| policy | ratio | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for (pol, r), items in sorted(pool.items(), key=lambda t: (t[0][0], -t[0][1])):
        fs = [x for _, _, f in items for x in f]
        br = np.array([x["group"] == "broken" for x in fs])
        x = arr(fs, "gt_recall")
        idx = np.digitize(x, bins[1:-1], right=True)
        cells_txt = []
        for i in range(len(names)):
            m = idx == i
            cells_txt.append(f"{br[m].mean():.2f} [{int(m.sum())}]" if m.sum() >= 10 else f"— [{int(m.sum())}]")
        L.append(f"| {pol} | {r:.3g} | " + " | ".join(cells_txt) + " |")
    L.append("")

    # 4. fate of broken samples vs token features
    L += ["## 4. Broken samples by failure type: mean token features", "",
          "| policy | fate | n | gt_recall | gt_enrich | ring_recall | gt_rows | gt_top | gt_bottom | dis_minus_gt |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for f in rows:
        if f["group"] == "broken" and not f["tag"].startswith(("late", "hyb-")):
            by[(f["policy"], f["fate"])].append(f)
    for (pol, fa), fs in sorted(by.items()):
        if len(fs) < 20:
            continue
        L.append(f"| {pol} | {fa} | {len(fs)} | " + " | ".join(
            f"{np.nanmean(arr(fs, k)):.2f}" for k in ["gt_recall", "gt_enrich", "ring_recall", "gt_rows", "gt_top", "gt_bottom", "dis_minus_gt"]) + " |")
    L.append("")

    # 5. method level: where does each method spend its budget, and does that track its accuracy?
    L += ["## 5. Method level: budget on the target vs accuracy (all single-box samples of the cell)", "",
          "| policy | ratio | cell | Acc@0.5 | broken | gt_recall | gt_enrich | dis_minus_gt | img_rows |", "|---|---|---|---|---|---|---|---|---|"]
    lvl = []
    for (tag, r), fs in cells.items():
        if tag.startswith(("late", "hyb-")):
            continue
        ok = [x for x in fs if x["group"] != "hard"]
        acc = np.mean([x["iou"] >= 0.5 for x in fs])
        lvl.append((fs[0]["policy"], r, tag, acc, np.mean([x["group"] == "broken" for x in ok]) if ok else np.nan,
                    *[np.nanmean(arr(fs, k)) for k in ("gt_recall", "gt_enrich", "dis_minus_gt", "img_rows")]))
    for row in sorted(lvl, key=lambda t: (t[0], -t[1], -t[3])):
        L.append(f"| {row[0]} | {row[1]:.3g} | {row[2]} | " + " | ".join(f"{v:.3f}" for v in row[3:]) + " |")
    L.append("")
    L += ["Rank correlation across cells of the same policy and ratio between a cell's mean gt_enrich and its Acc@0.5:", ""]
    for pol in ("gather", "reindex"):
        for r in sorted({t[1] for t in lvl}, reverse=True):
            g = [t for t in lvl if t[0] == pol and t[1] == r]
            if len(g) >= 5:
                ra = np.argsort(np.argsort([t[3] for t in g])); rb = np.argsort(np.argsort([t[6] for t in g]))
                L.append(f"- {pol} {r:.3g}: Spearman {np.corrcoef(ra, rb)[0, 1]:+.2f} over {len(g)} methods")
    L.append("")
    (out / f"token_anatomy_{a.model}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:12]))
    print(f"-> {out / f'token_anatomy_{a.model}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
