"""Aggregate preds/*.jsonl into the result tables.

python -m analysis.aggregate --preds preds --split data/v2_dev.jsonl --model qwen2.5-vl-7b --out reports/qwen25_7b

Produces
  main.csv / main.md      per method_tag: Acc@0.5, Acc@0.75, mIoU per ratio (samples with >=1 GT box; no-target
                          samples only enter failure.csv and multibox.csv); AUC_abs; AUC_ret (baseline-correct);
                          collapse; mean latency; bootstrap 95% CI (resampled by image)
  axes.csv                per method_tag x axis x ratio: Acc@0.5, mIoU
  failure.csv             per method_tag x ratio: failure-class histogram
  multibox.csv            per method_tag x ratio: F1@0.5, N-acc, hallucinated-box rate (multi/no-target samples only)
  per_sample.csv          long table for mixed-effects regression (R / statsmodels):
                          bench_id, dataset, axes, size_bin, n_distractor, expr_len, method, kpid, ratio, iou, cls
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from eval.schema import Sample, load_samples, read_jsonl
from eval.metrics import (best_iou, acc_at, auc_log_ratio, retention, classify, histogram, CLASSES,
                          prf1, n_acc, hallucinated_box_rate, RATIOS)


def load_preds(preds_root: Path, model: str) -> Dict[str, Dict[float, Dict[str, dict]]]:
    """-> {method_tag: {retain: {bench_id: pred}}}"""
    out: Dict[str, Dict[float, Dict[str, dict]]] = defaultdict(dict)
    for f in sorted((preds_root / model).glob("*/retain*.jsonl")):
        tag = f.parent.name
        r = float(f.stem.replace("retain", ""))
        out[tag][r] = {p["bench_id"]: p for p in read_jsonl(f)}
    return out


def per_sample_iou(pred: dict, s: Sample) -> Tuple[float, dict]:
    boxes = pred.get("boxes") or []
    res = classify(boxes, s.answers, s.distractor_boxes, pred.get("box_image_idx"), s.answer_image_idx,
                   format_ok=pred.get("format_ok", True))
    return (0.0 if np.isnan(res["iou"]) else res["iou"]), res


def bootstrap_ci(values: np.ndarray, groups: List[str], n_boot: int = 1000, seed: int = 0) -> Tuple[float, float]:
    """95% CI of the mean, resampling images (groups) with replacement."""
    rng = np.random.default_rng(seed)
    gid = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    g = np.array([gid[x] for x in groups])
    sums = np.bincount(g, weights=values, minlength=len(gid))
    cnts = np.bincount(g, minlength=len(gid)).astype(float)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(gid), len(gid))
        means.append(sums[pick].sum() / max(1.0, cnts[pick].sum()))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(preds_root: Path, split: Path, model: str, out_dir: Path, ratios=RATIOS) -> None:
    samples = {s.bench_id: s for s in load_samples(split)}
    preds = load_preds(preds_root, model)
    if "none" not in preds or 1.0 not in preds["none"]:
        raise SystemExit("baseline missing: run --method none first")
    base = preds["none"][1.0]
    base_iou = {bid: per_sample_iou(p, samples[bid])[0] for bid, p in base.items() if bid in samples}
    out_dir.mkdir(parents=True, exist_ok=True)

    main_rows, axes_rows, fail_rows, mb_rows, long_rows = [], [], [], [], []
    for tag, by_r in sorted(preds.items()):
        per_r_iou: Dict[float, Dict[str, float]] = {}
        for r, pm in by_r.items():
            ious, cls_list, mb_recs, groups = {}, [], [], []
            for bid, p in pm.items():
                s = samples.get(bid)
                if s is None:
                    continue
                v, res = per_sample_iou(p, s)
                cls_list.append(res["cls"])
                if s.is_no_target or (s.n_targets or len(s.answers)) > 1:
                    mb_recs.append(prf1(p.get("boxes") or [], s.answers))
                if s.is_no_target:
                    continue          # no-target samples are scored by N-acc / hallucination only, not IoU
                ious[bid] = v
                groups.append(s.image_paths[0])
                long_rows.append(dict(bench_id=bid, dataset=s.dataset, axes="|".join(s.axes), size_bin=s.size_bin,
                                      n_distractor=s.n_distractor, expr_len=s.expr_len, method=tag.split("_kpid")[0],
                                      kpid=int("_kpid" in tag), ratio=r, iou=v, cls=res["cls"],
                                      base_iou=base_iou.get(bid)))
            per_r_iou[r] = ious
            vals = np.array(list(ious.values()))
            lo, hi = bootstrap_ci(vals, groups) if len(vals) else (np.nan, np.nan)
            n_err = sum(1 for p in pm.values() if p.get("error"))   # failed predictions (OOM etc.) score IoU 0
            main_rows.append(dict(method=tag, retain=r, n=len(vals), n_pred=len(pm), n_error=n_err, acc50=acc_at(vals, 0.5), acc75=acc_at(vals, 0.75),
                                  miou=float(vals.mean()) if len(vals) else np.nan, miou_lo=lo, miou_hi=hi,
                                  collapse=float(np.mean([c == "collapse" for c in cls_list])) if cls_list else np.nan,
                                  latency=float(np.nanmean([p.get("latency_s") or np.nan for p in pm.values()]))))
            fail_rows.append(dict(method=tag, retain=r, **histogram(cls_list)))
            if mb_recs:
                mb_rows.append(dict(method=tag, retain=r, n=len(mb_recs), f1=float(np.mean([m["f1"] for m in mb_recs])),
                                    n_acc=n_acc(mb_recs), halluc=hallucinated_box_rate(mb_recs)))
            # per-axis
            by_axis = defaultdict(list)
            for bid, v in ious.items():
                for a in samples[bid].axes or ["unlabelled"]:
                    by_axis[a].append(v)
            for a, vs in sorted(by_axis.items()):
                axes_rows.append(dict(method=tag, axis=a, retain=r, n=len(vs), acc50=acc_at(vs, 0.5), miou=float(np.mean(vs))))
        # AUCs over ratios (per sample, then mean)
        # AUC over every ratio actually present (< 1), only when all ratios of a method are COMPLETE
        # (same sample set), so a half-finished ratio never enters the integral.
        rs = sorted(r for r in per_r_iou if r < 1.0)
        sizes = {r: len(per_r_iou[r]) for r in rs}
        if tag != "none" and len(rs) >= 2 and len(set(sizes.values())) == 1:
            ratios = rs
            common = set.intersection(*(set(per_r_iou[r]) for r in rs))
            auc_abs = [auc_log_ratio({r: per_r_iou[r][b] for r in rs}, rs) for b in common]
            bc = [b for b in common if base_iou.get(b, 0) >= 0.5]
            auc_ret = [auc_log_ratio({r: retention(per_r_iou[r][b], base_iou[b]) for r in rs}, rs) for b in bc]
            main_rows.append(dict(method=tag, retain="AUC", n=len(common), acc50=np.nan, acc75=np.nan,
                                  miou=float(np.mean(auc_abs)), miou_lo=np.nan, miou_hi=np.nan,
                                  collapse=np.nan, latency=np.nan, auc_abs=float(np.mean(auc_abs)),
                                  auc_ret=float(np.mean(auc_ret)) if auc_ret else np.nan, n_baseline_correct=len(bc)))

    _write_csv(out_dir / "main.csv", main_rows)
    _write_csv(out_dir / "axes.csv", axes_rows)
    _write_csv(out_dir / "failure.csv", fail_rows)
    _write_csv(out_dir / "multibox.csv", mb_rows)
    _write_csv(out_dir / "per_sample.csv", long_rows)
    (out_dir / "main.md").write_text(_markdown(main_rows), encoding="utf-8")
    print(f"[aggregate] wrote {out_dir}")


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8"); return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def _markdown(rows: List[dict]) -> str:
    cols = ["method", "retain", "n", "acc50", "acc75", "miou", "miou_lo", "miou_hi", "collapse", "latency", "auc_abs", "auc_ret"]
    fmt = lambda v: (f"{v:.3f}" if isinstance(v, float) and not np.isnan(v) else ("" if isinstance(v, float) else str(v)))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c, np.nan)) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    aggregate(Path(a.preds), Path(a.split), a.model, Path(a.out))


if __name__ == "__main__":
    main()
