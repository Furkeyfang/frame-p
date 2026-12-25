"""Natural stratified sampling.  No model-based filtering.

python -m data.sample --pool data/pool.jsonl --per-axis 1000 --seed 0 --out data/v2

pool.jsonl rows follow eval.schema.Sample with `axes`, `bbox_ratio`, `n_distractor`,
`expr_len`, `n_targets` filled by the dataset converters (data/convert_*.py).

For every axis A: cells = dataset x size_bin x distractor_bin x exprlen_bin (x n_targets for G1).
Draw uniformly from each cell (round-robin until the per-axis budget is met), de-duplicate
across axes, then split 30/70 dev/test stratified by (axis, size_bin).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from eval.schema import Sample, load_samples, write_jsonl
from eval.metrics.iou import size_bin


def distractor_bin(n) -> str:
    if n is None:
        return "na"
    return "0" if n == 0 else "1-2" if n <= 2 else "3-5" if n <= 5 else ">5"


def exprlen_bin(n) -> str:
    if n is None:
        return "na"
    return "<=4" if n <= 4 else "5-10" if n <= 10 else "11-20" if n <= 20 else ">20"


def targets_bin(n) -> str:
    return "0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3 else ">3"


def cell_key(s: Sample, axis: str) -> Tuple:
    sb = s.size_bin or (size_bin(s.bbox_ratio) if s.bbox_ratio is not None else "na")
    key = (s.dataset, sb, distractor_bin(s.n_distractor), exprlen_bin(s.expr_len))
    if axis == "G1":
        key = key + (targets_bin(s.n_targets if s.n_targets is not None else len(s.answers)),)
    return key


def sample_axis(pool: List[Sample], axis: str, budget: int, rng: np.random.Generator) -> List[Sample]:
    cells: Dict[Tuple, List[Sample]] = defaultdict(list)
    for s in pool:
        if axis in s.axes:
            cells[cell_key(s, axis)].append(s)
    for v in cells.values():
        rng.shuffle(v)
    chosen, keys = [], list(cells)
    while len(chosen) < budget and any(cells[k] for k in keys):
        for k in keys:
            if cells[k] and len(chosen) < budget:
                chosen.append(cells[k].pop())
    return chosen


def split_dev_test(samples: List[Sample], dev_frac: float, rng: np.random.Generator):
    strata: Dict[Tuple, List[Sample]] = defaultdict(list)
    for s in samples:
        strata[(s.axes[0] if s.axes else "", s.size_bin)].append(s)
    dev, test = [], []
    for v in strata.values():
        rng.shuffle(v)
        k = int(round(len(v) * dev_frac))
        dev += v[:k]; test += v[k:]
    return dev, test


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--per-axis", type=int, default=1000)
    ap.add_argument("--axes", nargs="*", default=["S1", "S2", "S3", "S4", "L1", "L2", "P1", "G1", "G2", "D1"])
    ap.add_argument("--dev-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    pool = load_samples(a.pool)
    for s in pool:
        if s.size_bin is None and s.bbox_ratio is not None:
            s.size_bin = size_bin(s.bbox_ratio)
    seen, chosen = set(), []
    for ax in a.axes:
        for s in sample_axis(pool, ax, a.per_axis, rng):
            if s.bench_id not in seen:
                seen.add(s.bench_id); chosen.append(s)
    dev, test = split_dev_test(chosen, a.dev_frac, rng)
    out = Path(a.out)
    write_jsonl(out.with_name(out.name + "_dev.jsonl"), (s.to_json() for s in dev))
    write_jsonl(out.with_name(out.name + "_test.jsonl"), (s.to_json() for s in test))
    stats = defaultdict(lambda: defaultdict(int))
    for s in chosen:
        for ax in s.axes:
            stats[ax][s.dataset] += 1
    (out.with_name(out.name + "_stats.json")).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[sample] {len(chosen)} samples -> dev {len(dev)} / test {len(test)}; stats in {out.name}_stats.json")


if __name__ == "__main__":
    main()
