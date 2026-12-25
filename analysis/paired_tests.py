"""Paired comparisons of two (method tag, ratio) cells on the same samples.

python -m analysis.paired_tests --preds preds/v2 --split data/v2_dev.jsonl --model qwen2.5-vl-7b \
    --pair resize@0.333333 vispruner_kpid@0.333333 --pair resize@0.333333 vispruner_kpid@0.0555556 [--md out.md]

Per pair: n common boxed samples, mean IoU of each, Δ mIoU with a 95% CI from a bootstrap that resamples IMAGES
(samples sharing an image move together), Δ Acc@0.5, and an exact two-sided sign test on per-sample IoU differences.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.aggregate import per_sample_iou
from eval.schema import load_samples, read_jsonl


def _cell(preds: Path, model: str, spec: str):
    tag, r = spec.rsplit("@", 1)
    d = preds / model / tag
    f = next((p for p in d.glob("retain*.jsonl") if abs(float(p.stem[6:]) - float(r)) < 1e-4), None)
    if f is None:
        raise SystemExit(f"missing cell {spec} under {d}")
    return {p["bench_id"]: p for p in read_jsonl(f)}


def image_bootstrap(d: np.ndarray, groups, n_boot: int = 2000, seed: int = 0):
    gid = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    g = np.array([gid[x] for x in groups])
    sums = np.bincount(g, weights=d, minlength=len(gid)); cnts = np.bincount(g, minlength=len(gid)).astype(float)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(gid), len(gid))
        bs.append(sums[pick].sum() / max(1.0, cnts[pick].sum()))
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def sign_test(d: np.ndarray) -> float:
    pos, neg = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    n, k = pos + neg, min(pos, neg)
    if n == 0:
        return 1.0
    # two-sided exact binomial p, computed in log space for large n
    logp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logp)
    return float(min(1.0, 2 * math.exp(m) * sum(math.exp(x - m) for x in logp)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A", "B"))
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)
    samples = {s.bench_id: s for s in load_samples(a.split)}
    lines = [f"model {a.model}; split {Path(a.split).name}; Δ = A − B; CI resamples images", "",
             "| A | B | n | mIoU A | mIoU B | Δ mIoU [95% CI] | Δ Acc@0.5 | A better / worse | sign-test p |",
             "|---|---|---|---|---|---|---|---|---|"]
    for A, B in a.pair:
        pa, pb = _cell(Path(a.preds), a.model, A), _cell(Path(a.preds), a.model, B)
        ids = sorted(b for b in set(pa) & set(pb) if b in samples and not samples[b].is_no_target)
        ia = np.array([per_sample_iou(pa[b], samples[b])[0] for b in ids])
        ib = np.array([per_sample_iou(pb[b], samples[b])[0] for b in ids])
        d = ia - ib
        lo, hi = image_bootstrap(d, [samples[b].image_paths[0] for b in ids])
        dacc = float(((ia >= 0.5).astype(float) - (ib >= 0.5)).mean())
        lines.append(f"| {A} | {B} | {len(ids)} | {ia.mean():.3f} | {ib.mean():.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                     f"{dacc:+.3f} | {(d > 1e-9).sum()} / {(d < -1e-9).sum()} | {sign_test(d):.1e} |")
    out = "\n".join(lines)
    print(out)
    if a.md:
        Path(a.md).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
