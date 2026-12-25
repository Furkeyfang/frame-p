"""Derived split files used by the analysis scripts, from the sampler's output (data/sample.py):

  v2_dev_singlebox.jsonl       the dev samples with exactly one ground-truth box, in file order (1,019 of 1,378);
                               the controlled keep sets and the origin attribution probe run on it
  v2_dev_singlebox_s300.jsonl  300 of them, drawn with numpy default_rng(seed).choice without replacement and kept in
                               file order; the band scan, the position probe and the LoRA test run on it
  v2_all.jsonl                 dev followed by test (4,597); read by the benchmark statistics

python -m scripts.make_dev_subsets --data $E/data [--n 300] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def write(path: Path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[make_dev_subsets] {len(rows)} -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with v2_dev.jsonl and v2_test.jsonl")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    data = Path(a.data)
    dev, test = read(data / "v2_dev.jsonl"), read(data / "v2_test.jsonl")
    single = [r for r in dev if len(r.get("answers") or []) == 1]
    write(data / "v2_dev_singlebox.jsonl", single)
    pick = sorted(np.random.default_rng(a.seed).choice(len(single), a.n, replace=False).tolist())
    write(data / f"v2_dev_singlebox_s{a.n}.jsonl", [single[i] for i in pick])
    write(data / "v2_all.jsonl", dev + test)


if __name__ == "__main__":
    main()
