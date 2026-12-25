"""Tuning split for our method (2026-11-01): FRAME's few options (layer, frame share, query rows, smoothing) are chosen on
samples that the reported dev numbers never see.  Draws n samples with >= 1 target from v2_test (seed 0) ->
data/v2_tune.jsonl; the other v2_test rows -> data/v2_test_rest.jsonl (kept untouched for a final held-out check).

python -m scripts.make_tune_split --test $E/data/v2_test.jsonl --out-dir $E/data [--n 600] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.test, encoding="utf-8") if l.strip()]
    pool = sorted((r for r in rows if int(r.get("n_targets") or 0) >= 1), key=lambda r: r["bench_id"])
    pick = set(r["bench_id"] for r in random.Random(a.seed).sample(pool, a.n))
    out = Path(a.out_dir)
    for name, keep in (("v2_tune.jsonl", True), ("v2_test_rest.jsonl", False)):
        with open(out / name, "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                if (r["bench_id"] in pick) == keep:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tune = [r for r in rows if r["bench_id"] in pick]
    print(f"v2_test {len(rows)} rows, {len(pool)} with a target -> tune {len(tune)}, rest {len(rows) - len(tune)}")
    print("tune by dataset:", Counter(r["dataset"] for r in tune).most_common())
    print("tune by n_targets:", sorted(Counter(int(r["n_targets"]) for r in tune).items()))


if __name__ == "__main__":
    main()
