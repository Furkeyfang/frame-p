"""Standard RefCOCO / RefCOCO+ / RefCOCOg evaluation file.

Concatenates already converted splits (data/convert_refcoco.py, lmms-lab parquet; one row per referring expression)
into one jsonl, shuffled with a fixed seed so that a partly finished run covers every split evenly.  Analysis
splits the predictions back by the `dataset` field.  Also prints how many rows are shared with the GRIP-v2 tune /
dev / held-out splits (tune was used to choose FRAME-P's configuration).

  python -m scripts.make_stdref --name test --splits refcoco/refcoco_testA refcoco/refcoco_testB \
      refcocoplus/refcocoplus_testA refcocoplus/refcocoplus_testB refcocog/refcocog_test
  -> data/stdref/stdref_test.jsonl
"""
import os
import argparse
import json
import random
from collections import Counter
from pathlib import Path

E = Path(os.environ.get("GRIP_ROOT", "."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", nargs="+", required=True, help="paths under data/ without .jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(E / "data"))
    a = ap.parse_args()
    data = Path(a.data)
    rows = []
    for s in a.splits:
        with open(data / f"{s}.jsonl") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    ids = [r["bench_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate bench_id across splits"
    random.Random(a.seed).shuffle(rows)
    out = data / "stdref" / f"stdref_{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".jsonl.part")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)
    print(f"[make_stdref] {out}: {len(rows)} rows")
    for k, v in sorted(Counter(r["dataset"] for r in rows).items()):
        print(f"  {k:24s} {v:6d}")
    mine = set(ids)
    for g in ("v2_tune", "v2_dev", "v2_test_rest"):
        with open(data / f"{g}.jsonl") as f:
            gid = [json.loads(line)["bench_id"] for line in f if line.strip()]
        shared = [i for i in gid if i in mine]
        by = Counter(i.rsplit("_", 2)[0] for i in shared)
        print(f"  shared with {g}: {len(shared)} of {len(gid)} GRIP rows ({dict(by)})")


if __name__ == "__main__":
    main()
