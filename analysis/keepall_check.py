"""Official-alignment GPU check (M2 / M5): a keep-all given cell must reproduce the
uncompressed cell sample for sample (same raw_text).  Prints the share of identical outputs and the first mismatches.

    python -m analysis.keepall_check --none $E/preds/v3/qwen2.5-vl-7b/none/retain1.jsonl \
        --cell $E/preds/v3/qwen2.5-vl-7b/given-keepall_q25_50_kpid/retain1.jsonl
"""
from __future__ import annotations

import argparse
import json


def load(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            p = json.loads(ln)
            out[p["bench_id"]] = p
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--none", required=True)
    ap.add_argument("--cell", required=True)
    a = ap.parse_args(argv)
    base, cell = load(a.none), load(a.cell)
    ids = sorted(set(base) & set(cell))
    err = [b for b in ids if cell[b].get("error")]
    same = [b for b in ids if not cell[b].get("error") and cell[b]["raw_text"] == base[b]["raw_text"]]
    kept = [b for b in ids if not cell[b].get("error") and cell[b].get("n_visual_tokens_kept") == base[b].get("n_visual_tokens_full")]
    print(f"{a.cell}: {len(ids)} samples, identical output {len(same)}, all tokens kept {len(kept)}, errors {len(err)}")
    for b in [b for b in ids if b not in same][:5]:
        print(f"  {b}\n    none: {base[b]['raw_text'][:120]!r}\n    cell: {(cell[b].get('raw_text') or cell[b].get('error'))[:120]!r}")
    return 0 if len(same) == len(ids) and ids else 1


if __name__ == "__main__":
    raise SystemExit(main())
