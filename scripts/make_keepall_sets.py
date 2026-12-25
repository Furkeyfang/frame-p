"""Keep-all given sets for the official-alignment GPU check (M2 / M5).

A line keeps every visual token, so `given-keepall_<model>_<n>` with --kpid on (original position ids) must reproduce
the uncompressed run token for token: it goes through the adapter's compressed generation path (Qwen: encoder-stage
generate(inputs_embeds) with the shared repetition-penalty rule; InternVL: the hand-written greedy loop that replaces
model.chat's generate), the baseline through the official generate / chat.  Compare raw_text with the none cell
(analysis/keepall_check.py).

    python -m scripts.make_keepall_sets --none $E/preds/v3/qwen2.5-vl-7b/none/retain1.jsonl --name keepall_q25_50 \
        --sets-out $E/sets --n 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--none", required=True, help="uncompressed predictions (n_visual_tokens_full per sample)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--sets-out", required=True)
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args(argv)
    rows = []
    with open(a.none, encoding="utf-8") as fh:
        for ln in fh:
            p = json.loads(ln)
            n = p.get("n_visual_tokens_full")
            if p.get("error") or not n or len(p.get("visual_grids") or [None]) > 1:
                continue
            rows.append({"bench_id": p["bench_id"], "keep": list(range(int(n))), "n_full": int(n)})
            if len(rows) == a.n:
                break
    path = Path(a.sets_out) / f"{a.name}.jsonl"
    meta = dict(set=a.name, n=len(rows), family="keepall", source=str(a.none))
    text = "".join(json.dumps(x) + "\n" for x in [{"_meta": meta}] + rows)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} exists and differs")
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"[keepall] {a.name}: {len(rows)} lines")


if __name__ == "__main__":
    main()
