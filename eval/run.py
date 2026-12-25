"""CLI driver:  model x method x ratio x split  ->  preds/<model>/<method_tag>/retain<r>.jsonl

Examples
--------
# uncompressed baseline (always run first; aggregate needs it)
python -m eval.run --model qwen2.5-vl-7b --method none --split data/v2_dev.jsonl

# one method, four ratios, both position-id policies
python -m eval.run --model qwen2.5-vl-7b --method fastv --ratios 0.125 0.25 0.5 0.75 --kpid both --split data/v2_dev.jsonl

# oracle O2 (GT boundary ring, 20% of budget) on top of DivPrune
python -m eval.run --model qwen2.5-vl-7b --method divprune+gtring20 --ratios 0.25 --split data/v2_dev.jsonl

# a given keep-set (scripts/make_role_sets.py -> $GRIP_SETS/<set>.jsonl); only the set's samples are run, and the
# set is applied even at ratio 1 (the ratio only names the output file)
python -m eval.run --model qwen2.5-vl-7b --method given-loro_gcore --ratios 1 --kpid both --split data/v2_dev.jsonl

# pipeline smoke test without a GPU
python -m eval.run --model dummy --method random --ratios 0.25 0.5 --split tests/fixtures/mini.jsonl --out /tmp/preds

Runs are resumable: existing bench_ids in the output file are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

from .schema import Sample, Prediction, load_samples, read_jsonl, write_jsonl
from .models import get_model
from .methods import get_method


def out_path(root: Path, model: str, method_tag: str, retain: float) -> Path:
    return root / model / method_tag / f"retain{retain:g}.jsonl"


def existing_ids(path: Path, retry_errors: bool = False) -> set:
    """ids already predicted.  With retry_errors, rows that recorded an exception (e.g. CUDA OOM)
    are dropped from the file so they are predicted again."""
    if not path.exists():
        return set()
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:          # a lane killed mid-write (Slurm time limit) leaves a torn line
                bad += 1
    if bad:
        print(f"[run] dropping {bad} unparseable line(s) in {path}", flush=True)
        write_jsonl(path, rows)
    if retry_errors:
        good = [r for r in rows if not r.get("error")]
        if len(good) != len(rows):
            print(f"[run] retrying {len(rows) - len(good)} rows that errored in {path}", flush=True)
            write_jsonl(path, good)
        rows = good
    return {r["bench_id"] for r in rows}


def run_one(model, samples: List[Sample], method: str, retain: float, policy,
            seed: int, out_root: Path, log_every: int = 50, flush_every: int = 20, retry_errors: bool = False) -> Path:
    """policy: "reindex" | "gather" | "coarsen" (a bool is accepted for backward compatibility)."""
    if isinstance(policy, bool):
        policy = "gather" if policy else "reindex"
    keep_position_ids = policy == "gather"
    compressor = None if method == "none" else get_method(method, retain, seed=seed, pos_policy=policy)
    tag = "none" if compressor is None else (compressor.tag + (f"_s{seed}" if method.startswith("random") else ""))
    path = out_path(out_root, model.name, tag, 1.0 if compressor is None else retain)
    done = existing_ids(path, retry_errors)
    todo = [s for s in samples if s.bench_id not in done]
    cover = getattr(compressor, "bench_ids", None)     # given-<set> (and late<k>-given-<set>): only the set's samples
    if cover is not None:
        n_out = sum(1 for s in todo if s.bench_id not in cover)
        todo = [s for s in todo if s.bench_id in cover]
        if n_out:
            print(f"[run] {tag}: {n_out} split samples are not in the given set -> skipped", flush=True)
    print(f"[run] {model.name} | {tag} | retain={retain:g} | {len(todo)} to do ({len(done)} resumed) -> {path}", flush=True)
    buf, t0 = [], time.time()
    for i, s in enumerate(todo, 1):
        pred = model.predict(s, method=tag, retain=1.0 if compressor is None else retain,
                             keep_position_ids=keep_position_ids, compressor=compressor)
        buf.append(pred.to_json())
        if len(buf) >= flush_every:
            write_jsonl(path, buf, append=True); buf = []
        if i % log_every == 0:
            print(f"  {i}/{len(todo)}  {(time.time() - t0) / i:.2f}s/sample", flush=True)
    if buf:
        write_jsonl(path, buf, append=True)
    return path


def _limit_cpu_threads() -> None:
    """Shared server: never let BLAS / torch grab every core (GRIP_NUM_THREADS, default 6)."""
    import os
    n = os.environ.get("GRIP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "6"))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, n)
    try:
        import torch
        torch.set_num_threads(int(n))
    except Exception:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    _limit_cpu_threads()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="registry name, e.g. qwen2.5-vl-7b, internvl3.5-8b, dummy")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--method", required=True, help="none | random | grid | resize | fastv | pdrop | divprune | dart | visionzip | vispruner | <m>+ivc10 | <m>+gtbox20 | <m>+gtring20")
    ap.add_argument("--ratios", type=float, nargs="*", default=[1 / 3, 2 / 9, 1 / 9, 1 / 18],
                    help="keep ratios; default = LLaVA 192/128/64/32-equivalent (drop 66.7/77.8/88.9/94.4%%)")
    ap.add_argument("--kpid", choices=["off", "on", "both", "coarsen", "all"], default="off",
                    help="position policy: off=reindex, on=gather, both=reindex+gather, coarsen, all=reindex+gather+coarsen")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0], help="for random; use 3 seeds in the paper runs")
    ap.add_argument("--split", required=True, help="samples jsonl")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="preds")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--attn-impl", default=None, help="set 'eager' for llm_layer methods that need attention weights")
    ap.add_argument("--retry-errors", action="store_true", help="re-predict rows whose earlier attempt raised (e.g. OOM)")
    ap.add_argument("--fixed-side", type=int, default=None,
                    help="Qwen only: resize every image to SIDE x SIDE first (S2Prune official protocol: 672); "
                         "write to a separate --out root")
    args = ap.parse_args(argv)

    samples = load_samples(args.split, limit=args.limit)
    model_kw = dict(device=args.device, dtype=args.dtype, max_new_tokens=args.max_new_tokens, attn_impl=args.attn_impl)
    if args.fixed_side:
        if not args.model.startswith("qwen"):
            raise SystemExit("--fixed-side is implemented for the Qwen families only")
        model_kw["fixed_side"] = args.fixed_side
    if args.model == "dummy":
        from .models.dummy import DummyVLM
        model = DummyVLM("dummy", **model_kw)
    else:
        model = get_model(args.model, args.model_path, **model_kw)
    model.load()
    out_root = Path(args.out)

    if args.method == "none":
        run_one(model, samples, "none", 1.0, "reindex", 0, out_root, retry_errors=args.retry_errors)
        return 0
    kpids = {"off": ["reindex"], "on": ["gather"], "both": ["reindex", "gather"], "coarsen": ["coarsen"],
             "all": ["reindex", "gather", "coarsen"]}[args.kpid]
    ratios = []
    for r in args.ratios:          # methods with official schedules only for some budgets (SparseVLM) skip the rest
        try:
            get_method(args.method, r)
            ratios.append(r)
        except ValueError as e:
            print(f"[run] skip ratio {r:g} for {args.method}: {e}", flush=True)
    if not ratios:
        return 0
    probe = get_method(args.method, ratios[0])
    if probe.stage == "input":   # resize-down has no position ids to keep
        kpids = ["reindex"]
    for seed in args.seeds:
        for kp in kpids:
            for r in ratios:
                run_one(model, samples, args.method, r, kp, seed, out_root, retry_errors=args.retry_errors)
    return 0


if __name__ == "__main__":
    sys.exit(main())
