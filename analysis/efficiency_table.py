"""Efficiency benchmark E1 (11-08): measured latency, TTFT and memory, with the
theoretical prefill FLOPs, for every cell under one --root (eval.run output, single process alone on one GPU, batch 1,
the same first --limit samples of data/stdref/stdref_test.jsonl in every cell, GRIP_TTFT=1).

  python -m analysis.efficiency_table --root $E/preds/timing --model qwen2.5-vl-7b --warmup 10 --out reports/v5/eff_q25

Per cell, after dropping the first --warmup rows of the file (CUDA warm-up):
  ttft    = time from the start of predict() to the first logits (preprocessing + vision tower + prefill), median;
  latency = predict() wall time (generation until the text is decoded on the CPU), median and mean;
  decode  = latency - ttft per sample, median;  speedup = median latency of the uncompressed cell / this cell's;
  peak memory = torch.cuda.max_memory_allocated during predict(), median (GB);
  FLOPs   = analysis.flops_view.cell_flops at the cell's mean uncompressed visual tokens: LLM prefill only, and
            end-to-end (vision tower + merger + LLM), relative to the uncompressed model; plus absolute TFLOPs.
Rows with an error are excluded and counted.  Writes <out>.md and <out>.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.flops_view import CFG, TAG, TEXT_TOKENS, VIT, cell_flops
from eval.metrics.efficiency import prefill_flops, vit_flops
from eval.schema import read_jsonl


def cell_rows(f: Path, warmup: int):
    rows = list(read_jsonl(f))
    return rows[warmup:], sum(1 for r in rows[warmup:] if r.get("error"))


def stats(rows):
    ok = [r for r in rows if not r.get("error") and r.get("latency_s") is not None]
    lat = np.array([r["latency_s"] for r in ok], float)
    tt = np.array([r["ttft_s"] for r in ok if r.get("ttft_s") is not None], float)
    dec = np.array([r["latency_s"] - r["ttft_s"] for r in ok if r.get("ttft_s") is not None], float)
    mem = np.array([r["peak_mem_gb"] for r in ok if r.get("peak_mem_gb") is not None], float)
    kept = [r["n_visual_tokens_kept"] for r in ok if r.get("n_visual_tokens_kept")]
    full = [r["n_visual_tokens_full"] for r in ok if r.get("n_visual_tokens_full")]
    med = lambda a: float(np.median(a)) if len(a) else None  # noqa: E731
    return dict(n=len(ok), lat_med=med(lat), lat_mean=float(lat.mean()) if len(lat) else None, ttft_med=med(tt),
                dec_med=med(dec), mem_med=med(mem), kept=float(np.mean(kept)) if kept else None,
                full=float(np.mean(full)) if full else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg, vit = CFG[a.model], VIT[a.model]
    mdir = Path(a.root) / a.model
    base_rows, _ = cell_rows(mdir / "none" / "retain1.jsonl", a.warmup)
    base = stats(base_rows)
    n_vis = base["full"]
    full_e2e = prefill_flops(int(n_vis + TEXT_TOKENS), cfg) + vit_flops(n_vis, vit)
    out = []
    for cdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
        for f in sorted(cdir.glob("retain*.jsonl")):
            ratio = float(f.stem[6:])
            rows, n_err = cell_rows(f, a.warmup)
            s = stats(rows)
            tag = cdir.name
            b = TAG.match(tag)["base"]
            if tag == "none":
                fl = fe = 1.0
            else:
                # a Qwen resize row records the RESIZED count as n_visual_tokens_full (kept == full), so the kept
                # fraction is taken against the uncompressed cell's mean on the same samples
                eff = (s["kept"] / n_vis) if (b == "resize" and s["kept"]) else None
                try:
                    fl = cell_flops(b, ratio, n_vis, cfg, eff_ratio=eff)
                    fe = cell_flops(b, ratio, n_vis, cfg, vit, eff)
                except Exception:
                    fl = fe = None
            s.update(tag=tag, ratio=ratio, errors=n_err, flops_llm=fl, flops_e2e=fe,
                     tflops_e2e=(fe * full_e2e / 1e12) if fe is not None else None,
                     speedup=(base["lat_med"] / s["lat_med"]) if s["lat_med"] else None)
            out.append(s)
    out.sort(key=lambda s: (s["tag"] != "none", -s["ratio"], s["tag"]))
    f2 = lambda v, k=2: "–" if v is None else f"{v:.{k}f}"  # noqa: E731
    lines = [f"# Efficiency, {a.model} ({a.root}; first {a.warmup} rows of each cell dropped)", "",
             f"Uncompressed: {n_vis:.0f} visual tokens on average; text tokens assumed {TEXT_TOKENS}; "
             f"end-to-end prefill {full_e2e / 1e12:.2f} TFLOPs.", "",
             "| method | ratio | n | kept tokens | FLOPs LLM | FLOPs e2e | TFLOPs e2e | TTFT ms | latency ms (median / mean) "
             "| decode ms | speedup | peak mem GB | errors |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in out:
        lines.append(f"| {s['tag']} | {s['ratio']:.3g} | {s['n']} | {f2(s['kept'], 0)} | {f2(s['flops_llm'], 3)} | "
                     f"{f2(s['flops_e2e'], 3)} | {f2(s['tflops_e2e'], 2)} | "
                     f"{f2(s['ttft_med'] and s['ttft_med'] * 1e3, 0)} | "
                     f"{f2(s['lat_med'] and s['lat_med'] * 1e3, 0)} / {f2(s['lat_mean'] and s['lat_mean'] * 1e3, 0)} | "
                     f"{f2(s['dec_med'] and s['dec_med'] * 1e3, 0)} | {f2(s['speedup'], 2)} | {f2(s['mem_med'], 1)} | "
                     f"{s['errors']} |")
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text(text + "\n", encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(dict(model=a.model, n_vis=n_vis, full_e2e=full_e2e, cells=out),
                                                indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
