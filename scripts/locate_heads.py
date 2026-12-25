"""Localization heads for FRAME -eh (eval/methods/frame.py): which attention heads of the UNCOMPRESSED model point the
instruction at the target?  GPU, one model per process, calibration split only (v2_tune, disjoint from v2_dev).

For every single-image sample with >= 1 target, the model runs uncompressed (a keep-all probe at the last layer, so
every earlier layer sees the full sequence) and for every layer l < L-1 and head h the instruction rows' attention over
the image (FRAME's text query rows; frame.head_attention: each head and row normalized over the image tokens, rows
averaged) is compared with the GT box tokens G (every answer box; Qwen: the cells of the token grid it overlaps;
InternVL: the mosaic cells of the tiles and the thumbnail cells):
  hit_B = |top-B tokens of the head  ∩  G| / min(|G|, B),   B = n_keep(n) at 1/9 and at 1/18
(the share of the reachable GT coverage a top-B selection by that head gets).  A head's score is the mean of hit_9 and
hit_18 over the samples.

Two halves (the sample list in split order): the first --n-rank samples rank the heads; on the remaining samples the
combined scores (frame.head_scores of the top-n heads below FRAME's default layer K, n in 1 .. 64) are compared, on the
same hit_B, with FRAME's default attention score (heads averaged, layer K-1) -- a held-out check of the head count.
The head file written for the method ranks the heads on ALL calibration samples.

  python -m scripts.locate_heads --model qwen2.5-vl-7b --model-path ... --split $E/data/v2_tune.jsonl \
      --out-dir $E/heads [--heads-out eval/methods/frame_heads] [--n-rank 300] [--limit N]
Writes <out-dir>/<model>.npz (per-sample hit arrays), <out-dir>/<model>_summary.json, <heads-out>/<model>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from analysis.token_anatomy import box_cells
from analysis.token_roles import TILE_SIDE, mosaic_seq_index
from eval.methods.base import Compressor
from eval.methods.frame import FRAME, head_attention, head_scores
from eval.schema import load_samples

RATIOS = (1 / 9, 1 / 18)
N_HEADS = (1, 2, 4, 8, 16, 32, 64)


def gt_offsets(s, grid, tiles) -> np.ndarray:
    """Offsets (into the image span) of the tokens every answer box of single-image sample s overlaps."""
    W, H = s.widths[0], s.heights[0]
    t, h, w = (int(x) for x in grid)
    out = set()
    if tiles is None:
        assert t == 1, grid
        for b in s.answers:
            r1, r2, c1, c2 = box_cells(b, W, H, h, w)
            out |= {r * w + c for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
        return np.array(sorted(out), dtype=int)
    tc, tr, th = (int(x) for x in tiles)
    assert t == tc * tr + int(th) and h == w == TILE_SIDE, (grid, tiles)
    seq = mosaic_seq_index(tc, tr)
    for b in s.answers:
        r1, r2, c1, c2 = box_cells(b, W, H, tr * TILE_SIDE, tc * TILE_SIDE)
        out |= set(int(i) for i in seq[r1:r2 + 1, c1:c2 + 1].reshape(-1))
        if th:
            r1, r2, c1, c2 = box_cells(b, W, H, TILE_SIDE, TILE_SIDE)
            off = tc * tr * TILE_SIDE * TILE_SIDE
            out |= {off + r * TILE_SIDE + c for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
    return np.array(sorted(out), dtype=int)


def hits(score, G: np.ndarray, budgets) -> list:
    """hit_B of score ((..., n) torch) for every budget B: |top-B ∩ G| / min(|G|, B), over the last axis."""
    import torch
    g = torch.zeros(score.shape[-1], dtype=torch.bool, device=score.device)
    g[torch.as_tensor(G, device=score.device)] = True
    out = []
    for B in budgets:
        top = score.topk(B, dim=-1).indices
        out.append((g[top].sum(-1).float() / min(len(G), B)).cpu().numpy())
    return out


class HeadProbe(Compressor):
    """Keep-all llm_layer 'method' at the last layer: records per-head hit_B of every layer below it (module doc)."""
    name = "headprobe"
    stage = "llm_layer"
    needs_attention = False
    needs_prev_layer_query_rows = True     # the adapter then skips the eager layer-(K-1) map capture
    prune_earlier_kv = False
    always_apply = True                    # BaseVLM.predict: run the compressed path at retain 1

    def __init__(self, k_default: int, **kw):
        super().__init__(1.0, **kw)
        self.k_default = k_default
        self.frame = FRAME(1 / 9, pos_policy="gather")     # FRAME's query rows and default score
        self.ranked = None                                 # [(l, h)] once the ranking half is done
        self.rec = []

    def layer_for(self, n_layers: int, family: str = "") -> int:
        return n_layers - 1

    def query_row_layers(self, n_layers: int, model: str = ""):
        return list(range(n_layers - 1))

    def _select_single(self, ctx, start: int, end: int):
        raise RuntimeError("HeadProbe selects in select_stage()")

    def gt(self, ctx) -> np.ndarray:
        tiles = ctx.extra.get("tile_layouts")
        return gt_offsets(ctx.sample, ctx.grids[0], tiles[0] if tiles is not None else None)

    def select_stage(self, ctx, stage_idx: int):
        import torch
        assert len(ctx.image_spans or [(0, ctx.n_visual)]) == 1, "single-image samples only"
        vis = ctx.extra["seq_vis_pos"]
        n = len(vis)
        G = self.gt(ctx)
        budgets = [max(1, int(math.ceil(n * r - 1e-6))) for r in RATIOS]
        rows = self.frame.query_rows(ctx, 0, n)
        fn = ctx.extra["layer_query_rows"]
        self.n_probed = ctx.layer
        per = [head_attention(fn(l, rows), vis) for l in range(ctx.layer)]          # [(H, n)] for l < L-1
        P = torch.stack(per)                                                          # (L-1, H, n)
        h9, h18 = hits(P, G, budgets)
        r = dict(bid=getattr(ctx.sample, "bench_id", None), n=n, n_gt=len(G), hit9=h9.astype(np.float16),
                 hit18=h18.astype(np.float16))
        K = self.k_default
        base = fn(K - 1, rows)[0].float().mean(0).mean(0)[vis]                         # FRAME -ea at K
        r["base"] = [float(x[0]) for x in hits(base[None], G, budgets)]
        if self.ranked is not None:
            for nh in N_HEADS:
                sc = head_scores(fn, self.ranked[:nh], rows, vis)
                r[f"top{nh}"] = [float(x[0]) for x in hits(sc[None], G, budgets)]
        self.rec.append(r)
        return list(range(ctx.n_visual))


def rank(recs, k: int):
    """[(l, h, score)] over l < k, best first; score = mean over recs of (hit9 + hit18) / 2."""
    S = np.mean([(r["hit9"].astype(np.float32) + r["hit18"].astype(np.float32)) / 2 for r in recs], axis=0)
    out = [(l, h, float(S[l, h])) for l in range(min(k, S.shape[0])) for h in range(S.shape[1])]
    return sorted(out, key=lambda t: -t[2])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--heads-out", default=str(Path(__file__).resolve().parents[1] / "eval" / "methods" / "frame_heads"))
    ap.add_argument("--n-rank", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from eval.models import get_model
    from eval.run import _limit_cpu_threads
    _limit_cpu_threads()
    samples = [s for s in load_samples(a.split) if not s.is_no_target and len(s.image_paths) == 1][:a.limit]
    model = get_model(a.model, a.model_path, device=a.device, dtype="bfloat16", max_new_tokens=1)
    model.load()
    n_layers = len(model._decoder_layers())
    k_default = FRAME(1 / 9).layer_for(n_layers, model.name)
    probe = HeadProbe(k_default, pos_policy="gather")
    t0, errors = time.time(), []
    for i, s in enumerate(samples, 1):
        if i == 21 and not probe.rec:
            raise SystemExit(f"[heads] the probe recorded nothing on 20 samples (errors: {errors[:3]})")
        if i == a.n_rank + 1:
            probe.ranked = [(l, h) for (l, h, _) in rank(probe.rec, k_default)]
            print(f"[heads] ranked on {len(probe.rec)} samples; top 8 {probe.ranked[:8]}", flush=True)
        pred = model.predict(s, method="headprobe", retain=1.0, keep_position_ids=True, compressor=probe)
        if pred.error:
            errors.append((s.bench_id, pred.error))
        if i % 50 == 0:
            print(f"  {i}/{len(samples)}  {(time.time() - t0) / i:.2f}s/sample  errors {len(errors)}", flush=True)
    recs = probe.rec
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{a.model}.npz", bid=np.array([r["bid"] for r in recs]),
                        n=np.array([r["n"] for r in recs]), n_gt=np.array([r["n_gt"] for r in recs]),
                        hit9=np.stack([r["hit9"] for r in recs]), hit18=np.stack([r["hit18"] for r in recs]))
    held = [r for r in recs if "top1" in r]
    summ = dict(model=a.model, split=a.split, n_samples=len(recs), n_rank=min(a.n_rank, len(recs)), n_held=len(held),
                errors=errors[:20], n_errors=len(errors), n_layers=n_layers, k_default=k_default,
                ranking_half_top16=[list(x) for x in rank(recs[:a.n_rank], k_default)[:16]],
                held_out={k: [float(np.mean([r[k][j] for r in held])) for j in range(len(RATIOS))]
                          for k in ["base"] + [f"top{nh}" for nh in N_HEADS]} if held else None,
                all_base=[float(np.mean([r["base"][j] for r in recs])) for j in range(len(RATIOS))])
    (out / f"{a.model}_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    full = rank(recs, k_default)
    ho = Path(a.heads_out); ho.mkdir(parents=True, exist_ok=True)
    (ho / f"{a.model}.json").write_text(json.dumps(dict(
        model=a.model, split=Path(a.split).name, n_samples=len(recs), n_layers=n_layers, k_default=k_default,
        criterion="mean over samples of (hit_1/9 + hit_1/18) / 2 of the head's normalized text-query attention "
                  "(scripts/locate_heads.py)", ranked=[[l, h, round(sc, 5)] for (l, h, sc) in full[:256]]),
        indent=0), encoding="utf-8")
    print(json.dumps(summ, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
