"""Per-layer query -> image attention maps of the UNCOMPRESSED model, for scoring rules tried offline on CPU
(analysis/score_maps.py).  GPU, one model per process, calibration split only (v2_tune).

For every single-image sample with >= 1 target: a keep-all probe at the last layer (scripts/locate_heads.HeadProbe's
mechanics) records, for every layer l < L-1, FRAME's -ea score at that layer -- the instruction rows' attention over
the image tokens, averaged over heads and rows, NOT normalized (frame.FRAME._scores with prev_layer_query_rows = layer
l) -- plus the GT token offsets (locate_heads.gt_offsets) and the grid / tile layout.

  python -m scripts.dump_layer_maps --model qwen2.5-vl-7b --model-path ... --split $E/data/v2_tune.jsonl \
      --out $E/heads/maps_qwen2.5-vl-7b.npz [--limit N]
npz: bid (S,), n (S,), grid (S, 3), tiles (S, 3; -1 = none), maps (concatenated (L-1, n_s) float32 blocks, flat),
offs (S+1,) offsets into the flat map array per sample (block s = maps[offs[s]:offs[s+1]].reshape(L-1, n_s)),
gt (flat int32) with gt_offs (S+1,).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from eval.schema import load_samples
from scripts.locate_heads import HeadProbe


class MapProbe(HeadProbe):
    def select_stage(self, ctx, stage_idx: int):
        import torch
        assert len(ctx.image_spans or [(0, ctx.n_visual)]) == 1, "single-image samples only"
        vis = ctx.extra["seq_vis_pos"]
        n = len(vis)
        rows = self.frame.query_rows(ctx, 0, n)
        fn = ctx.extra["layer_query_rows"]
        maps = torch.stack([fn(l, rows)[0].float().mean(0).mean(0)[vis] for l in range(ctx.layer)])   # (L-1, n)
        tiles = ctx.extra.get("tile_layouts")
        self.rec.append(dict(bid=getattr(ctx.sample, "bench_id", None), n=n, grid=[int(x) for x in ctx.grids[0]],
                             tiles=[int(x) for x in tiles[0]] if tiles is not None else [-1, -1, -1],
                             maps=maps.cpu().numpy().astype(np.float32), gt=self.gt(ctx).astype(np.int32)))
        self.n_probed = ctx.layer
        return list(range(ctx.n_visual))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from eval.models import get_model
    from eval.run import _limit_cpu_threads
    _limit_cpu_threads()
    samples = [s for s in load_samples(a.split) if not s.is_no_target and len(s.image_paths) == 1][:a.limit]
    model = get_model(a.model, a.model_path, device=a.device, dtype="bfloat16", max_new_tokens=1)
    model.load()
    probe = MapProbe(1, pos_policy="gather")
    t0, errors = time.time(), []
    for i, s in enumerate(samples, 1):
        pred = model.predict(s, method="mapprobe", retain=1.0, keep_position_ids=True, compressor=probe)
        if pred.error:
            errors.append((s.bench_id, pred.error))
        if i == 20 and not probe.rec:
            raise SystemExit(f"[maps] nothing recorded on 20 samples (errors: {errors[:3]})")
        if i % 100 == 0:
            print(f"  {i}/{len(samples)}  {(time.time() - t0) / i:.2f}s/sample  errors {len(errors)}", flush=True)
    R = probe.rec
    offs = np.cumsum([0] + [r["maps"].size for r in R])
    goffs = np.cumsum([0] + [len(r["gt"]) for r in R])
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bid=np.array([r["bid"] for r in R]), n=np.array([r["n"] for r in R]),
                        grid=np.array([r["grid"] for r in R]), tiles=np.array([r["tiles"] for r in R]),
                        maps=np.concatenate([r["maps"].reshape(-1) for r in R]), offs=offs,
                        gt=np.concatenate([r["gt"] for r in R]), gt_offs=goffs, n_layers=probe.n_probed + 1)
    print(f"[maps] {a.model}: {len(R)} samples, {len(errors)} errors -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
