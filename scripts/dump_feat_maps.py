"""FRAME-P's score maps plus the visual tokens' hidden states at the pruning layer, for offline target-EXTENT studies
(scratch feat_extent.py).  GPU, one model per process, calibration split only (v2_tune).

Why (11-02 15:00): half of FRAME-P's residual 1/18 losses against the unpruned model are boxes shrunk around a target
whose kept tokens span too little of it, and neither the pointer nor the instruction rows' attention covers more of
the target (scratch xspread_p.py: spreading inside the top-scored region does not widen the kept extent).  The hidden
states at layer K may: tokens of one object should be similar there.  For every single-image sample with >= 1 target
a keep-all probe AT FRAME's layer K records ptr (n,) = the pointer row's layer K-1 attention over the image and pre
(n,) = the instruction rows' mean (heads averaged, each normalized over the image), feat (n, D) = the layer-K input
hidden states of the visual tokens through a fixed Gaussian projection (seed 0, D = --dim, ~ cosine-preserving),
plus the GT token offsets and grid.

  python -m scripts.dump_feat_maps --model qwen3-vl-8b --model-path ... --split $E/data/v2_tune.jsonl \
      --out $E/heads/feat_qwen3-vl-8b.npz [--dim 128] [--limit N]
npz: bid, n, grid (S, 3), layer, ptr / pre (flat float16, sample s = x[offs[s]:offs[s+1]]), offs, feat (flat
float16, sample s = feat[foffs[s]:foffs[s+1]].reshape(n_s, D)), foffs, gt, gt_offs.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from eval.methods.frame import FRAME, head_attention
from eval.schema import load_samples
from scripts.dump_ptr_heads import PtrHeadProbe


class FeatProbe(PtrHeadProbe):
    def __init__(self, dim: int = 128, **kw):
        super().__init__([], **kw)
        self.dim, self._proj, self.K = dim, None, None
        self._frame = FRAME(1 / 9, pos_policy="gather")

    def layer_for(self, n_layers: int, family: str = "") -> int:
        self.K = self._frame.layer_for(n_layers, family)
        return self.K

    def query_row_layers(self, n_layers: int, model: str = ""):
        return [self._frame.layer_for(n_layers, model) - 1]

    def select_stage(self, ctx, stage_idx: int):
        import torch
        assert len(ctx.image_spans or [(0, ctx.n_visual)]) == 1, "single-image samples only"
        vis = ctx.extra["seq_vis_pos"]
        n = len(vis)
        q = int(ctx.extra["seq_query_pos"])
        fn = ctx.extra["layer_query_rows"]
        l = ctx.layer - 1
        ptr = head_attention(fn(l, [q]), vis).float().mean(0)
        pre = head_attention(fn(l, self.pre.query_rows(ctx, 0, n)), vis).float().mean(0)
        x = ctx.visual.float()
        if self._proj is None or self._proj.shape[0] != x.shape[-1]:
            g = torch.Generator().manual_seed(0)
            self._proj = (torch.randn(x.shape[-1], self.dim, generator=g) / self.dim ** 0.5).to(x.device)
        tiles = ctx.extra.get("tile_layouts")
        self.rec.append(dict(bid=getattr(ctx.sample, "bench_id", None), n=n, grid=[int(v) for v in ctx.grids[0]],
                             tiles=[int(v) for v in tiles[0]] if tiles is not None else [-1, -1, -1],
                             ptr=(ptr / ptr.sum()).cpu().numpy().astype(np.float16),
                             pre=(pre / pre.sum()).cpu().numpy().astype(np.float16),
                             feat=(x @ self._proj).cpu().numpy().astype(np.float16), gt=self.gt(ctx).astype(np.int32)))
        self.n_probed = ctx.layer
        return list(range(ctx.n_visual))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from eval.models import get_model
    from eval.run import _limit_cpu_threads
    _limit_cpu_threads()
    samples = [s for s in load_samples(a.split) if not s.is_no_target and len(s.image_paths) == 1][:a.limit]
    model = get_model(a.model, a.model_path, device=a.device, dtype="bfloat16", max_new_tokens=1)
    model.load()
    probe = FeatProbe(a.dim, pos_policy="gather")
    t0, errors = time.time(), []
    for i, s in enumerate(samples, 1):
        pred = model.predict(s, method="featmaps", retain=1.0, keep_position_ids=True, compressor=probe)
        if pred.error:
            errors.append((s.bench_id, pred.error))
        if i == 20 and not probe.rec:
            raise SystemExit(f"[featmaps] nothing recorded on 20 samples (errors: {errors[:3]})")
        if i % 100 == 0:
            print(f"  {i}/{len(samples)}  {(time.time() - t0) / i:.2f}s/sample  errors {len(errors)}", flush=True)
    R = probe.rec
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bid=np.array([r["bid"] for r in R]), n=np.array([r["n"] for r in R]),
                        grid=np.array([r["grid"] for r in R]), tiles=np.array([r["tiles"] for r in R]),
                        layer=np.array(probe.K), ptr=np.concatenate([r["ptr"] for r in R]),
                        pre=np.concatenate([r["pre"] for r in R]), offs=np.cumsum([0] + [r["n"] for r in R]),
                        feat=np.concatenate([r["feat"].reshape(-1) for r in R]),
                        foffs=np.cumsum([0] + [r["feat"].size for r in R]),
                        gt=np.concatenate([r["gt"] for r in R]), gt_offs=np.cumsum([0] + [len(r["gt"]) for r in R]))
    print(f"[featmaps] {a.model}: {len(R)} samples, {len(errors)} errors -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
