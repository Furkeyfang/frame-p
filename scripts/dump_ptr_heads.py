"""Per HEAD maps of FRAME-P's two query sources, for choosing heads offline (analysis/frame_ptr_heads.py).  GPU, one
model per process, calibration split only (v2_tune).

FRAME-P (eval/methods/frame.py -qm75) scores the evidence with 0.75 x the pointer row (the last token of the forced
answer prefix, right before the first coordinate) + 0.25 x the instruction rows, heads averaged.  The heads differ in
how well they point (scripts/locate_heads.py found +0.03-0.06 hit for the instruction rows' best heads); with the
pointer row they may differ more.  For every single-image sample with >= 1 target a keep-all probe at the last layer
(scripts/locate_heads.HeadProbe's mechanics, answer_prefix set so the adapter appends its own answer prefix) records,
for each layer in --layers: ptr (H, n) = the pointer row's attention over the image tokens per head, and pre (H, n) =
the instruction rows' (frame -qpre's rows) mean per head, each normalized over the image (frame.head_attention);
plus the GT token offsets, grid and tile layout.

  python -m scripts.dump_ptr_heads --model qwen2.5-vl-7b --model-path ... --split $E/data/v2_tune.jsonl \
      --layers 13 14 15 --out $E/heads/ptrheads_qwen2.5-vl-7b.npz [--limit N]
npz: bid, n, grid (S, 3), tiles (S, 3; -1 = none), layers, H, ptr / pre (flat float16; sample s =
x[offs[s]:offs[s+1]].reshape(Lr, H, n_s)), offs, gt, gt_offs.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from eval.methods.frame import FRAME, head_attention
from eval.schema import load_samples
from scripts.locate_heads import HeadProbe


class PtrHeadProbe(HeadProbe):
    def __init__(self, layers, **kw):
        super().__init__(0, **kw)
        self.layers = list(layers)
        self.answer_prefix = "answer"                     # the adapter appends its own answer prefix
        self.pre = FRAME(1 / 9, query="pre", pos_policy="gather")

    def query_row_layers(self, n_layers: int, model: str = ""):
        return [l for l in self.layers if l < n_layers - 1]

    def select_stage(self, ctx, stage_idx: int):
        import torch
        assert len(ctx.image_spans or [(0, ctx.n_visual)]) == 1, "single-image samples only"
        vis = ctx.extra["seq_vis_pos"]
        n = len(vis)
        q = int(ctx.extra["seq_query_pos"])
        rows = self.pre.query_rows(ctx, 0, n)
        fn = ctx.extra["layer_query_rows"]
        ptr = torch.stack([head_attention(fn(l, [q]), vis) for l in self.layers])     # (Lr, H, n)
        pre = torch.stack([head_attention(fn(l, rows), vis) for l in self.layers])
        tiles = ctx.extra.get("tile_layouts")
        self.rec.append(dict(bid=getattr(ctx.sample, "bench_id", None), n=n, grid=[int(x) for x in ctx.grids[0]],
                             tiles=[int(x) for x in tiles[0]] if tiles is not None else [-1, -1, -1],
                             ptr=ptr.cpu().numpy().astype(np.float16), pre=pre.cpu().numpy().astype(np.float16),
                             gt=self.gt(ctx).astype(np.int32)))
        self.n_probed = ctx.layer
        return list(range(ctx.n_visual))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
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
    probe = PtrHeadProbe(a.layers, pos_policy="gather")
    t0, errors = time.time(), []
    for i, s in enumerate(samples, 1):
        pred = model.predict(s, method="ptrheads", retain=1.0, keep_position_ids=True, compressor=probe)
        if pred.error:
            errors.append((s.bench_id, pred.error))
        if i == 20 and not probe.rec:
            raise SystemExit(f"[ptrheads] nothing recorded on 20 samples (errors: {errors[:3]})")
        if i % 100 == 0:
            print(f"  {i}/{len(samples)}  {(time.time() - t0) / i:.2f}s/sample  errors {len(errors)}", flush=True)
    R = probe.rec
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bid=np.array([r["bid"] for r in R]), n=np.array([r["n"] for r in R]),
                        grid=np.array([r["grid"] for r in R]), tiles=np.array([r["tiles"] for r in R]),
                        layers=np.array(a.layers), H=np.array(R[0]["ptr"].shape[1]),
                        ptr=np.concatenate([r["ptr"].reshape(-1) for r in R]),
                        pre=np.concatenate([r["pre"].reshape(-1) for r in R]),
                        offs=np.cumsum([0] + [r["ptr"].size for r in R]),
                        gt=np.concatenate([r["gt"] for r in R]), gt_offs=np.cumsum([0] + [len(r["gt"]) for r in R]))
    print(f"[ptrheads] {a.model}: {len(R)} samples, {len(errors)} errors -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
