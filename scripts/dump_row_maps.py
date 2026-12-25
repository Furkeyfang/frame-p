"""Per QUERY ROW attention maps of the uncompressed model at a few layers, for testing offline which instruction tokens
should score FRAME's evidence (analysis/frame_rows.py).  GPU, one model per process, calibration split only (v2_tune).

FRAME's -ea score averages the attention of EVERY instruction token after the image ("Locate {expr}, output its bbox
coordinates using JSON format." plus the chat template's closing tokens), so the referring expression's few tokens are
outvoted by ~15 template tokens.  This dump keeps the rows apart: for every single-image sample with >= 1 target, a
keep-all probe at the last layer (scripts/locate_heads.HeadProbe's mechanics, as scripts/dump_layer_maps.py) records,
for each layer in --layers, the (R, n) map = each query row's attention over the image tokens, heads averaged, not
normalized (frame.FRAME._attention_scores before its row mean), plus the GT token offsets and the grid.  The rows are
FRAME's query_rows (vision_end + 2 .. the last prompt token); analysis/frame_rows.py labels them by re-tokenizing the
prompt with the model's own chat template.

  python -m scripts.dump_row_maps --model qwen2.5-vl-7b --model-path ... --split $E/data/v2_tune.jsonl \
      --layers 13 15 --out $E/heads/rows_qwen2.5-vl-7b.npz [--answer-prefix qwen-json] [--limit N]
--answer-prefix qwen-json appends the fixed start of every Qwen answer (ANSWER_PREFIX; 1370 / 1378 Qwen2.5 and
1293 / 1378 Qwen3 uncompressed dev answers begin with it) to the prompt, so the rows also include the tokens the model
emits right before its first coordinate -- where it is about to point at the target.
npz: bid, n, R (rows per sample), grid (S, 3), multi (S,), layers (Lr,), maps (flat float16; sample s =
maps[offs[s]:offs[s+1]].reshape(Lr, R_s, n_s)), offs, gt, gt_offs.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from eval.schema import load_samples
from scripts.locate_heads import HeadProbe

ANSWER_PREFIX = {"qwen-json": '```json\n[\n\t{"bbox_2d": [',
                 # 11-02: a dummy top-left corner after the prefix -- the last token is then about to write x2 (the right
                 # edge); a probe only (dropped before any answer would be generated), for analysis/frame_rows.py
                 "qwen-json-x2": '```json\n[\n\t{"bbox_2d": [0, 0,'}


class RowMapProbe(HeadProbe):
    def __init__(self, layers, **kw):
        super().__init__(0, **kw)
        self.layers = list(layers)

    def query_row_layers(self, n_layers: int, model: str = ""):
        return [l for l in self.layers if l < n_layers - 1]

    def select_stage(self, ctx, stage_idx: int):
        import torch
        assert len(ctx.image_spans or [(0, ctx.n_visual)]) == 1, "single-image samples only"
        vis = ctx.extra["seq_vis_pos"]
        n = len(vis)
        rows = self.frame.query_rows(ctx, 0, n)
        fn = ctx.extra["layer_query_rows"]
        maps = torch.stack([fn(l, rows)[0].float().mean(0)[:, vis] for l in self.layers])     # (Lr, R, n)
        self.rec.append(dict(bid=getattr(ctx.sample, "bench_id", None), n=n, R=len(rows),
                             grid=[int(x) for x in ctx.grids[0]], maps=maps.cpu().numpy().astype(np.float16),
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
    ap.add_argument("--answer-prefix", choices=sorted(ANSWER_PREFIX), default=None)
    a = ap.parse_args(argv)
    from eval.models import get_model
    from eval.run import _limit_cpu_threads
    _limit_cpu_threads()
    samples = [s for s in load_samples(a.split) if not s.is_no_target and len(s.image_paths) == 1][:a.limit]
    model = get_model(a.model, a.model_path, device=a.device, dtype="bfloat16", max_new_tokens=1)
    model.load()
    if a.answer_prefix:
        tmpl = model.processor.apply_chat_template
        model.processor.apply_chat_template = lambda *x, **k: tmpl(*x, **k) + ANSWER_PREFIX[a.answer_prefix]
    probe = RowMapProbe(a.layers, pos_policy="gather")
    t0, errors, multi = time.time(), [], {}
    for i, s in enumerate(samples, 1):
        multi[s.bench_id] = (s.n_targets or len(s.answers)) != 1          # BaseVLM.predict's prompt choice
        pred = model.predict(s, method="rowprobe", retain=1.0, keep_position_ids=True, compressor=probe)
        if pred.error:
            errors.append((s.bench_id, pred.error))
        if i == 20 and not probe.rec:
            raise SystemExit(f"[rows] nothing recorded on 20 samples (errors: {errors[:3]})")
        if i % 100 == 0:
            print(f"  {i}/{len(samples)}  {(time.time() - t0) / i:.2f}s/sample  errors {len(errors)}", flush=True)
    R = probe.rec
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, prefix=np.array(ANSWER_PREFIX.get(a.answer_prefix, "")),
                        bid=np.array([r["bid"] for r in R]), n=np.array([r["n"] for r in R]),
                        R=np.array([r["R"] for r in R]), grid=np.array([r["grid"] for r in R]),
                        multi=np.array([multi[r["bid"]] for r in R]), layers=np.array(a.layers),
                        maps=np.concatenate([r["maps"].reshape(-1) for r in R]),
                        offs=np.cumsum([0] + [r["maps"].size for r in R]),
                        gt=np.concatenate([r["gt"] for r in R]), gt_offs=np.cumsum([0] + [len(r["gt"]) for r in R]))
    print(f"[rows] {a.model}: {len(R)} samples, {len(errors)} errors -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
