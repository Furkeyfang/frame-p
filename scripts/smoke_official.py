"""GPU smoke test of the official ports on a real model (one model load): every method x both position policies on a
few dev samples, plus teacher-forced scoring for the LLM-layer methods.  Prints, per cell, errors, kept tokens
(mean, and per stage for multi-stage methods), recycled tokens, mean best IoU and the IoU of the uncompressed run.

  python scripts/smoke_official.py --model qwen2.5-vl-7b --model-path <path> --split <dev.jsonl> --limit 12
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics.iou import best_iou                      # noqa: E402
from eval.methods import get_method                         # noqa: E402
from eval.models import get_model                           # noqa: E402
from eval.schema import load_samples                        # noqa: E402

ENCODER = ["divprune", "visionzip", "vispruner", "cdpruner"]
LAYER = ["fastv", "pdrop", "sparsevlm", "dart", "ivcprune", "s2prune"]


def vit_check(model, sample) -> str:
    """Recompute the last vision-tower attention block from the q / k / v our criteria use and compare it with the
    module's own output on a real image (validates _vit_last_attention / _internvit_cls_attention inputs)."""
    import torch
    out = {}
    if model.name.startswith("internvl"):
        pv, *_ = model._prepare_tiles(sample)
        attn = model.model.vision_model.encoder.layers[-1].attn
        hs = [attn.register_forward_pre_hook(lambda m, a, k: out.update(x=a[0]), with_kwargs=True),
              attn.register_forward_hook(lambda m, a, k, o: out.update(y=o), with_kwargs=True)]
        try:
            with torch.inference_mode():
                model.model.extract_feature(pv)
                x = out["x"]; B, N, C = x.shape
                qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                if attn.qk_normalization:
                    B_, H_, N_, D_ = q.shape
                    q = attn.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
                    k = attn.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
                a = ((q * attn.scale) @ k.transpose(-2, -1)).float().softmax(-1).to(v.dtype)
                y = attn.proj((a @ v).transpose(1, 2).reshape(B, N, C))
                cls, _ = model._internvit_cls_attention(x)
        finally:
            for h in hs:
                h.remove()
        rel = float((y - out["y"]).norm() / out["y"].norm())
        return f"InternViT last block reproduced: rel err {rel:.4f}; cls tokens {cls.numel()} (tiles x 256 = {pv.shape[0] * 256})"
    inputs, _, _ = model._prepare(sample, False)
    vis = model.model.model.visual
    attn = vis.blocks[-1].attn
    store = {}

    def cap(m, a, k):
        store.update(hidden=k.get("hidden_states", a[0] if a else None),
                     cu_seqlens=k.get("cu_seqlens", a[1] if len(a) > 1 else None),
                     position_embeddings=k.get("position_embeddings"))
    hs = [attn.register_forward_pre_hook(cap, with_kwargs=True),
          attn.register_forward_hook(lambda m, a, k, o: out.update(y=o), with_kwargs=True)]
    try:
        with torch.inference_mode():
            model._prefill_embeds(inputs)
            x = store["hidden"]; S = x.shape[0]
            rope = model._vision_rope()
            q, k, v = attn.qkv(x).reshape(S, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            q, k = rope(q, k, *store["position_embeddings"])
            q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
            cu = [int(c) for c in store["cu_seqlens"].tolist()]
            o = torch.cat([(torch.softmax((q[:, a:b] @ k[:, a:b].transpose(1, 2)).float() / math.sqrt(q.shape[-1]),
                                          -1).to(v.dtype) @ v[:, a:b]) for a, b in zip(cu[:-1], cu[1:])], 1)
            y = attn.proj(o.transpose(0, 1).reshape(S, -1))
            recv, _ = model._vit_last_attention(store, inputs["image_grid_thw"])
    finally:
        for h in hs:
            h.remove()
    rel = float((y - out["y"]).norm() / out["y"].norm())
    return f"vision last block reproduced: rel err {rel:.4f}; received-attention tokens {recv.numel()}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--ratio", type=float, default=2 / 9)
    ap.add_argument("--methods", nargs="*", default=ENCODER + LAYER)
    ap.add_argument("--attn-impl", default="eager", help="eager: FastV needs the attention weights")
    a = ap.parse_args()
    samples = load_samples(a.split, limit=a.limit)
    model = get_model(a.model, a.model_path, attn_impl=a.attn_impl)
    model.load()

    def score(preds):
        v = [best_iou(p.boxes[0] if p.boxes else None, s.answers) for p, s in zip(preds, samples)]
        return sum(v) / len(v)

    try:
        print(vit_check(model, samples[0]), flush=True)
    except Exception:
        print("vit_check ERROR", traceback.format_exc().splitlines()[-1], flush=True)
    base = [model.predict(s, method="none", retain=1.0, keep_position_ids=False) for s in samples]
    print(f"none: mIoU {score(base):.3f}  errors {sum(p.error is not None for p in base)}", flush=True)
    for name in a.methods:
        if name.startswith("s2prune") and a.model.startswith("internvl"):
            print(f"{name:10s} not applicable to InternVL tiles", flush=True)
            continue
        for policy in ("reindex", "gather"):
            t0 = time.time()
            try:
                comp = get_method(name, a.ratio, pos_policy=policy)
            except ValueError as e:
                print(f"{name:10s} {policy:8s} skipped: {e}", flush=True)
                continue
            preds = [model.predict(s, method=comp.tag, retain=a.ratio, keep_position_ids=comp.keep_position_ids,
                                   compressor=comp) for s in samples]
            errs = [p.error for p in preds if p.error]
            kept = [p.n_visual_tokens_kept / p.n_visual_tokens_full for p in preds
                    if p.n_visual_tokens_kept and p.n_visual_tokens_full]
            stages = ""
            if preds[0].stage_kept:
                stages = " stages " + "/".join(str(len(k)) for k in preds[0].stage_kept)
            if preds[0].stage_merged:
                stages += " recycled " + "/".join(str(len(m)) for m in preds[0].stage_merged)
            print(f"{name:10s} {policy:8s} mIoU {score(preds):.3f}  kept {sum(kept) / max(1, len(kept)):.3f}"
                  f"{stages}  errors {len(errs)}  {time.time() - t0:.0f}s", flush=True)
            for e in errs[:2]:
                print("    ERROR", e, flush=True)
            if comp.stage == "llm_layer" and not errs and a.model.startswith("qwen2.5"):   # scoring: Qwen2.5-VL only
                try:
                    s = samples[0]
                    res = model.score_sequence(s, [s.answers[:1], [[0, 0, 10, 10]]], compressor=comp)
                    lp = [r.total_logprob for r in res]
                    ok = all(math.isfinite(x) for x in lp) and lp[0] > lp[1]
                    print(f"    score_sequence gt {lp[0]:.2f} vs corner box {lp[1]:.2f}  {'ok' if ok else 'CHECK'}",
                          flush=True)
                except Exception:
                    print("    score_sequence ERROR", traceback.format_exc().splitlines()[-1], flush=True)
    print("SMOKE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
