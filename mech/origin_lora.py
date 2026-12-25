"""Root-cause experiment R4 (11-15): is the path of the origin set by training?  A causal test on Qwen2.5-VL-7B.

Two LoRA fine-tunes of the language model on the same grounding samples, same steps, same amount of position-id noise;
they differ only in WHICH visual tokens get the noise:
    jitter   the row ids of the row-0 tokens are moved by a random offset per sample (row 0 becomes an unreliable
             origin; its content and every other token are untouched)
    ctrl     as many random other visual tokens get the same kind of offset (row 0 stays a reliable origin)
    drop     (optional third arm) the row-0 tokens are deleted from the sequence, ids of the others kept
Afterwards the origin attribution probe (given sets + pos_off of sets_v3, analysis.shift_summary / origin_matrix) is
run on both merged models.  Prediction if the path is learned: after `jitter` the row-0 slope and the keep-set gain of
row 0 shrink and the all-visual slope (O channel) or the feature shift (F) grows; after `ctrl` they stay as in the
base model.

Training data: single-target, single-image samples of data/pool.jsonl whose bench_id AND image are not in v2_all.jsonl
(tune / dev / held-out) and whose dataset is not a RefCOCO-family TEST split (the standard benchmarks of Table 2).
LoRA by hand (no extra dependency): rank-r adapters on q_proj and v_proj of every decoder layer, float32 parameters,
merged into the bf16 weights before saving.  Loss: cross-entropy on the official answer string (teacher forcing).

python -m mech.origin_lora --variant jitter --out $E/models/q25_lora_jitter [--n 3000 --rank 16 --lr 1e-4]
"""
from __future__ import annotations

import os
import argparse
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from eval.models import get_model
from eval.models.coords import from_original
from eval.schema import Sample

E = os.environ.get("GRIP_ROOT", ".")
TEST_SPLITS = ("refcoco_testA", "refcoco_testB", "refcocoplus_testA", "refcocoplus_testB", "refcocog_test",
               "grefcoco_testA", "grefcoco_testB")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=dev, dtype=torch.float32) / math.sqrt(rank))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))

    def forward(self, x):
        d = (x.float() @ self.A.T) @ self.B.T
        return self.base(x) + (self.scale * d).to(x.dtype)

    def merge(self):
        with torch.no_grad():
            self.base.weight += (self.scale * (self.B @ self.A)).to(self.base.weight.dtype)
        return self.base


def add_lora(layers, rank, alpha):
    mods = []
    for layer in layers:
        att = layer.self_attn
        for name in ("q_proj", "v_proj"):
            m = LoRALinear(getattr(att, name), rank, alpha)
            setattr(att, name, m)
            mods.append((att, name, m))
    return mods


def training_samples(n, seed):
    used_ids, used_imgs = set(), set()
    for line in open(f"{E}/data/v2_all.jsonl", encoding="utf-8"):
        d = json.loads(line)
        used_ids.add(d["bench_id"])
        used_imgs.update(d["image_paths"])
    by_ds = {}
    for line in open(f"{E}/data/pool.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if (d["bench_id"] in used_ids or d["dataset"] in TEST_SPLITS or len(d["image_paths"]) != 1
                or len(d.get("answers") or []) != 1 or d["image_paths"][0] in used_imgs):
            continue
        by_ds.setdefault(d["dataset"], []).append(d)
    rng = np.random.default_rng(seed)
    out, names = [], sorted(by_ds)
    per = int(math.ceil(n / len(names)))
    for ds in names:                       # equal share per source dataset, as far as it has samples
        rows = by_ds[ds]
        out += [rows[i] for i in rng.choice(len(rows), size=min(per, len(rows)), replace=False)]
    rng.shuffle(out)
    keys = set(Sample.__dataclass_fields__)
    return [Sample(**{k: v for k, v in d.items() if k in keys}) for d in out[:n]], {ds: len(by_ds[ds]) for ds in names}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["jitter", "ctrl", "drop"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen2.5-vl-7b")
    ap.add_argument("--model-path", default=f"{E}/models/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-offset", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-save", action="store_true", help="smoke: train only, do not merge / save")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    m = get_model(a.model, a.model_path, device=a.device, dtype="bfloat16", max_new_tokens=8, attn_impl=None)
    m.load()
    model = m.model
    for p in model.parameters():
        p.requires_grad_(False)
    mods = add_lora(m._decoder_layers(), a.rank, a.alpha)
    params = [p for _, _, mod in mods for p in (mod.A, mod.B)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    samples, pool = training_samples(a.n, a.seed)
    steps = len(samples) // a.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / max(1, steps)))
    print(f"[origin_lora] variant {a.variant}: {len(samples)} samples from {pool}, {len(params)} LoRA tensors, "
          f"{sum(p.numel() for p in params) / 1e6:.1f} M parameters, {steps} optimizer steps", flush=True)
    tok = m.processor.tokenizer
    emb = model.model.get_input_embeddings()
    model.train()
    t0, losses, skipped = time.time(), [], 0
    for it, s in enumerate(samples):
        rng = np.random.default_rng(a.seed * 1_000_003 + zlib.crc32(s.bench_id.encode()) % 1_000_003)
        try:
            with torch.no_grad():
                inputs, metas, grids = m._prepare(s, False)
                embeds, _, vidx, pos = m._prefill_embeds(inputs)
            t, gh, gw = grids[0]
            if t != 1 or vidx.numel() != gh * gw or gh < 3:
                skipped += 1
                continue
            box = from_original(s.answers[0], m.coord_space, metas[0])
            tgt_ids = tok(m._target_text([box], s.prompt), add_special_tokens=False).input_ids + [m.im_end_id]
            tgt = torch.tensor(tgt_ids, device=embeds.device)
            T, Lp = len(tgt_ids), embeds.shape[1]
            seq = torch.cat([embeds, emb(tgt.view(1, -1))], 1)
            tpos = (pos.max() + 1 + torch.arange(T, device=pos.device)).view(1, 1, T).expand(3, 1, T)
            pos = pos.clone()
            d = int(rng.choice([x for x in range(-a.max_offset, a.max_offset + 1) if x != 0]))
            row0 = vidx[:gw]
            if a.variant == "jitter":
                pos[1, 0, row0] += d
            elif a.variant == "ctrl":
                other = vidx[torch.as_tensor(np.sort(rng.choice(np.arange(gw, gh * gw), size=gw, replace=False)),
                                             device=vidx.device)]
                pos[1, 0, other] += d
            full_pos = torch.cat([pos, tpos], -1)
            labels = torch.full((1, Lp + T), -100, dtype=torch.long, device=seq.device)
            labels[0, Lp:] = tgt
            if a.variant == "drop":
                keep = torch.ones(Lp + T, dtype=torch.bool, device=seq.device)
                keep[row0] = False
                seq, full_pos, labels = seq[:, keep], full_pos[..., keep.to(full_pos.device)], labels[:, keep]
            out = model(inputs_embeds=seq, position_ids=full_pos, labels=labels, use_cache=False,
                        attention_mask=torch.ones(1, seq.shape[1], dtype=torch.long, device=seq.device))
            (out.loss / a.accum).backward()
            losses.append(float(out.loss))
        except torch.cuda.OutOfMemoryError:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        if (it + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (it + 1) % 200 == 0 or it + 1 == len(samples):
            print(f"[origin_lora] {a.variant} {it + 1}/{len(samples)} loss(last 200) {np.mean(losses[-200:]):.4f} "
                  f"skipped {skipped} {time.time() - t0:.0f}s", flush=True)
    if a.no_save:
        print("[origin_lora] smoke run: not saved")
        return
    for att, name, mod in mods:
        setattr(att, name, mod.merge())
    model.eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(a.model_path).save_pretrained(out)
    json.dump({"variant": a.variant, "n": len(samples), "skipped": skipped, "rank": a.rank, "alpha": a.alpha,
               "lr": a.lr, "accum": a.accum, "max_offset": a.max_offset, "seed": a.seed, "base": a.model_path,
               "final_loss": float(np.mean(losses[-200:])), "first_loss": float(np.mean(losses[:200])),
               "pool": pool}, open(out / "origin_lora.json", "w"), indent=1)
    print(f"[origin_lora] saved merged model to {out}")


if __name__ == "__main__":
    main()
