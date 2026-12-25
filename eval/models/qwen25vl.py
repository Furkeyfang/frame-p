"""Qwen2.5-VL adapter.

Coordinate space : ABS_PROCESSED  (absolute pixels of the smart-resized image)
Position encoding: M-RoPE (3 x L position ids; image tokens carry a 2-D grid)
Official grounding output: ```json [{"bbox_2d": [x1,y1,x2,y2], "label": "..."}]```

Compression support (all verified on transformers==4.57.1, RTX PRO 6000, 2026-10-22)
-------------------------------------------------------------------------------------
encoder stage : build inputs_embeds + full M-RoPE position ids ourselves, apply the keep-set,
                override `get_rope_index` for the prefill so generate() uses our (gathered or
                re-indexed) ids and the matching rope_deltas.
llm_layer stage: forward pre-hooks on decoder layers >= k gather hidden states, mask and the
                (3, B, L, hd) cos/sin; FastV-style attention is captured from layer k-1 (eager), or, for
                fastv_rows, its one query row is recomputed from layer k-1's input (no maps needed).
encoder+llm_layer (2026-11-07, Nüwa only): the encoder-stage path, then the llm_layer hooks on the survivors
                (_generate_two_stage_pruned); Qwen2.5-VL only.
score_sequence : teacher-forced log-likelihood of candidate answers, with or without compression.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..schema import Sample
from .base import BaseVLM, GenOutput, ScoreResult
from .coords import CoordSpace, ImageMeta, from_original
from . import pruning_utils as pu

# Official grounding prompts (Qwen cookbook, QwenLM/Qwen3-VL cookbooks/2d_grounding.ipynb, checked 2026-10-30):
# single object "Locate the top right brown cake, output its bbox coordinates using JSON format." (the referring
# expression takes the place of "the top right brown cake"); multiple instances 'Locate every instance that belongs
# to the following categories: "...". Report bbox coordinates in JSON format.'  Until 2026-10-30 the harness used
# its own wording ("Locate the {expr} in the image and output its bounding box in JSON format, as a list with one
# element: ..."); every Qwen2.5-VL / Qwen3-VL prediction made before that date is labeled non-official
# and is re-run.
GROUNDING_SINGLE = "Locate {expr}, output its bbox coordinates using JSON format."
GROUNDING_MULTI = 'Locate every instance that belongs to the following categories: "{expr}". Report bbox coordinates in JSON format.'
# The fixed start of a Qwen grounding answer (uncompressed v2_dev: 1370 / 1378 Qwen2.5 and 1293 / 1378 Qwen3 answers
# begin with it; the rest are "There is no ..." refusals).  A compressor with answer_prefix set gets the adapter's
# answer prefix (_answer_prefix_text) appended to the prompt (the model then continues from the first coordinate) and
# prepended to the decoded text (FRAME -qptr / -qpre, eval/methods/frame.py: the prefix's last token is where the model
# is about to point at the target).
ANSWER_PREFIXES = {"qwen-json": '```json\n[\n\t{"bbox_2d": ['}
# PROBE text (2026-11-02): appended after the (optional) forced answer prefix, run through the layers below the pruning
# layer K only -- its rows are dropped at K together with the pruned visual tokens (and from the earlier layers' KV),
# and the decode positions continue as if it had never been there -- so it can serve as a query without changing the
# answer.  'answer' = the answer prefix itself (FRAME -qd<w>: the pointer without forcing the answer start);
# 'x2' = a dummy top-left corner after the forced prefix (FRAME -qx<w>: a pointer about to write x2, the right edge).
PROBE_TEXTS = {"x2": "0, 0,"}


class PromptRepetitionPenalty:
    """The official generation_config's repetition_penalty (Qwen2.5-VL: 1.05) over the PROMPT ids and the generated
    ids, as HF generate(input_ids=...) applies it.  generate(inputs_embeds=...) only sees the generated ids, so before
    2026-10-30 the encoder-stage paths (and the M8 / M8b / given- cells) penalized fewer tokens than the baseline and
    the llm_layer paths.  Every Qwen2.5-VL generate call now disables HF's own penalty and uses this processor with
    the uncompressed prompt ids (pruning removes image-pad copies only, never a distinct id), so all paths decode
    under one rule; on the input_ids paths the result is identical to HF's (same id set, same formula)."""

    def __init__(self, prompt_ids, penalty: float):
        import torch
        self.prompt = torch.unique(prompt_ids.reshape(-1))
        self.penalty = float(penalty)

    def __call__(self, input_ids, scores):
        import torch
        if self.penalty == 1.0:
            return scores
        ids = torch.unique(torch.cat([self.prompt.to(input_ids.device), input_ids[0]]))[None]
        s = torch.gather(scores, 1, ids)
        s = torch.where(s < 0, s * self.penalty, s / self.penalty)
        return scores.scatter(1, ids, s)


class FirstLogitTimer:
    """GRIP_TTFT=1 only (11-08, efficiency benchmark E1): on its first call, i.e. once the prefill has produced the
    first logits, synchronize the device and store time.perf_counter() on the adapter (owner._t_first), from which
    BaseVLM.predict derives ttft_s.  Returns the scores unchanged, so decoding is not affected."""

    def __init__(self, owner):
        self.owner = owner

    def __call__(self, input_ids, scores):
        if getattr(self.owner, "_t_first", None) is None:
            import torch
            if scores.is_cuda:
                torch.cuda.synchronize(scores.device)
            self.owner._t_first = time.perf_counter()
        return scores


def mark_first_logits(owner, logits) -> None:
    """GRIP_TTFT=1 only (11-23): FirstLogitTimer's clock read for the hand-written greedy loops, which do not go
    through generate() and so never call a logits processor (Qwen3-VL encoder-stage pruning, InternVL pruned paths).
    Call it on the prefill's last-position logits; it only synchronizes the device and reads the clock."""
    if os.environ.get("GRIP_TTFT") == "1" and getattr(owner, "_t_first", None) is None:
        import torch
        if logits.is_cuda:
            torch.cuda.synchronize(logits.device)
        owner._t_first = time.perf_counter()


class Qwen25VL(BaseVLM):
    name = "qwen2.5-vl"
    coord_space = CoordSpace.ABS_PROCESSED
    supports_multi_image = True

    def __init__(self, model_path: str, min_pixels: int = 256 * 28 * 28, max_pixels: int = 1280 * 28 * 28,
                 fixed_side: Optional[int] = None, **kw):
        super().__init__(model_path, **kw)
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        # fixed_side: every image bicubically resized to fixed_side x fixed_side before the processor (S2Prune's
        # official protocol, s2prune/qwen.py prepare_input: 672 x 672 = 576 tokens); None = native resolution
        self.fixed_side = fixed_side

    # ------------------------------------------------------------------ lifecycle
    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        dtype = getattr(torch, self.dtype)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path, dtype=dtype, device_map=self.device,
            attn_implementation=self.attn_impl or "sdpa",
        ).eval()
        # The processor must NOT re-resize what qwen_vl_utils already produced (it would re-upscale the
        # resize-down baseline to its own min_pixels).  Give it the widest range and control the actual
        # size per image through the message dicts in _prepare().
        self.processor = AutoProcessor.from_pretrained(self.model_path, min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28)
        ip = self.processor.image_processor
        for attr, val in (("min_pixels", 4 * 28 * 28), ("max_pixels", 16384 * 28 * 28)):
            if hasattr(ip, attr):
                setattr(ip, attr, val)
        if hasattr(ip, "size") and isinstance(ip.size, dict):
            ip.size = {"shortest_edge": 4 * 28 * 28, "longest_edge": 16384 * 28 * 28}
        self.image_token_id = self.model.config.image_token_id
        self.merge = self.model.config.vision_config.spatial_merge_size   # 2
        self.patch = self.model.config.vision_config.patch_size           # 14
        self.im_end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _decode(self, prompt_ids) -> Dict[str, Any]:
        """generate() kwargs shared by every path: greedy (the official config samples at T = 1e-6), and the official
        repetition penalty over prompt + generated ids (PromptRepetitionPenalty).  With GRIP_TTFT=1 (11-08, efficiency
        benchmark) a FirstLogitTimer also records when the first logits exist; it only reads the clock."""
        from transformers import LogitsProcessorList
        pen = getattr(self.model.generation_config, "repetition_penalty", None) or 1.0
        procs = [PromptRepetitionPenalty(prompt_ids, pen)]
        if os.environ.get("GRIP_TTFT") == "1":
            procs.append(FirstLogitTimer(self))
        return dict(do_sample=False, repetition_penalty=1.0, logits_processor=LogitsProcessorList(procs))

    def _penalize(self, logits, prompt_ids, gen):
        """the same rule for the hand-written decoding loops (logits: (V,))."""
        import torch
        pen = getattr(self.model.generation_config, "repetition_penalty", None) or 1.0
        g = torch.tensor([gen], dtype=torch.long, device=logits.device)
        return PromptRepetitionPenalty(prompt_ids, pen)(g, logits[None])[0]

    # ------------------------------------------------------------------ prompts
    def build_messages(self, sample: Sample, multi_box: bool) -> List[Dict[str, Any]]:
        tmpl = GROUNDING_MULTI if multi_box else GROUNDING_SINGLE
        content = [{"type": "image", "image": p} for p in sample.image_paths]
        content.append({"type": "text", "text": tmpl.format(expr=sample.prompt)})
        return [{"role": "user", "content": content}]

    def _answer_prefix_text(self, sample: Sample, multi_box: bool) -> str:
        """The fixed start of this model's grounding answer (see ANSWER_PREFIXES)."""
        return ANSWER_PREFIXES["qwen-json"]

    def _probe_text(self, sample: Sample, multi_box: bool, key: str) -> str:
        """Text of the dropped probe `key` (PROBE_TEXTS; 'answer' = this model's answer prefix)."""
        return self._answer_prefix_text(sample, multi_box) if key == "answer" else PROBE_TEXTS[key]

    def _after_probe_drop(self, n: int) -> None:
        """The probe's n rows left the sequence at the pruning layer: decode positions (HF: cache_position +
        rope_deltas) must continue from the last kept token, not after the probe."""
        m = self.model.model
        if getattr(m, "rope_deltas", None) is not None:
            m.rope_deltas = m.rope_deltas - n

    def _target_text(self, boxes_model_space: Sequence[Sequence[float]], label: str) -> str:
        """The exact string the model emits for these boxes (what generate() produces)."""
        items = [{"bbox_2d": [int(round(v)) for v in b], "label": label} for b in boxes_model_space]
        return "```json\n" + json.dumps(items) + "\n```"

    # ------------------------------------------------------------------ preprocessing
    def _prepare(self, sample: Sample, multi_box: bool, max_pixels: Optional[int] = None,
                 resize_ratio: Optional[float] = None, answer_prefix: Optional[str] = None,
                 probe: Optional[str] = None):
        """resize_ratio: resize-down baseline matched to THIS image's own token count
        (target pixels = ratio x pixels the image would get at full setting), so the token
        budget equals what a pruning method keeps at the same ratio.  answer_prefix: text appended after the
        generation prompt, probe: text appended after it (dropped at the pruning layer, PROBE_TEXTS); the token count
        of both is left in self._answer_prefix_len and the probe's alone in self._probe_len (0 without them)."""
        from qwen_vl_utils import process_vision_info
        from .coords import smart_resize_qwen
        messages = self.build_messages(sample, multi_box)
        if self.fixed_side:
            if resize_ratio is not None or max_pixels is not None:
                raise ValueError("fixed_side cannot be combined with resize_ratio / max_pixels")
            from PIL import Image
            s = int(self.fixed_side)
            for c in messages[0]["content"]:
                if c["type"] == "image":
                    with Image.open(c["image"]) as im:
                        c["image"] = im.convert("RGB").resize((s, s), resample=Image.Resampling.BICUBIC)
                    c["min_pixels"] = c["max_pixels"] = s * s
        elif resize_ratio is not None:
            per_image = []
            for i in range(len(sample.image_paths)):
                hb, wb = smart_resize_qwen(sample.heights[i], sample.widths[i], factor=self.patch * self.merge,
                                           min_pixels=self.min_pixels, max_pixels=self.max_pixels)
                per_image.append(max(4 * (self.patch * self.merge) ** 2, int(resize_ratio * hb * wb)))
            k = 0
            for c in messages[0]["content"]:
                if c["type"] == "image":   # ratio > 1 (up<f>- probe): min = max, so images below the cap are enlarged
                    c["max_pixels"] = per_image[k]
                    c["min_pixels"] = per_image[k] if resize_ratio > 1 else (self.patch * self.merge) ** 2; k += 1
        else:
            for c in messages[0]["content"]:
                if c["type"] == "image":
                    c["min_pixels"] = self.min_pixels
                    c["max_pixels"] = max_pixels if max_pixels is not None else self.max_pixels
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self._answer_prefix_len = self._probe_len = 0
        if answer_prefix or probe:
            tok = self.processor.tokenizer
            n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])          # noqa: E731
            forced = text + (answer_prefix or "")
            self._answer_prefix_len = n(forced + (probe or "")) - n(text)
            self._probe_len = n(forced + (probe or "")) - n(forced)
            text = forced + (probe or "")
        # image_patch_size = the model's patch (14 / 16): qwen-vl-utils then resizes to multiples of patch x merge once, as
        # the official processor would.  Before 2026-10-30 the default 14 was used for Qwen3-VL too, so its images
        # were resized to a multiple of 28 here and again to a multiple of 32 by the processor (two resamplings).
        images, videos = process_vision_info(messages, image_patch_size=self.patch)
        self._last_images = images      # the resized PIL images the processor got (E2 feature shift re-encodes them)
        inputs = self.processor(text=[text], images=images, videos=videos, return_tensors="pt").to(self.model.device)
        metas, grids = [], []
        for i, thw in enumerate(inputs["image_grid_thw"].tolist()):
            t, h, w = thw
            metas.append(ImageMeta(orig_w=sample.widths[i], orig_h=sample.heights[i],
                                   proc_w=w * self.patch, proc_h=h * self.patch,
                                   grid_h=h // self.merge, grid_w=w // self.merge))
            grids.append((t, h // self.merge, w // self.merge))
        return inputs, metas, grids

    @staticmethod
    def _spans(grids):
        spans, off = [], 0
        for (t, h, w) in grids:
            spans.append((off, off + t * h * w)); off += t * h * w
        return spans, off

    # ------------------------------------------------------------------ baseline
    def generate_baseline(self, sample: Sample, multi_box: bool, max_pixels: Optional[int] = None,
                          resize_ratio: Optional[float] = None) -> GenOutput:
        import torch
        inputs, metas, grids = self._prepare(sample, multi_box, max_pixels, resize_ratio)
        n_vis = int((inputs["input_ids"] == self.image_token_id).sum())
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, **self._decode(inputs["input_ids"]))
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return GenOutput(text=text, metas=metas, n_visual_full=n_vis, n_visual_kept=n_vis,
                         ttft_s=None, extra={"gen_time": time.perf_counter() - t0, "grids": [list(g) for g in grids]})

    # ------------------------------------------------------------------ compressed
    def generate_compressed(self, sample: Sample, multi_box: bool, compressor) -> GenOutput:
        if compressor.stage == "input":
            return self.generate_baseline(sample, multi_box, resize_ratio=compressor.ratio)
        if compressor.stage == "encoder":
            return self._generate_encoder_pruned(sample, multi_box, compressor)
        if compressor.stage == "llm_layer":
            return self._generate_layer_pruned(sample, multi_box, compressor)
        if compressor.stage == "encoder+llm_layer":          # Nüwa (2026-11-07); refuses every model but Qwen2.5-VL
            return self._generate_two_stage_pruned(sample, multi_box, compressor)
        raise NotImplementedError(f"stage {compressor.stage} on {self.name}")

    # .................................................................. encoder stage
    def _prefill_embeds(self, inputs):
        """Replicates the first half of Qwen2_5_VLModel.forward: text embeds + image features
        merged, plus the full M-RoPE position ids (3, 1, L)."""
        import torch
        m = self.model.model  # Qwen2_5_VLModel (has .visual, .language_model, .get_rope_index)
        input_ids = inputs["input_ids"]
        embeds = m.get_input_embeddings()(input_ids)
        image_embeds = m.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
        image_embeds = torch.cat(image_embeds, dim=0) if isinstance(image_embeds, (list, tuple)) else image_embeds
        vis_mask = input_ids[0] == self.image_token_id
        visual_seq_idx = torch.nonzero(vis_mask).squeeze(-1)
        embeds[0, visual_seq_idx] = image_embeds.to(embeds.dtype)
        position_ids, rope_deltas = m.get_rope_index(input_ids, inputs["image_grid_thw"], None,
                                                     inputs.get("attention_mask"))
        return embeds, image_embeds, visual_seq_idx, position_ids

    def _vit_last_attention(self, store, grid_thw):
        """VisionZip's Qwen2.5-VL criterion, from the official port (dvlab-research/VisionZip @8f86b55,
        Qwen2_5_VL/qwen2_5vl_visionzip.py, Qwen2_5_VLVisionAttention.forward with return_logits and
        Qwen2_5_VisionTransformerPretrainedModel.forward lines 605-613): eager attention of the LAST vision block
        (full attention within each image), averaged over heads, summed over queries (= attention each patch
        RECEIVES), averaged over the 4 patches of a merge unit, reordered from window order to raster order; keys of
        that block averaged the same way and over heads.  `store` holds the block's attention inputs captured by a
        pre-hook (normed hidden, cu_seqlens, position embeddings).  -> (received (N,), keys (N, head_dim))."""
        import math
        import torch
        apply_rotary_pos_emb_vision = self._vision_rope()
        vis = self.model.model.visual
        attn = vis.blocks[-1].attn
        x = store["hidden"]
        S = x.shape[0]
        q, k, _ = attn.qkv(x).reshape(S, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = store["position_embeddings"]
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k = q.transpose(0, 1), k.transpose(0, 1)                      # (heads, S, head_dim)
        cu = [int(c) for c in store["cu_seqlens"].tolist()]
        recv = torch.zeros(S, dtype=q.dtype, device=x.device)
        for a, b in zip(cu[:-1], cu[1:]):                                 # block-diagonal mask = per image
            w = torch.matmul(q[:, a:b], k[:, a:b].transpose(1, 2)) / math.sqrt(q.shape[-1])
            # official eager path (line 298): float32 softmax cast back to q's dtype; the head mean, query sum and
            # 2x2 mean then run in that dtype (float32 throughout before 2026-10-30)
            w = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
            recv[a:b] = w.mean(0).sum(0)
        unit = self._merge_unit()
        reverse = self._vit_raster_order(grid_thw, S // unit, x.device)
        recv = recv.view(S // unit, unit).mean(-1)[reverse]
        keys = k.reshape(k.shape[0], S // unit, unit, k.shape[-1]).mean(2)[:, reverse].mean(0)
        return recv, keys

    def _vision_rope(self):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
        return apply_rotary_pos_emb_vision

    def _merge_unit(self) -> int:
        vis = self.model.model.visual
        return getattr(vis, "spatial_merge_unit", vis.spatial_merge_size ** 2)

    def _vit_raster_order(self, grid_thw, n_units: int, device):
        """Permutation from the vision blocks' merge-unit order to raster order: Qwen2.5-VL processes merge units in
        window order (get_window_index) and puts the merger output back with argsort(window_index)."""
        import torch
        window_index, _ = self.model.model.visual.get_window_index(grid_thw)
        return torch.argsort(window_index)

    def _vit_merger_input(self, x, grid_thw):
        """Input of the PatchMerger (the projector) per merged token: its 4 patches concatenated, (N, 4C), in raster
        order.  The vision tower permutes merge units into window order before the blocks and the merger output is
        put back with argsort(window_index); the same permutation is undone here.  VisPruner's 'features handed to
        the projector'."""
        unit = self._merge_unit()
        return x.reshape(x.shape[0] // unit, -1)[self._vit_raster_order(grid_thw, x.shape[0] // unit, x.device)]

    def _encoder_prune(self, sample, inputs, metas, grids, compressor, block_ok: bool = False):
        """-> (pruned embeds, pruned position ids, keep (visual idx), n_visual_full)

        Given-set mechanism ops (eval/methods/given.py, P9), applied after override / blank and the keep-set (whose
        "add" GivenSet already ran): copy_src -- kept token i's LLM-input embedding := the ORIGINAL one of token j
        (before override / blank); pos_src (gather) -- token i's M-RoPE ids := token j's original ids; order -- the
        kept visual slots of the pruned sequence are refilled in the given order, each token carrying its own embedding
        and ids (text positions unchanged).  block is not applied here: its keys and query rows are mapped to
        pruned-sequence positions and left in self._last_block for _generate_encoder_pruned, the only caller that
        passes block_ok (elsewhere GivenSet refuses the op, as it refuses copy_src / order when a subclass generates
        on its own, e.g. Qwen3-VL whose DeepStack features they would not move).  self._last_given = (given_added,
        given_ops) of this call; self._last_order = the kept visual tokens in pruned-sequence slot order (the given
        "order", else None: raster order = keep), so a caller that labels per-slot outputs uses it, not keep."""
        import torch
        from ..methods.base import CompressionContext
        from ..methods.given import ADAPTER_OPS
        vit_store, vit_hooks = {}, []
        # Nüwa (2026-11-07): vision blocks whose outputs are captured; asked before any hook exists (it may raise)
        mid_ids = (list(compressor.vit_mid_blocks(len(self.model.model.visual.blocks)))
                   if getattr(compressor, "needs_vit_mid_features", False) else [])
        if getattr(compressor, "needs_vit_attention", False):
            def _capture(mod, args, kwargs):
                vit_store.update(hidden=kwargs.get("hidden_states", args[0] if args else None),
                                 cu_seqlens=kwargs.get("cu_seqlens", args[1] if len(args) > 1 else None),
                                 position_embeddings=kwargs.get("position_embeddings"))
            vit_hooks.append(self.model.model.visual.blocks[-1].attn.register_forward_pre_hook(_capture, with_kwargs=True))
        if getattr(compressor, "needs_vit_features", False):
            def _capture_merger(mod, args, kwargs):
                vit_store["merger_in"] = kwargs.get("x", args[0] if args else None)
            vit_hooks.append(self.model.model.visual.merger.register_forward_pre_hook(_capture_merger, with_kwargs=True))
        # Nüwa (2026-11-07; nothing below runs for a compressor without these attributes): the outputs of the vision
        # blocks mid_ids (needs_vit_mid_features, in the blocks' window order), and the vision attention implementation
        # for this forward (vit_attn_impl; restored afterwards)
        vit_mid: List[Any] = []
        if mid_ids:
            blocks = self.model.model.visual.blocks

            def _capture_mid(mod, args, output):
                vit_mid.append(output[0] if isinstance(output, tuple) else output)
            vit_hooks += [blocks[i].register_forward_hook(_capture_mid) for i in mid_ids]
        vit_cfgs = self._vision_attn_configs() if getattr(compressor, "vit_attn_impl", None) else []
        vit_impl0 = [c._attn_implementation for c in vit_cfgs]
        try:
            for c in vit_cfgs:
                c._attn_implementation = compressor.vit_attn_impl
            embeds, image_embeds, visual_seq_idx, position_ids = self._prefill_embeds(inputs)
        finally:
            for h in vit_hooks:
                h.remove()
            for c, old in zip(vit_cfgs, vit_impl0):
                c._attn_implementation = old
        spans, n_full = self._spans(grids)
        ctx = CompressionContext(
            stage="encoder", ratio=compressor.ratio, sample=sample, metas=metas,
            visual=image_embeds, image_spans=spans, grids=grids,
            text=embeds[0, ~(inputs["input_ids"][0] == self.image_token_id)],
            vit_cls_attn=None,  # Qwen ViT has no [CLS]; VisionZip-style methods must adapt
            seed=compressor.seed, extra={"visual_seq_idx": visual_seq_idx},
        )
        own = type(self)._generate_encoder_pruned is Qwen25VL._generate_encoder_pruned
        # seq_off / feat_src (E2): applied here for every subclass; feat_src also moves Qwen3-VL's DeepStack rows
        ctx.extra["given_ops_supported"] = {op for op in ADAPTER_OPS
                                            if op in ("pos_src", "pos_off", "seq_off", "feat_src")
                                            or (op == "block" and block_ok)
                                            or (op in ("copy_src", "order") and own)}
        # exact IVC scores (IVC-Prune, ICLR 2026): mean over M-RoPE axes and head dims of the actual
        # cos / sin at each visual token's position (includes the text-prefix offset, unlike the
        # grid approximation in methods/position.py which is only a fallback).
        ids = inputs["input_ids"][0]
        vend = torch.nonzero(ids == self.model.config.vision_end_token_id).squeeze(-1)
        if vend.numel():            # the user instruction: text after the last image up to <|im_end|> (CDPruner)
            a = int(vend[-1]) + 1
            stop = torch.nonzero(ids[a:] == self.im_end_id).squeeze(-1)
            b = a + int(stop[0]) if stop.numel() else ids.shape[0]
            ctx.extra["instruction_embeds"] = embeds[0, a:b]
        cos, sin = self._rotary()(embeds, position_ids)   # (3, 1, L, hd) for M-RoPE, (1, L, hd) otherwise
        ctx.extra["ivc_cos"], ctx.extra["ivc_sin"] = _ivc_scores(cos, sin, visual_seq_idx)
        if "hidden" in vit_store:
            ctx.extra["vit_attn_received"], ctx.extra["vit_keys"] = self._vit_last_attention(vit_store, inputs["image_grid_thw"])
        if "merger_in" in vit_store:
            ctx.extra["vit_features"] = self._vit_merger_input(vit_store["merger_in"], inputs["image_grid_thw"])
        if vit_mid:     # official Nüwa: merger(mean of the block outputs), NOT put back into raster order (see nuwa.py)
            ctx.extra["vit_mid_merged"] = self.model.model.visual.merger(torch.stack(vit_mid, 0).mean(0))
        compressor.check_requirements(ctx)
        keep = compressor.select(ctx)
        copy_src = ctx.extra.get("given_copy_src") or []
        orig_vis = embeds[0, visual_seq_idx] if copy_src else None       # a copy: original LLM-input visual embeddings
        # methods that MERGE (VisionZip contextual tokens) return replacement embeddings for some kept tokens
        override = ctx.extra.get("embed_override") or {}
        self._last_override_members = ctx.extra.get("embed_override_members") or {}
        if override:
            embeds = embeds.clone()
            for vi, vec in override.items():
                embeds[0, visual_seq_idx[vi]] = vec.to(embeds.dtype)
        # given sets (P2b skeleton-vs-content): blanked tokens stay in place (same positions and order) but carry the
        # mean LLM-input embedding of all visual tokens of their image instead of their own
        blank = sorted(int(i) for i in (ctx.extra.get("embed_blank") or []))
        self._last_blank = blank
        if blank:
            embeds = embeds.clone()
            bt = torch.as_tensor(blank, dtype=torch.long)
            for (s, e) in spans:
                sel = bt[(bt >= s) & (bt < e)]
                if sel.numel():
                    mean = image_embeds[s:e].float().mean(0).to(embeds.dtype)
                    embeds[0, visual_seq_idx[sel.to(visual_seq_idx.device)]] = mean
        if copy_src:
            embeds = embeds.clone()
            dst = torch.as_tensor([i for i, _ in copy_src], dtype=torch.long, device=visual_seq_idx.device)
            src = torch.as_tensor([j for _, j in copy_src], dtype=torch.long, device=orig_vis.device)
            embeds[0, visual_seq_idx[dst]] = orig_vis[src]
        feat = ctx.extra.get("given_feat_src")
        if feat:                    # E2 feature shift: kept token i := token j of a padded re-encoding (ids unchanged)
            embeds = self._apply_feat_src(embeds, visual_seq_idx, spans, grids, feat, ctx.extra.get("given_ops"))
        keep_seq = pu.sequence_keep_index(embeds.shape[1], visual_seq_idx.tolist(), keep).to(embeds.device)
        new_embeds = embeds[:, keep_seq]
        self._coarse_metas = None
        if getattr(compressor, "pos_policy", None) == "coarsen":
            s = pu.coarsen_factor(compressor.ratio)
            plist, coarse = pu.coarsen_position_list(keep_seq.tolist(), visual_seq_idx.tolist(), spans, grids, s)
            new_pos = torch.tensor(plist, dtype=position_ids.dtype, device=embeds.device).T.reshape(3, 1, -1)
            # the model now "sees" a (h' x w')-cell image: its absolute pixel outputs refer to that size
            cell = self.patch * self.merge
            self._coarse_metas = [dataclasses.replace(m, proc_w=cw * cell, proc_h=ch * cell)
                                  for m, (ch, cw) in zip(metas, coarse)]
        else:
            new_pos = pu.gather_positions(position_ids, keep_seq, compressor.keep_position_ids)
        self._last_given = (ctx.extra.get("given_added"), ctx.extra.get("given_ops"))
        self._last_block = None
        pos_src, order = ctx.extra.get("given_pos_src") or [], ctx.extra.get("given_order")
        pos_off = ctx.extra.get("given_pos_off") or []
        self._last_order = None if order is None else [int(v) for v in order]
        blocks = ctx.extra.get("given_block") or []
        if pos_src or pos_off or order is not None or blocks:
            new_embeds, new_pos, self._last_block = self._apply_given_ops(
                new_embeds, new_pos, position_ids, keep_seq, visual_seq_idx, keep, pos_src, order, blocks, pos_off)
        seq_off = ctx.extra.get("given_seq_off") or []
        if seq_off:                 # E2: move the ids of a token before the image (e.g. <|vision_start|>)
            new_pos = self._apply_seq_off(new_pos, keep_seq, visual_seq_idx, spans, inputs["input_ids"][0], seq_off,
                                          ctx.extra.get("given_ops"))
        return new_embeds, new_pos, keep, n_full

    # .................................................................. E2 origin attribution probe (11-14)
    def _apply_seq_off(self, new_pos, keep_seq, visual_seq_idx, spans, input_ids, seq_off, ops):
        """Given-set seq_off: the non-visual token at sequence offset rel (< 0) from the image's first token keeps its
        own M-RoPE ids plus (dt, dh, dw).  Single image only (GivenSet checks); the token must not be visual and must be
        in the pruned sequence (tokens before the image are never pruned).  Its token id goes into the given_ops record
        (seq_off_token_ids), so every output row says which token moved."""
        import torch
        if new_pos.shape[0] != 3:
            raise ValueError(f"given-set seq_off needs 3-axis M-RoPE position ids, got shape {tuple(new_pos.shape)}")
        first = int(visual_seq_idx[spans[0][0]])
        new_pos, tok_ids = new_pos.clone(), []
        for rel, dt, dh, dw in seq_off:
            orig = first + rel
            if orig < 0 or int(input_ids[orig]) == self.image_token_id:
                raise ValueError(f"given-set seq_off: sequence offset {rel} from the image is not a text token")
            slot = int(torch.searchsorted(keep_seq, torch.as_tensor([orig], device=keep_seq.device))[0])
            if slot >= keep_seq.numel() or int(keep_seq[slot]) != orig:
                raise RuntimeError(f"given-set seq_off: token {orig} is not in the pruned sequence")
            new_pos[:, ..., slot] += torch.as_tensor([dt, dh, dw], dtype=new_pos.dtype,
                                                     device=new_pos.device).view(3, *([1] * (new_pos.dim() - 2)))
            tok_ids.append(int(input_ids[orig]))
        if ops is not None:
            ops["seq_off_token_ids"] = tok_ids
        return new_pos

    def _alt_pixel_inputs(self, image):
        """(pixel_values, image_grid_thw) of one already-resized PIL image, with no further resize (do_resize=False:
        the image is a multiple of patch x merge by construction)."""
        ip = self.processor.image_processor
        enc = ip(images=[image], do_resize=False, return_tensors="pt")
        return enc["pixel_values"].to(self.model.device), enc["image_grid_thw"].to(self.model.device)

    def _image_features(self, pixel_values, grid_thw):
        """-> (visual embeddings (N, D) in raster order, DeepStack list or None)."""
        import torch
        e = self.model.model.get_image_features(pixel_values, grid_thw)
        return (torch.cat(e, 0) if isinstance(e, (list, tuple)) else e), None

    def _apply_feat_src(self, embeds, visual_seq_idx, spans, grids, feat, ops):
        """Given-set feat_src (E2 feature shift): re-encode the image this sample's processor got with `top` / `bottom`
        blank merge-rows (the processor's mean colour = zero after normalisation), then kept token i's LLM-input
        embedding := token j of that encoding (and, on Qwen3-VL, its DeepStack rows).  Position ids are untouched."""
        import torch
        from PIL import Image
        if len(self._last_images) != 1 or len(grids) != 1:
            raise ValueError("given-set feat_src needs a single-image sample")
        top, bottom = feat["pad"]
        t, gh, gw = grids[0]
        cell = self.patch * self.merge
        im = self._last_images[0]
        if (im.height, im.width) != (gh * cell, gw * cell):
            raise RuntimeError(f"feat_src: resized image {im.size} does not match the grid {gh} x {gw} x {cell}")
        mean = tuple(int(round(255 * v)) for v in self.processor.image_processor.image_mean)
        alt = Image.new("RGB", (im.width, im.height + (top + bottom) * cell), mean)
        alt.paste(im, (0, top * cell))
        pv, thw = self._alt_pixel_inputs(alt)
        at, ah, aw = [int(v) for v in thw[0].tolist()]
        if (ah // self.merge, aw // self.merge) != (gh + top + bottom, gw):
            raise RuntimeError(f"feat_src: re-encoded grid {(ah // self.merge, aw // self.merge)} != "
                               f"{(gh + top + bottom, gw)}")
        alt_e, alt_ds = self._image_features(pv, thw)
        n_alt = alt_e.shape[0]
        dst = [i for i, _ in feat["pairs"]]
        src = [j for _, j in feat["pairs"]]
        if src and max(src) >= n_alt:
            raise ValueError(f"feat_src: source index {max(src)} outside the re-encoded grid ({n_alt} tokens)")
        if dst:
            embeds = embeds.clone()
            dt_ = torch.as_tensor(dst, dtype=torch.long, device=visual_seq_idx.device)
            st_ = torch.as_tensor(src, dtype=torch.long, device=alt_e.device)
            embeds[0, visual_seq_idx[dt_]] = alt_e[st_].to(embeds.dtype)
            ds = getattr(self, "_last_deepstack", None)
            if ds is not None:
                if alt_ds is None:
                    raise RuntimeError("feat_src: this model has DeepStack features but the re-encoding returned none")
                new_ds = []
                for d, a in zip(ds, alt_ds):
                    d = d.clone()
                    d[dt_.to(d.device)] = a[st_.to(a.device)].to(d.dtype)
                    new_ds.append(d)
                self._last_deepstack = new_ds
        if ops is not None:
            ops["feat_alt_grid"] = [gh + top + bottom, gw]
        return embeds

    def _apply_given_ops(self, new_embeds, new_pos, position_ids, keep_seq, visual_seq_idx, keep, pos_src, order,
                         blocks, pos_off=()):
        """pos_src / order / block of a given set on the pruned sequence (see _encoder_prune).  slot[v] = position of
        kept visual token v in the pruned sequence (searchsorted of its original position in keep_seq; after order,
        where the token now sits).  Every block entry becomes {"cols": key slots, "rows": (L,) bool prefill query rows
        (class minus keys), "text": generated tokens are queries, "lo", "hi"}, one without keys (or with an empty query
        class) too: it masks nothing but its layers still get the explicit mask, i.e. the same attention kernel as a
        masking entry (sdpa with a mask cannot use the flash kernel the unhooked is_causal path may use on the GPU), so
        all lines of a block cell run the same kernels and such a line is the cell's kernel placebo.  Every entry's
        layer range is checked against the decoder depth and the attention implementation must take an arbitrary
        additive mask.  -> (embeds, position ids, block entries or None)."""
        import torch
        dev = new_embeds.device
        kt = torch.as_tensor(keep, dtype=torch.long, device=visual_seq_idx.device)
        slot = dict(zip(keep, torch.searchsorted(keep_seq, visual_seq_idx[kt].to(keep_seq.device)).tolist()))
        if pos_src:
            new_pos = new_pos.clone()
            for i, j in pos_src:
                new_pos[..., slot[i]] = position_ids[..., int(visual_seq_idx[j])].to(new_pos.device)
        if pos_off:                 # M1 anchor shift: own (or pos_src) ids + (dt, dh, dw) on the M-RoPE axes
            if new_pos.shape[0] != 3:
                raise ValueError(f"given-set pos_off needs 3-axis M-RoPE position ids, got shape {tuple(new_pos.shape)}")
            new_pos = new_pos.clone()
            for i, dt, dh, dw in pos_off:
                new_pos[:, ..., slot[i]] += torch.as_tensor([dt, dh, dw], dtype=new_pos.dtype,
                                                            device=new_pos.device).view(3, *([1] * (new_pos.dim() - 2)))
        if order is not None:
            dst = torch.as_tensor([slot[v] for v in keep], dtype=torch.long, device=dev)
            src = torch.as_tensor([slot[v] for v in order], dtype=torch.long, device=dev)
            new_embeds, new_pos = new_embeds.clone(), new_pos.clone()
            new_embeds[:, dst] = new_embeds[:, src]
            new_pos[..., dst] = new_pos[..., src.to(new_pos.device)]
            slot = {v: slot[keep[k]] for k, v in enumerate(order)}
        if not blocks:
            return new_embeds, new_pos, None
        n_layers = len(self._decoder_layers())
        impl = self._llm_attn_impl()
        if impl not in ("sdpa", "eager"):
            raise NotImplementedError(f"given-set 'block' needs an attention implementation that takes an arbitrary "
                                      f"additive 4-D mask (sdpa or eager); got {impl!r} (flash_attention_2 cannot)")
        L = new_embeds.shape[1]
        vis_rows = torch.zeros(L, dtype=torch.bool, device=dev)
        vis_rows[torch.as_tensor(list(slot.values()), dtype=torch.long, device=dev)] = True
        entries = []
        for b in blocks:
            lo, hi = b["layers"]
            if not 0 <= lo < hi <= n_layers:
                raise ValueError(f"given-set block layers [{lo}, {hi}] outside 0 <= lo < hi <= {n_layers} (decoder depth)")
            cols = torch.as_tensor([slot[v] for v in b["keys"]], dtype=torch.long, device=dev)
            rows = torch.zeros(L, dtype=torch.bool, device=dev)
            if b["queries"] in ("image", "all"):
                rows |= vis_rows
            if b["queries"] in ("text", "all"):
                rows |= ~vis_rows
            rows[cols] = False
            entries.append({"cols": cols, "rows": rows, "text": b["queries"] != "image", "lo": lo, "hi": hi})
        return new_embeds, new_pos, entries

    def _llm_attn_impl(self) -> str:
        return self._decoder_layers()[0].self_attn.config._attn_implementation

    def _install_block_hooks(self, entries, prompt_len: int):
        """Forward pre-hooks applying given-set block entries (_apply_given_ops) in decoder layers lo <= l < hi, at the
        prefill and at every decode step of generate().  transformers 4.57.1 (Qwen2_5_VLTextModel.forward): every layer
        gets the one mask create_causal_mask made -- None under sdpa for batch 1 without padding (is_causal shortcut,
        prefill and decode alike), a 4-D float mask (0 / finfo.min) under eager -- and cache_position, the absolute
        positions of the current queries.  A blocked layer gets instead an additive (B, 1, q, past + q) float mask:
        allowed = the incoming mask (causal from cache_position when None) minus, for each active entry, its query
        rows x key columns, masked with finfo.min (weight exactly 0 after softmax); queries at positions >= prompt_len
        are generated tokens (class text).  Key tokens stay queries' keys only in other entries and layers, so no row is
        ever fully masked.  An entry without keys or query rows masks nothing, but its layers still get the explicit
        mask (equal to the causal one: the kernel placebo).  Layers outside every range keep the incoming mask.
        Returns the hook handles."""
        import torch
        layers = self._decoder_layers()
        cache: Dict[Any, Any] = {}

        def mask_for(active, hidden, kwargs):
            cp = kwargs.get("cache_position")
            if cp is None:
                raise RuntimeError("given-set block hooks need cache_position in the decoder-layer kwargs")
            q, dev = hidden.shape[1], hidden.device
            step = (int(cp[0]), q)
            if cache.get("step") != step:
                cache.clear()
                cache["step"] = step
            if active in cache:
                return cache[active]
            cp = cp.to(dev)
            Lk = int(cp[-1]) + 1
            am = kwargs.get("attention_mask")
            if am is not None and am.dim() == 4:
                am = am[:, :, :, :Lk].to(dev)
                allowed = am if am.dtype == torch.bool else am > torch.finfo(am.dtype).min / 2
                allowed = allowed.expand(hidden.shape[0], 1, q, Lk).clone()
            else:
                cols = torch.arange(Lk, device=dev)
                allowed = (cols[None, :] <= cp[:, None])[None, None].expand(hidden.shape[0], 1, q, Lk).clone()
            inside = cp < prompt_len
            for e in (entries[i] for i in active):
                if not e["cols"].numel():
                    continue
                isq = torch.full((q,), e["text"], dtype=torch.bool, device=dev)
                isq[inside] = e["rows"].to(dev)[cp[inside]]
                r = torch.nonzero(isq).squeeze(-1)
                if r.numel():
                    allowed[:, :, r[:, None], e["cols"].to(dev)[None, :]] = False
            m = torch.zeros(allowed.shape, dtype=hidden.dtype, device=dev).masked_fill(~allowed, torch.finfo(hidden.dtype).min)
            cache[active] = m
            return m

        def hook_for(active):
            def hook(module, args, kwargs):
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                kwargs = dict(kwargs)
                kwargs["attention_mask"] = mask_for(active, hidden, kwargs)
                return args, kwargs
            return hook

        handles = []
        for j in range(len(layers)):
            active = tuple(i for i, e in enumerate(entries) if e["lo"] <= j < e["hi"])
            if active:
                handles.append(layers[j].register_forward_pre_hook(hook_for(active), with_kwargs=True))
        return handles

    @contextlib.contextmanager
    def _rope_override(self, position_ids, rope_deltas):
        """Make the prefill use our position ids; decoding steps then use rope_deltas."""
        m = self.model.model
        orig = m.get_rope_index

        def patched(*a, **k):
            return position_ids, rope_deltas
        m.get_rope_index = patched
        try:
            yield
        finally:
            m.get_rope_index = orig

    def _generate_encoder_pruned(self, sample, multi_box, compressor) -> GenOutput:
        import torch
        inputs, metas, grids = self._prepare(sample, multi_box, resize_ratio=getattr(compressor, "pre_resize", None))
        with torch.inference_mode():
            new_embeds, new_pos, keep, n_full = self._encoder_prune(sample, inputs, metas, grids, compressor,
                                                                    block_ok=True)
            new_mask = torch.ones(1, new_embeds.shape[1], dtype=torch.long, device=new_embeds.device)
            deltas = pu.rope_deltas_from_positions(new_pos, new_embeds.shape[1]).to(new_embeds.device)
            handles = self._install_block_hooks(self._last_block, new_embeds.shape[1]) if self._last_block else []
            t0 = time.perf_counter()
            try:
                with self._rope_override(new_pos, deltas):
                    out = self.model.generate(inputs_embeds=new_embeds, attention_mask=new_mask,
                                              max_new_tokens=self.max_new_tokens, **self._decode(inputs["input_ids"]))
            finally:
                for h in handles:
                    h.remove()
        text = self.processor.batch_decode(out, skip_special_tokens=True)[0]
        added, ops = self._last_given
        return GenOutput(text=text, metas=self._coarse_metas or metas, n_visual_full=int(n_full), n_visual_kept=len(keep),
                         kept_indices=keep, extra={"gen_time": time.perf_counter() - t0, "pos_policy": compressor.pos_policy,
                                                   "grids": [list(g) for g in grids],
                                                   "blank_indices": list(self._last_blank) or None,
                                                   "given_added": added, "given_ops": ops})

    def predict(self, sample: Sample, method: str, retain: float, keep_position_ids: bool, compressor=None,
                multi_box: Optional[bool] = None):
        """BaseVLM.predict plus the given-set mechanism record of the encoder-stage run (GenOutput.extra given_added /
        given_ops -> Prediction fields of the same names; None, and absent from the row, for every other run)."""
        self._last_given = None
        pred = super().predict(sample, method, retain, keep_position_ids, compressor=compressor, multi_box=multi_box)
        if self._last_given is not None and pred.error is None:
            pred.given_added, pred.given_ops = self._last_given
        return pred

    @staticmethod
    def visual_order(grids, order: str, seed: int = 0) -> List[int]:
        """Permutation over the concatenated visual tokens: slot i receives old token perm[i].
        orders: identity | rows_reversed | cols_reversed | col_major | shuffle"""
        import numpy as np
        rng = np.random.default_rng(seed)
        perm, off = [], 0
        for (t, h, w) in grids:
            idx = np.arange(t * h * w).reshape(t, h, w)
            o = {"identity": lambda: idx.reshape(-1),
                 "rows_reversed": lambda: idx[:, ::-1, :].reshape(-1),
                 "cols_reversed": lambda: idx[:, :, ::-1].reshape(-1),
                 "col_major": lambda: idx.transpose(0, 2, 1).reshape(-1),
                 "shuffle": lambda: rng.permutation(t * h * w)}[order]()
            perm += (np.asarray(o) + off).tolist()
            off += t * h * w
        return perm

    def generate_with_order(self, sample: Sample, order: str, multi_box: bool = False, seed: int = 0):
        """M8b: keep every token AND its own position ids, only change the order in which image
        tokens appear in the (causal) sequence.  Returns (text, metas)."""
        import torch
        inputs, metas, grids = self._prepare(sample, multi_box)
        with torch.inference_mode():
            embeds, _, vidx, pos = self._prefill_embeds(inputs)
            perm = torch.as_tensor(self.visual_order(grids, order, seed), device=embeds.device)
            new_embeds, new_pos = embeds.clone(), pos.clone()
            new_embeds[0, vidx] = embeds[0, vidx[perm]]
            new_pos[:, :, vidx] = pos[:, :, vidx[perm]]
            text = self._generate_from(new_embeds, new_pos, perm, prompt_ids=inputs["input_ids"])
        return text, metas

    def _generate_from(self, embeds, pos, perm=None, prompt_ids=None):
        import torch
        L = embeds.shape[1]
        mask = torch.ones(1, L, dtype=torch.long, device=embeds.device)
        deltas = pu.rope_deltas_from_positions(pos, L).to(embeds.device)
        with self._rope_override(pos, deltas):
            out = self.model.generate(inputs_embeds=embeds, attention_mask=mask,
                                      max_new_tokens=self.max_new_tokens, **self._decode(prompt_ids))
        return self.processor.batch_decode(out, skip_special_tokens=True)[0]

    def generate_with_positions(self, sample: Sample, factor, multi_box: bool = False):
        """M8 position-axis intervention: keep every token, rewrite image-token M-RoPE ids as
        (base+t, base+floor(r/fh), base+floor(c/fw)) with factor=(fh, fw).  Returns
        (text, metas, ids_unchanged) where ids_unchanged is True iff the rewrite reproduced the
        original ids (expected for factor (1, 1))."""
        import torch
        inputs, metas, grids = self._prepare(sample, multi_box)
        with torch.inference_mode():
            embeds, _, vidx, pos = self._prefill_embeds(inputs)
            L = embeds.shape[1]
            spans, _ = self._spans(grids)
            plist, _ = pu.coarsen_position_list(list(range(L)), vidx.tolist(), spans, grids, factor)
            new_pos = torch.tensor(plist, dtype=pos.dtype, device=embeds.device).T.reshape(3, 1, -1)
            mask = torch.ones(1, L, dtype=torch.long, device=embeds.device)
            deltas = pu.rope_deltas_from_positions(new_pos, L).to(embeds.device)
            with self._rope_override(new_pos, deltas):
                out = self.model.generate(inputs_embeds=embeds, attention_mask=mask,
                                          max_new_tokens=self.max_new_tokens, **self._decode(inputs["input_ids"]))
        return self.processor.batch_decode(out, skip_special_tokens=True)[0], metas, bool(torch.equal(new_pos, pos))

    # .................................................................. llm_layer stage
    def _decoder_layers(self):
        return self.model.model.language_model.layers

    def _rotary(self):
        return self.model.model.language_model.rotary_emb

    def _self_layer_attention_row(self, layer, hidden, kwargs, q_index: int):
        """Head-averaged attention of token `q_index` over every token of the current sequence, computed with
        `layer`'s OWN input_layernorm / q / k / RoPE (and q / k norms, GQA), i.e. PyramidDrop's pdrop_rank_drop
        (official: q_proj, k_proj, rotary of layer `rank_layer`, causal mask, softmax in float32, mean over heads).
        Implemented by calling the layer's attention with eager attention on a causal mask, so model-specific
        details stay the model's own code.  The head mean is taken in the attention dtype, as the official
        torch.mean(attn_weights, dim=0) on the half-precision weights (float32 before 2026-10-30)."""
        return self._layer_attention_probs(layer, hidden, kwargs)[0, :, q_index, :].mean(0)

    def _self_layer_attention_rows(self, layer, hidden, kwargs, rows):
        """(len(rows), L) attention of the given query rows, averaged over heads in the attention's own dtype (what
        SparseVLM's layer returns and averages: self_attn_weights.mean(1))."""
        return self._layer_attention_probs(layer, hidden, kwargs)[0][:, rows, :].mean(0)

    def _layer_attention_probs(self, layer, hidden, kwargs):
        """(B, H, L, L) softmax attention `layer` computes for its input `hidden` (causal, eager)."""
        import torch
        attn = layer.self_attn
        h = layer.input_layernorm(hidden)
        L = h.shape[1]
        mask = torch.zeros(1, 1, L, L, dtype=h.dtype, device=h.device)
        mask.masked_fill_(torch.ones(L, L, dtype=torch.bool, device=h.device).triu(1), torch.finfo(h.dtype).min)
        cfg = attn.config
        old = cfg._attn_implementation
        cfg._attn_implementation = "eager"
        try:
            out = attn(hidden_states=h, position_embeddings=kwargs["position_embeddings"], attention_mask=mask,
                       past_key_values=None)
        finally:
            cfg._attn_implementation = old
        return out[1]

    def _layer_query_attention_rows(self, layer, hidden, kwargs, rows):
        """(B, H, len(rows), L) softmax attention of the query positions `rows` that `layer` computes for its input
        `hidden`, WITHOUT the (B, H, L, L) map: eager_attention_forward (transformers 4.57.1, identical in qwen2_5_vl /
        qwen3_vl / qwen3) restricted to those query rows -- q and k of every position from the layer's own
        input_layernorm / projections / q-k norms / RoPE (_rotated_qk, as the layer computes them), keys repeated to
        the query heads, q k^T * scaling, + the rows of the layer's 4-D mask (or the causal rows the mask stands for
        when sdpa passed None / a bool mask), softmax in float32, cast to the query dtype.  FastV (fastv_rows) uses
        the last prompt token's row of layer K-1; memory O(L * hidden) instead of O(H * L^2)."""
        import torch
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv
        attn = layer.self_attn
        h = layer.input_layernorm(hidden)
        L = h.shape[1]
        q, k = self._rotated_qk(attn, h, kwargs["position_embeddings"])          # (B, H, L, hd), (B, kv, L, hd)
        r = torch.as_tensor(list(rows), dtype=torch.long, device=q.device)
        q = q.index_select(2, r)
        k = repeat_kv(k, attn.num_key_value_groups)
        w = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
        w = w + _mask_rows(kwargs.get("attention_mask"), r, L, w.dtype, w.device)
        return torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)

    def _rotated_qk(self, attn, h, position_embeddings):
        """(q (B, H, L, hd), k (B, n_kv, L, hd)) of attention module `attn` for the normed input h, after M-RoPE --
        Qwen2_5_VLAttention.forward up to the attention call."""
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        B, L, _ = h.shape
        q = attn.q_proj(h).view(B, L, -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(B, L, -1, attn.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        return apply_multimodal_rotary_pos_emb(q, k, cos, sin, attn.rope_scaling["mrope_section"])

    def _final_norm(self):
        return self.model.model.language_model.norm

    def _layer_ctx_extras(self, metas):
        """Model-specific context for LLM-layer selection (InternVL: the tile layout of every image)."""
        return {}

    def _layer_keys(self, layer, hidden, kwargs):
        """Key states of `layer` for its input `hidden` (after input_layernorm, k_proj and M-RoPE; KV heads not
        repeated), flattened to (L, n_kv_heads * head_dim) -- what DART's modified attention returns as key_states
        (DART/Qwen2_5-VL/Qwen2_5VL_DART/modeling_qwen2_5_vl_self.py lines 670-681, 706)."""
        h = layer.input_layernorm(hidden)
        B, L, _ = h.shape
        k = self._rotated_keys(layer.self_attn, h, kwargs["position_embeddings"])
        return k.permute(0, 2, 1, 3).reshape(B, L, -1)[0]

    def _rotated_keys(self, attn, h, position_embeddings):
        """(B, n_kv, L, hd) keys of attention module `attn` for the normed input h, after its M-RoPE."""
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        B, L, _ = h.shape
        q = attn.q_proj(h).view(B, L, -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(B, L, -1, attn.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        _, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, attn.rope_scaling["mrope_section"])
        return k

    def _layer_values(self, layer, hidden):
        """Value states of `layer` for its input `hidden` (input_layernorm, v_proj; values carry no RoPE), KV heads
        repeated to the attention heads, (B, H, L, hd) -- what IVC-Prune's attention returns with
        output_value_states (IVC-Prune/.../qwen2_5_vl/modeling_qwen2_5_vl.py lines 869-889, 918, 948)."""
        attn = layer.self_attn
        h = layer.input_layernorm(hidden)
        B, L, _ = h.shape
        v = attn.v_proj(h).view(B, L, -1, attn.head_dim).transpose(1, 2)
        return v.repeat_interleave(attn.num_key_value_groups, dim=1)        # = repeat_kv

    def _install_layer_hooks(self, sample, metas, grids, compressor, visual_seq_idx, query_pos: int, spans=None):
        """Prune hidden states entering decoder layers, in one or several stages (FastV, PyramidDrop, ...).

        Stages: `compressor.stages_for(n_layers)` if defined, else `[compressor.layer]`.  Stage s prunes the
        tokens ENTERING layer stages[s] (official PyramidDrop: rank & drop after layer rank_layer-1, scored with
        layer rank_layer) and calls compressor.select_stage(ctx, s), which returns indices into the CURRENT visual
        tokens.  kept / stage_kept are recorded as indices into the uncompressed visual tokens.
        Scores: score_source == "self_layer" -> ctx.attn_to_visual from the pruning layer's own attention
        (_self_layer_attention_row); needs_prev_layer_query_rows -> the last prompt token's row of layer k-1's
        attention recomputed from that layer's captured input (fastv_rows; _layer_query_attention_rows, no eager);
        otherwise, for the first stage, the attention captured from layer k-1's forward (FastV; needs eager attention).
        Position ids: gather keeps the survivors' original ids.  Re-index renumbers the surviving sequence 0..L'-1
        after every stage AND, like the official LLaVA code (PyramidDrop pdrop_forward shifts decode positions by
        the dropped count; FastV likewise), continues decoding at L'_j + t in every layer j after the first stage
        (L'_j = sequence length that layer saw at prefill, t = decode step).  Before 2026-10-23 the decode step kept
        the uncompressed position in re-index mode.
        Shapes (transformers 4.57.1): hidden (B,L,D); attention_mask (B,1,L,L) or None; position_embeddings
        ((3,B,L,hd),(3,B,L,hd)) for M-RoPE, ((B,L,hd),(B,L,hd)) for 1-D RoPE.
        `query_pos`: index of the last instruction token in the uncompressed sequence.
        Returns (handles, state); call state["reset"]() before every new prefill forward, and state.clear() once done:
        state holds its own reset closure (a reference cycle), so without clear() the tensors it keeps (layer k-1's
        eager attention map, layer inputs) wait for the cyclic garbage collector.  On InternVL (eager LLM) that grew
        GPU memory by ~0.16 GB per sample until rows hit CUDA OOM.
        `spans` (2026-11-07, two-stage pruning): per image (start, end) of the visual tokens in `visual_seq_idx` when the
        sequence was already pruned before the LLM (default None: the uncompressed spans from `grids`, as before); a
        compressor with needs_prev_layer_attention_map gets layer k-1's captured (B, H, L, L) eager weights as
        ctx.extra["prev_layer_attention_map"] at the first stage (Nüwa).
        """
        import torch
        from ..methods.base import CompressionContext
        layers = self._decoder_layers()
        rotary = self._rotary()
        if hasattr(compressor, "stages_for"):
            stages = list(compressor.stages_for(len(layers)))
        else:
            stages = [compressor.layer_for(len(layers), self.name) if hasattr(compressor, "layer_for") else compressor.layer]
        assert stages and all(s is not None and s >= 1 for s in stages) and stages == sorted(set(stages)), stages
        if getattr(compressor, "pos_policy", None) == "coarsen":
            raise NotImplementedError("pos_policy=coarsen is implemented for encoder-stage pruning only")
        keep_ids = compressor.keep_position_ids
        self_scores = getattr(compressor, "score_source", None) == "self_layer"
        needs_keys = bool(getattr(compressor, "needs_prev_layer_keys", False))
        needs_values = bool(getattr(compressor, "needs_prev_layer_values", False))
        needs_prev_attn = bool(getattr(compressor, "needs_prev_layer_attention", False))   # SparseVLM
        query_rows = bool(getattr(compressor, "needs_prev_layer_query_rows", False))   # fastv_rows: no eager map
        assert not query_rows or len(stages) == 1, "query-row scoring is single-stage (FastV)"
        # FRAME -eh / scripts.locate_heads: inputs of these layers (< K) captured, their query rows on demand
        row_layers = (sorted(set(int(l) for l in compressor.query_row_layers(len(layers), self.name)))
                      if hasattr(compressor, "query_row_layers") else [])
        assert all(0 <= l < stages[0] for l in row_layers), (row_layers, stages)
        prune_kv = bool(getattr(compressor, "prune_earlier_kv", False))      # IVC-Prune: prune layers < K's KV too
        assert not prune_kv or len(stages) == 1, "earlier-KV pruning is single-stage"
        attn_map = bool(getattr(compressor, "needs_prev_layer_attention_map", False))   # Nüwa: layer k-1's weights
        spans_full = [tuple(sp) for sp in spans] if spans is not None else self._spans(grids)[0]
        vis_full = visual_seq_idx.tolist()
        n_vis = len(vis_full)
        img_of = [i for i, (s, e) in enumerate(spans_full) for _ in range(e - s)]
        state: Dict[str, Any] = {}
        # cur_vis entries: int = index into the uncompressed visual tokens; tuple ("m", image, members) = a token
        # recycled from several dropped ones (SparseVLM).  cur_seq: per current token the sequence position whose
        # position id it uses (its own; a recycled token's cluster centre), in sequence order.

        def reset():
            state.update(cur_seq=None, cur_vis=list(range(n_vis)), stage=0, attn=None, h0=None, h0_seq=None,
                         h1=None, keep=None, n_alive=None, stage_kept=[], stage_merged=[], len_at={}, t=-1, L_full=None,
                         prev_in={}, layer_in={})
        reset()
        state["reset"] = reset

        def _hidden(args, kwargs):
            return kwargs.get("hidden_states", args[0] if args else None)

        def _img(v):
            return img_of[v] if isinstance(v, int) else v[1]

        def _members(v):
            return [v] if isinstance(v, int) else list(v[2])

        def capture_attn(module, args, kwargs, output):
            if state["stage"] == 0 and isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                state["attn"] = output[1]

        def layer0_pre(module, args, kwargs):   # input of decoder layer 0 = LLM input embeddings (S2Prune's h^0)
            hidden = _hidden(args, kwargs)
            if hidden.shape[1] > 1:
                state["h0"] = hidden[0, visual_seq_idx]
                state["h0_seq"] = hidden[0]
                state["L_full"] = hidden.shape[1]
                state["t"] = -1
            else:
                state["t"] += 1
            return None

        def follow(j, args, kwargs):            # prefill, a layer after the first stage that does not prune
            if state["cur_seq"] is None:
                return None
            state["len_at"][j] = state["cur_seq"].numel()
            return _gather_layer_inputs(args, kwargs, state["cur_seq"], keep_ids, rotary, hidden_already_pruned=True)

        def decode_fix(j, args, kwargs, hidden):
            if keep_ids or j not in state["len_at"]:
                return None
            pe = kwargs.get("position_embeddings")
            if pe is None:
                return None
            pos = state["len_at"][j] + max(0, state["t"])
            cos = pe[0]
            shape = (3, cos.shape[1], hidden.shape[1]) if cos.dim() == 4 else (cos.shape[0], hidden.shape[1])
            p = torch.full(shape, pos, dtype=torch.long, device=hidden.device)
            kwargs = dict(kwargs)
            kwargs["position_embeddings"] = rotary(hidden, p)
            return args, kwargs

        def stage_hook(si, j):
            def hook(module, args, kwargs):
                hidden = _hidden(args, kwargs)
                if hidden.shape[1] == 1:
                    return decode_fix(j, args, kwargs, hidden)
                if state["stage"] != si:
                    return follow(j, args, kwargs)
                if state["cur_seq"] is None:
                    args_c, kwargs_c, vis_pos = args, kwargs, visual_seq_idx
                else:
                    args_c, kwargs_c = _gather_layer_inputs(args, kwargs, state["cur_seq"], keep_ids, rotary,
                                                            hidden_already_pruned=True)
                    vis_pos = torch.nonzero(torch.isin(state["cur_seq"], visual_seq_idx)).squeeze(-1)
                cur_vis = state["cur_vis"]
                counts = [0] * len(spans_full)
                for v in cur_vis:
                    counts[_img(v)] += 1
                spans_cur, off = [], 0
                for c in counts:
                    spans_cur.append((off, off + c)); off += c
                q_cur = query_pos - (n_vis - len(cur_vis))      # every visual token precedes the instruction end
                L_cur = hidden.shape[1]
                vis_mask = torch.zeros(L_cur, dtype=torch.bool, device=hidden.device)
                vis_mask[vis_pos] = True
                attn_vec = None
                if self_scores:
                    attn_vec = self._self_layer_attention_row(layers[j], hidden, kwargs_c, q_cur)[vis_pos]
                elif si == 0 and query_rows:
                    # layer K-1 ran on the full sequence: its query row, read exactly as from the eager map
                    hin, kin = state["prev_in"][j]
                    rows = self._layer_query_attention_rows(layers[j - 1], hin, kin, [query_pos])
                    attn_vec = pu.last_text_to_visual_attention(rows, vis_full, 0)
                elif si == 0 and state["attn"] is not None:
                    attn_vec = pu.last_text_to_visual_attention(state["attn"], vis_full, query_pos)
                ctx = CompressionContext(stage="llm_layer", ratio=compressor.ratio, sample=sample, metas=metas,
                                         visual=hidden[0, vis_pos], image_spans=spans_cur, grids=grids,
                                         text=hidden[0, ~vis_mask], attn_to_visual=attn_vec, layer=j,
                                         seed=compressor.seed)
                ctx.extra.update(stage=si, n_visual_full=n_vis, alive_visual=list(cur_vis),
                                 full_spans=spans_full, answer_prefix_len=getattr(self, "_answer_prefix_len", 0),
                                 probe_len=getattr(self, "_probe_len", 0), visual_update_supported=True,
                                 **self._layer_ctx_extras(metas))
                pe = kwargs_c.get("position_embeddings")
                if pe is not None:   # exact IVC scores from the layer's own cos / sin (see _encoder_prune)
                    ctx.extra["ivc_cos"], ctx.extra["ivc_sin"] = _ivc_scores(pe[0], pe[1], vis_pos)
                    ctx.extra["seq_position_embeddings"] = pe
                if state["h0"] is not None and all(isinstance(v, int) for v in cur_vis):
                    ctx.extra["visual_layer0_input"] = state["h0"][torch.as_tensor(cur_vis, device=hidden.device)]
                    if state.get("h1") is not None:
                        ctx.extra["visual_layer1_input"] = state["h1"][torch.as_tensor(cur_vis, device=hidden.device)]
                if state["h0"] is not None:     # SparseVLM raters: layer-0 inputs of all visual tokens and of the text
                    t_pos = torch.arange(vis_full[-1] + 1, query_pos + 1, device=hidden.device)    # after the last image
                    ctx.extra.update(visual_layer0_input_all=state["h0"],
                                     layer0_text_after_image=(state["h0_seq"][t_pos], t_pos))
                ctx.extra.update(seq_len_full=state["L_full"], seq_len=L_cur,
                                 n_visual_full_per_image=[e - s for (s, e) in spans_full])
                if si == 0 and state["attn"] is not None:   # (T, N) instruction-token -> visual attention, heads averaged
                    a = state["attn"][0].float().mean(0)
                    text_idx = torch.nonzero(~vis_mask).squeeze(-1)
                    text_idx = text_idx[text_idx <= q_cur]
                    ctx.extra["attn_text_to_visual"] = a[text_idx][:, vis_pos]
                if si == 0 and attn_map:                    # Nüwa: the raw (B, H, L, L) weights of layer k-1
                    ctx.extra["prev_layer_attention_map"] = state["attn"]
                # whole current sequence, for methods that look at text tokens after the image (DART)
                ctx.extra.update(seq_hidden=hidden[0], seq_vis_pos=vis_pos, seq_query_pos=q_cur, final_norm=self._final_norm())
                if j in state["prev_in"]:
                    hin, kin = state["prev_in"][j]
                    if needs_keys:
                        ctx.extra["prev_layer_keys"] = self._layer_keys(layers[j - 1], hin, kin)
                    if needs_values:
                        ctx.extra["prev_layer_values"] = self._layer_values(layers[j - 1], hin)
                    if needs_prev_attn:
                        ctx.extra["prev_layer_attention_rows"] = (
                            lambda rows, _l=layers[j - 1], _h=hin, _k=kin: self._self_layer_attention_rows(_l, _h, _k, rows))
                    if query_rows:      # FRAME: any query rows of layer K-1, (B, H, R, L), no eager map
                        ctx.extra["prev_layer_query_rows"] = (
                            lambda rows, _l=layers[j - 1], _h=hin, _k=kin: self._layer_query_attention_rows(_l, _h, _k, rows))
                if si == 0 and row_layers:      # query rows of any captured layer l < K: fn(l, rows) -> (B, H, R, L)
                    ctx.extra["layer_query_rows"] = (
                        lambda l, rows, _li=dict(state["layer_in"]): self._layer_query_attention_rows(layers[l], *_li[l], rows))
                compressor.check_requirements(ctx)
                keep_local = [int(i) for i in compressor.select_stage(ctx, si)]
                merges = ctx.extra.pop("merge_tokens", None) or []
                src = state["cur_seq"] if state["cur_seq"] is not None else torch.arange(L_cur, device=hidden.device)
                # new sequence: every non-visual token, the kept visual tokens, and each image's recycled tokens right
                # after that image's visual block (official SparseVLM: after the kept visual tokens)
                kept = set(keep_local)
                last_row = {img: int(vis_pos[e - 1]) for img, (s, e) in enumerate(spans_cur) if e > s}
                loc_of_row = {int(r): i for i, r in enumerate(vis_pos.tolist())}
                by_img: Dict[int, list] = {}
                for (img, members, centre, vec) in merges:
                    by_img.setdefault(img, []).append((members, centre, vec))
                probe_len = int(getattr(self, "_probe_len", 0)) if si == 0 else 0
                if probe_len:                   # the probe's rows leave here (and the earlier layers' KV with them)
                    # (11-08: also under reindexing, for the X3 ablation -- layers < K decode from the HF positions
                    # shifted back by the probe, as with gather; layers >= K from the pruned length (decode_fix), which
                    # excludes the probe; test_dropped_probe_is_invisible_reindexed)
                    assert not merges and prune_kv and len(stages) == 1, \
                        "a dropped probe needs single-stage pruning with earlier-KV pruning"
                if not merges:
                    rows = torch.nonzero(~vis_mask).squeeze(-1)
                    if probe_len:
                        rows = rows[rows < L_cur - probe_len]
                    rows = torch.sort(torch.cat([rows, vis_pos[torch.as_tensor(keep_local, dtype=torch.long,
                                                                               device=hidden.device)]])).values
                    new_seq, new_hidden = src[rows], hidden[:, rows]
                    new_vis = [cur_vis[i] for i in keep_local]
                    upd = ctx.extra.pop("visual_update", None)
                    if upd is not None:     # FRAME -mg: some kept visual tokens' layer-K inputs replaced (merged)
                        rp = vis_pos[torch.as_tensor(upd[0], dtype=torch.long, device=hidden.device)]
                        at = torch.searchsorted(rows, rp)
                        assert bool((rows[at] == rp).all()), "visual_update on a dropped visual token"
                        new_hidden = new_hidden.clone()
                        new_hidden[0, at] = upd[1].to(device=hidden.device, dtype=hidden.dtype)
                else:
                    assert "visual_update" not in ctx.extra, "visual_update with recycled tokens"
                    pieces, new_src, new_vis = [], [], []
                    for r in range(L_cur):
                        i = loc_of_row.get(r)
                        if i is None or i in kept:
                            pieces.append(hidden[:, r:r + 1]); new_src.append(src[r:r + 1])
                            if i is not None:
                                new_vis.append(cur_vis[i])
                        if i is not None and r == last_row[_img(cur_vis[i])]:
                            for (members, centre, vec) in by_img.pop(_img(cur_vis[i]), []):
                                pieces.append(vec.to(hidden.dtype).view(1, 1, -1))
                                new_src.append(src[vis_pos[centre]].view(1))
                                new_vis.append(("m", _img(cur_vis[i]),
                                                tuple(sorted(m for k in members for m in _members(cur_vis[k])))))
                    assert not by_img, "recycled tokens of an image without a visual block"
                    new_seq = torch.cat(new_src)
                    new_hidden = torch.cat(pieces, dim=1)
                if prune_kv:
                    assert not merges
                    _prune_cache(kwargs.get("past_key_values", kwargs.get("past_key_value")), j, new_seq)
                if probe_len:
                    self._after_probe_drop(probe_len)
                real = [v for v in new_vis if isinstance(v, int)]
                state.update(cur_seq=new_seq, cur_vis=new_vis, keep=real, n_alive=len(new_vis), stage=si + 1)
                state["stage_kept"].append(real)
                state["stage_merged"].append([list(v[2]) for v in new_vis if not isinstance(v, int)])
                state["len_at"][j] = new_seq.numel()
                args2, kwargs2 = list(args), dict(kwargs)
                if "hidden_states" in kwargs2:
                    kwargs2["hidden_states"] = new_hidden
                else:
                    args2[0] = new_hidden
                return _gather_layer_inputs(tuple(args2), kwargs2, new_seq, keep_ids, rotary, hidden_already_pruned=True)
            return hook

        def plain_hook(j):
            def hook(module, args, kwargs):
                hidden = _hidden(args, kwargs)
                if hidden.shape[1] == 1:
                    return decode_fix(j, args, kwargs, hidden)
                return follow(j, args, kwargs)
            return hook

        def capture_prev_input(j):              # input of layer j-1 (prefill), for its keys (DART) / values (IVC-Prune)
            def hook(module, args, kwargs):
                hidden = _hidden(args, kwargs)
                if hidden.shape[1] > 1:
                    state["prev_in"][j] = (hidden, kwargs)
                return None
            return hook

        def capture_input(l):                   # input of layer l < K (prefill), for its query rows (FRAME -eh)
            def hook(module, args, kwargs):
                hidden = _hidden(args, kwargs)
                if hidden.shape[1] > 1:
                    state["layer_in"][l] = (hidden, kwargs)
                return None
            return hook

        def layer0_post(module, args, output):  # output of layer 0 = S2Prune's h^1 (before any DeepStack injection)
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] > 1:
                state["h1"] = h[0, visual_seq_idx]

        first = stages[0]
        handles = [layers[0].register_forward_pre_hook(layer0_pre, with_kwargs=True),
                   layers[0].register_forward_hook(layer0_post)]
        if not self_scores and not needs_prev_attn and not query_rows:
            handles.append(layers[first - 1].self_attn.register_forward_hook(capture_attn, with_kwargs=True))
        for j in range(first, len(layers)):
            fn = stage_hook(stages.index(j), j) if j in stages else plain_hook(j)
            handles.append(layers[j].register_forward_pre_hook(fn, with_kwargs=True))
        # registered after the restriction hooks, so a layer j-1 behind an earlier stage is captured with the
        # inputs it actually runs on (pre-hooks see the args / kwargs returned by the hooks before them)
        if needs_keys or needs_values or needs_prev_attn or query_rows:
            handles += [layers[j - 1].register_forward_pre_hook(capture_prev_input(j), with_kwargs=True)
                        for j in stages if j - 1 < len(layers)]
        handles += [layers[l].register_forward_pre_hook(capture_input(l), with_kwargs=True) for l in row_layers]
        return handles, state

    def _generate_layer_pruned(self, sample, multi_box, compressor) -> GenOutput:
        import torch
        prefix = self._answer_prefix_text(sample, multi_box) if getattr(compressor, "answer_prefix", None) else ""
        key = getattr(compressor, "probe", None)
        probe = self._probe_text(sample, multi_box, key) if key else ""
        inputs, metas, grids = self._prepare(sample, multi_box, resize_ratio=getattr(compressor, "pre_resize", None),
                                             answer_prefix=prefix or None, probe=probe or None)
        L_prompt = inputs["input_ids"].shape[1] - int(getattr(self, "_probe_len", 0))   # without the dropped probe
        vis_mask = inputs["input_ids"][0] == self.image_token_id
        visual_seq_idx = torch.nonzero(vis_mask).squeeze(-1)
        handles, state = self._install_layer_hooks(sample, metas, grids, compressor, visual_seq_idx,
                                                   query_pos=inputs["input_ids"].shape[1] - 1)
        try:
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          output_attentions=bool(getattr(compressor, "needs_attention", False)),
                                          **self._decode(inputs["input_ids"][:, :L_prompt]))
        finally:
            for h in handles:
                h.remove()
            self._probe_len = 0
        text = prefix + self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        n_full = int(vis_mask.sum())
        merged = state["stage_merged"] if any(state["stage_merged"]) else None
        out = GenOutput(text=text, metas=metas, n_visual_full=n_full,
                        n_visual_kept=state["n_alive"] if state["n_alive"] is not None else n_full,
                        kept_indices=state["keep"],
                        extra={"gen_time": time.perf_counter() - t0, "grids": [list(g) for g in grids],
                               "stage_kept": state["stage_kept"] if len(state["stage_kept"]) > 1 else None,
                               "stage_merged": merged})
        state.clear()                   # break the reset-closure cycle (see _install_layer_hooks)
        return out

    # .................................................................. encoder stage + llm_layer stage (Nüwa)
    def _vision_attn_configs(self):
        """The distinct config objects the vision attention modules read `_attn_implementation` from at forward time
        (transformers 4.57.1: the vision config, shared by every block)."""
        vis = self.model.model.visual
        out: List[Any] = []
        for c in [getattr(vis, "config", None)] + [getattr(b.attn, "config", None) for b in vis.blocks]:
            if c is not None and all(c is not x for x in out):
                out.append(c)
        return out

    def _eager_unmasked_layer_hooks(self, layer_idx: int):
        """Decoder layer `layer_idx` runs the EAGER attention with attention_mask=None, at the prefill and at every
        decode step: official Nüwa's layer 14 (qwen2_5vl_nuwa.py 1087-1088: that layer is always the eager class; it
        adds a mask only if one is passed, 830-832, and the official default attention -- sdpa, or flash-attention-2 --
        passes None for an unpadded batch, 1446-1448 / 1458-1470).  So in the prefill this layer attends without a
        causal mask, as the official code does; at a decode step (one query) None is the full row anyway.  Its weights
        are then the second output of its self_attn (eager_attention_forward), which _install_layer_hooks captures.
        The implementation is switched on the layer's config only while the layer runs (pre / post hooks)."""
        layer = self._decoder_layers()[layer_idx]
        cfg = layer.self_attn.config
        saved: List[Any] = []

        def pre(module, args, kwargs):
            saved.append(cfg._attn_implementation)
            cfg._attn_implementation = "eager"
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = None
            return args, kwargs

        def post(module, args, output):
            if saved:
                cfg._attn_implementation = saved.pop()
            return None
        return [layer.register_forward_pre_hook(pre, with_kwargs=True), layer.register_forward_hook(post)]

    def _check_two_stage_model(self, compressor) -> None:
        mt = getattr(getattr(self.model, "config", None), "model_type", None)
        if mt != "qwen2_5_vl":
            raise NotImplementedError(
                f"{getattr(compressor, 'name', compressor)}: official code exists for Qwen2.5-VL only "
                f"(eval/methods/nuwa.py); not ported to {self.name} (model_type {mt!r})")
        if getattr(compressor, "pos_policy", None) == "coarsen":
            raise NotImplementedError("pos_policy=coarsen is not implemented for two-stage pruning")

    def _generate_two_stage_pruned(self, sample, multi_box, compressor) -> GenOutput:
        """Encoder-stage pruning (compressor.select, through _encoder_prune: keep-set, replacement embeddings, gathered or
        re-indexed position ids) followed by llm_layer pruning of the survivors (compressor.select_stage, through
        _install_layer_hooks with the post-encoder spans), in one generate() over inputs_embeds -- Nüwa's two stages.
        Layer stages[0] - 1 runs eager and unmasked when the compressor asks (prev_layer_eager_unmasked; see
        _eager_unmasked_layer_hooks).  The layers before the stage keep the encoder-stage survivors in their KV
        caches (official: only the layers from the stage on are pruned).  kept_indices / n_visual_kept are the tokens
        left after the LAST stage (what the budget check counts), stage_kept = [after stage 1, after stage 2], both as
        indices into the uncompressed visual tokens.  Teacher-forced scoring is not implemented for this stage."""
        import torch
        self._check_two_stage_model(compressor)
        layers = self._decoder_layers()
        stages = list(compressor.stages_for(len(layers)))
        if len(stages) != 1:
            raise NotImplementedError("two-stage pruning: one encoder stage + one llm_layer stage")
        score_layer = stages[0] - 1
        cfg = layers[score_layer].self_attn.config
        impl0 = cfg._attn_implementation
        inputs, metas, grids = self._prepare(sample, multi_box, resize_ratio=getattr(compressor, "pre_resize", None))
        handles: List[Any] = []
        state = None
        try:
            with torch.inference_mode():
                new_embeds, new_pos, keep1, n_full = self._encoder_prune(sample, inputs, metas, grids, compressor)
                L1 = new_embeds.shape[1]
                vis_full = torch.nonzero(inputs["input_ids"][0] == self.image_token_id).squeeze(-1)
                keep_seq = pu.sequence_keep_index(inputs["input_ids"].shape[1], vis_full.tolist(), keep1).to(new_embeds.device)
                kept_pos = vis_full[torch.as_tensor(keep1, dtype=torch.long, device=vis_full.device)].to(keep_seq.device)
                vis1 = torch.nonzero(torch.isin(keep_seq, kept_pos)).squeeze(-1)     # survivors in the pruned sequence
                spans1, off = [], 0
                for (s, e) in self._spans(grids)[0]:
                    c = sum(1 for i in keep1 if s <= i < e)
                    spans1.append((off, off + c)); off += c
                handles, state = self._install_layer_hooks(sample, metas, grids, compressor, vis1, query_pos=L1 - 1,
                                                           spans=spans1)
                if getattr(compressor, "prev_layer_eager_unmasked", False):
                    handles += self._eager_unmasked_layer_hooks(score_layer)
                new_mask = torch.ones(1, L1, dtype=torch.long, device=new_embeds.device)
                deltas = pu.rope_deltas_from_positions(new_pos, L1).to(new_embeds.device)
                t0 = time.perf_counter()
                with self._rope_override(new_pos, deltas):
                    out = self.model.generate(inputs_embeds=new_embeds, attention_mask=new_mask,
                                              max_new_tokens=self.max_new_tokens, **self._decode(inputs["input_ids"]))
                gen_time = time.perf_counter() - t0
        finally:
            for h in handles:
                h.remove()
            cfg._attn_implementation = impl0
        text = self.processor.batch_decode(out, skip_special_tokens=True)[0]
        keep1 = [int(i) for i in keep1]
        final = [keep1[i] for i in state["keep"]] if state["keep"] is not None else list(keep1)
        n_kept = state["n_alive"] if state["n_alive"] is not None else len(keep1)
        res = GenOutput(text=text, metas=metas, n_visual_full=int(n_full), n_visual_kept=int(n_kept), kept_indices=final,
                        extra={"gen_time": gen_time, "pos_policy": compressor.pos_policy,
                               "grids": [list(g) for g in grids], "stage_kept": [keep1, final]})
        state.clear()                   # break the reset-closure cycle (see _install_layer_hooks)
        return res

    # ------------------------------------------------------------------ decoding-time attention (M2)
    def generate_with_attention(self, sample: Sample, multi_box: bool = False, layers: Optional[Sequence[int]] = None,
                                compressor=None) -> Dict[str, Any]:
        """Greedy generation that also returns, for the prefill's last instruction token and for
        every generated token, the mean-over-heads-and-layers attention over VISUAL tokens.

        Requires attn_implementation="eager".  Returns dict with
            tokens        : list[str] generated tokens
            prefill_attn  : (N,) numpy, last instruction token -> visual tokens
            step_attn     : (T, N) numpy, generated token t -> visual tokens
            visual_idx    : (N,) sequence indices of the visual tokens (after any encoder pruning)
            grid          : (t, h, w) of image 0 ; kept : visual indices kept (encoder stage) or None
        kept[k] is the token at slot visual_idx[k] (entry k of prefill_attn / step_attn): raster order, except that a
        given set's "order" permutes the slots, and then kept is that order (sorted, it is GenOutput.kept_indices).
        pos_src / copy_src do not move tokens: slot of i stays labelled i.  Only baseline and encoder-stage compression
        are supported here (llm_layer pruning changes the key length mid-forward, which needs a different bookkeeping;
        a given-set "block" needs generate and is refused).
        """
        import numpy as np
        import torch
        if compressor is not None and compressor.stage == "encoder+llm_layer":
            raise NotImplementedError("generate_with_attention: two-stage pruning (Nüwa) is not supported")
        inputs, metas, grids = self._prepare(sample, multi_box)
        tok = self.processor.tokenizer
        with torch.inference_mode():
            if compressor is not None and compressor.stage == "encoder":
                embeds, pos, keep, n_full = self._encoder_prune(sample, inputs, metas, grids, compressor)
                vis_full = torch.nonzero(inputs["input_ids"][0] == self.image_token_id).squeeze(-1)
                keep_seq = pu.sequence_keep_index(inputs["input_ids"].shape[1], vis_full.tolist(), keep).to(embeds.device)
                visual_idx = torch.nonzero(torch.isin(keep_seq, vis_full[torch.as_tensor(keep, device=vis_full.device)])).squeeze(-1)
                if self._last_order is not None:
                    keep = self._last_order
                mask = torch.ones(1, embeds.shape[1], dtype=torch.long, device=embeds.device)
                deltas = pu.rope_deltas_from_positions(pos, embeds.shape[1]).to(embeds.device)
                with self._rope_override(pos, deltas):
                    out = self.model.generate(inputs_embeds=embeds, attention_mask=mask, max_new_tokens=self.max_new_tokens,
                                              output_attentions=True, return_dict_in_generate=True,
                                              **self._decode(inputs["input_ids"]))
                gen_ids = out.sequences[0]
            else:
                keep = None
                visual_idx = torch.nonzero(inputs["input_ids"][0] == self.image_token_id).squeeze(-1)
                out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                          output_attentions=True, return_dict_in_generate=True,
                                          **self._decode(inputs["input_ids"]))
                gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
            n_layers = len(out.attentions[0])
            use = list(layers) if layers is not None else list(range(n_layers))
            vi = visual_idx.to(out.attentions[0][0].device)

            def vis_attn(step_attn_tuple, q_row):
                acc = None
                for l in use:
                    a = step_attn_tuple[l][0, :, q_row, :].float().mean(0)   # (kv_len,)
                    acc = a if acc is None else acc + a
                acc = acc / len(use)
                v = acc[vi]
                return (v / (v.sum() + 1e-9)).cpu().numpy()

            prefill = vis_attn(out.attentions[0], -1)
            steps = [vis_attn(out.attentions[t], 0) for t in range(1, len(out.attentions))]
        tokens = [tok.decode([int(i)]) for i in gen_ids[: len(steps)]]
        return {"tokens": tokens, "prefill_attn": prefill, "step_attn": np.stack(steps) if steps else np.zeros((0, len(prefill))),
                "visual_idx": visual_idx.cpu().numpy(), "grid": grids[0], "kept": keep, "metas": metas,
                "text": tok.decode(gen_ids, skip_special_tokens=True)}

    # ------------------------------------------------------------------ decode-time masking (O5 / DSTP-style analysis)
    def generate_decode_masked(self, sample: Sample, visible_fn, multi_box: bool = False, prefill_visible=None,
                               max_new_tokens: Optional[int] = None) -> Dict[str, Any]:
        """Greedy decoding where the set of VISIBLE visual tokens can change per step.

        Prefill runs over the full sequence (so every visual token has KV at every layer);
        `prefill_visible` (set of visual indices or None=all) restricts which visual tokens the
        *text* queries may attend to during prefill (via a 4-D additive mask).  At decode step t,
        `visible_fn(t, generated_tokens) -> set of visual indices` says which visual tokens the new
        token may attend to.  This is the "KV-mask" view of pruning: cheaper than recomputing KV,
        and exactly what is needed to test decode-time re-insertion (O5) and DSTP-style swaps
        without implementing their caches.  Returns text, tokens, and the visible-set sizes.
        """
        import torch
        tok = self.processor.tokenizer
        inputs, metas, grids = self._prepare(sample, multi_box)
        with torch.inference_mode():
            embeds, _, visual_seq_idx, pos = self._prefill_embeds(inputs)
            L = embeds.shape[1]
            dev, dt = embeds.device, embeds.dtype
            neg = torch.finfo(dt).min
            vis = visual_seq_idx
            # prefill mask: causal; text queries see only `prefill_visible` visual keys
            m = torch.zeros(1, 1, L, L, dtype=dt, device=dev)
            m.masked_fill_(torch.triu(torch.ones(L, L, dtype=torch.bool, device=dev), 1), neg)
            if prefill_visible is not None:
                hidden_cols = vis[torch.tensor([i not in prefill_visible for i in range(len(vis))], device=dev)]
                text_rows = torch.ones(L, dtype=torch.bool, device=dev); text_rows[vis] = False
                m[0, 0][text_rows.nonzero().squeeze(-1)[:, None], hidden_cols[None, :]] = neg
            out = self.model(inputs_embeds=embeds, position_ids=pos, attention_mask=m, use_cache=True)
            cache = out.past_key_values
            next_id = int(self._penalize(out.logits[0, -1], inputs["input_ids"], []).argmax())
            gen, sizes = [next_id], []
            start = int(pos.max()) + 1
            for t in range(1, (max_new_tokens or self.max_new_tokens)):
                if gen[-1] == self.im_end_id or gen[-1] == tok.eos_token_id:
                    break
                allowed = visible_fn(t, gen)
                sizes.append(len(allowed) if allowed is not None else len(vis))
                Lk = L + t
                step_mask = torch.zeros(1, 1, 1, Lk, dtype=dt, device=dev)
                if allowed is not None:
                    hidden_cols = vis[torch.tensor([i not in allowed for i in range(len(vis))], device=dev)]
                    step_mask[0, 0, 0, hidden_cols] = neg
                p = torch.full((3, 1, 1), start + t - 1, dtype=pos.dtype, device=dev)
                e = self.model.model.get_input_embeddings()(torch.tensor([[gen[-1]]], device=dev))
                out = self.model(inputs_embeds=e, position_ids=p, attention_mask=step_mask, past_key_values=cache,
                                 use_cache=True, cache_position=torch.tensor([Lk - 1], device=dev))
                cache = out.past_key_values
                gen.append(int(self._penalize(out.logits[0, -1], inputs["input_ids"], gen).argmax()))
        text = tok.decode(gen, skip_special_tokens=True)
        return {"text": text, "tokens": [tok.decode([g]) for g in gen], "metas": metas, "grid": grids[0],
                "n_visual": int(len(vis)), "visible_sizes": sizes}

    # ------------------------------------------------------------------ teacher-forced scoring
    def score_sequence(self, sample: Sample, candidates: Sequence[Sequence[Sequence[float]]],
                       compressor=None, multi_box: bool = False) -> List[ScoreResult]:
        import torch
        if compressor is not None and compressor.stage == "encoder+llm_layer":
            raise NotImplementedError("score_sequence: teacher-forced scoring of two-stage pruning (Nüwa) is not "
                                      "implemented (its layer 14 attends without a causal mask in the prefill)")
        tok = self.processor.tokenizer
        stage = None if compressor is None else compressor.stage
        # resize as in the generation path: this image's own full-setting pixels x ratio (before 2026-10-30 the global
        # max_pixels x ratio, which kept more than the ratio for images below the pixel cap; M3 / M4 only)
        inputs, metas, grids = self._prepare(sample, multi_box, resize_ratio=compressor.ratio if stage == "input" else None)
        vis_mask = inputs["input_ids"][0] == self.image_token_id
        visual_seq_idx = torch.nonzero(vis_mask).squeeze(-1)
        n_full = int(vis_mask.sum())
        results: List[ScoreResult] = []
        handles, state = [], None
        with torch.inference_mode():
            if stage == "encoder":
                embeds, pos, keep, _ = self._encoder_prune(sample, inputs, metas, grids, compressor)
                n_kept = len(keep)
            else:
                embeds, _, _, pos = self._prefill_embeds(inputs)
                n_kept = n_full
                if stage == "llm_layer":
                    handles, state = self._install_layer_hooks(sample, metas, grids, compressor, visual_seq_idx,
                                                               query_pos=embeds.shape[1] - 1)
            Lp = embeds.shape[1]
            dropped = None
            if state is not None and getattr(compressor, "prune_earlier_kv", False):
                # the keep-set depends on the prompt only: find it with a prompt forward, then hide the dropped
                # tokens from the answer tokens in the layers before K as well (see _earlier_kv_mask)
                state["reset"]()
                self.model(inputs_embeds=embeds, position_ids=pos, use_cache=False,
                           attention_mask=torch.ones(1, Lp, dtype=torch.long, device=embeds.device))
                kept = set(visual_seq_idx[torch.as_tensor(state["keep"])].tolist())
                dropped = [p for p in visual_seq_idx.tolist() if p not in kept]
            try:
                for cand in candidates:
                    boxes_ms = [from_original(b, self.coord_space, metas[0]) for b in cand]
                    tgt_text = self._target_text(boxes_ms, sample.prompt)
                    tgt_ids = tok(tgt_text, add_special_tokens=False).input_ids + [self.im_end_id]
                    T = len(tgt_ids)
                    tgt = torch.tensor(tgt_ids, device=embeds.device)
                    t_emb = self.model.model.get_input_embeddings()(tgt.view(1, -1))
                    seq = torch.cat([embeds, t_emb], 1)
                    start = pos.max() + 1
                    tpos = (start + torch.arange(T, device=pos.device)).view(1, 1, T).expand(3, 1, T)
                    full_pos = torch.cat([pos, tpos], -1)
                    mask = torch.ones(1, seq.shape[1], dtype=torch.long, device=seq.device)
                    if dropped is not None:
                        mask = _earlier_kv_mask(seq.shape[1], Lp, dropped, seq.dtype, seq.device)
                    if state is not None:
                        state["reset"]()
                    out = self.model(inputs_embeds=seq, position_ids=full_pos, attention_mask=mask,
                                     use_cache=False, output_attentions=(stage == "llm_layer" and bool(getattr(compressor, "needs_attention", False))))
                    # target tokens are always the last T positions, whatever the (possibly
                    # layer-pruned) sequence length is; logit at p predicts token p+1
                    logits = out.logits[0, -T - 1: -1].float()
                    lp = torch.log_softmax(logits, -1).gather(1, tgt.view(-1, 1)).squeeze(1)
                    if state is not None and state["n_alive"] is not None:
                        n_kept = state["n_alive"]
                    results.append(ScoreResult(
                        total_logprob=float(lp.sum()), n_tokens=T,
                        tokens=[(tok.decode([i]), float(v)) for i, v in zip(tgt_ids, lp.tolist())],
                        target_text=tgt_text, n_visual_kept=n_kept))
            finally:
                for h in handles:
                    h.remove()
                if state is not None:
                    state.clear()       # break the reset-closure cycle (see _install_layer_hooks)
        return results


def _ivc_scores(cos, sin, visual_seq_idx):
    """Mean cos / sin over rotary axes and head dims at each visual token's position (IVC-Prune).
    cos: (3, B, L, hd) for M-RoPE models or (B, L, hd) for 1-D RoPE."""
    if cos.dim() == 4:
        c = cos[:, 0, visual_seq_idx].float().mean(dim=(0, 2)); s_ = sin[:, 0, visual_seq_idx].float().mean(dim=(0, 2))
    else:
        c = cos[0, visual_seq_idx].float().mean(dim=1); s_ = sin[0, visual_seq_idx].float().mean(dim=1)
    return c.cpu().numpy(), s_.cpu().numpy()


def _mask_rows(attention_mask, rows, L: int, dtype, device):
    """Additive mask rows (1 or B, 1, len(rows), L) for the query positions `rows`, as eager attention adds them:
    the rows of a 4-D float mask as given (eager: 0 / finfo.min), a 4-D bool mask (sdpa: True = attend) converted to
    0 / finfo.min, and for None (sdpa's is_causal shortcut, batch 1 without padding) the causal rows."""
    import torch
    neg = torch.finfo(dtype).min
    if attention_mask is not None and attention_mask.dim() == 4:
        m = attention_mask.index_select(2, rows.to(attention_mask.device))[:, :, :, :L].to(device)
        if m.dtype == torch.bool:
            return torch.zeros(m.shape, dtype=dtype, device=device).masked_fill(~m, neg)
        return m.to(dtype)
    cols = torch.arange(L, device=device)
    return torch.zeros(1, 1, rows.numel(), L, dtype=dtype, device=device).masked_fill(
        (cols[None, :] > rows.to(device)[:, None])[None, None], neg)


def _prune_cache(cache, n_layers: int, keep_seq):
    """Keep only the `keep_seq` positions in the KV cache of layers 0..n_layers-1 (IVC-Prune prune_past_key_values).
    No-op without a cache (teacher-forced scoring runs use_cache=False; score_sequence masks those tokens instead)."""
    if cache is None:
        return
    if hasattr(cache, "layers"):                 # transformers >= 4.56: DynamicCache.layers[i].keys / .values
        for lay in cache.layers[:n_layers]:
            if getattr(lay, "keys", None) is not None and lay.keys.numel():
                lay.keys = lay.keys[:, :, keep_seq]
                lay.values = lay.values[:, :, keep_seq]
    else:
        for i in range(min(n_layers, len(cache.key_cache))):
            cache.key_cache[i] = cache.key_cache[i][:, :, keep_seq]
            cache.value_cache[i] = cache.value_cache[i][:, :, keep_seq]


def _earlier_kv_mask(seq_len: int, prompt_len: int, dropped_pos, dtype, device):
    """Additive 4-D causal mask under which the tokens after the prompt do not see `dropped_pos` -- in one teacher-
    forced forward this is what pruning the KV caches of the layers before K does to decoding (the layers from K on
    never see the dropped tokens anyway)."""
    import torch
    neg = torch.finfo(dtype).min
    m = torch.zeros(1, 1, seq_len, seq_len, dtype=dtype, device=device)
    m.masked_fill_(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).triu(1), neg)
    if len(dropped_pos):
        m[0, 0, prompt_len:, torch.as_tensor(dropped_pos, device=device)] = neg
    return m


def _gather_layer_inputs(args, kwargs, keep_seq, keep_position_ids: bool, rotary, hidden_already_pruned: bool = False):
    """Rewrite a decoder layer's inputs so that only `keep_seq` positions remain.

    keep_position_ids=True : gather cos/sin rows of the survivors (original ids).
    keep_position_ids=False: recompute cos/sin for contiguous ids 0..L'-1 on all three
                             M-RoPE axes, i.e. what FastV's released code does when it
                             rebuilds position_ids = arange(new_len) after pruning.
    """
    import torch
    kwargs = dict(kwargs)
    args = list(args)
    hidden = kwargs.get("hidden_states", args[0] if args else None)
    if not hidden_already_pruned:
        hidden = hidden[:, keep_seq]
        if "hidden_states" in kwargs:
            kwargs["hidden_states"] = hidden
        else:
            args[0] = hidden
    Lp = keep_seq.numel()
    pe = kwargs.get("position_embeddings")
    if pe is not None:
        cos, sin = pe
        seq_dim = cos.dim() - 2          # (3,B,L,hd) -> 2 ; (B,L,hd) -> 1
        if keep_position_ids:
            kwargs["position_embeddings"] = (cos.index_select(seq_dim, keep_seq), sin.index_select(seq_dim, keep_seq))
        else:
            if cos.dim() == 4:   # M-RoPE: (3, B, L, hd) -> contiguous ids on all three axes
                pos = torch.arange(Lp, device=keep_seq.device).view(1, 1, Lp).expand(3, cos.shape[1], Lp)
            else:                # 1-D RoPE: (B, L, hd)
                pos = torch.arange(Lp, device=keep_seq.device).view(1, Lp).expand(cos.shape[0], Lp)
            kwargs["position_embeddings"] = rotary(hidden, pos)
    pid = kwargs.get("position_ids")
    if pid is not None and pid.shape[-1] != Lp:
        kwargs["position_ids"] = pid[..., keep_seq] if keep_position_ids else torch.arange(Lp, device=pid.device).expand_as(pid[..., :Lp])
    am = kwargs.get("attention_mask")
    if am is not None and am.dim() == 4 and am.shape[-1] != Lp:
        if Lp < 2 or bool((keep_seq[1:] > keep_seq[:-1]).all()):
            kwargs["attention_mask"] = am.index_select(2, keep_seq).index_select(3, keep_seq)
        else:   # reordered sequence (SparseVLM's recycled tokens): causal over the NEW order (batch 1, no padding)
            causal = torch.ones(Lp, Lp, dtype=torch.bool, device=am.device).tril()
            if am.dtype == torch.bool:
                kwargs["attention_mask"] = causal[None, None]
            else:
                kwargs["attention_mask"] = torch.zeros(1, 1, Lp, Lp, dtype=am.dtype, device=am.device).masked_fill(
                    ~causal, torch.finfo(am.dtype).min)
    cp = kwargs.get("cache_position")
    if cp is not None and cp.numel() > 1:
        kwargs["cache_position"] = cp[:Lp]
    return tuple(args), kwargs
