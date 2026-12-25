"""Qwen3-VL adapter (subclass of the Qwen2.5-VL adapter).

Differences that matter for pruning (verified against transformers 4.57.1 source):
  * coordinates are 0-1000 relative (REL_1000), patch 16, merge 2 (32-px cells)
  * DeepStack: the vision tower returns (image_embeds, deepstack_image_embeds) where the latter is a
    list of 3 tensors (N_vis, D) that the text model ADDS to the visual positions after decoder
    layers 0, 1, 2 (`_deepstack_process`, driven by `visual_pos_masks` (B, L)).
  * generate() recomputes visual_pos_masks from pixel_values, so encoder-stage pruning cannot go
    through generate(): we run our own greedy loop on the text model with the pruned embeds,
    pruned position ids, pruned visual_pos_masks and pruned deepstack tensors (prefill), then plain
    cached decode steps (no deepstack).
  * llm_layer-stage hooks (FastV & co.) are inherited; the pruning layer must be >= 3 so that all
    three DeepStack injections happen before tokens disappear (FastV default 2 -> 3 here, as other
    Qwen ports also shift it; DART 2 -> 3; S2Prune 1 -> 3, still scored by the change across layer 0).
  * no official code exists for Qwen3-VL for any method; the Qwen2.5-VL ports run with the model's own pieces:
    q / k norms before RoPE and interleaved M-RoPE already merged into (B, L, hd) cos / sin (_rotated_keys),
    a vision tower without window reordering (_vit_raster_order = identity), and VisionZip's contextual tokens
    merged in the DeepStack features exactly as in the LLM-input embedding.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from ..schema import Sample
from .base import GenOutput
from .coords import CoordSpace, ImageMeta
from .qwen25vl import Qwen25VL, mark_first_logits
from . import pruning_utils as pu


class Qwen3VL(Qwen25VL):
    name = "qwen3-vl"
    coord_space = CoordSpace.REL_1000
    supports_multi_image = True
    MIN_PRUNE_LAYER = 3

    def __init__(self, model_path: str, min_pixels: int = 256 * 32 * 32, max_pixels: int = 1280 * 32 * 32, **kw):
        super().__init__(model_path, min_pixels=min_pixels, max_pixels=max_pixels, **kw)

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path, dtype=getattr(torch, self.dtype), device_map=self.device,
            attn_implementation=self.attn_impl or "sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(self.model_path, min_pixels=4 * 32 * 32, max_pixels=16384 * 32 * 32)
        ip = self.processor.image_processor
        for attr, val in (("min_pixels", 4 * 32 * 32), ("max_pixels", 16384 * 32 * 32)):
            if hasattr(ip, attr):
                setattr(ip, attr, val)
        if hasattr(ip, "size") and isinstance(ip.size, dict):
            ip.size = {"shortest_edge": 4 * 32 * 32, "longest_edge": 16384 * 32 * 32}
        self.image_token_id = self.model.config.image_token_id
        self.merge = self.model.config.vision_config.spatial_merge_size   # 2
        self.patch = self.model.config.vision_config.patch_size           # 16
        self.im_end_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    # ------------------------------------------------------------------ prefill with deepstack
    def _prefill_embeds(self, inputs):
        import torch
        m = self.model.model
        input_ids = inputs["input_ids"]
        embeds = m.get_input_embeddings()(input_ids)
        image_embeds, deepstack = m.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
        image_embeds = torch.cat(image_embeds, 0) if isinstance(image_embeds, (list, tuple)) else image_embeds
        vis_mask = input_ids[0] == self.image_token_id
        visual_seq_idx = torch.nonzero(vis_mask).squeeze(-1)
        embeds[0, visual_seq_idx] = image_embeds.to(embeds.dtype)
        position_ids, _ = m.get_rope_index(input_ids, inputs["image_grid_thw"], None, inputs.get("attention_mask"))
        self._last_deepstack = [d.to(embeds.dtype) for d in deepstack]
        return embeds, image_embeds, visual_seq_idx, position_ids

    def _image_features(self, pixel_values, grid_thw):
        """E2 feature shift: (embeddings (N, D), DeepStack list), as _prefill_embeds gets them."""
        import torch
        e, ds = self.model.model.get_image_features(pixel_values, grid_thw)
        return (torch.cat(e, 0) if isinstance(e, (list, tuple)) else e), list(ds)

    def _generate_encoder_pruned(self, sample, multi_box, compressor) -> GenOutput:
        import torch
        inputs, metas, grids = self._prepare(sample, multi_box, resize_ratio=getattr(compressor, "pre_resize", None))
        tok = self.processor.tokenizer
        with torch.inference_mode():
            new_embeds, new_pos, keep, n_full = self._encoder_prune(sample, inputs, metas, grids, compressor)
            vis_full = torch.nonzero(inputs["input_ids"][0] == self.image_token_id).squeeze(-1)
            keep_t = torch.as_tensor(keep, device=new_embeds.device, dtype=torch.long)
            keep_seq = pu.sequence_keep_index(inputs["input_ids"].shape[1], vis_full.tolist(), keep).to(new_embeds.device)
            vis_mask_new = torch.zeros(new_embeds.shape[1], dtype=torch.bool, device=new_embeds.device)
            vis_mask_new[torch.isin(keep_seq, vis_full[keep_t])] = True
            members = getattr(self, "_last_override_members", None) or {}
            blank = getattr(self, "_last_blank", None) or []
            spans, _ = self._spans(grids)
            deepstack = []
            for d in self._last_deepstack:
                if members:          # VisionZip contextual tokens: target + mean(absorbed), as for the embedding
                    d = d.clone()
                    for t, mem in members.items():
                        if mem:
                            d[t] = d[t] + d[torch.as_tensor(mem, device=d.device)].mean(0)
                if blank:            # given-set blanking: the DeepStack features of a blanked token = the image mean too
                    d = d.clone()
                    bt = torch.as_tensor(blank, dtype=torch.long, device=d.device)
                    for (s, e) in spans:
                        sel = bt[(bt >= s) & (bt < e)]
                        if sel.numel():
                            d[sel] = d[s:e].float().mean(0).to(d.dtype)
                deepstack.append(d[keep_t])
            t0 = time.perf_counter()
            gen = self._manual_generate(new_embeds, new_pos, vis_mask_new, deepstack)
        text = tok.decode(gen, skip_special_tokens=True)
        # coarsen needs no metadata change here: REL_1000 outputs are relative to the whole image,
        # and the coarse grid still spans the whole image.
        return GenOutput(text=text, metas=metas, n_visual_full=int(n_full), n_visual_kept=len(keep),
                         kept_indices=keep, extra={"gen_time": time.perf_counter() - t0, "decode": "manual",
                                                   "blank_indices": list(blank) or None})

    def _rotated_keys(self, attn, h, position_embeddings):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
        B, L, _ = h.shape
        shape = (B, L, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
        cos, sin = position_embeddings
        _, k = apply_rotary_pos_emb(q, k, cos, sin)
        return k

    def _rotated_qk(self, attn, h, position_embeddings):
        """Qwen3VLTextAttention.forward up to the attention call: q / k norms, then RoPE with the merged (B, L, hd)
        cos / sin."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
        B, L, _ = h.shape
        shape = (B, L, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
        cos, sin = position_embeddings
        return apply_rotary_pos_emb(q, k, cos, sin)

    def _vision_rope(self):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
        return apply_rotary_pos_emb_vision

    def _vit_raster_order(self, grid_thw, n_units: int, device):
        import torch
        return torch.arange(n_units, device=device)      # no window attention: merge units are in raster order

    def _manual_generate(self, embeds, pos, vis_mask, deepstack) -> List[int]:
        """Greedy decode on the text model with explicit M-RoPE ids and DeepStack injection at prefill."""
        import torch
        tok = self.processor.tokenizer
        lm, head = self.model.model.language_model, self.model.lm_head
        out = lm(inputs_embeds=embeds, position_ids=pos, use_cache=True,
                 visual_pos_masks=vis_mask.view(1, -1), deepstack_visual_embeds=deepstack)
        cache = out.past_key_values
        logits = head(out.last_hidden_state[:, -1])
        mark_first_logits(self, logits)          # GRIP_TTFT=1 only: the first logits exist (11-23)
        gen = [int(logits.argmax())]
        start, L = int(pos.max()) + 1, embeds.shape[1]
        eos = self.model.generation_config.eos_token_id      # official stop ids [151645, 151643] (151643 added 2026-10-30)
        stops = {self.im_end_id, tok.eos_token_id} | set(eos if isinstance(eos, (list, tuple)) else [eos])
        for t in range(1, self.max_new_tokens):
            if gen[-1] in stops:
                break
            e = self.model.model.get_input_embeddings()(torch.tensor([[gen[-1]]], device=embeds.device))
            p = torch.full((3, 1, 1), start + t - 1, dtype=pos.dtype, device=embeds.device)
            out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True,
                     cache_position=torch.tensor([L + t - 1], device=embeds.device))
            cache = out.past_key_values
            gen.append(int(head(out.last_hidden_state[:, -1]).argmax()))
        return gen

    def generate_with_order(self, sample: Sample, order: str, multi_box: bool = False, seed: int = 0):
        """M8b on Qwen3-VL: permute image tokens (with their ids AND their DeepStack features)."""
        import torch
        inputs, metas, grids = self._prepare(sample, multi_box)
        with torch.inference_mode():
            embeds, _, vidx, pos = self._prefill_embeds(inputs)
            perm = torch.as_tensor(self.visual_order(grids, order, seed), device=embeds.device)
            new_embeds, new_pos = embeds.clone(), pos.clone()
            new_embeds[0, vidx] = embeds[0, vidx[perm]]
            new_pos[:, :, vidx] = pos[:, :, vidx[perm]]
            vis_mask = inputs["input_ids"][0] == self.image_token_id
            gen = self._manual_generate(new_embeds, new_pos, vis_mask, [d[perm] for d in self._last_deepstack])
        return self.processor.tokenizer.decode(gen, skip_special_tokens=True), metas

    def generate_with_positions(self, sample: Sample, factor, multi_box: bool = False):
        """M8: keep every token, rewrite image-token ids with per-axis divisors (see Qwen25VL)."""
        import torch
        inputs, metas, grids = self._prepare(sample, multi_box)
        with torch.inference_mode():
            embeds, _, vidx, pos = self._prefill_embeds(inputs)
            L = embeds.shape[1]
            spans, _ = self._spans(grids)
            plist, _ = pu.coarsen_position_list(list(range(L)), vidx.tolist(), spans, grids, factor)
            new_pos = torch.tensor(plist, dtype=pos.dtype, device=embeds.device).T.reshape(3, 1, -1)
            vis_mask = inputs["input_ids"][0] == self.image_token_id
            gen = self._manual_generate(embeds, new_pos, vis_mask, self._last_deepstack)
        return self.processor.tokenizer.decode(gen, skip_special_tokens=True), metas, bool(torch.equal(new_pos, pos))

    def _generate_layer_pruned(self, sample, multi_box, compressor) -> GenOutput:
        if compressor.layer is not None and compressor.layer < self.MIN_PRUNE_LAYER:
            compressor.layer = self.MIN_PRUNE_LAYER   # after the three DeepStack injections
        return super()._generate_layer_pruned(sample, multi_box, compressor)

    def score_sequence(self, *a, **k):
        raise NotImplementedError("qwen3-vl: score_sequence needs the deepstack-aware prefill (TODO)")

    def generate_with_attention(self, *a, **k):
        raise NotImplementedError("qwen3-vl: generate_with_attention TODO")
