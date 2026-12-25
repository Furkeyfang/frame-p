"""GLM-4.6V-Flash adapter (subclass of the Qwen2.5-VL adapter), 11-11.

Model: zai-org/GLM-4.6V-Flash (10.3 B, MIT), loaded from the transformers-4.57.1 view of the repo written by
scripts/glm46v_tf457.py (same weights; config keys in the 4.57.1 format).  Architecture = Glm4v (as
GLM-4.1V-9B-Thinking), checked against transformers 4.57.1 models/glm4v/modeling_glm4v.py:
  * vision: patch 14, 2 x 2 merge (28-px cells), one dynamic-resolution view per image (no tiles, no thumbnail); 24 full
    attention blocks in raster merge-unit order (no window reordering); a learned position embedding interpolated to
    the grid plus 2-D RoPE; post_layernorm -> 2 x 2 conv (downsample) -> merger MLP.
  * LLM: GLM-4-9B, 40 layers, 32 heads, 2 KV heads, head_dim 128, partial rotary (first 64 dims) with 3-D M-RoPE
    (mrope_section 8 / 12 / 12, pairs interleaved: rotate_half_llm); position_embeddings are (3, B, L, 64) cos / sin as
    in Qwen2.5-VL (not merged), the attention merges the sections itself.  Decoder layers add two extra norms
    (post_self_attn / post_mlp) -- black boxes to the hooks.
  * Glm4vModel.forward computes the M-RoPE ids with get_rope_index at the prefill and rope_deltas afterwards, exactly as
    Qwen2_5_VLModel.forward: _rope_override, _after_probe_drop and the llm_layer hooks work unchanged.
Official usage (model card / github zai-org/GLM-V, 11-11): grounding prompt "Help me to locate <expr> in the image and
give me its bounding boxes."; boxes [x1, y1, x2, y2] normalized by the image width / height and scaled by 1000, wrapped in
<|begin_of_box|> ... <|end_of_box|>  -> CoordSpace.REL_1000.  Non-thinking mode = the chat template with
enable_thinking=False ('/nothink' after the user text, '<think></think>' after <|assistant|>), the model's own switch.
Image size = the repo's preprocessor_config (size: shortest_edge 12544, longest_edge 9633792, i.e. up to 2 x 4.8 MP with
the temporal patch 2), resized by GLM's own smart_resize.  Decoding greedy, as for every model here (the repo's
generation_config samples; it sets no repetition penalty).
No method has official code for GLM: the Qwen2.5-VL ports run with the model's own pieces, as for Qwen3-VL (vision RoPE,
LLM RoPE, raster order, the merger input).  IVC-Prune's layer for 40 layers: round(40 * 16 / 28) = 23 (ivcprune.layer_for).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..schema import Sample
from .coords import CoordSpace, ImageMeta
from .qwen25vl import Qwen25VL

GROUNDING = "Help me to locate {expr} in the image and give me its bounding boxes."
# FRAME's pointer probe (-qd, PROBE 'answer'; dropped at the pruning layer, the answer is never forced): the start of
# the model's own answer up to where it is about to write x1, the role of Qwen's fixed JSON prefix '... {"bbox_2d": ['.
# GLM's non-thinking answers restate the expression in one fixed sentence, then the box.  N1 check 11-11 (first 40 dev
# answers, before any FRAME cell ran): 39 of 40 are "The bounding box of <expr> in the image is <|begin_of_box|>[[...",
# plural "boxes ... are" for a plural reading; the expression is the user's, sometimes with articles added or typos
# fixed; 1 of 40 is a free sentence.  So the probe is that sentence with the sample's expression as written, then the
# box opener (CPU smoke used the bare opener '<|begin_of_box|>[['; replaced before any GPU FRAME cell).
ANSWER_PREFIX: Optional[str] = "The bounding box of {expr} in the image is <|begin_of_box|>[["
ANSWER_PREFIX_MULTI = "The bounding boxes of {expr} in the image are <|begin_of_box|>[["


class Glm4V(Qwen25VL):
    name = "glm4v"
    coord_space = CoordSpace.REL_1000
    supports_multi_image = True

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, Glm4vForConditionalGeneration
        self.model = Glm4vForConditionalGeneration.from_pretrained(
            self.model_path, dtype=getattr(torch, self.dtype), device_map=self.device,
            attn_implementation=self.attn_impl or "sdpa").eval()
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        ip = self.processor.image_processor
        self._size0 = dict(ip.size)                           # the official resolution range (pixels x temporal patch)
        cfg = self.model.config
        self.image_token_id = cfg.image_token_id
        self.merge = cfg.vision_config.spatial_merge_size     # 2
        self.patch = cfg.vision_config.patch_size             # 14
        self.temporal = cfg.vision_config.temporal_patch_size  # 2
        tok = self.processor.tokenizer
        # Qwen's instruction span runs from <|vision_end|> to <|im_end|>; GLM's from <|end_of_image|> to <|assistant|>
        # (_encoder_prune reads config.vision_end_token_id and self.im_end_id; im_end_id is also a stop token of the
        # hand-written decoding loops, harmless here: GLM never writes <|assistant|> inside an answer).
        if not hasattr(cfg, "vision_end_token_id"):
            cfg.vision_end_token_id = cfg.image_end_token_id
        self.im_end_id = tok.convert_tokens_to_ids("<|assistant|>")

    # ------------------------------------------------------------------ prompts
    def build_messages(self, sample: Sample, multi_box: bool) -> List[Dict[str, Any]]:
        content = [{"type": "image", "image": p} for p in sample.image_paths]
        content.append({"type": "text", "text": GROUNDING.format(expr=sample.prompt)})
        return [{"role": "user", "content": content}]

    def _answer_prefix_text(self, sample: Sample, multi_box: bool) -> str:
        if ANSWER_PREFIX is None:
            raise NotImplementedError("glm4v: answer prefix not set yet (eval/models/glm4v.py ANSWER_PREFIX, from N1)")
        return (ANSWER_PREFIX_MULTI if multi_box else ANSWER_PREFIX).format(expr=sample.prompt)

    def _target_text(self, boxes_model_space, label: str) -> str:
        raise NotImplementedError("glm4v: score_sequence not wired")

    # ------------------------------------------------------------------ preprocessing
    def _target_size(self, h: int, w: int, max_pixels: Optional[int] = None, resize_ratio: Optional[float] = None):
        """(height, width) GLM's processor gives this image (its smart_resize with the repo's size range); with
        resize_ratio r the resize-down baseline: r x that pixel count, so the token budget matches pruning at r."""
        from transformers.models.glm4v.image_processing_glm4v import smart_resize
        f, T = self.patch * self.merge, self.temporal
        lo, hi = self._size0["shortest_edge"], self._size0["longest_edge"]
        if max_pixels is not None:
            hi = min(hi, T * max_pixels)
        hb, wb = smart_resize(T, h, w, temporal_factor=T, factor=f, min_pixels=lo, max_pixels=hi)
        if resize_ratio is not None:
            target = max(4 * f * f, int(resize_ratio * hb * wb))
            lo2, hi2 = (T * target, T * target) if resize_ratio > 1 else (T * f * f, T * target)
            hb, wb = smart_resize(T, h, w, temporal_factor=T, factor=f, min_pixels=lo2, max_pixels=hi2)
        return hb, wb

    def _prepare(self, sample: Sample, multi_box: bool, max_pixels: Optional[int] = None,
                 resize_ratio: Optional[float] = None, answer_prefix: Optional[str] = None,
                 probe: Optional[str] = None):
        """As Qwen25VL._prepare (same answer_prefix / probe bookkeeping), with GLM's processor.  Every image is resized
        here to the size GLM's processor would choose (_target_size, PIL bicubic = the processor's own resample), and the
        processor gets a range that keeps it, so the native and the resize-down paths take one route."""
        from PIL import Image
        if self.fixed_side:
            raise NotImplementedError("glm4v: fixed_side not supported")
        messages = self.build_messages(sample, multi_box)
        images = []
        for p in sample.image_paths:
            with Image.open(p) as im:
                im = im.convert("RGB")
            hb, wb = self._target_size(im.height, im.width, max_pixels, resize_ratio)
            images.append(im if (im.height, im.width) == (hb, wb) else im.resize((wb, hb), Image.Resampling.BICUBIC))
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        self._answer_prefix_len = self._probe_len = 0
        if answer_prefix or probe:
            tok = self.processor.tokenizer
            n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])          # noqa: E731
            forced = text + (answer_prefix or "")
            self._answer_prefix_len = n(forced + (probe or "")) - n(text)
            self._probe_len = n(forced + (probe or "")) - n(forced)
            text = forced + (probe or "")
        ip = self.processor.image_processor
        f, T = self.patch * self.merge, self.temporal
        old = ip.size
        ip.size = {"shortest_edge": T * f * f, "longest_edge": T * max(im.height * im.width for im in images) + 1}
        try:
            inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        finally:
            ip.size = old
        self._last_images = images      # E2 feature shift re-encodes these (already at the processor's size)
        metas, grids = [], []
        for i, (t, h, w) in enumerate(inputs["image_grid_thw"].tolist()):
            assert (h * self.patch, w * self.patch) == (images[i].height, images[i].width), "processor re-resized"
            metas.append(ImageMeta(orig_w=sample.widths[i], orig_h=sample.heights[i],
                                   proc_w=w * self.patch, proc_h=h * self.patch,
                                   grid_h=h // self.merge, grid_w=w // self.merge))
            grids.append((t, h // self.merge, w // self.merge))
        inputs.pop("mm_token_type_ids", None)
        return inputs, metas, grids

    def _alt_pixel_inputs(self, image):
        """E2 feature shift: pixel inputs of one image already at a size GLM's processor keeps, through the same
        size-range route as _prepare (so the original and the re-encoded image take one path)."""
        ip = self.processor.image_processor
        f, T = self.patch * self.merge, self.temporal
        old = ip.size
        ip.size = {"shortest_edge": T * f * f, "longest_edge": T * image.height * image.width + 1}
        try:
            enc = ip(images=[image], return_tensors="pt")
        finally:
            ip.size = old
        return enc["pixel_values"].to(self.model.device), enc["image_grid_thw"].to(self.model.device)

    # ------------------------------------------------------------------ vision tower pieces
    def _vision_rope(self):
        from transformers.models.glm4v.modeling_glm4v import apply_rotary_pos_emb_vision
        return apply_rotary_pos_emb_vision

    def _vit_raster_order(self, grid_thw, n_units: int, device):
        import torch
        return torch.arange(n_units, device=device)      # no window attention: merge units are in raster order

    def _vit_merger_input(self, x, grid_thw):
        """The merger's input is already one vector per merged token (the 2 x 2 conv output), in raster order."""
        return x

    def _vit_last_attention(self, store, grid_thw, chunk: int = 2048):
        """Qwen25VL._vit_last_attention (VisionZip's criterion) computed in blocks of query rows: GLM keeps images up to
        6,144 merged tokens (24,576 patches; GRIP-v2 dev max), whose whole (heads, S, S) float32 map would take ~29 GB on
        a GPU shared by four lanes.  Same quantity: per image, softmax(q k^T / sqrt(d)) in float32, cast to q's dtype,
        mean over heads, summed over the query rows (here block by block, accumulated in float32), averaged over the 4
        patches of a merge unit; keys averaged the same way and over heads.  No window order (raster)."""
        import math
        import torch
        apply_rotary_pos_emb_vision = self._vision_rope()
        attn = self.model.model.visual.blocks[-1].attn
        x = store["hidden"]
        S = x.shape[0]
        q, k, _ = attn.qkv(x).reshape(S, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = store["position_embeddings"]
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k = q.transpose(0, 1), k.transpose(0, 1)                      # (heads, S, head_dim)
        cu = [int(c) for c in store["cu_seqlens"].tolist()]
        recv = torch.zeros(S, dtype=torch.float32, device=x.device)
        for a, b in zip(cu[:-1], cu[1:]):                                 # block-diagonal mask = per image
            kt = k[:, a:b].transpose(1, 2)
            for r in range(a, b, chunk):
                w = torch.matmul(q[:, r:min(r + chunk, b)], kt) / math.sqrt(q.shape[-1])
                w = torch.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
                recv[a:b] += w.mean(0).float().sum(0)
        recv = recv.to(q.dtype)
        unit = self._merge_unit()
        recv = recv.view(S // unit, unit).mean(-1)
        keys = k.reshape(k.shape[0], S // unit, unit, k.shape[-1]).mean(2).mean(0)
        return recv, keys

    def _vision_attn_configs(self):
        raise NotImplementedError("glm4v: vit_attn_impl (Nuwa) not wired")

    # ------------------------------------------------------------------ LLM pieces
    def _rotated_qk(self, attn, h, position_embeddings):
        """Glm4vTextAttention.forward up to the attention call: q / k projections (with bias), then GLM's M-RoPE
        (sections merged inside, interleaved pairs, first half of the head dims)."""
        from transformers.models.glm4v.modeling_glm4v import apply_multimodal_rotary_pos_emb
        B, L, _ = h.shape
        q = attn.q_proj(h).view(B, L, -1, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(h).view(B, L, -1, attn.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        return apply_multimodal_rotary_pos_emb(q, k, cos, sin, attn.rope_scaling["mrope_section"])

    def _rotated_keys(self, attn, h, position_embeddings):
        return self._rotated_qk(attn, h, position_embeddings)[1]

    # ------------------------------------------------------------------ not wired
    def _generate_two_stage_pruned(self, *a, **k):
        raise NotImplementedError("glm4v: Nuwa's two-stage path is Qwen2.5-VL only")

    def score_sequence(self, *a, **k):
        raise NotImplementedError("glm4v: score_sequence not wired")

    def generate_with_attention(self, *a, **k):
        raise NotImplementedError("glm4v: generate_with_attention not wired")
