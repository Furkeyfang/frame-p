"""InternVL3 / InternVL3.5 adapter (remote code `InternVLChatModel`; LLM = Qwen3ForCausalLM, 1-D RoPE).

Coordinate space : REL_1000, official output  <ref>expr</ref><box>[[x1, y1, x2, y2]]</box>
Vision input     : dynamic tiling, 448x448 tiles -> 256 tokens each (16x16 after pixel-shuffle) + thumbnail.
                   Token layout per image: [tile_1 ... tile_k, thumbnail].  No 2-D grid; the IVC-token
                   notion of 2-D M-RoPE does not apply (this is the architecture that tests it).

Compression
-----------
chat() builds the prompt (system + template) and calls self.model.generate(pixel_values, input_ids, ...).
We swap that method for a wrapper that reproduces its body (extract_feature -> input_embeds with
<IMG_CONTEXT> positions replaced), applies the keep-set, and runs our own greedy loop on the
language model with explicit 1-D position ids:
    gather   (keep_position_ids=True) : survivors keep their original positions
    re-index (keep_position_ids=False): contiguous 0..L'-1  (= what HF generate() does with inputs_embeds)
llm_layer-stage hooks are inherited from the Qwen2.5-VL adapter (decoder layers / rotary resolved via
_decoder_layers / _rotary); cos/sin here are (B, L, hd).

Official-method ports (no method has official InternVL3.5 code; IVC-Prune has official InternVL2.5 code, used here):
  * keys for DART: Qwen3 attention, q / k norms before the 1-D RoPE (_rotated_keys)
  * VisionZip / VisPruner: InternViT HAS a [CLS] token, so the official LLaVA criterion applies -- [CLS] attention of
    the feature layer (select_layer = -1: the last layer), heads averaged, per tile; the 4 patches a pixel-shuffled
    token merges are averaged; VisionZip's merge keys = that layer's keys (heads and the 4 patches averaged);
    VisPruner's features = the projector (mlp1) input, i.e. the pixel-shuffled ViT features
  * CDPruner: instruction = the text after the last </img> up to <|im_end|>
  * IVC-Prune: the official InternVL2.5 variant (methods/ivcprune.py ivcp_select_tiled) on [tiles, thumbnail], layer
    = half the depth (official 16 of 32), earlier KV caches pruned; decoding keeps the original positions (the
    official code continues at L' + t after the first step, an inconsistency not reproduced)
  * S2Prune (2026-11-18; before that refused): official code is Qwen2.5-VL only and its allocation is defined on one
    2-D grid.  Our adaptation (methods/s2prune.py select_s2prune_tiled): the tiles stitched into one grid of the whole
    image plus the thumbnail as a second grid, the budget split in proportion to their token counts; pruning layer 1,
    the layer-0 KV cache pruned, original positions kept -- as on Qwen2.5-VL.  s2prune_lite stays refused.

Given-set mechanism ops (origin probe, phase 2, 2026-11-18; encoder stage, gather only -- methods/given.py):
  * pos_off / seq_off: the ids are 1-D, so an entry's offset is dt + dh + dw (the sets write it in the dh slot:
    16 ids = one token row of a tile or of the thumbnail).  The decoding positions continue after the UNSHIFTED last
    id, so only the named tokens move.
  * feat_src {"pad": [top, bottom], "pairs": [[i, j]]}: the image is encoded a second time with its content moved
    down by `top` token rows inside the same tiles (internvl_preprocess.load_image_shifted; the Qwen adapters instead
    add rows to the grid) and the last `bottom` rows blanked; kept token i's LLM-input embedding := token j of that
    encoding (same [tiles, thumbnail] layout and count).  Ids unchanged.  Pad [0, 0], j = i is the identity.
  The other ops (pos_src, copy_src, order, block, blank) stay refused on this adapter.
"""
from __future__ import annotations

import contextlib
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..schema import Sample
from .base import GenOutput
from .coords import CoordSpace, ImageMeta
from .qwen25vl import FirstLogitTimer, Qwen25VL, mark_first_logits
from . import pruning_utils as pu

GROUNDING_SINGLE = "Please provide the bounding box coordinate of the region this sentence describes: <ref>{expr}</ref>"
GROUNDING_MULTI = ("Please provide the bounding box coordinates of all regions this sentence describes: <ref>{expr}</ref>. "
                   "Output one <box>[[x1, y1, x2, y2]]</box> per instance, or 'None' if there is no such object.")


class InternVL(Qwen25VL):
    name = "internvl"
    coord_space = CoordSpace.REL_1000
    supports_multi_image = True

    def __init__(self, model_path: str, max_tiles: int = 12, tile: int = 448, **kw):
        super().__init__(model_path, **kw)
        self.max_tiles, self.tile = max_tiles, tile

    # ------------------------------------------------------------------ lifecycle
    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.model = AutoModel.from_pretrained(self.model_path, dtype=getattr(torch, self.dtype), trust_remote_code=True,
                                               device_map=self.device).eval()
        self._apply_llm_attn_impl()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True, use_fast=False)
        self.tokens_per_tile = int(self.model.num_image_token)          # 256
        self.side = int(self.tokens_per_tile ** 0.5)                      # 16
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.model.img_context_token_id = self.img_context_token_id
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def _decoder_layers(self):
        return self.model.language_model.model.layers

    def _rotary(self):
        return self.model.language_model.model.rotary_emb

    def _final_norm(self):
        return self.model.language_model.model.norm

    def _rotated_keys(self, attn, h, position_embeddings):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        B, L, _ = h.shape
        shape = (B, L, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
        cos, sin = position_embeddings
        _, k = apply_rotary_pos_emb(q, k, cos, sin)
        return k

    def _rotated_qk(self, attn, h, position_embeddings):
        """Qwen3Attention.forward up to the attention call: q / k norms, then the 1-D RoPE."""
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        B, L, _ = h.shape
        shape = (B, L, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
        cos, sin = position_embeddings
        return apply_rotary_pos_emb(q, k, cos, sin)

    def _apply_llm_attn_impl(self) -> None:
        """--attn-impl for the LLM, opt-in.  Without flash-attn the remote InternVLChatModel forces its LLM to eager
        (config.llm_config._attn_implementation = 'eager'), so every InternVL run so far used eager attention whatever
        --attn-impl said.  attn_impl=None (the default; chain_slurm4.sh for fastv_rows) leaves that unchanged, 'eager'
        (chain_slurm3/4.sh for fastv) restates it, 'sdpa' (opt-in, e.g. "fastv_rows:--attn-impl sdpa") runs the Qwen3
        LLM with sdpa: ~1 GB instead of ~3.7 GB activations at 3.3k visual tokens (CPU, real model, 2026-10-24), but a
        different kernel from every other InternVL cell (bf16: 369 / 370 kept tokens shared with eager, decodes may
        differ).  The switch is per process, not per method: '--attn-impl sdpa' (silently ignored before 2026-10-24)
        now puts the InternVL LLM on sdpa for whatever method that run uses; no current plan passes it to InternVL."""
        if self.attn_impl:
            self.model.language_model.config._attn_implementation = self.attn_impl

    def _layer_ctx_extras(self, metas):
        return {"tile_layouts": [m.__dict__["tiles"] for m in metas]}

    def _internvit_cls_attention(self, x):
        """[CLS] attention and keys of the last InternViT layer for its normed input x (tiles, 1 + P, C), computed as
        InternAttention._naive_attn does (softmax in the model dtype, bf16); the 2 x 2 patches a pixel-shuffled token
        merges averaged.  Heads reduced as each official LLaVA code does: VisPruner averages them (llava_arch.py:154),
        VisionZip sums them (clip_encoder.py:52).  Before 2026-10-30 the softmax and all reductions ran in float32 and
        both methods used the head mean.
        -> (cls attention, head mean (tiles * P / 4,), keys (tiles * P / 4, head_dim), cls attention, head sum)."""
        import torch
        attn = self.model.vision_model.encoder.layers[-1].attn
        B, N, C = x.shape
        qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        if attn.qk_normalization:
            B_, H_, N_, D_ = q.shape
            q = attn.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
            k = attn.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(B_, N_, H_, D_).transpose(1, 2)
        a = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(dim=-1)                # (tiles, H, N, N), model dtype
        heads = a[:, :, 0, 1:]                                                       # (tiles, H, P)
        keys = k[:, :, 1:].mean(1)                                                   # (tiles, P, D)
        side = int(round((N - 1) ** 0.5))
        h2 = side // 2                                    # pixel shuffle: token (i, j) = patch rows 2i..2i+1, cols 2j..2j+1
        shuffle = lambda t: t.view(B, h2, 2, h2, 2).mean(dim=(2, 4)).reshape(-1)
        keys = keys.view(B, h2, 2, h2, 2, -1).mean(dim=(2, 4)).reshape(B * h2 * h2, -1)
        return shuffle(heads.mean(1)), keys, shuffle(heads.sum(1))

    def _layer_values(self, layer, hidden):
        """IVC-Prune's value states as the official InternVL2.5 port computes them (IVC-Prune @03afd9c, transformers/
        .../internvl/modeling_internlm2.py compute_attention_weights, lines 1450-1481): the value projection of the
        layer's input hidden state WITHOUT the attention RMSNorm (wqkv(hidden_states) there; v_proj here), KV heads
        repeated to the attention heads (the similarity is averaged over heads, so the repeat does not change it).
        Before 2026-10-30 the Qwen2.5-VL port's normed values were used on InternVL too."""
        attn = layer.self_attn
        B, L, _ = hidden.shape
        v = attn.v_proj(hidden).view(B, L, -1, attn.head_dim).transpose(1, 2)
        return v.repeat_interleave(attn.num_key_value_groups, dim=1)

    # ------------------------------------------------------------------ prompts / tiling
    def build_messages(self, sample: Sample, multi_box: bool) -> List[Dict[str, Any]]:
        tmpl = GROUNDING_MULTI if multi_box else GROUNDING_SINGLE
        prefix = "".join(f"Image-{i + 1}: <image>\n" for i in range(len(sample.image_paths))) if sample.is_multi_image else "<image>\n"
        return [{"role": "user", "content": prefix + tmpl.format(expr=sample.prompt)}]

    def _load_tiles(self, path: str, max_tiles: Optional[int] = None):
        from .internvl_preprocess import load_image_dynamic
        return load_image_dynamic(path, input_size=self.tile, max_num=max_tiles or self.max_tiles)

    def _prepare_tiles(self, sample: Sample, max_tiles: Optional[int] = None):
        import torch
        pvs, metas, patch_lists, grids = [], [], [], []
        for i, p in enumerate(sample.image_paths):
            pv, layout = self._load_tiles(p, max_tiles)
            pvs.append(pv.to(getattr(torch, self.dtype)).to(self.model.device))
            patch_lists.append(pv.shape[0])
            m = ImageMeta(orig_w=sample.widths[i], orig_h=sample.heights[i], grid_h=None, grid_w=None)
            m.__dict__["tiles"] = layout
            metas.append(m)
            grids.append((pv.shape[0], self.side, self.side))   # t = number of tiles (incl. thumbnail)
        return torch.cat(pvs, 0), metas, patch_lists, grids

    # ------------------------------------------------------------------ baseline
    def generate_baseline(self, sample: Sample, multi_box: bool, max_tiles: Optional[int] = None, **_) -> GenOutput:
        import torch
        pixel_values, metas, patch_lists, grids = self._prepare_tiles(sample, max_tiles)
        question = self.build_messages(sample, multi_box)[0]["content"]
        gen_cfg = dict(max_new_tokens=self.max_new_tokens, do_sample=False)
        if os.environ.get("GRIP_TTFT") == "1":      # 11-23: chat() -> generate() -> language_model.generate(**kwargs)
            from transformers import LogitsProcessorList
            gen_cfg["logits_processor"] = LogitsProcessorList([FirstLogitTimer(self)])
        t0 = time.perf_counter()
        with torch.inference_mode():
            text = self.model.chat(self.tokenizer, pixel_values, question, gen_cfg,
                                   num_patches_list=patch_lists if sample.is_multi_image else None)
        n_vis = int(pixel_values.shape[0]) * self.tokens_per_tile
        return GenOutput(text=text, metas=metas, n_visual_full=n_vis, n_visual_kept=n_vis,
                         extra={"gen_time": time.perf_counter() - t0})

    # ------------------------------------------------------------------ compressed
    def resize_max_tiles(self, sample: Sample, ratio: float):
        """Budget-matched resize for tiled input: the max_num giving the most tiles (incl. thumbnail) that do not
        exceed ratio x this sample's own full tile count, so resize never gets more tokens than the pruning
        methods at the same ratio.  InternViT tiles are fixed at 448 px = 256 tokens and the layouts are coarse
        (a 4:3 image: 13 / 7 / 5 / 1 tiles), so the budget is quantised with a floor of one tile, which exceeds
        1/18 of a 13-tile image.  The achieved count is recorded per prediction (n_visual_kept vs n_visual_full)
        and resize is compared at its achieved budget."""
        from .internvl_preprocess import tile_layout

        def count(mn):
            n = 0
            for w, h in zip(sample.widths, sample.heights):
                c, r, th = tile_layout(w, h, max_num=mn, image_size=self.tile)
                n += c * r + int(th)
            return n
        full = count(self.max_tiles)
        fits = [mn for mn in range(1, self.max_tiles + 1) if count(mn) <= ratio * full + 1e-9]
        best = max(fits, key=lambda mn: (count(mn), -mn)) if fits else 1
        return best, full

    def generate_compressed(self, sample: Sample, multi_box: bool, compressor) -> GenOutput:
        if compressor.stage == "input":
            mn, full = self.resize_max_tiles(sample, compressor.ratio)
            out = self.generate_baseline(sample, multi_box, max_tiles=mn)
            out.n_visual_full = full * self.tokens_per_tile
            return out
        if compressor.stage in ("encoder", "llm_layer"):
            return self._generate_pruned(sample, multi_box, compressor)
        if compressor.stage == "encoder+llm_layer":          # Nüwa (2026-11-07): official code for Qwen2.5-VL only
            raise NotImplementedError(f"{compressor.name}: official code exists for Qwen2.5-VL only "
                                      f"(eval/methods/nuwa.py); not ported to {self.name}")
        raise NotImplementedError(f"stage {compressor.stage} on {self.name}")

    @contextlib.contextmanager
    def _patched_generate(self, fn):
        orig = self.model.generate
        self.model.generate = fn
        try:
            yield
        finally:
            self.model.generate = orig

    def _answer_prefix_text(self, sample: Sample, multi_box: bool) -> str:
        """The start of an InternVL grounding answer: the expression echoed in <ref> and the box opener
        (1377 / 1378 uncompressed v2_dev answers read '<expr>[[' once the special tokens are dropped)."""
        return f"<ref>{sample.prompt}</ref><box>[["

    def _after_probe_drop(self, n: int) -> None:
        """The manual decoding loop below continues its positions after the last kept token itself."""

    def _generate_pruned(self, sample, multi_box, compressor) -> GenOutput:
        import torch
        if getattr(compressor, "pre_resize", None) is not None:
            raise NotImplementedError("internvl: hyb- / up<f>- (pre_resize) are implemented for the Qwen adapters only")
        if getattr(compressor, "pos_policy", None) == "coarsen":
            raise NotImplementedError("internvl: 1-D RoPE has no 2-D layout to coarsen")
        if compressor.name.startswith("s2prune_lite"):
            raise NotImplementedError("s2prune_lite: its allocation is defined on one 2-D token grid; InternVL tiles "
                                      "are supported by the official port only (s2prune, select_s2prune_tiled)")
        from ..methods.base import CompressionContext
        pixel_values, metas, patch_lists, grids = self._prepare_tiles(sample)   # (bug fixed 2026-10-22: multi_box was passed as max_tiles)
        question = self.build_messages(sample, multi_box)[0]["content"]
        state: Dict[str, Any] = {}
        lm = self.model.language_model
        prefix_ids, self._answer_prefix_len, self._probe_len, n_forced = None, 0, 0, 0
        key = getattr(compressor, "probe", None)
        if getattr(compressor, "answer_prefix", None) or key:   # FRAME -qptr / -qpre / -qd / -qx: appended text
            if compressor.stage != "llm_layer":
                raise NotImplementedError("answer_prefix / probe: llm_layer compressors only")
            forced = self._answer_prefix_text(sample, multi_box) if getattr(compressor, "answer_prefix", None) else ""
            probe = self._probe_text(sample, multi_box, key) if key else ""
            enc = lambda s: self.tokenizer(s, add_special_tokens=False, return_tensors="pt")["input_ids"]  # noqa: E731
            prefix_ids = enc(forced + probe)
            n_forced = int(enc(forced).shape[1]) if forced else 0
            self._answer_prefix_len = int(prefix_ids.shape[1])
            self._probe_len = self._answer_prefix_len - n_forced
        core, head = lm.model, lm.get_output_embeddings()
        tok = self.tokenizer

        @torch.inference_mode()     # the whole replacement runs without autograd: before 2026-10-23 the vision tower
        # and the embedding ran outside inference_mode, building a graph over the tower (extra memory) and making
        # VisionZip's .numpy() fail on every sample ("Can't call numpy() on Tensor that requires grad")
        def pruned_generate(pixel_values=None, input_ids=None, attention_mask=None, **gk):
            store, vit_hooks = {}, []
            if compressor.stage == "encoder" and getattr(compressor, "needs_vit_attention", False):
                def _cap_attn(mod, args, kwargs):
                    store["vit_x"] = kwargs.get("hidden_states", args[0] if args else None)
                vit_hooks.append(self.model.vision_model.encoder.layers[-1].attn.register_forward_pre_hook(
                    _cap_attn, with_kwargs=True))
            if compressor.stage == "encoder" and getattr(compressor, "needs_vit_features", False):
                def _cap_proj(mod, args, kwargs):
                    store["proj_in"] = args[0] if args else next(iter(kwargs.values()))
                vit_hooks.append(self.model.mlp1.register_forward_pre_hook(_cap_proj, with_kwargs=True))
            try:
                vit = self.model.extract_feature(pixel_values)               # (tiles, 256, C)
            finally:
                for h in vit_hooks:
                    h.remove()
            C = vit.shape[-1]
            if prefix_ids is not None:
                input_ids = torch.cat([input_ids, prefix_ids.to(input_ids.device)], dim=1)
            emb = lm.get_input_embeddings()(input_ids)                        # (1, L, C)
            ids = input_ids[0]
            vis_mask = ids == self.img_context_token_id
            visual_seq_idx = torch.nonzero(vis_mask).squeeze(-1)
            image_embeds = vit.reshape(-1, C).to(emb.dtype)
            emb[0, visual_seq_idx] = image_embeds
            L = emb.shape[1]
            spans, off = [], 0
            for n_t in patch_lists:
                spans.append((off, off + n_t * self.tokens_per_tile)); off += n_t * self.tokens_per_tile
            pos_full = torch.arange(L, device=emb.device).view(1, L)
            max_new = gk.get("max_new_tokens", self.max_new_tokens)
            eos = gk.get("eos_token_id", self.im_end_id)
            if compressor.stage == "encoder":
                ctx = CompressionContext(stage="encoder", ratio=compressor.ratio, sample=sample, metas=metas,
                                         visual=image_embeds, image_spans=spans, grids=grids,
                                         text=emb[0, ~vis_mask], vit_cls_attn=None, seed=compressor.seed)
                if "vit_x" in store:          # [CLS] attention: the official criterion for towers with a [CLS] token
                    cls, keys, cls_sum = self._internvit_cls_attention(store["vit_x"])
                    ctx.vit_cls_attn = cls
                    ctx.extra.update(vit_attn_received=cls, vit_attn_received_sum=cls_sum, vit_keys=keys,
                                     vit_attn_kind="cls")
                if "proj_in" in store:
                    pin = store["proj_in"]
                    ctx.extra["vit_features"] = pin.reshape(-1, pin.shape[-1])
                    # official LLaVA VisionZip merges the contextual tokens in the tower-feature space and then
                    # projects them (llava_arch.py:31-40): here the projector (mlp1) input, then mlp1
                    ctx.extra["merge_features"] = ctx.extra["vit_features"]
                    ctx.extra["projector"] = lambda z: self.model.mlp1(z[None].to(pin.dtype))[0]
                if getattr(compressor, "per_tile", False):
                    # official LLaVA-NeXT VisionZip / VisPruner select per crop with one count per crop
                    # (VisionZip llava_arch.py:94-95, clip_encoder.py:53; VisPruner llava_arch.py:141-186, 201):
                    # every 256-token tile (thumbnail included) is its own selection span; the image's budget
                    # n_keep(N) is split evenly over its tiles (remainder to the first tiles).  Before 2026-10-30
                    # both methods selected over the whole image at once.
                    tq = []
                    for (s, e) in spans:
                        n_t = (e - s) // self.tokens_per_tile
                        base, rem = divmod(compressor.n_keep(e - s), n_t)
                        tq += [(s + i * self.tokens_per_tile, s + (i + 1) * self.tokens_per_tile, base + (i < rem))
                               for i in range(n_t)]
                    ctx.extra["tile_quota_spans"] = tq
                iend = torch.nonzero(ids == self.tokenizer.convert_tokens_to_ids("</img>")).squeeze(-1)
                if iend.numel():              # the user instruction after the last image (CDPruner)
                    a0 = int(iend[-1]) + 1
                    stop = torch.nonzero(ids[a0:] == self.im_end_id).squeeze(-1)
                    b0 = a0 + int(stop[0]) if stop.numel() else L
                    ctx.extra["instruction_embeds"] = emb[0, a0:b0]
                ctx.extra["given_ops_supported"] = {"pos_off", "seq_off", "feat_src"}   # 1-D forms, module docstring
                compressor.check_requirements(ctx)
                keep = compressor.select(ctx)
                if ctx.extra.get("embed_blank"):
                    raise NotImplementedError("embed_blank (given sets with 'blank') is implemented for Qwen2.5-VL / "
                                              "Qwen3-VL only")
                override = ctx.extra.get("embed_override") or {}
                if override:                  # VisionZip contextual tokens replace their target's embedding
                    emb = emb.clone()
                    for vi, vec in override.items():
                        emb[0, visual_seq_idx[vi]] = vec.to(emb.dtype)
                feat = ctx.extra.get("given_feat_src")
                if feat:                      # origin probe: kept token i := token j of a shifted re-encoding
                    emb = self._apply_feat_src_tiled(emb, visual_seq_idx, sample, feat, int(off),
                                                     ctx.extra.get("given_ops"))
                keep_seq = pu.sequence_keep_index(L, visual_seq_idx.tolist(), keep).to(emb.device)
                emb = emb[:, keep_seq]
                pos = pu.gather_positions(pos_full, keep_seq, compressor.keep_position_ids)
                state["pos_end"] = int(pos.max()) + 1          # before any id shift: decoding continues from here
                pos_off, seq_off = ctx.extra.get("given_pos_off") or [], ctx.extra.get("given_seq_off") or []
                if pos_off or seq_off:
                    pos = self._apply_pos_ops_1d(pos, keep_seq, visual_seq_idx, keep, ids, pos_off, seq_off,
                                                 ctx.extra.get("given_ops"))
                if "given_ops" in ctx.extra:
                    state["given"] = (ctx.extra.get("given_added"), ctx.extra.get("given_ops"))
                state.update(keep=keep, n_full=int(off))
                handles = []
            else:
                pos = pos_full
                handles, hstate = self._install_layer_hooks(sample, metas, grids, compressor, visual_seq_idx, query_pos=L - 1)
                state.update(n_full=int(off), hstate=hstate)
            try:
                with torch.inference_mode():
                    # No output_attentions: with eager attention every self_attn already returns its weights, and the
                    # layer-(k-1) hook in _install_layer_hooks captures the one map the criterion needs.  Requesting
                    # output_attentions also keeps all 36 layers' (heads x L x L) maps -- ~26 GB per sample at InternVL's
                    # ~2-3k visual tokens -- which OOMed every FastV cell on 2026-10-23 (rows recorded as errors and
                    # redone by --retry-errors).
                    out = core(inputs_embeds=emb, position_ids=pos, use_cache=True)
                    cache = out.past_key_values
                    logits = head(out.last_hidden_state[:, -1])
                    mark_first_logits(self, logits)          # GRIP_TTFT=1 only: the first logits exist (11-23)
                    gen = [int(logits.argmax())]
                    start = state.get("pos_end", int(pos.max()) + 1) - self._probe_len   # a dropped probe leaves no positions
                    Lp = emb.shape[1]
                    for t in range(1, max_new):
                        if gen[-1] in (eos, self.im_end_id, tok.eos_token_id):
                            break
                        e = lm.get_input_embeddings()(torch.tensor([[gen[-1]]], device=emb.device))
                        p = torch.tensor([[start + t - 1]], device=emb.device)
                        out = core(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True,
                                   cache_position=torch.tensor([Lp + t - 1], device=emb.device))
                        cache = out.past_key_values
                        gen.append(int(head(out.last_hidden_state[:, -1]).argmax()))
            finally:
                for h in handles:
                    h.remove()
            if "hstate" in state and state["hstate"].get("keep") is not None:
                hs = state["hstate"]
                state.update(keep=hs["keep"], n_alive=hs.get("n_alive"),
                             stage_kept=hs["stage_kept"] if len(hs["stage_kept"]) > 1 else None,
                             stage_merged=hs["stage_merged"] if any(hs["stage_merged"]) else None)
            if "hstate" in state:
                # break the hook state's reset-closure cycle: it keeps layer k-1's eager attention map and layer
                # inputs, which otherwise waited for the cyclic GC and leaked ~0.16 GB of GPU memory per sample
                # (llm_layer cells ran out of memory after ~500-700 samples)
                state.pop("hstate").clear()
            return torch.tensor([gen], device=emb.device)

        gen_cfg = dict(max_new_tokens=self.max_new_tokens, do_sample=False)
        t0 = time.perf_counter()
        with self._patched_generate(pruned_generate):
            text = self.model.chat(tok, pixel_values, question, gen_cfg,
                                   num_patches_list=patch_lists if sample.is_multi_image else None)
        if n_forced:                                                 # chat() decodes the generated tokens only
            text = tok.decode(prefix_ids[0, :n_forced].tolist(), skip_special_tokens=True) + text
        self._probe_len = 0
        keep = state.get("keep")
        n_kept = state.get("n_alive") or (len(keep) if keep is not None else state.get("n_full"))
        given = state.get("given")
        if given is not None:                 # Qwen25VL.predict copies it to Prediction.given_added / given_ops
            self._last_given = given
        return GenOutput(text=text, metas=metas, n_visual_full=state.get("n_full"), n_visual_kept=n_kept,
                         kept_indices=keep,
                         extra={"gen_time": time.perf_counter() - t0, "decode": "manual",
                                **({"given_added": given[0], "given_ops": given[1]} if given is not None else {}),
                                "grids": [list(g) for g in grids], "stage_kept": state.get("stage_kept"),
                                "stage_merged": state.get("stage_merged"),
                                "tiles": [list(m.__dict__["tiles"]) for m in metas]})

    # .................................................................. origin probe, phase 2 (2026-11-18)
    def _apply_pos_ops_1d(self, pos, keep_seq, visual_seq_idx, keep, input_ids, pos_off, seq_off, ops):
        """Given-set pos_off / seq_off on 1-D position ids (1, L'): kept visual token i, or the non-visual token at
        sequence offset rel (< 0) from the image's first token, keeps its own id plus dt + dh + dw.  Single image
        (GivenSet checks).  The moved text token's id goes into the given_ops record (seq_off_token_ids)."""
        import torch
        if pos.dim() != 2 or pos.shape[0] != 1:
            raise ValueError(f"1-D position ids of shape (1, L) expected, got {tuple(pos.shape)}")
        pos = pos.clone()
        if pos_off:
            kt = torch.as_tensor(keep, dtype=torch.long, device=visual_seq_idx.device)
            slot = dict(zip(keep, torch.searchsorted(keep_seq, visual_seq_idx[kt].to(keep_seq.device)).tolist()))
            for i, dt, dh, dw in pos_off:
                pos[0, slot[i]] += dt + dh + dw
        tok_ids = []
        first = int(visual_seq_idx[0])
        for rel, dt, dh, dw in seq_off:
            orig = first + rel
            if orig < 0 or int(input_ids[orig]) == self.img_context_token_id:
                raise ValueError(f"given-set seq_off: sequence offset {rel} from the image is not a text token")
            sl = int(torch.searchsorted(keep_seq, torch.as_tensor([orig], device=keep_seq.device))[0])
            if sl >= keep_seq.numel() or int(keep_seq[sl]) != orig:
                raise RuntimeError(f"given-set seq_off: token {orig} is not in the pruned sequence")
            pos[0, sl] += dt + dh + dw
            tok_ids.append(int(input_ids[orig]))
        if ops is not None and seq_off:
            ops["seq_off_token_ids"] = tok_ids
        return pos

    def _apply_feat_src_tiled(self, emb, visual_seq_idx, sample, feat, n_full: int, ops):
        """Given-set feat_src on tiled input (module docstring): re-encode the image with its content moved down by
        `top` token rows / its last `bottom` rows blanked, then kept token i's LLM-input embedding := token j of that
        encoding.  Position ids are untouched."""
        import torch
        from .internvl_preprocess import load_image_shifted
        if len(sample.image_paths) != 1:
            raise ValueError("given-set feat_src needs a single-image sample")
        top, bottom = feat["pad"]
        pv, layout = load_image_shifted(sample.image_paths[0], top, bottom, input_size=self.tile,
                                        max_num=self.max_tiles, side=self.side)
        pv = pv.to(getattr(torch, self.dtype)).to(self.model.device)
        alt = self.model.extract_feature(pv)
        alt = alt.reshape(-1, alt.shape[-1])
        if alt.shape[0] != n_full:
            raise RuntimeError(f"feat_src: the shifted encoding has {alt.shape[0]} tokens, the image {n_full}")
        dst = [i for i, _ in feat["pairs"]]
        src = [j for _, j in feat["pairs"]]
        if src and max(src) >= n_full:
            raise ValueError(f"feat_src: source index {max(src)} outside the {n_full} tokens of the shifted encoding")
        if dst:
            emb = emb.clone()
            dt_ = torch.as_tensor(dst, dtype=torch.long, device=visual_seq_idx.device)
            st_ = torch.as_tensor(src, dtype=torch.long, device=alt.device)
            emb[0, visual_seq_idx[dt_]] = alt[st_].to(emb.dtype)
        if ops is not None:
            ops["feat_alt_tiles"] = [int(v) for v in layout]
        return emb

    def score_sequence(self, *a, **k):
        raise NotImplementedError("internvl: score_sequence TODO")

    def generate_with_attention(self, *a, **k):
        raise NotImplementedError("internvl: generate_with_attention TODO")


def tiles_token_mask(box: Sequence[float], meta: ImageMeta, tokens_per_side: int = 16) -> List[int]:
    """Tile-aware equivalent of coords.box_to_token_mask for InternVL: indices into the image's
    visual tokens ([tile_1 ... tile_k, thumbnail]) overlapping `box` (original pixels)."""
    cols, rows, has_thumb = meta.__dict__["tiles"]
    x1, y1, x2, y2 = box
    out: List[int] = []
    tw, th = meta.orig_w / cols, meta.orig_h / rows
    for r in range(rows):
        for c in range(cols):
            ox, oy = c * tw, r * th
            lx1, ly1, lx2, ly2 = max(x1, ox), max(y1, oy), min(x2, ox + tw), min(y2, oy + th)
            if lx1 >= lx2 or ly1 >= ly2:
                continue
            cw, ch = tw / tokens_per_side, th / tokens_per_side
            c1, c2 = int((lx1 - ox) // cw), min(int((lx2 - ox) // cw), tokens_per_side - 1)
            r1, r2 = int((ly1 - oy) // ch), min(int((ly2 - oy) // ch), tokens_per_side - 1)
            base = (r * cols + c) * tokens_per_side * tokens_per_side
            out += [base + rr * tokens_per_side + cc for rr in range(r1, r2 + 1) for cc in range(c1, c2 + 1)]
    if has_thumb:
        base = rows * cols * tokens_per_side * tokens_per_side
        cw, ch = meta.orig_w / tokens_per_side, meta.orig_h / tokens_per_side
        c1, c2 = int(x1 // cw), min(int(x2 // cw), tokens_per_side - 1)
        r1, r2 = int(y1 // ch), min(int(y2 // ch), tokens_per_side - 1)
        out += [base + rr * tokens_per_side + cc for rr in range(r1, r2 + 1) for cc in range(c1, c2 + 1)]
    return out
