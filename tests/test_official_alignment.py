"""Fixes of the 2026-10-30 official-alignment audit: budget rounding, PyramidDrop's last-stage
count and bf16 top-k, VisionZip's official LLaVA dominant / contextual split, and the Qwen2.5-VL repetition penalty
that every generation path now applies over prompt + generated ids."""
import math

import pytest
import torch

from eval.methods import get_method
from eval.methods.base import CompressionContext


@pytest.mark.parametrize("ratio,frac", [(0.0555555556, 1 / 18), (0.0556, None), (0.1111111111, 1 / 9),
                                        (0.2222222222, 2 / 9), (0.3333333333, 1 / 3)])
def test_n_keep_decimal_ratios_equal_the_fraction(ratio, frac):
    m = get_method("random", ratio)
    for n in (36, 576, 1296, 1008, 2304, 3328, 557, 1):
        want = max(1, math.ceil(round(n * frac, 9))) if frac else max(1, math.ceil(n * ratio))
        assert m.n_keep(n) == want, (ratio, n)
    assert get_method("random", 0.0555555556).n_keep(1296) == 72          # 73 before the fix


@pytest.mark.parametrize("ratio,n,want", [(1 / 3, 576, 192), (2 / 9, 576, 128), (1 / 9, 576, 64), (1 / 18, 576, 32),
                                          (0.1111111111, 576, 64), (0.3333333333, 1296, 432)])
def test_pdrop_last_stage_keeps_the_exact_budget(ratio, n, want):
    m = get_method("pdrop", ratio)
    a = torch.rand(n, dtype=torch.bfloat16)
    ctx = CompressionContext(stage="llm_layer", ratio=ratio, sample=None, metas=[], visual=torch.zeros(n, 4),
                             image_spans=[(0, n)], grids=[], attn_to_visual=a)
    ctx.extra.update(full_spans=[(0, n)], n_visual_full=n)
    assert len(m.select_stage(ctx, 2)) == want
    assert len(m.select_stage(ctx, 0)) == int(n * m.lam + 1e-6)


def test_pdrop_ranks_with_torch_topk_on_the_bf16_mean():
    n, k_ratio = 200, 1 / 2
    m = get_method("pdrop", k_ratio ** 3)                                  # lambda = 1/2 -> stage 0 keeps 100
    a = torch.full((n,), 0.5, dtype=torch.bfloat16)                        # all tied: topk's order, not a stable sort
    a[[7, 50, 199]] = 1.0
    ctx = CompressionContext(stage="llm_layer", ratio=m.ratio, sample=None, metas=[], visual=torch.zeros(n, 4),
                             image_spans=[(0, n)], grids=[], attn_to_visual=a)
    ctx.extra.update(full_spans=[(0, n)], n_visual_full=n)
    keep = m.select_stage(ctx, 0)
    assert keep == sorted(torch.topk(a, int(n * 0.5 + 1e-6)).indices.tolist())
    assert {7, 50, 199} <= set(keep)


@pytest.mark.parametrize("n_keep,ctx_num", [(192, 30), (128, 20), (64, 10), (32, 5), (2, 1)])
def test_visionzip_uses_the_official_llava_split(n_keep, ctx_num):
    from eval.methods.visionzip import visionzip_select
    n = 600
    g = torch.Generator().manual_seed(n_keep)
    recv, keys, hid = torch.rand(n, generator=g), torch.randn(n, 16, generator=g), torch.randn(n, 32, generator=g)
    members = {}
    keep, ov = visionzip_select(recv, keys, hid, n_keep, members)
    assert len(keep) == n_keep and len(ov) == ctx_num
    dominant = set(torch.topk(recv, n_keep - ctx_num).indices.tolist())
    assert dominant <= set(keep) and not (dominant & set(ov))


def test_prompt_repetition_penalty_equals_hf_on_input_ids():
    from transformers import RepetitionPenaltyLogitsProcessor
    from eval.models.qwen25vl import PromptRepetitionPenalty
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, 50, (1, 30), generator=g)
    gen = torch.randint(0, 50, (1, 6), generator=g)
    scores = torch.randn(1, 64, generator=g)
    hf = RepetitionPenaltyLogitsProcessor(1.05)(torch.cat([prompt, gen], 1), scores.clone())
    ours = PromptRepetitionPenalty(prompt, 1.05)(gen, scores.clone())       # embeds path: input_ids = generated only
    assert torch.equal(hf, ours)
    assert torch.equal(PromptRepetitionPenalty(prompt, 1.05)(torch.cat([prompt, gen], 1), scores.clone()), hf)
    assert torch.equal(PromptRepetitionPenalty(prompt, 1.0)(gen, scores.clone()), scores)


def test_official_grounding_prompts():
    from eval.models import qwen25vl
    assert qwen25vl.GROUNDING_SINGLE.format(expr="the top right brown cake") == \
        "Locate the top right brown cake, output its bbox coordinates using JSON format."
    assert qwen25vl.GROUNDING_MULTI.format(expr="car") == \
        'Locate every instance that belongs to the following categories: "car". Report bbox coordinates in JSON format.'


@pytest.mark.parametrize("h,w", [(h, w) for h in range(12, 41, 7) for w in range(12, 41, 5)])
@pytest.mark.parametrize("ratio", [1 / 3, 2 / 9, 1 / 9, 1 / 18])
def test_grid_keeps_exactly_the_budget(h, w, ratio):
    from eval.methods.baselines import uniform_grid_indices
    k = max(1, math.ceil(h * w * ratio - 1e-6))
    out = uniform_grid_indices(h, w, k)
    assert len(out) == k and len(set(out)) == k and all(0 <= i < h * w for i in out)


def _vz_ctx(n, feats_dim=12, proj=None, tq=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    ctx = CompressionContext(stage="encoder", ratio=1 / 9, sample=None, metas=[], visual=torch.randn(n, 32, generator=g),
                             image_spans=[(0, n)], grids=[])
    ctx.extra.update(vit_attn_received=torch.rand(n, generator=g), vit_attn_received_sum=torch.rand(n, generator=g),
                     vit_keys=torch.randn(n, 8, generator=g), vit_features=torch.randn(n, feats_dim, generator=g))
    if proj is not None:
        ctx.extra.update(merge_features=ctx.extra["vit_features"], projector=proj)
    if tq is not None:
        ctx.extra["tile_quota_spans"] = tq
    return ctx


def test_tiled_visionzip_and_vispruner_select_per_tile():
    n_t, P = 5, 256
    tq = [(i * P, (i + 1) * P, 29 + (i < 2)) for i in range(n_t)]          # 147 = n_keep over 5 tiles
    for name in ("visionzip", "vispruner"):
        m = get_method(name, 1 / 9)
        keep = m.select(_vz_ctx(n_t * P, tq=tq))
        per = [sum(s <= k < e for k in keep) for (s, e, _) in tq]
        assert per == [q for (_, _, q) in tq], name


def test_tiled_visionzip_uses_the_head_sum_and_merges_before_the_projector():
    from eval.methods.visionzip import visionzip_select
    W = torch.randn(12, 32, generator=torch.Generator().manual_seed(3))
    proj = lambda z: z @ W
    ctx = _vz_ctx(256, proj=proj, tq=[(0, 256, 40)])
    m = get_method("visionzip", 1 / 9)
    keep = m.select(ctx)
    k_ref, ov_ref = visionzip_select(ctx.extra["vit_attn_received_sum"], ctx.extra["vit_keys"],
                                     ctx.extra["vit_features"], 40)
    assert keep == k_ref
    ov = ctx.extra["embed_override"]
    assert set(ov) == set(ov_ref) and all(torch.allclose(ov[t], proj(ov_ref[t]), atol=1e-5) for t in ov)


def test_internvl_ivc_values_skip_the_attention_norm():
    from eval.models.internvl import InternVL

    class Attn(torch.nn.Module):
        head_dim, num_key_value_groups = 4, 2

        def __init__(self):
            super().__init__()
            self.v_proj = torch.nn.Linear(16, 8, bias=False)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()
            self.input_layernorm = lambda h: h * 100.0                     # would change the values if applied

    lay, h = Layer(), torch.randn(1, 5, 16)
    v = InternVL._layer_values(None, lay, h)
    want = lay.self_attn.v_proj(h).view(1, 5, 2, 4).transpose(1, 2).repeat_interleave(2, dim=1)
    assert v.shape == (1, 4, 5, 4) and torch.allclose(v, want)


def test_internvit_cls_attention_reductions_in_model_dtype():
    from eval.models.internvl import InternVL

    class VAttn(torch.nn.Module):
        num_heads, qk_normalization = 2, False

        def __init__(self, C):
            super().__init__()
            self.qkv = torch.nn.Linear(C, 3 * C).to(torch.bfloat16)
            self.scale = (C // 2) ** -0.5

    class Stub:
        pass

    C, B, P = 8, 2, 16
    ad = Stub()
    ad.model = Stub(); ad.model.vision_model = Stub(); ad.model.vision_model.encoder = Stub()
    lay = Stub(); lay.attn = VAttn(C); ad.model.vision_model.encoder.layers = [lay]
    x = torch.randn(B, 1 + P, C).to(torch.bfloat16)
    mean, keys, ssum = InternVL._internvit_cls_attention(ad, x)
    qkv = lay.attn.qkv(x).reshape(B, 1 + P, 3, 2, C // 2).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    a = ((q * lay.attn.scale) @ k.transpose(-2, -1)).softmax(dim=-1)[:, :, 0, 1:]
    sh = lambda t: t.view(B, 2, 2, 2, 2).mean(dim=(2, 4)).reshape(-1)
    assert mean.dtype == torch.bfloat16 and torch.equal(mean, sh(a.mean(1))) and torch.equal(ssum, sh(a.sum(1)))
    assert keys.shape == (B * 4, C // 2)
