"""The official-method ports on a tiny random Qwen3-VL (CPU, float32): q / k norms before RoPE, interleaved M-RoPE
already merged into (B, L, hd) cos / sin, a vision tower without window reordering.  Same checks as
test_layer_hooks_tiny.py: keys equal the KV cache; cached decoding equals one teacher-forced forward under the hooks
(both position policies, multi-stage, recycled tokens, earlier-KV pruning); the vision-tower captures reproduce the
block output and the LLM-input embeddings."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen3_vl")

PROMPT_LEN, VIS0, GRID = 40, 6, (1, 4, 6)


def _tiny(attn="eager", n_layers=8):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen3VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=320, max_position_embeddings=512,
                         rope_theta=10000.0, rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2],
                                                           "mrope_interleaved": True}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[0], num_position_embeddings=64),
        image_token_id=310, video_token_id=311, vision_start_token_id=312, vision_end_token_id=313)
    cfg._attn_implementation = attn
    for sub in (cfg.text_config, cfg.vision_config):
        sub._attn_implementation = attn
    return Qwen3VLForConditionalGeneration(cfg).eval()


def _adapter(model):
    from eval.models.qwen3vl import Qwen3VL
    ad = Qwen3VL.__new__(Qwen3VL)
    ad.model = model
    return ad


def _ids():
    return torch.randint(0, 300, (1, PROMPT_LEN), generator=torch.Generator().manual_seed(1))


def _hooks(ad, comp, sample=None):
    vis = torch.arange(VIS0, VIS0 + GRID[1] * GRID[2])
    return ad._install_layer_hooks(sample, [], [GRID], comp, vis, query_pos=PROMPT_LEN - 1)


def _image_sample(tmp_path):
    import numpy as np
    from PIL import Image
    from eval.schema import Sample
    img = tmp_path / "im.png"
    Image.fromarray(np.random.default_rng(3).integers(0, 256, (133, 190, 3), dtype=np.uint8), "RGB").save(img)
    return Sample(bench_id="s", dataset="d", image_paths=[str(img)], prompt="x", answers=[[0, 0, 1, 1]],
                  answer_image_idx=[0], widths=[190], heights=[133])


def _run(model, comp, sample=None, earlier_kv=False, n_new=6):
    from eval.models.qwen25vl import _earlier_kv_mask
    ad = _adapter(model)
    ids = _ids()
    handles, state = _hooks(ad, comp, sample)
    try:
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False,
                               output_scores=True, return_dict_in_generate=True)
    finally:
        for h in handles:
            h.remove()
    kept, merged = list(state["stage_kept"]), list(state["stage_merged"])
    gen = g.sequences[0, PROMPT_LEN:]
    seq = torch.cat([ids, gen[:-1].view(1, -1)], 1)
    T = seq.shape[1]
    kw = {}
    if earlier_kv:
        dropped = [VIS0 + i for i in range(24) if i not in state["keep"]]
        kw = dict(attention_mask=_earlier_kv_mask(T, PROMPT_LEN, dropped, torch.float32, "cpu"),
                  position_ids=torch.arange(T).view(1, 1, T).expand(3, 1, T), use_cache=False)
    handles, state = _hooks(ad, comp, sample)
    try:
        with torch.no_grad():
            out = model(input_ids=seq, **kw)
    finally:
        for h in handles:
            h.remove()
    assert state["stage_kept"] == kept and state["stage_merged"] == merged
    tf, dec = out.logits[0, -n_new:], torch.stack([s[0] for s in g.scores])
    assert torch.equal(tf.argmax(-1), gen)
    assert torch.allclose(tf, dec, atol=1e-4, rtol=1e-4), (tf - dec).abs().max()
    return kept, merged


def test_q3_layer_keys_match_the_kv_cache():
    model = _tiny()
    ad = _adapter(model)
    layers = ad._decoder_layers()
    seen = {}

    def cap(m, a, k):
        seen.update(x=k.get("hidden_states", a[0] if a else None), kw=k)
    h = layers[1].register_forward_pre_hook(cap, with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(input_ids=_ids(), use_cache=True)
            mine = ad._layer_keys(layers[1], seen["x"], seen["kw"])
    finally:
        h.remove()
    cache = out.past_key_values
    k = cache.layers[1].keys if hasattr(cache, "layers") else cache.key_cache[1]
    assert seen["kw"]["position_embeddings"][0].dim() == 3                  # merged (B, L, hd)
    assert torch.allclose(mine, k.permute(0, 2, 1, 3).reshape(1, PROMPT_LEN, -1)[0], atol=1e-5)


@pytest.mark.parametrize("policy", ["gather", "reindex"])
@pytest.mark.parametrize("name,ratio,n_layers", [("pdrop", 1 / 8, 8), ("fastv", 0.25, 8), ("dart", 1 / 3, 8),
                                                  ("sparsevlm", 1 / 3, 18)])
def test_q3_decode_matches_teacher_forcing(name, ratio, n_layers, policy):
    from eval.methods import get_method
    kept, merged = _run(_tiny(n_layers=n_layers), get_method(name, ratio, pos_policy=policy))
    assert kept


@pytest.mark.parametrize("policy", ["gather", "reindex"])
@pytest.mark.parametrize("name,layer", [("ivcprune", None), ("s2prune", 3)])
def test_q3_earlier_kv_pruning_decode_matches_teacher_forcing(tmp_path, name, layer, policy):
    """S2Prune at layer 3 (Qwen3-VL's DeepStack floor) still scores with the change across layer 0."""
    from eval.methods import get_method
    comp = get_method(name, 0.5, pos_policy=policy)
    if layer is not None:
        comp.layer = layer
    kept, _ = _run(_tiny(), comp, _image_sample(tmp_path), earlier_kv=True)
    assert len(kept[-1]) == 12


def test_q3_vit_captures_reproduce_block_and_embeddings():
    import math
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
    model = _tiny()
    ad = _adapter(model)
    vis = model.model.visual
    thw = torch.tensor([[1, 8, 12]])
    px = torch.randn(96, 3 * 2 * 16 * 16, generator=torch.Generator().manual_seed(7))
    store, out_attn = {}, {}

    def cap(m, a, k):
        store.update(hidden=k.get("hidden_states", a[0] if a else None),
                     cu_seqlens=k.get("cu_seqlens", a[1] if len(a) > 1 else None),
                     position_embeddings=k.get("position_embeddings"))

    def cap_out(m, a, k, o):
        out_attn["y"] = o

    def cap_merger(m, a, k):
        store["merger_in"] = k.get("x", a[0] if a else None)
    hs = [vis.blocks[-1].attn.register_forward_pre_hook(cap, with_kwargs=True),
          vis.blocks[-1].attn.register_forward_hook(cap_out, with_kwargs=True),
          vis.merger.register_forward_pre_hook(cap_merger, with_kwargs=True)]
    try:
        with torch.no_grad():
            emb, _ = vis(px, grid_thw=thw)
    finally:
        for h in hs:
            h.remove()
    attn = vis.blocks[-1].attn
    x = store["hidden"]
    S = x.shape[0]
    with torch.no_grad():
        q, k, v = attn.qkv(x).reshape(S, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = apply_rotary_pos_emb_vision(q, k, *store["position_embeddings"])
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        w = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(q.shape[-1]), dim=-1)
        assert torch.allclose(attn.proj((w @ v).transpose(0, 1).reshape(S, -1)), out_attn["y"], atol=1e-5)
        recv, _ = ad._vit_last_attention(store, thw)
        assert torch.allclose(recv, w.mean(0).sum(0).view(S // 4, 4).mean(-1), atol=1e-5)
        feats = ad._vit_merger_input(store["merger_in"], thw)
        m, C = vis.merger, store["merger_in"].shape[-1]
        rebuilt = m.linear_fc2(m.act_fn(m.linear_fc1(m.norm(feats.reshape(-1, C)).view(-1, 4 * C))))
        assert torch.allclose(rebuilt, emb, atol=1e-5)
