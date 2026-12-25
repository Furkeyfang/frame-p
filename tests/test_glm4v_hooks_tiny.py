"""The official-method ports on a tiny random GLM-4V (Glm4v, the architecture of GLM-4.6V-Flash; CPU, float32), 11-11:
partial rotary with GLM's interleaved M-RoPE (sections merged inside the attention), q / k / v with bias, two extra norms
per decoder layer, a vision tower without window reordering whose merger input is already one vector per merged token.
Same checks as test_qwen3_hooks_tiny.py: keys equal the KV cache; cached decoding equals one teacher-forced forward
under the hooks (both position policies, multi-stage, earlier-KV pruning); the vision-tower captures reproduce the
block output and the LLM-input embeddings."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.glm4v")

PROMPT_LEN, VIS0, GRID = 40, 6, (1, 4, 6)


def _tiny(attn="eager", n_layers=8):
    from transformers import Glm4vConfig, Glm4vForConditionalGeneration
    torch.manual_seed(0)
    cfg = Glm4vConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=320, max_position_embeddings=512, rope_theta=10000.0,
                         partial_rotary_factor=0.5, rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
                         attention_bias=True),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=14, spatial_merge_size=2, temporal_patch_size=2, image_size=56),
        image_token_id=310, video_token_id=311, image_start_token_id=312, image_end_token_id=313,
        video_start_token_id=314, video_end_token_id=315)
    cfg._attn_implementation = attn
    for sub in (cfg.text_config, cfg.vision_config):
        sub._attn_implementation = attn
    return Glm4vForConditionalGeneration(cfg).eval()


def _adapter(model):
    from eval.models.glm4v import Glm4V
    ad = Glm4V.__new__(Glm4V)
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


def test_glm_layer_keys_match_the_kv_cache():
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
    assert seen["kw"]["position_embeddings"][0].dim() == 4                  # (3, B, L, rotary dims), not merged
    assert torch.allclose(mine, k.permute(0, 2, 1, 3).reshape(1, PROMPT_LEN, -1)[0], atol=1e-5)


def test_glm_query_rows_match_eager_attention():
    """_layer_query_attention_rows (FastV's row, FRAME's query rows) == the rows of the layer's own eager map."""
    model = _tiny()
    ad = _adapter(model)
    layers = ad._decoder_layers()
    seen = {}

    def cap(m, a, k):
        seen.update(x=k.get("hidden_states", a[0] if a else None), kw=k)
    h = layers[2].register_forward_pre_hook(cap, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids=_ids(), use_cache=True)     # use_cache=False without a mask trips masking_utils (3-axis ids)
            rows = [PROMPT_LEN - 1, 10, 3]
            mine = ad._layer_query_attention_rows(layers[2], seen["x"], seen["kw"], rows)
            full = ad._layer_attention_probs(layers[2], seen["x"], seen["kw"])
    finally:
        h.remove()
    assert torch.allclose(mine, full[:, :, rows, :], atol=1e-5)


@pytest.mark.parametrize("policy", ["gather", "reindex"])
@pytest.mark.parametrize("name,ratio", [("pdrop", 1 / 8), ("fastv", 0.25)])
def test_glm_decode_matches_teacher_forcing(name, ratio, policy):
    from eval.methods import get_method
    kept, merged = _run(_tiny(), get_method(name, ratio, pos_policy=policy))
    assert kept


@pytest.mark.parametrize("policy", ["gather", "reindex"])
@pytest.mark.parametrize("name", ["ivcprune", "frame-r30"])
def test_glm_earlier_kv_pruning_decode_matches_teacher_forcing(tmp_path, name, policy):
    from eval.methods import get_method
    comp = get_method(name, 0.5, pos_policy=policy)
    kept, _ = _run(_tiny(), comp, _image_sample(tmp_path), earlier_kv=True)
    assert len(kept[-1]) == 12


def test_glm_vit_captures_reproduce_block_and_embeddings():
    import math
    from transformers.models.glm4v.modeling_glm4v import apply_rotary_pos_emb_vision
    model = _tiny()
    ad = _adapter(model)
    vis = model.model.visual
    thw = torch.tensor([[1, 8, 12]])
    px = torch.randn(96, 3 * 2 * 14 * 14, generator=torch.Generator().manual_seed(7))
    store, out_attn = {}, {}

    def cap(m, a, k):
        store.update(hidden=k.get("hidden_states", a[0] if a else None),
                     cu_seqlens=k.get("cu_seqlens", a[1] if len(a) > 1 else None),
                     position_embeddings=k.get("position_embeddings"))

    def cap_out(m, a, k, o):
        out_attn["y"] = o

    def cap_merger(m, a, k):
        store["merger_in"] = k.get("hidden_state", a[0] if a else None)
    hs = [vis.blocks[-1].attn.register_forward_pre_hook(cap, with_kwargs=True),
          vis.blocks[-1].attn.register_forward_hook(cap_out, with_kwargs=True),
          vis.merger.register_forward_pre_hook(cap_merger, with_kwargs=True)]
    try:
        with torch.no_grad():
            emb = vis(px, grid_thw=thw)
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
        recv, keys = ad._vit_last_attention(store, thw)
        assert torch.allclose(recv, w.mean(0).sum(0).view(S // 4, 4).mean(-1), atol=1e-5)
        recv7, keys7 = ad._vit_last_attention(store, thw, chunk=7)          # blocks of query rows (GLM's large images)
        assert torch.allclose(recv7, recv, atol=1e-5) and torch.equal(keys7, keys)
        from eval.models.qwen25vl import Qwen25VL                         # the unchunked parent on the same store
        ad._vit_raster_order = lambda g, n, d: torch.arange(n)
        recv_p, keys_p = Qwen25VL._vit_last_attention(ad, store, thw)
        assert torch.allclose(recv_p, recv, atol=1e-5) and torch.allclose(keys_p, keys)
        feats = ad._vit_merger_input(store["merger_in"], thw)
        assert feats.shape[0] == S // 4
        assert torch.allclose(vis.merger(feats), emb, atol=1e-5)
