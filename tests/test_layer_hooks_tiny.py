"""Layer-pruning hooks on a tiny random Qwen2.5-VL (CPU, float32).  Skipped where torch / transformers are missing.

1. keep-everything (PyramidDrop lambda = 1) with original ids reproduces the uncompressed logits exactly;
2. cached greedy decoding under the hooks matches one teacher-forced forward over prompt + generated tokens under the
   same hooks, for both position policies and for multi-stage (PyramidDrop) and single-stage (FastV) pruning --
   this checks the re-index decode positions (L'_j + t) against the prefill semantics;
3. the multi-stage schedule keeps 24 -> 12 -> 6 -> 3 tokens at lambda = 0.5 and records every stage.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

PROMPT_LEN, VIS0, GRID = 40, 6, (1, 4, 6)          # 24 "visual" tokens at positions 6..29


def _tiny(attn="sdpa", n_layers=8):
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=320, max_position_embeddings=512, rope_theta=10000.0,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           fullatt_block_indexes=[0]),
        vocab_size=320, image_token_id=310, video_token_id=311, vision_start_token_id=312, vision_end_token_id=313)
    cfg._attn_implementation = attn
    m = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    return m


def _adapter(model):
    from eval.models.qwen25vl import Qwen25VL
    ad = Qwen25VL.__new__(Qwen25VL)
    ad.model = model
    return ad


def _ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 300, (1, PROMPT_LEN), generator=g)


def _hooks(ad, comp, query_pos, sample=None):
    vis = torch.arange(VIS0, VIS0 + GRID[1] * GRID[2])
    return ad._install_layer_hooks(sample, [], [GRID], comp, vis, query_pos=query_pos)


def _image_sample(tmp_path):
    """S2Prune reads the source image for its Laplacian allocation."""
    import numpy as np
    from PIL import Image
    from eval.schema import Sample
    rng = np.random.default_rng(3)
    img = tmp_path / "im.png"
    Image.fromarray(rng.integers(0, 256, (GRID[1] * 28 + 5, GRID[2] * 28 - 3, 3), dtype=np.uint8), "RGB").save(img)
    return Sample(bench_id="s", dataset="d", image_paths=[str(img)], prompt="x", answers=[[0, 0, 1, 1]],
                  answer_image_idx=[0], widths=[GRID[2] * 28 - 3], heights=[GRID[1] * 28 + 5])


def _decode_vs_teacher_forced(model, comp, n_new=6):
    ad = _adapter(model)
    ids = _ids()
    handles, state = _hooks(ad, comp, PROMPT_LEN - 1)
    try:
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=n_new, do_sample=False, output_scores=True,
                               return_dict_in_generate=True, min_new_tokens=n_new)
    finally:
        for h in handles:
            h.remove()
    gen = g.sequences[0, PROMPT_LEN:]
    kept = list(state["stage_kept"])
    handles, state = _hooks(ad, comp, PROMPT_LEN - 1)
    try:
        with torch.no_grad():
            out = model(input_ids=torch.cat([ids, gen[:-1].view(1, -1)], 1))
    finally:
        for h in handles:
            h.remove()
    tf = out.logits[0, -n_new:]                      # logits that predict each generated token
    dec = torch.stack([s[0] for s in g.scores])
    assert state["stage_kept"] == kept               # same keep-sets in both passes
    assert torch.equal(tf.argmax(-1), gen)
    assert torch.allclose(tf, dec, atol=1e-4, rtol=1e-4), (tf - dec).abs().max()
    return kept


def test_keep_all_reproduces_uncompressed_logits():
    from eval.methods import get_method
    model = _tiny()
    ids = _ids()
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    ad = _adapter(model)
    handles, state = _hooks(ad, get_method("pdrop", 1.0, pos_policy="gather"), PROMPT_LEN - 1)
    try:
        with torch.no_grad():
            got = model(input_ids=ids).logits
    finally:
        for h in handles:
            h.remove()
    assert [len(k) for k in state["stage_kept"]] == [24, 24, 24]
    assert torch.allclose(ref, got, atol=1e-5)


@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_pdrop_decode_matches_teacher_forcing(policy):
    from eval.methods import get_method
    kept = _decode_vs_teacher_forced(_tiny(), get_method("pdrop", 1 / 8, pos_policy=policy))
    assert [len(k) for k in kept] == [12, 6, 3]                       # int(24 * 0.5^s): official schedule
    assert set(kept[1]) <= set(kept[0]) and set(kept[2]) <= set(kept[1])


@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_fastv_decode_matches_teacher_forcing(policy):
    from eval.methods import get_method
    _decode_vs_teacher_forced(_tiny("eager"), get_method("fastv", 0.25, pos_policy=policy))


def _official_visionzip_reference(attn_logits, attn_key, embeds_img, dominant_num, contextual_num):
    """Lines 1916-1967 of VisionZip/Qwen2_5_VL/qwen2_5vl_visionzip.py, transcribed with the budget as arguments and
    the image span taken as the whole sequence (attn_key: (1, N, d); embeds_img: (1, N, D))."""
    topk_values, topk_indices = torch.topk(attn_logits, dominant_num)
    mask = torch.zeros_like(attn_logits, dtype=torch.bool)
    mask[topk_indices] = True
    contextual_mask = ~mask
    metric_filtered = attn_key[:, contextual_mask]
    metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True)
    step = max(1, metric_normalized.shape[1] // contextual_num)
    target_indices = torch.arange(0, metric_normalized.shape[1], step, device=metric_normalized.device)[:contextual_num]
    target_tokens = metric_normalized[:, target_indices, :]
    tokens_to_merge = metric_normalized[:, ~torch.isin(torch.arange(metric_normalized.shape[1]), target_indices), :]
    similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
    assign_one_hot = torch.zeros(tokens_to_merge.shape[0], tokens_to_merge.shape[1], contextual_num, dtype=attn_logits.dtype)
    assign_one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
    counts = assign_one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
    select_mask = torch.zeros_like(attn_logits, dtype=torch.bool)
    select_mask[topk_indices] = True
    false_pos = (~select_mask).nonzero(as_tuple=True)[0]
    select_mask[false_pos[target_indices]] = True
    hidden_states_filtered = embeds_img[:, contextual_mask]
    hidden_to_merge = hidden_states_filtered[:, ~torch.isin(torch.arange(hidden_states_filtered.shape[1]), target_indices), :]
    aggregated_hidden = torch.bmm(assign_one_hot.transpose(1, 2), hidden_to_merge) / counts
    target_hidden = hidden_states_filtered[:, target_indices, :]
    contextual_tokens = target_hidden + aggregated_hidden
    keep = torch.nonzero(select_mask).squeeze(-1).tolist()
    return keep, {int(t): contextual_tokens[0, j] for j, t in enumerate(false_pos[target_indices].tolist())}


@pytest.mark.parametrize("n,n_keep", [(64, 21), (100, 70), (514, 57), (300, 1)])
def test_visionzip_matches_official_code(n, n_keep):
    from eval.methods.visionzip import visionzip_select, CONTEXTUAL_SHARE
    g = torch.Generator().manual_seed(n)
    recv, keys, hid = torch.rand(n, generator=g), torch.randn(n, 16, generator=g), torch.randn(n, 32, generator=g)
    keep, ov = visionzip_select(recv, keys, hid, n_keep)
    assert len(keep) == n_keep
    if n_keep == 1:
        assert ov == {} and keep == [int(recv.argmax())]
        return
    ctx_num = min(n_keep - 1, max(1, int(round(CONTEXTUAL_SHARE * n_keep))))
    ref_keep, ref_ov = _official_visionzip_reference(recv, keys[None], hid[None], n_keep - ctx_num, ctx_num)
    assert keep == ref_keep and set(ov) == set(ref_ov)
    for t in ov:
        assert torch.allclose(ov[t], ref_ov[t], atol=1e-6)


def test_layer_keys_match_the_kv_cache():
    """_layer_keys (DART's key states: after k_proj and M-RoPE, KV heads flattened) equals what the layer caches."""
    model = _tiny()
    ad = _adapter(model)
    layers = ad._decoder_layers()
    seen = {}
    h = layers[1].register_forward_pre_hook(lambda m, a, k: seen.update(x=k.get("hidden_states", a[0] if a else None), kw=k),
                                            with_kwargs=True)
    try:
        with torch.no_grad():
            out = model(input_ids=_ids(), use_cache=True)
            mine = ad._layer_keys(layers[1], seen["x"], seen["kw"])
    finally:
        h.remove()
    cache = out.past_key_values
    k = cache.layers[1].keys if hasattr(cache, "layers") else cache.key_cache[1]      # (B, kv, L, hd)
    assert torch.allclose(mine, k.permute(0, 2, 1, 3).reshape(1, PROMPT_LEN, -1)[0], atol=1e-5)


@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_dart_runs_through_the_hooks(policy):
    from eval.methods import get_method
    kept = _decode_vs_teacher_forced(_tiny(), get_method("dart", 1 / 3, pos_policy=policy))
    assert len(kept) == 1 and len(kept[0]) == 4 + 8 * int(24 * (1 / 3) / 8)      # 4 pivots + 8 x TOKEN_TOPK


def _official_ivcp_reference(critical_value_states, position_embeddings, start, length, seq_length_with_past, target,
                             head_dim):
    """IVC-Prune/transformers/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py lines 1355-1390 and 1486-1551,
    transcribed with the 50% target and the 10% IVC share as arguments (critical_value_states: (B, S, H, D), the
    flash-attention layout the official layer returns)."""
    import math
    from torch import nn

    def calculate_avg_similarity_for_subset_einsum(value_states, query_token_indices, head_dim, img_start, img_len):
        value_states = value_states.transpose(1, 2)
        value_states_query = value_states[:, :, query_token_indices, :]
        value_states_t = value_states[:, :, img_start:img_start + img_len, :].transpose(2, 3)
        scale = math.sqrt(head_dim)
        sim_slice = torch.einsum('bhqd,bhdk->bhqk', value_states_query, value_states_t) / scale
        weights_slice = nn.functional.softmax(sim_slice, dim=-1, dtype=torch.float32).to(value_states.dtype)
        return torch.mean(weights_slice, dim=(0, 1))

    IVCP_image_token_start_index, IVCP_image_token_length = start, length
    text_query_indices = torch.arange(IVCP_image_token_start_index + IVCP_image_token_length + 2, seq_length_with_past)
    value_attn_text_to_img = calculate_avg_similarity_for_subset_einsum(
        critical_value_states, text_query_indices, head_dim, IVCP_image_token_start_index, IVCP_image_token_length)
    value_attn_text_to_img_mean = torch.mean(value_attn_text_to_img, dim=0)
    top_attention_rank_index = value_attn_text_to_img_mean.topk(
        max(1, round(IVCP_image_token_length * 0.01))).indices + IVCP_image_token_start_index
    value_attn_A_to_img = calculate_avg_similarity_for_subset_einsum(
        critical_value_states, top_attention_rank_index, head_dim, IVCP_image_token_start_index, IVCP_image_token_length)
    img_scores_final = torch.cat((value_attn_text_to_img, value_attn_A_to_img), dim=0)
    img_scores_final_mean = torch.mean(img_scores_final, dim=0)
    cos, sin = position_embeddings
    cos_mean = cos[:, 0, IVCP_image_token_start_index: IVCP_image_token_start_index + IVCP_image_token_length, ].mean(dim=(0, 2))
    sin_mean = sin[:, 0, IVCP_image_token_start_index: IVCP_image_token_start_index + IVCP_image_token_length, ].mean(dim=(0, 2))
    topk_index_1 = cos_mean.topk(round(IVCP_image_token_length * 0.1)).indices + IVCP_image_token_start_index
    topk_index_2 = sin_mean.topk(round(IVCP_image_token_length * 0.1)).indices + IVCP_image_token_start_index
    pe_index = torch.cat((topk_index_1, topk_index_2))
    priority_indices = torch.cat((pe_index, top_attention_rank_index))
    priority_indices_unique = torch.unique(priority_indices)
    target_image_token_count = target
    remaining_count = target_image_token_count - len(priority_indices_unique)
    if remaining_count > 0:
        all_value_scores_indices = img_scores_final_mean.topk(IVCP_image_token_length).indices + IVCP_image_token_start_index
        mask = ~torch.isin(all_value_scores_indices, priority_indices_unique)
        additional_indices = all_value_scores_indices[mask][:remaining_count]
        selected_image_indices = torch.cat((priority_indices_unique, additional_indices))
    else:
        selected_image_indices = priority_indices_unique
    return sorted(torch.unique(selected_image_indices).tolist())


@pytest.mark.parametrize("n,target,dtype", [(64, 32, torch.float32), (400, 200, torch.float32),
                                             (1296, 648, torch.bfloat16), (300, 20, torch.float32)])
def test_ivcp_select_matches_official_code(n, target, dtype):
    from eval.methods.ivcprune import ivcp_select
    g = torch.Generator().manual_seed(n)
    start, n_text, H, d = 5, 17, 4, 16
    S = start + n + 2 + n_text
    v = torch.randn(1, H, S, d, generator=g).to(dtype)
    pos = torch.arange(S).view(1, 1, S).expand(3, 1, S).float()
    freqs = pos[..., None] * torch.rand(d // 2, generator=g)
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
    mine = ivcp_select(v, cos, sin, start, n, torch.arange(start + n + 2, S), target, round(n * 0.1))
    ref = _official_ivcp_reference(v.transpose(1, 2), (cos, sin), start, n, S, target, d)
    assert mine == ref
    assert len(mine) == max(target, len(set(mine)))


@pytest.mark.parametrize("name,ratio,K", [("ivcprune", 0.5, 5), ("s2prune", 0.5, 1)])
@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_earlier_kv_pruning_decode_matches_teacher_forcing(tmp_path, name, ratio, K, policy):
    """IVC-Prune and S2Prune also prune the KV caches of the layers before K (official code): cached decoding must
    equal one teacher-forced forward in which the generated tokens cannot see the dropped tokens in ANY layer
    (_earlier_kv_mask)."""
    from eval.methods import get_method
    from eval.models.qwen25vl import _earlier_kv_mask
    model, n_new = _tiny("eager"), 6
    comp = get_method(name, ratio, pos_policy=policy)
    ad = _adapter(model)
    n_layers = len(ad._decoder_layers())
    assert (comp.layer_for(n_layers) if hasattr(comp, "layer_for") else comp.layer) == K   # ivcprune: round(8 * 16 / 28)
    sample = _image_sample(tmp_path)
    ids = _ids()
    handles, state = _hooks(ad, comp, PROMPT_LEN - 1, sample)
    try:
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False,
                               output_scores=True, return_dict_in_generate=True)
    finally:
        for h in handles:
            h.remove()
    kept = list(state["keep"])
    assert len(kept) == 12
    n_seq = PROMPT_LEN - 24 + 12
    cache = g.past_key_values
    lens = [lay.keys.shape[-2] for lay in cache.layers] if hasattr(cache, "layers") else [k.shape[-2] for k in cache.key_cache]
    assert lens == [n_seq + n_new - 1] * n_layers                   # every layer, including those before K
    gen = g.sequences[0, PROMPT_LEN:]
    seq = torch.cat([ids, gen[:-1].view(1, -1)], 1)
    T = seq.shape[1]
    dropped = [VIS0 + i for i in range(24) if i not in kept]
    handles, state = _hooks(ad, comp, PROMPT_LEN - 1, sample)
    try:
        with torch.no_grad():
            out = model(input_ids=seq, attention_mask=_earlier_kv_mask(T, PROMPT_LEN, dropped, torch.float32, "cpu"),
                        position_ids=torch.arange(T).view(1, 1, T).expand(3, 1, T), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    assert list(state["keep"]) == kept
    tf, dec = out.logits[0, -n_new:], torch.stack([s[0] for s in g.scores])
    assert torch.equal(tf.argmax(-1), gen)
    assert torch.allclose(tf, dec, atol=1e-4, rtol=1e-4), (tf - dec).abs().max()


def _vision_run(model, grid=(1, 8, 12)):
    """Run the tiny vision tower on random pixels with VisionZip / VisPruner's captures (as in _encoder_prune)."""
    vis = model.model.visual
    thw = torch.tensor([list(grid)])
    n = grid[0] * grid[1] * grid[2]
    px = torch.randn(n, 3 * 2 * 14 * 14, generator=torch.Generator().manual_seed(7))
    store, out_attn = {}, {}

    def cap(mod, args, kwargs):
        store.update(hidden=kwargs.get("hidden_states", args[0] if args else None),
                     cu_seqlens=kwargs.get("cu_seqlens", args[1] if len(args) > 1 else None),
                     position_embeddings=kwargs.get("position_embeddings"))

    def cap_out(mod, args, kwargs, output):
        out_attn["y"] = output

    def cap_merger(mod, args, kwargs):
        store["merger_in"] = kwargs.get("x", args[0] if args else None)
    hs = [vis.blocks[-1].attn.register_forward_pre_hook(cap, with_kwargs=True),
          vis.blocks[-1].attn.register_forward_hook(cap_out, with_kwargs=True),
          vis.merger.register_forward_pre_hook(cap_merger, with_kwargs=True)]
    try:
        with torch.no_grad():
            emb = vis(px, grid_thw=thw)
    finally:
        for h in hs:
            h.remove()
    emb = getattr(emb, "pooler_output", emb)
    return vis, thw, store, out_attn["y"], emb


def test_vit_last_attention_reproduces_the_block_and_merger_input_the_embeddings():
    """The received-attention criterion (VisionZip / VisPruner) is computed from the same q / k / RoPE / per-image
    blocks as the vision block itself (its output is reproduced from those weights), and the PatchMerger input
    regrouped by _vit_merger_input maps to exactly the LLM-input visual embeddings."""
    import math
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
    model = _tiny("eager")
    ad = _adapter(model)
    vis, thw, store, y, emb = _vision_run(model)
    attn = vis.blocks[-1].attn
    x = store["hidden"]; S = x.shape[0]
    q, k, v = attn.qkv(x).reshape(S, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    q, k = apply_rotary_pos_emb_vision(q, k, *store["position_embeddings"])
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    w = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(q.shape[-1]), dim=-1)      # one image: one block
    assert torch.allclose(attn.proj((w @ v).transpose(0, 1).reshape(S, -1)), y, atol=1e-5)
    recv, keys = ad._vit_last_attention(store, thw)
    unit = vis.spatial_merge_unit
    reverse = torch.argsort(vis.get_window_index(thw)[0])
    assert torch.allclose(recv, w.mean(0).sum(0).view(S // unit, unit).mean(-1)[reverse], atol=1e-5)
    feats = ad._vit_merger_input(store["merger_in"], thw)
    C = store["merger_in"].shape[-1]
    assert feats.shape == (S // unit, unit * C)
    m = vis.merger
    assert torch.allclose(m.mlp(m.ln_q(feats.reshape(-1, C)).view(-1, unit * C)), emb, atol=1e-5)


def _official_vispruner_reference(image_features, image_attentions, visual_token_num, important_ratio):
    """VisPruner @aefa01a llava/model/llava_arch.py lines 141-185 (batched, B = 1), transcribed; image_features
    (1, N, C), image_attentions (1, H, N) as returned by the tower."""
    B, N, C = image_features.shape
    important_token_num = int(visual_token_num * important_ratio)
    diverse_token_num = visual_token_num - important_token_num
    image_attentions = image_attentions.mean(dim=1)
    token_indices = image_attentions.argsort(dim=-1, descending=True)
    important_indices = token_indices[:, :important_token_num]
    residual_indices = token_indices[:, important_token_num:]
    image_normalized = image_features / image_features.norm(dim=-1, keepdim=True)
    while diverse_token_num > 0:
        R = residual_indices.shape[1]
        r = min(8, R - diverse_token_num)
        if r <= 0:
            break
        residual_tokens = image_normalized[torch.arange(B).unsqueeze(-1).expand(-1, R), residual_indices]
        a, b = residual_tokens[..., ::2, :], residual_tokens[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)
        scores = scores.max(dim=-1).values
        distinct_indices = scores.argsort(dim=-1, descending=True)[:, r:]
        residual_indices = torch.cat([
            residual_indices[..., ::2][torch.arange(B).unsqueeze(-1).expand(-1, R // 2 - r), distinct_indices],
            residual_indices[..., 1::2]], dim=-1)
    if diverse_token_num > 0:
        selected_indices = torch.cat([important_indices, residual_indices], dim=-1)
    else:
        selected_indices = important_indices
    return sorted(selected_indices[0].tolist())


@pytest.mark.parametrize("n,T,r", [(576, 128, 0.5), (576, 64, 0.75), (576, 32, 0.5), (400, 100, 0.5)])
def test_vispruner_matches_official_code(n, T, r):
    from eval.methods.vispruner import vispruner_select
    g = torch.Generator().manual_seed(n + T)
    feats, attn = torch.randn(1, n, 24, generator=g), torch.rand(1, 3, n, generator=g)
    assert vispruner_select(attn[0].mean(0), feats[0], T, r) == _official_vispruner_reference(feats, attn, T, r)


def test_vispruner_odd_residual_count():
    from eval.methods.vispruner import vispruner_select
    g = torch.Generator().manual_seed(11)
    keep = vispruner_select(torch.rand(301, generator=g), torch.randn(301, 16, generator=g), 57, 0.5)
    assert len(keep) == 57 == len(set(keep))


def _official_cdpruner_reference(image_features, relevance, visual_token_num):
    """CDPruner @9541616 llava/model/llava_arch.py lines 150-183 (batched, B = 1), transcribed from the similarity
    on; `relevance` (1, N) is the already min-max normalised relevance."""
    B, N, C = image_features.shape
    device = image_features.device
    image_normalized = image_features / image_features.norm(dim=-1, keepdim=True)
    image_normalized = image_normalized.float()
    similarity = torch.matmul(image_normalized, image_normalized.transpose(1, 2))
    kernel = relevance.unsqueeze(2) * similarity * relevance.unsqueeze(1)
    cis = torch.zeros((visual_token_num, B, N), device=device)
    di2s = torch.diagonal(kernel, dim1=1, dim2=2).clone()
    select_idx = torch.empty((visual_token_num, B), dtype=torch.long, device=device)
    for i in range(visual_token_num):
        j = torch.argmax(di2s, dim=-1)
        select_idx[i] = j
        eis = (kernel[torch.arange(B), j] - torch.einsum('tb,tbn->bn', cis[:i, torch.arange(B), j], cis[:i])) \
            / torch.sqrt(di2s[torch.arange(B), j]).unsqueeze(-1)
        cis[i, :, :] = eis
        di2s -= torch.square(eis)
        di2s[torch.arange(B), j] = -float('inf')
    return torch.sort(select_idx.t()).values[0].tolist()


@pytest.mark.parametrize("n,T", [(64, 16), (300, 60), (1296, 128)])
def test_cdpruner_matches_official_code(n, T):
    from eval.methods.cdpruner import cdpruner_select
    g = torch.Generator().manual_seed(n)
    feats, text = torch.randn(n, 48, generator=g), torch.randn(48, generator=g)
    fn = feats / feats.norm(dim=-1, keepdim=True)
    rel = fn @ (text / text.norm())
    rel = (rel - rel.min() + 1e-6) / (rel.max() - rel.min())
    assert cdpruner_select(feats, text, T) == _official_cdpruner_reference(feats[None], rel[None], T)


def test_sparsevlm_schedule_and_ratio_guard():
    from eval.methods import get_method
    m = get_method("sparsevlm", 1 / 3)
    assert m.stages_for(28) == [3, 7, 16] and m.counts == [300, 200, 110]
    # 576 -> keep 300, recycle int(0.3 * 276) + 1 = 83 into 9 -> 309; keep 200 of 309, 33 into 4 -> 204; 110 + 3
    assert [round(f * 576) for f in m.ratio_list[1:]] == [309, 204, 113]
    with pytest.raises(ValueError):
        get_method("sparsevlm", 1 / 18)


def test_cluster_and_merge_averages_members():
    from eval.methods.sparsevlm import cluster_and_merge
    x = torch.randn(23, 8, generator=torch.Generator().manual_seed(4))
    merged, centres, assign = cluster_and_merge(x, 3, torch.Generator().manual_seed(0))
    assert merged.shape == (3, 8) and sorted(assign[centres].tolist()) == [0, 1, 2]       # centres in their cluster
    for c in range(3):
        mem = x[assign == c]
        assert torch.allclose(merged[c], mem.sum(0) / (len(mem) + 1e-6), atol=1e-5)


@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_sparsevlm_decode_matches_teacher_forcing(policy):
    """Three stages with recycled tokens (sequence re-ordered: cluster tokens after the kept visual tokens)."""
    from eval.methods import get_method
    model = _tiny("eager", n_layers=18)
    comp = get_method("sparsevlm", 1 / 3, pos_policy=policy)
    ad = _adapter(model)
    ids = _ids()
    handles, state = _hooks(ad, comp, PROMPT_LEN - 1)
    try:
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=6, min_new_tokens=6, do_sample=False,
                               output_scores=True, return_dict_in_generate=True)
    finally:
        for h in handles:
            h.remove()
    kept, merged, alive = list(state["stage_kept"]), list(state["stage_merged"]), state["n_alive"]
    # 24 visual tokens: keep round(24 * 300 / 576) = 12, recycle int(0.3 * 12) + 1 = 4 into 1; then 8 of 13 (+1),
    # then 5 of 9 (+1)
    assert [len(k) + len(m) for k, m in zip(kept, merged)] == [13, 9, 6] and alive == 6
    assert all(len(m) >= 1 for m in merged)
    gen = g.sequences[0, PROMPT_LEN:]
    handles, state = _hooks(ad, comp, PROMPT_LEN - 1)
    try:
        with torch.no_grad():
            out = model(input_ids=torch.cat([ids, gen[:-1].view(1, -1)], 1))
    finally:
        for h in handles:
            h.remove()
    assert state["stage_kept"] == kept and state["stage_merged"] == merged
    tf, dec = out.logits[0, -6:], torch.stack([s[0] for s in g.scores])
    assert torch.equal(tf.argmax(-1), gen)
    assert torch.allclose(tf, dec, atol=1e-4, rtol=1e-4), (tf - dec).abs().max()
