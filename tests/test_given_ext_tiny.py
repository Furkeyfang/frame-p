"""Given-set mechanism fields (eval/methods/given.py: add / pos_src / copy_src / order / block; P9 E0-E3) on a tiny
random Qwen2.5-VL (CPU, float32) and on stub contexts.

(1) identity: every field in a no-op form (add n = 0, pos_src [[i, i]], copy_src [[i, i]], order = sorted keep) gives
    exactly the same greedy text and logits as the same keep without it; a block with empty keys or an empty query
    class still installs the masks and reproduces the logits (allclose: explicit causal mask vs is_causal);
(1b) kernel placebo: every block entry, one without keys too, hands exactly its layers an explicit mask at the prefill
    and at every decode step (equal to the causal mask when it masks nothing), in every line of a cell, and no other
    layer one: a cell's k = 0 lines run the same attention kernels as its masking lines;
(2) effect: every non-trivial field changes the logits; pos_src hands exactly the specified ids to the rope override,
    copy_src the specified embeddings; order permutes embeddings and ids together;
(3) block "all" over every layer: changing the keys' LLM-input embeddings leaves every logit unchanged; block "image"
    does not (text still reads the keys);
(4) eager attention weights from the blocked query class to the keys are exactly 0 in the blocked layers (prefill and
    decode steps for text, prefill for image) and positive outside them;
(5) keep-all + block {keys K, queries all, layers [k, L)} == late<k>-given with keep = all minus K;
(6) add div == vispruner_select over the candidates, add ivc follows the alternating cos / sin rule, exclude honoured;
    ivc ranks at IVC-Prune's precision (bf16-rounded mean, ties -> lower index): on Qwen2.5-VL-7B rotary grids after
    the harness's 15-token prompt prefix its cos / sin rankings, fed the adapter's own ctx.extra means, equal
    analysis/row_profile's official-precision reconstruction (every top-n, ivc_sets at 1/3 .. 1/18) and differ from a
    float ranking; the picks alternate cos / sin as documented (pick sequence, top-ceil / top-floor containment,
    n = 2m == the official union when the two top-m sets are disjoint, exactly n tokens when they overlap);
(7) LateDrop refuses every field; invalid lines, reindex, unsupported call paths and flash_attention_2 raise;
    the run record (GenOutput.extra / Prediction.given_*) holds what ran and other rows are unchanged;
(8) generate_with_attention labels each visual slot with the token it holds: kept = the given order (else raster), so
    prefill_attn[k] / step_attn[:, k] belong to kept[k] (embedding and original ids checked per slot).
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from eval.methods import get_method                                   # noqa: E402
from eval.methods.base import CompressionContext                      # noqa: E402
from eval.methods.given import EXT_FIELDS, ivc_alternating, ivc_rank, ivc_score   # noqa: E402
from eval.methods.vispruner import vispruner_select                   # noqa: E402
from eval.schema import Prediction, Sample                            # noqa: E402
from analysis import row_profile as rp                                # noqa: E402  (read-only reference)

PIX_GRID, GRID = (1, 8, 12), (1, 4, 6)                     # 96 ViT patches -> 24 merged visual tokens
GH, GW = GRID[1], GRID[2]
N_VIS, VIS0, IM_END, N_LAYERS = 24, 6, 299, 4
ROW0 = list(range(GW))
LAST = [(GH - 1) * GW + c for c in range(GW)]
BASE = [0, 1, 2, 3, 4, 5, 8, 9, 14, 15, 21]                # row 0 + a few others; slot of BASE[k] = VIS0 + k
R9 = 1 / 9


def _sample(bid="tiny"):
    return Sample(bench_id=bid, dataset="d", image_paths=["im.png"], prompt="x", answers=[[30, 20, 90, 70]],
                  answer_image_idx=[0], widths=[168], heights=[112])


def _write_set(d, name, rows):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": {"set": name}}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _line(keep, **fields):
    return dict(bench_id="tiny", keep=list(keep), n_full=N_VIS, **fields)


def _tiny_adapter(attn="sdpa", n_layers=N_LAYERS, max_new=3):
    """The tiny model of tests/test_given_tiny.py (seed 0), with the attention implementation selectable."""
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from eval.models.qwen25vl import Qwen25VL
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=320, max_position_embeddings=512, rope_theta=10000.0,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           fullatt_block_indexes=[0]),
        vocab_size=320, image_token_id=310, video_token_id=311, vision_start_token_id=312, vision_end_token_id=313)
    cfg._attn_implementation = attn
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    ad = Qwen25VL.__new__(Qwen25VL)
    ad.model, ad.image_token_id, ad.merge, ad.patch, ad.im_end_id = model, 310, 2, 14, IM_END
    ad.max_new_tokens, ad.name = max_new, "qwen2.5-vl-tiny"

    class _Proc:
        @staticmethod
        def batch_decode(seqs, skip_special_tokens=True):
            return [" ".join(str(int(t)) for t in seqs[0])]
    ad.processor = _Proc()
    g = torch.Generator().manual_seed(5)
    pre = torch.randint(0, 290, (VIS0 - 1,), generator=g).tolist()
    post = torch.randint(0, 290, (8,), generator=g).tolist()
    ids = pre + [312] + [310] * N_VIS + [313] + post + [IM_END] + [7, 8]
    inputs = {"input_ids": torch.tensor([ids]),
              "pixel_values": torch.randn(96, 3 * 2 * 14 * 14, generator=g),
              "image_grid_thw": torch.tensor([list(PIX_GRID)]),
              "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
    ad._prepare = lambda sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None: (inputs, [], [GRID])
    logits = []
    model.lm_head.register_forward_hook(lambda m, a, out: logits.append(out[:, -1].detach().clone()))
    return ad, inputs, logits


def _run(ad, logits, spec, policy="gather", ratio=R9):
    logits.clear()
    out = ad.generate_compressed(_sample(), False, get_method(spec, ratio, pos_policy=policy))
    return out, [t.clone() for t in logits]


def _prune(ad, inputs, spec, policy="gather", block_ok=True):
    with torch.inference_mode():
        return ad._encoder_prune(_sample(), inputs, [], [GRID], get_method(spec, R9, pos_policy=policy),
                                 block_ok=block_ok)


def _same(a, b):
    (oa, la), (ob, lb) = a, b
    return oa.text == ob.text and len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))


def _close(a, b, atol=1e-5):
    (oa, la), (ob, lb) = a, b
    return oa.text == ob.text and len(la) == len(lb) and all(torch.allclose(x, y, atol=atol) for x, y in zip(la, lb))


def _stub_ctx(n=N_VIS, spans=None, supported=("pos_src", "copy_src", "order", "block"), seed=0):
    g = torch.Generator().manual_seed(seed)
    ctx = CompressionContext(stage="encoder", ratio=R9, sample=_sample(), metas=[], visual=None,
                             image_spans=spans or [(0, n)], grids=[GRID])
    ctx.extra.update(given_ops_supported=set(supported), vit_attn_received=torch.rand(n, generator=g),
                     vit_features=torch.randn(n, 16, generator=g),
                     ivc_cos=torch.rand(n, generator=g).numpy(), ivc_sin=torch.rand(n, generator=g).numpy())
    return ctx


# ----------------------------------------------------------------------------- (1) identity

def test_noop_forms_reproduce_the_plain_keep(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    noop = {
        "adddiv0": dict(add={"rule": "div", "n": 0, "exclude": []}),
        "addivc0": dict(add={"rule": "ivc", "n": 0, "exclude": ROW0}),
        "posid": dict(pos_src=[[i, i] for i in BASE]),
        "copyid": dict(copy_src=[[i, i] for i in BASE]),
        "orderid": dict(order=BASE),
        "blockempty": dict(block=[{"keys": [], "queries": q, "layers": [0, N_LAYERS]} for q in ("image", "text", "all")]),
    }
    _write_set(tmp_path, "base", [_line(BASE)])
    for name, f in noop.items():
        _write_set(tmp_path, name, [_line(BASE, **f)])
    ref = _run(ad, logits, "given-base")
    e0, p0, k0, _ = _prune(ad, inputs, "given-base")
    assert ref[0].kept_indices == BASE and len(ref[1]) == ad.max_new_tokens
    assert ref[0].extra["given_added"] is None and ref[0].extra["given_ops"] is None
    for name in noop:
        got = _run(ad, logits, f"given-{name}")
        hooked = name.startswith("block")
        assert (_close(ref, got) if hooked else _same(ref, got)), name
        e1, p1, k1, _ = _prune(ad, inputs, f"given-{name}")
        assert k1 == k0 and torch.equal(e1, e0) and torch.equal(p1, p0), name
        if hooked:                                               # masks nothing, still hooked (kernel placebo)
            assert len(ad._last_block) == 3 and all(not e["cols"].numel() for e in ad._last_block), name
        else:
            assert ad._last_block is None, name                  # no block entry: generate() runs unhooked
    assert get_method("given-adddiv0", R9).needs_vit_attention and not hasattr(get_method("given-base", R9),
                                                                                "needs_vit_attention")
    assert _run(ad, logits, "given-adddiv0")[0].extra["given_added"] == []
    ops = _run(ad, logits, "given-blockempty")[0].extra["given_ops"]
    assert ops == {"n_pos_src": 0, "n_copy_src": 0, "order": False,
                   "block": [["image", 0, N_LAYERS, 0], ["text", 0, N_LAYERS, 0], ["all", 0, N_LAYERS, 0]]}
    assert _run(ad, logits, "given-posid")[0].extra["given_ops"]["n_pos_src"] == len(BASE)
    # a block whose query class is empty (image queries, every kept token a key) installs the hooks: their causal
    # masks reproduce generate()'s own at prefill and at every decode step
    _write_set(tmp_path, "blocknoq", [_line(BASE, block=[{"keys": BASE, "queries": "image", "layers": [0, N_LAYERS]}])])
    _prune(ad, inputs, "given-blocknoq")
    assert ad._last_block is not None and not bool(ad._last_block[0]["rows"].any())
    assert _close(ref, _run(ad, logits, "given-blocknoq"))


def _capture_masks(ad):
    """attention_mask handed to each decoder layer's self_attn, per call (prefill, then every decode step)."""
    store, handles = {}, []
    for j, layer in enumerate(ad._decoder_layers()):
        def hook(mod, args, kwargs, _j=j):
            m = kwargs.get("attention_mask")
            store.setdefault(_j, []).append(None if m is None else m.detach().clone())
        handles.append(layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True))
    return store, handles


def test_every_block_entry_masks_exactly_its_layers_in_every_line(tmp_path, monkeypatch):
    """(1b) the kernel placebo: a line of a block cell whose keys are empty (k = 0) gets the explicit mask on the same
    layers as the masking lines (sdpa: None = is_causal everywhere else), equal to the causal mask, and reproduces
    the unhooked logits."""
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter(max_new=4)
    lo, hi = 1, 3
    blk = lambda keys: [{"keys": keys, "queries": "all", "layers": [lo, hi]}]
    _write_set(tmp_path, "base", [_line(BASE), dict(_line(BASE), bench_id="tiny0")])
    _write_set(tmp_path, "cell", [_line(BASE, block=blk(ROW0)), dict(_line(BASE, block=blk([])), bench_id="tiny0")])
    L = VIS0 + len(BASE) + 1 + 8 + 1 + 2
    neg = torch.finfo(torch.float32).min
    causal = torch.zeros(L, L).masked_fill(torch.ones(L, L, dtype=torch.bool).triu(1), neg)
    keys = torch.as_tensor([VIS0 + BASE.index(c) for c in ROW0])
    res = {}
    for name in ("base", "cell"):
        for bid in ("tiny", "tiny0"):
            store, handles = _capture_masks(ad)
            logits.clear()
            try:
                out = ad.generate_compressed(_sample(bid), False, get_method(f"given-{name}", R9, pos_policy="gather"))
            finally:
                for h in handles:
                    h.remove()
            res[name, bid] = (out, [t.clone() for t in logits], store)
    for bid in ("tiny", "tiny0"):
        assert all(m is None for steps in res["base", bid][2].values() for m in steps)       # unhooked: is_causal
        out, lg, store = res["cell", bid]
        assert len(lg) == 4 and out.extra["given_ops"]["block"] == [["all", lo, hi, len(ROW0) if bid == "tiny" else 0]]
        for j, steps in store.items():
            assert len(steps) == len(lg), (bid, j)
            if not lo <= j < hi:
                assert all(m is None for m in steps), (bid, j)
                continue
            assert all(m is not None for m in steps), (bid, j)
            pre, dec = steps[0][0, 0], [s[0, 0, 0] for s in steps[1:]]
            assert pre.shape == (L, L) and [d.shape[0] for d in dec] == [L + t for t in range(1, len(lg))]
            if bid == "tiny0":                                    # masks nothing: exactly the causal mask
                assert torch.equal(pre, causal) and all(bool((d == 0).all()) for d in dec), j
            else:
                assert not torch.equal(pre, causal)
                for d in dec:                                     # generated tokens: only the keys are hidden
                    want = torch.zeros_like(d)
                    want[keys] = neg
                    assert torch.equal(d, want), j
    base0, cell0 = res["base", "tiny0"], res["cell", "tiny0"]
    assert _close(base0[:2], cell0[:2])
    assert not torch.allclose(res["cell", "tiny"][1][0], res["base", "tiny"][1][0], atol=1e-4)


# ----------------------------------------------------------------------------- (2) effect

def test_each_field_changes_the_output_as_specified(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    rev = BASE[::-1]
    fields = {
        "adddiv": dict(add={"rule": "div", "n": 3, "exclude": []}),
        "addivc": dict(add={"rule": "ivc", "n": 3, "exclude": []}),
        "poslast": dict(pos_src=[[c, LAST[c]] for c in ROW0]),
        "copylast": dict(copy_src=[[c, LAST[c]] for c in ROW0]),
        "orderrev": dict(order=rev),
        "blkimg": dict(block=[{"keys": ROW0, "queries": "image", "layers": [0, N_LAYERS]}]),
        "blktxt": dict(block=[{"keys": ROW0, "queries": "text", "layers": [0, N_LAYERS]}]),
        "blkall": dict(block=[{"keys": ROW0, "queries": "all", "layers": [1, 3]}]),
    }
    _write_set(tmp_path, "base", [_line(BASE)])
    for name, f in fields.items():
        _write_set(tmp_path, name, [_line(BASE, **f)])
    ref = _run(ad, logits, "given-base")
    for name in fields:
        out, lg = _run(ad, logits, f"given-{name}")
        assert not torch.allclose(lg[0], ref[1][0], atol=1e-4), name
    for rule in ("div", "ivc"):
        out = _run(ad, logits, f"given-add{rule}")[0]
        added = out.extra["given_added"]
        assert len(added) == 3 and not set(added) & set(BASE) and out.kept_indices == sorted(BASE + added)
    with torch.inference_mode():
        _, _, vidx, P = ad._prefill_embeds(inputs)
    e0, p0, _, _ = _prune(ad, inputs, "given-base")
    slots = [VIS0 + k for k in range(len(BASE))]
    assert torch.equal(vidx[torch.as_tensor(BASE)], torch.as_tensor(BASE) + VIS0)
    # pos_src: exactly the specified original ids reach the rope override, everything else as the plain keep
    seen = []
    orig = ad._rope_override
    monkeypatch.setattr(ad, "_rope_override", lambda pos, deltas: (seen.append(pos.clone()), orig(pos, deltas))[1])
    _run(ad, logits, "given-poslast")
    want = p0.clone()
    for c in ROW0:
        want[:, :, VIS0 + BASE.index(c)] = P[:, :, VIS0 + LAST[c]]
    assert len(seen) == 1 and torch.equal(seen[0], want) and not torch.equal(want, p0)
    e1, p1, _, _ = _prune(ad, inputs, "given-poslast")
    assert torch.equal(p1, want) and torch.equal(e1, e0)
    # copy_src: the listed slots carry the original embeddings of the sources, positions untouched
    with torch.inference_mode():
        full = ad._prefill_embeds(inputs)[0]
    e2, p2, _, _ = _prune(ad, inputs, "given-copylast")
    want_e = e0.clone()
    for c in ROW0:
        want_e[0, VIS0 + BASE.index(c)] = full[0, VIS0 + LAST[c]]
    assert torch.equal(e2, want_e) and torch.equal(p2, p0)
    # order: slot k holds token rev[k] with its own embedding AND its own ids; text positions unchanged
    e3, p3, k3, _ = _prune(ad, inputs, "given-orderrev")
    assert k3 == BASE
    for k, v in enumerate(rev):
        src = VIS0 + BASE.index(v)
        assert torch.equal(e3[0, slots[k]], e0[0, src]) and torch.equal(p3[:, :, slots[k]], p0[:, :, src])
    other = [i for i in range(e0.shape[1]) if i not in slots]
    assert torch.equal(e3[0, other], e0[0, other]) and torch.equal(p3[:, :, other], p0[:, :, other])
    assert _run(ad, logits, "given-orderrev")[0].extra["given_ops"] == {"n_pos_src": 0, "n_copy_src": 0,
                                                                        "order": True, "block": []}


# ----------------------------------------------------------------------------- (3) blocked keys are not read

def test_block_all_hides_the_keys_and_block_image_does_not(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter(max_new=5)
    perturb = [[c, LAST[c]] for c in ROW0]
    res = {}
    for q in ("all", "image"):
        blk = [{"keys": ROW0, "queries": q, "layers": [0, N_LAYERS]}]
        _write_set(tmp_path, f"b{q}", [_line(BASE, block=blk)])
        _write_set(tmp_path, f"b{q}copy", [_line(BASE, block=blk, copy_src=perturb)])
        res[q] = (_run(ad, logits, f"given-b{q}"), _run(ad, logits, f"given-b{q}copy"))
    (a, b) = res["all"]
    assert len(a[1]) == len(b[1]) == 5 and _close(a, b, atol=1e-6)
    (a, b) = res["image"]
    assert not torch.allclose(a[1][0], b[1][0], atol=1e-4)
    _write_set(tmp_path, "base", [_line(BASE)])
    assert not torch.allclose(_run(ad, logits, "given-base")[1][0], res["all"][0][1][0], atol=1e-4)


# ----------------------------------------------------------------------------- (4) attention weights

def _capture_attention(ad):
    store, handles = {}, []
    for j, layer in enumerate(ad._decoder_layers()):
        def hook(mod, args, kwargs, output, _j=j):
            store.setdefault(_j, []).append(output[1].detach().clone())
        handles.append(layer.self_attn.register_forward_hook(hook, with_kwargs=True))
    return store, handles


@pytest.mark.parametrize("queries", ["text", "image", "all"])
def test_blocked_attention_weights_are_zero(tmp_path, monkeypatch, queries):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter(attn="eager", max_new=4)
    lo, hi = 1, 3
    _write_set(tmp_path, "blk", [_line(BASE, block=[{"keys": ROW0, "queries": queries, "layers": [lo, hi]}])])
    store, handles = _capture_attention(ad)
    try:
        out, lg = _run(ad, logits, "given-blk")
    finally:
        for h in handles:
            h.remove()
    L = VIS0 + len(BASE) + 1 + 8 + 1 + 2                    # pruned prompt: pre, <vs> | kept | <ve>, post, im_end, 7, 8
    keys = torch.as_tensor([VIS0 + BASE.index(c) for c in ROW0])
    img_rows = torch.as_tensor([VIS0 + k for k in range(len(BASE)) if BASE[k] not in ROW0])
    txt_rows = torch.arange(VIS0 + len(BASE), L)                        # text after the image (sees the keys causally)
    n_steps = len(lg)
    assert n_steps == 4
    for j, steps in store.items():
        assert len(steps) == n_steps and steps[0].shape[-2:] == (L, L)
        blocked = lo <= j < hi
        pre = steps[0][0]                                               # (H, L, L)
        t = pre[:, txt_rows][:, :, keys]
        i = pre[:, img_rows][:, :, keys]
        dec = torch.stack([s[0, :, 0, keys] for s in steps[1:]])        # (steps, H, |K|)
        txt_blocked = blocked and queries in ("text", "all")
        img_blocked = blocked and queries in ("image", "all")
        assert bool((t == 0).all()) if txt_blocked else bool((t > 0).all()), (j, "text prefill")
        assert bool((dec == 0).all()) if txt_blocked else bool((dec > 0).all()), (j, "decode")
        assert bool((i == 0).all()) if img_blocked else bool((i > 0).all()), (j, "image prefill")
        kk = pre[:, keys][:, :, keys]                                   # keys are no queries: they read each other
        assert bool((kk[:, torch.ones(len(keys), len(keys), dtype=torch.bool).tril()] > 0).all())
        assert torch.allclose(pre.sum(-1), torch.ones_like(pre.sum(-1)), atol=1e-5)


# ----------------------------------------------------------------------------- (5) block == late deletion

@pytest.mark.parametrize("k", [1, 2, 3])
def test_block_all_from_layer_k_equals_late_k_deletion(tmp_path, monkeypatch, k):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter(max_new=5)
    K = ROW0 + [13, 20]
    full = list(range(N_VIS))
    _write_set(tmp_path, "blk", [_line(full, block=[{"keys": K, "queries": "all", "layers": [k, N_LAYERS]}])])
    _write_set(tmp_path, "rest", [_line([i for i in full if i not in K])])
    a = _run(ad, logits, "given-blk")
    b = _run(ad, logits, f"late{k}-given-rest")
    assert a[0].kept_indices == full and b[0].kept_indices == [i for i in full if i not in K]
    assert len(a[1]) == 5 and _close(a, b, atol=1e-5)
    plain = _run(ad, logits, "given-rest")                             # deletion before the LLM differs
    assert not torch.allclose(plain[1][0], a[1][0], atol=1e-4)


# ----------------------------------------------------------------------------- (6) add rules

def _bf16(a):
    """bf16 rounding of float32 values computed apart from given.py (numpy, round to nearest even), as float64."""
    return rp.to_bf16(np.asarray(a, dtype=np.float32)).astype(np.float64)


def _ivc_reference(cos, sin, cand, n, score=_bf16):
    """The documented rule, computed independently: score(cos) / score(sin) descending, ties by the lower index; the
    best not-yet-taken of the cos ranking, then of the sin ranking, alternately.  score = identity for scores that
    are already at the official precision (row_profile.ivc_scores(..., 'official'))."""
    by = [sorted(cand, key=lambda i: (-float(b[i]), i)) for b in (score(cos), score(sin))]
    out = []
    while len(out) < min(n, len(cand)):
        for rank in by:
            if len(out) < min(n, len(cand)):
                out.append(next(i for i in rank if i not in out))
    return sorted(out)


def _picks(cos, sin, cand, upto=None):
    """ivc_alternating's pick sequence: pick t = the one token ivc_alternating(t) adds to ivc_alternating(t - 1)."""
    seq, prev = [], set()
    for t in range(1, min(len(cand), upto or len(cand)) + 1):
        cur = set(ivc_alternating(cos, sin, cand, t))
        assert len(cur) == t and prev <= cur, t
        seq.append((cur - prev).pop())
        prev = cur
    return seq


QWEN25_7B_TEXT = dict(hidden_size=3584, num_attention_heads=28, num_key_value_heads=4, rope_theta=1e6,
                      max_position_embeddings=128000, rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]})
IVC_GRIDS = [(8, 8), (12, 20), (23, 17), (27, 36)]              # (gh, gw) token grids, 64 .. 972 tokens
S_PREFIX = rp.DEFAULT_PREFIX                                      # 15 tokens before the first <|image_pad|>
RATIOS = (1 / 3, 2 / 9, 1 / 9, 1 / 18)
_MEANS = {}


def _adapter_ivc_means(gh, gw, s=S_PREFIX):
    """ctx.extra ivc_cos / ivc_sin as Qwen25VL._encoder_prune computes them for one (gh, gw) image after an s-token
    prefix: transformers' Qwen2_5_VLRotaryEmbedding (Qwen2.5-VL-7B rotary config: head_dim 128, theta 1e6) on bf16
    hidden states at the image's M-RoPE ids, then _ivc_scores (float32 mean of the bf16 cos / sin)."""
    if (gh, gw, s) not in _MEANS:
        from transformers import Qwen2_5_VLConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding
        from eval.models.qwen25vl import _ivc_scores
        text = dict(QWEN25_7B_TEXT, rope_scaling=dict(QWEN25_7B_TEXT["rope_scaling"]))   # the config edits it
        rot = Qwen2_5_VLRotaryEmbedding(Qwen2_5_VLConfig(text_config=text).text_config)
        assert np.allclose(rot.inv_freq.numpy(), rp.inv_freq(1e6, 128), rtol=1e-6, atol=0)
        n = gh * gw
        with torch.no_grad():
            cos, sin = rot(torch.zeros(1, dtype=torch.bfloat16), torch.tensor(rp.rope_image_ids(s, gh, gw))[:, None])
        assert cos.dtype == torch.bfloat16 and tuple(cos.shape) == (3, 1, n, 128)
        _MEANS[(gh, gw, s)] = _ivc_scores(cos, sin, torch.arange(n))
    return _MEANS[(gh, gw, s)]


def test_ivc_alternating_rule_on_a_worked_example():
    cos = np.array([0.0, 0.9, 0.8, 0.1, 0.2, 0.3, 0.95, 1.0])
    sin = np.array([0.0, 0.1, 0.85, 0.9, 0.0, 0.5, 0.2, 1.0])
    cand = [1, 2, 3, 4, 5, 6]                                           # keep {0}, exclude {7}
    # cos ranking 6 1 2 5 4 3, sin ranking 3 2 5 6 1 4 (also at bf16): 6, 3, 1, 2, then cos skips the taken 2 -> 5,
    # sin skips the taken 3 2 5 6 1 -> 4
    assert _picks(cos, sin, cand) == [6, 3, 1, 2, 5, 4]
    assert ivc_alternating(cos, sin, cand, 1) == [6]
    assert ivc_alternating(cos, sin, cand, 3) == [1, 3, 6]
    assert ivc_alternating(cos, sin, cand, 4) == [1, 2, 3, 6]
    assert ivc_alternating(cos, sin, cand, 5) == [1, 2, 3, 5, 6]
    assert ivc_alternating(cos, sin, cand, 6) == ivc_alternating(cos, sin, cand, 99) == cand
    assert ivc_alternating(cos, sin, cand, 0) == []
    tie = np.array([0.0, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1])
    assert ivc_alternating(tie, tie, cand, 2) == [1, 2]                 # ties by the lower index
    rng = np.random.default_rng(0)
    for _ in range(20):
        c, s = rng.random(30), rng.random(30)
        cd = sorted(rng.choice(30, size=17, replace=False).tolist())
        n = int(rng.integers(0, 20))
        assert ivc_alternating(c, s, cd, n) == _ivc_reference(c, s, cd, n)


def test_ivc_ties_at_bf16_go_to_the_lower_index(tmp_path, monkeypatch):
    """Scores distinct in float32 but equal at bf16 tie, and a tie goes to the lower index (cast, ranking, picks and
    GivenSet), where a float ranking would order them by value."""
    # bf16 keeps 8 significant bits: spacing 2^-8 on [0.5, 1), 2^-9 on [0.25, 0.5); round to nearest, ties to even:
    # 0.5 + 2^-10 and 0.5 - 2^-11 -> 0.5; 0.5 + 2^-9 (halfway, even below) -> 0.5; 0.50390625 + 2^-9 (halfway, even
    # above) -> 0.5078125
    v = np.array([0.1, 0.5 + 2 ** -10, 0.5, 0.5 + 2 ** -9, 0.5 - 2 ** -11, 0.50390625 + 2 ** -9, 0.3], dtype=np.float32)
    want = np.array([0.10009765625, 0.5, 0.5, 0.5, 0.5, 0.5078125, 0.30078125])
    assert np.array_equal(ivc_score(v), want) and np.array_equal(_bf16(v), want)
    assert np.array_equal(ivc_score(v.astype(np.float64)), want)        # float64 means are cast to float32 first
    assert np.argsort(-v.astype(np.float64), kind="stable").tolist() == [5, 3, 1, 2, 4, 6, 0]   # float order
    assert ivc_rank(v, range(7)) == [5, 1, 2, 3, 4, 6, 0]               # the four tied 0.5 by index
    assert ivc_rank(v, [6, 4, 3, 2]) == [2, 3, 4, 6] and ivc_rank(v, []) == []
    flat = np.zeros(7, dtype=np.float32)                                # one tie over all: the index order
    assert ivc_rank(flat, [5, 0, 3]) == [0, 3, 5]
    assert _picks(v, flat, list(range(7))) == [5, 0, 1, 2, 3, 4, 6]
    assert _picks(v, v, list(range(7))) == [5, 1, 2, 3, 4, 6, 0]
    # GivenSet: keep {0}, exclude {6}; cos bf16 ranking 5 1 2 3 4 7 .. 23 (the zeros), sin all tied -> 5, 1, 2
    # (a float32 ranking would take 5, 1, 3)
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    cos = np.zeros(N_VIS, dtype=np.float32)
    cos[:7] = v
    _write_set(tmp_path, "ivctie", [_line([0], add={"rule": "ivc", "n": 3, "exclude": [6]})])
    ctx = _stub_ctx()
    ctx.extra.update(ivc_cos=cos, ivc_sin=np.zeros(N_VIS, dtype=np.float32))
    keep = get_method("given-ivctie", R9, pos_policy="gather").select(ctx)
    assert ctx.extra["given_added"] == [1, 2, 5] and keep == [0, 1, 2, 5]
    assert _ivc_reference(cos, ctx.extra["ivc_sin"], list(range(1, 6)) + list(range(7, N_VIS)), 3) == [1, 2, 5]
    assert _ivc_reference(cos, ctx.extra["ivc_sin"], list(range(1, 6)) + list(range(7, N_VIS)), 3,
                          score=lambda a: np.asarray(a, dtype=np.float64)) == [1, 3, 5]


@pytest.mark.parametrize("grid", IVC_GRIDS)
def test_ivc_rankings_equal_the_official_reconstruction(grid):
    """Qwen2.5-VL-7B rotary, harness prompt prefix: ivc_score of the adapter's own means == row_profile's official
    scores; ivc_rank's cos / sin rankings == row_profile.top_n for every n and == ivc_sets(..., 'official') at every
    ratio; a candidate subset keeps the full ranking's order; ranking the float32 means directly would not."""
    gh, gw = grid
    n = gh * gw
    everyone = list(range(n))
    c, s = _adapter_ivc_means(gh, gw)
    oc, os_ = rp.ivc_scores(S_PREFIX, gh, gw, precision="official")
    hc, hs = rp.ivc_scores(S_PREFIX, gh, gw, precision="harness")
    assert c.dtype == np.float32 and np.abs(c - hc).max() < 1e-6 and np.abs(s - hs).max() < 1e-6
    for mean, off in ((c, oc), (s, os_), (hc, oc), (hs, os_)):
        assert np.array_equal(ivc_score(mean), off)                     # the official score from the adapter's mean
        assert np.array_equal(ivc_score(mean), _bf16(mean))             # torch cast == numpy round to nearest even
    assert len(np.unique(oc)) < n / 2 and len(np.unique(os_)) < n / 2   # many ties at this precision
    rank, off = {"cos": ivc_rank(c, everyone), "sin": ivc_rank(s, everyone)}, {"cos": oc, "sin": os_}
    for key in ("cos", "sin"):
        assert sorted(rank[key]) == everyone
        assert rank[key] == sorted(everyone, key=lambda i: (-off[key][i], i))
        for k in range(1, n + 1):                                       # every prefix is the official top-k set
            assert sorted(rank[key][:k]) == rp.top_n(off[key], k).tolist(), (key, k)
    for r in RATIOS:
        m, S = rp.n_ivc(n, r), rp.ivc_sets(S_PREFIX, gh, gw, r, precision="official")
        assert m >= 1 and len(S["cos"]) == len(S["sin"]) == m
        assert sorted(rank["cos"][:m]) == S["cos"].tolist() and sorted(rank["sin"][:m]) == S["sin"].tolist(), r
    G = {i for i in everyone if 2 <= i // gw < gh // 2 + 2 and 1 <= i % gw < gw // 2 + 1}   # a GT-like box
    C = [i for i in everyone if i not in G and i % 5]                   # minus keep and an exclude
    for key, mean in (("cos", c), ("sin", s)):
        assert ivc_rank(mean, C[::-1]) == [i for i in rank[key] if i in set(C)]
    m9 = rp.n_ivc(n, R9)
    flt = sorted(np.argsort(-c.astype(np.float64), kind="stable")[:m9].tolist())
    assert flt != sorted(rank["cos"][:m9])                              # the precision changes the IVC set at 1/9


@pytest.mark.parametrize("grid", IVC_GRIDS)
def test_ivc_alternation_on_the_official_rankings(grid):
    """The pick sequence on a 7B grid: cos best, sin best not taken, cos next not taken, ... on the official rankings;
    after t picks the official top ceil(t / 2) cos and top floor(t / 2) sin tokens are in; n = 2m == the official IVC
    union of ivc_sets at every ratio (the two top-m sets are disjoint on these grids)."""
    gh, gw = grid
    n = gh * gw
    everyone = list(range(n))
    c, s = _adapter_ivc_means(gh, gw)
    oc, os_ = rp.ivc_scores(S_PREFIX, gh, gw, precision="official")
    T = min(n, 2 * rp.n_ivc(n, RATIOS[0]) + 8)
    seq = _picks(c, s, everyone, upto=T)
    by, want, taken = [sorted(everyone, key=lambda i: (-o[i], i)) for o in (oc, os_)], [], set()
    for t in range(T):
        want.append(next(i for i in by[t % 2] if i not in taken))
        taken.add(want[-1])
    assert seq == want
    for t in range(1, T + 1):
        assert set(seq[:t]) >= set(rp.top_n(oc, (t + 1) // 2).tolist()) | set(rp.top_n(os_, t // 2).tolist()), t
    for r in RATIOS:
        m, S = rp.n_ivc(n, r), rp.ivc_sets(S_PREFIX, gh, gw, r, precision="official")
        assert not np.intersect1d(S["cos"], S["sin"]).size
        assert ivc_alternating(c, s, everyone, 2 * m) == S["union"].tolist() == sorted(seq[:2 * m]), r


def test_ivc_alternation_is_count_controlled_when_the_rankings_overlap():
    """Overlapping rankings: the union of the two top-2 sets has 2 tokens, the rule still takes exactly n."""
    cos = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float32)
    sin = np.array([0.8, 0.9, 0.1, 0.2, 0.3, 0.6], dtype=np.float32)
    # cos ranking 0 1 2 3 4 5, sin ranking 1 0 5 4 3 2 (distinct at bf16): 0, 1, cos skips 0 1 -> 2, sin skips 1 0 ->
    # 5, cos -> 3, sin -> 4
    assert ivc_rank(cos, range(6)) == [0, 1, 2, 3, 4, 5] and ivc_rank(sin, range(6)) == [1, 0, 5, 4, 3, 2]
    assert _picks(cos, sin, list(range(6))) == [0, 1, 2, 5, 3, 4]
    assert set(rp.top_n(_bf16(cos), 2).tolist()) | set(rp.top_n(_bf16(sin), 2).tolist()) == {0, 1}
    assert ivc_alternating(cos, sin, range(6), 4) == [0, 1, 2, 5]
    for t in range(7):
        assert len(ivc_alternating(cos, sin, range(6), t)) == min(t, 6)


def test_ivc_add_on_a_7b_grid_follows_the_official_scores(tmp_path, monkeypatch):
    """GivenSet's ivc add (only_gall_ivcgw's form: keep = a GT box, n = k = |row 0 minus GT|, exclude []) fed the
    adapter's means of a 12 x 20 grid == the rule applied to row_profile's official scores over C = all minus keep."""
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    gh, gw = 12, 20
    n = gh * gw
    c, s = _adapter_ivc_means(gh, gw)
    oc, os_ = rp.ivc_scores(S_PREFIX, gh, gw, precision="official")
    G = [r * gw + col for r in range(3, 6) for col in range(4, 10)]
    k = len(set(range(gw)) - set(G))
    C = [i for i in range(n) if i not in set(G)]
    _write_set(tmp_path, "ivc7b", [dict(bench_id="tiny", keep=G, n_full=n, add={"rule": "ivc", "n": k, "exclude": []})])
    ctx = _stub_ctx(n=n)
    ctx.extra.update(ivc_cos=c, ivc_sin=s)
    keep = get_method("given-ivc7b", R9, pos_policy="gather").select(ctx)
    added = ctx.extra["given_added"]
    want = _ivc_reference(oc, os_, C, k, score=lambda a: a)
    assert added == want == ivc_alternating(c, s, C, k) and len(added) == k == 20
    assert keep == sorted(G + added)
    oc_c = sorted(C, key=lambda i: (-oc[i], i))
    os_c = sorted(C, key=lambda i: (-os_[i], i))
    assert set(added) >= set(oc_c[:(k + 1) // 2]) | set(os_c[:k // 2])


@pytest.mark.parametrize("rule", ["div", "ivc"])
def test_add_rules_on_stub_contexts(tmp_path, monkeypatch, rule):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    excl = [6, 7, 10, 23]
    cand = [i for i in range(N_VIS) if i not in BASE and i not in excl]
    for n in (0, 1, 5, len(cand), len(cand) + 3):
        name = f"a{rule}{n}"
        _write_set(tmp_path, name, [_line(BASE, add={"rule": rule, "n": n, "exclude": excl})])
        ctx = _stub_ctx(seed=n)
        keep = get_method(f"given-{name}", R9, pos_policy="gather").select(ctx)
        added = ctx.extra["given_added"]
        if rule == "div":
            ct = torch.as_tensor(cand)
            sel = vispruner_select(ctx.extra["vit_attn_received"][ct], ctx.extra["vit_features"][ct], n, 0.0)
            want = sorted(cand[i] for i in sel) if n < len(cand) else cand
        else:
            want = _ivc_reference(ctx.extra["ivc_cos"], ctx.extra["ivc_sin"], cand, n)
        assert added == want and len(added) == min(n, len(cand)), (rule, n)
        assert not set(added) & set(excl) and keep == sorted(BASE + added)
        assert ctx.extra["given_ops"] is None                           # no adapter op on these lines


def test_add_rules_on_the_tiny_model(tmp_path, monkeypatch):
    """div / ivc against the adapter's own ViT attention, projector input and M-RoPE cos / sin."""
    from eval.methods.given import GivenSet
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    seen = {}

    class Spy(GivenSet):
        def select(self, ctx):
            seen["ctx"] = ctx
            return super().select(ctx)
    for rule in ("div", "ivc"):
        _write_set(tmp_path, f"t{rule}", [_line(BASE, add={"rule": rule, "n": 4, "exclude": LAST})])
        comp = Spy(R9, f"t{rule}", pos_policy="gather")
        with torch.inference_mode():
            _, _, keep, _ = ad._encoder_prune(_sample(), inputs, [], [GRID], comp)
        x = seen["ctx"].extra
        cand = [i for i in range(N_VIS) if i not in BASE and i not in LAST]
        if rule == "div":
            ct = torch.as_tensor(cand)
            want = sorted(cand[i] for i in vispruner_select(x["vit_attn_received"][ct], x["vit_features"][ct], 4, 0.0))
        else:
            want = _ivc_reference(x["ivc_cos"], x["ivc_sin"], cand, 4)
        assert x["given_added"] == want and keep == sorted(BASE + want)
        assert ad._last_given == (want, None)


# ----------------------------------------------------------------------------- (7) refusals and records

def test_late_drop_refuses_every_mechanism_field(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    valid = {"add": {"rule": "div", "n": 2, "exclude": []}, "pos_src": [[0, 1]], "copy_src": [[0, 1]],
             "order": BASE, "block": [{"keys": [0], "queries": "all", "layers": [1, 2]}],
             "pos_off": [[0, 0, 1, 0]],                     # pos_off: 11-07, tests/test_anchor_shift_frames.py
             "seq_off": [[-1, 0, 1, 0]],                    # seq_off / feat_src: 11-14 E2, tests/test_origin_probe_tiny.py
             "feat_src": {"pad": [1, 0], "pairs": [[0, 6]]}}
    assert set(valid) == set(EXT_FIELDS)
    for f, v in valid.items():
        for val, tag in ((v, ""), ([] if f != "add" else {"rule": "ivc", "n": 0, "exclude": []}, "empty")):
            name = f"late{f.replace('_', '')}{tag}"
            _write_set(tmp_path, name, [_line(BASE, **{f: val})])
            assert get_method(f"given-{name}", R9, pos_policy="gather").stage == "encoder"
            with pytest.raises(NotImplementedError, match="encoder-stage"):
                get_method(f"late2-given-{name}", R9, pos_policy="gather")
    _write_set(tmp_path, "plain", [_line(BASE)])
    assert get_method("late2-given-plain", R9).stage == "llm_layer"   # plain sets still run late


BAD = {
    "pos_notkept": (dict(pos_src=[[6, 1]]), ValueError, "not kept"),
    "pos_dup": (dict(pos_src=[[0, 1], [0, 2]]), ValueError, "more than once"),
    "pos_range": (dict(pos_src=[[0, 24]]), ValueError, "outside"),
    "copy_notkept": (dict(copy_src=[[7, 1]]), ValueError, "not kept"),
    "copy_dup": (dict(copy_src=[[1, 2], [1, 3]]), ValueError, "more than once"),
    "copy_blank": (dict(copy_src=[[1, 2]], blank=[1]), ValueError, "blanked"),
    "order_short": (dict(order=BASE[:-1]), ValueError, "permutation"),
    "order_dup": (dict(order=BASE[:-1] + [0]), ValueError, "permutation"),
    "order_add": (dict(order=BASE, add={"rule": "ivc", "n": 1, "exclude": []}), ValueError, "combined"),
    "add_rule": (dict(add={"rule": "grid", "n": 1}), ValueError, "add rule"),
    "add_n": (dict(add={"rule": "ivc", "n": -1}), ValueError, "int >= 0"),
    "blk_keys": (dict(block=[{"keys": [6], "queries": "all", "layers": [0, 2]}]), ValueError, "not kept"),
    "blk_dup": (dict(block=[{"keys": [0, 0], "queries": "all", "layers": [0, 2]}]), ValueError, "duplicates"),
    "blk_q": (dict(block=[{"keys": [0], "queries": "vision", "layers": [0, 2]}]), ValueError, "queries"),
    "blk_lohi": (dict(block=[{"keys": [0], "queries": "text", "layers": [2, 2]}]), ValueError, "lo < hi"),
    "blk_neg": (dict(block=[{"keys": [0], "queries": "text", "layers": [-1, 2]}]), ValueError, "lo < hi"),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_invalid_lines_raise(tmp_path, monkeypatch, case):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    fields, exc, msg = BAD[case]
    _write_set(tmp_path, "bad", [_line(BASE, **fields)])
    with pytest.raises(exc, match=msg):
        get_method("given-bad", R9, pos_policy="gather").select(_stub_ctx())


def test_policy_call_path_and_adapter_refusals(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    blk = [{"keys": ROW0, "queries": "text", "layers": [0, N_LAYERS]}]
    _write_set(tmp_path, "pos", [_line(BASE, pos_src=[[0, 1]])])
    _write_set(tmp_path, "ord", [_line(BASE, order=BASE[::-1])])
    _write_set(tmp_path, "blk", [_line(BASE, block=blk)])
    _write_set(tmp_path, "deep", [_line(BASE, block=[{"keys": ROW0, "queries": "text", "layers": [1, N_LAYERS + 1]}])])
    for name in ("pos", "ord"):                                  # original ids only: gather
        for policy in ("reindex", "coarsen"):
            with pytest.raises(ValueError, match="gather only"):
                get_method(f"given-{name}", R9, pos_policy=policy).select(_stub_ctx())
    assert get_method("given-blk", R9, pos_policy="reindex").select(_stub_ctx()) == BASE   # block: any policy
    with pytest.raises(NotImplementedError, match="does not apply"):        # adapter / call path without the op
        get_method("given-blk", R9, pos_policy="gather").select(_stub_ctx(supported=("pos_src",)))
    with pytest.raises(ValueError, match="single-image"):
        get_method("given-pos", R9, pos_policy="gather").select(_stub_ctx(spans=[(0, 12), (12, 24)]))
    ad, inputs, logits = _tiny_adapter()
    with pytest.raises(ValueError, match="decoder depth"):
        _run(ad, logits, "given-deep")
    with pytest.raises(NotImplementedError, match="does not apply"):   # only generate applies the masks (score_sequence /
        _prune(ad, inputs, "given-blk", block_ok=False)                  # generate_with_attention call it like this)
    ad._decoder_layers()[0].self_attn.config._attn_implementation = "flash_attention_2"   # shared by every layer
    assert ad._llm_attn_impl() == "flash_attention_2"
    with pytest.raises(NotImplementedError, match="flash_attention_2"):
        _run(ad, logits, "given-blk")
    assert _prune(ad, inputs, "given-pos")[2] == BASE                      # ops without masks are unaffected


def test_records_reach_the_prediction_row(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    _write_set(tmp_path, "plain", [_line(BASE)])
    _write_set(tmp_path, "mix", [_line(BASE, add={"rule": "ivc", "n": 2, "exclude": []}, pos_src=[[0, LAST[0]]],
                                       copy_src=[[1, LAST[1]], [2, LAST[2]]],
                                       block=[{"keys": ROW0, "queries": "image", "layers": [0, 2]},
                                              {"keys": [], "queries": "text", "layers": [2, 4]}])])
    rows = {}
    for name in ("plain", "mix"):
        comp = get_method(f"given-{name}", R9, pos_policy="gather")
        pred = ad.predict(_sample(), method=comp.tag, retain=R9, keep_position_ids=True, compressor=comp)
        assert pred.error is None, pred.error
        rows[name] = pred.to_json()
    assert "given_added" not in rows["plain"] and "given_ops" not in rows["plain"]
    mix = rows["mix"]
    assert len(mix["given_added"]) == 2 and mix["kept_indices"] == sorted(BASE + mix["given_added"])
    assert mix["given_ops"] == {"n_pos_src": 1, "n_copy_src": 2, "order": False,
                                "block": [["image", 0, 2, len(ROW0)], ["text", 2, 4, 0]]}
    back = Prediction.from_json(json.loads(json.dumps(mix)))
    assert back.given_ops == mix["given_ops"] and back.given_added == mix["given_added"]
    assert set(rows["plain"]) == set(Prediction.__dataclass_fields__) - set(Prediction.OPTIONAL_KEYS)


# ----------------------------------------------------------------------------- (8) attention path labels

def test_generate_with_attention_labels_slots_by_the_given_order(tmp_path, monkeypatch):
    """M2's per-token attention (mech/m2_decode_attn.py maps entry k to cell kept[k]) must name the token each slot
    holds: after "order" that is order[k], not the sorted keep.  Checked against the layer-0 input embedding and the
    M-RoPE ids handed to the rope override, slot by slot."""
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter(attn="eager", max_new=3)

    class _Tok:
        @staticmethod
        def decode(ids, skip_special_tokens=False):
            return " ".join(str(int(i)) for i in ids)
    ad.processor.tokenizer = _Tok()
    with torch.inference_mode():
        full, _, vidx, P = ad._prefill_embeds(inputs)
    rev, rot = BASE[::-1], BASE[3:] + BASE[:3]
    sets = {"base": (dict(), BASE), "ordrev": (dict(order=rev), rev), "ordrot": (dict(order=rot), rot),
            "poscopy": (dict(pos_src=[[c, LAST[c]] for c in ROW0], copy_src=[[1, LAST[2]]]), BASE)}
    for name, (f, _) in sets.items():
        _write_set(tmp_path, name, [_line(BASE, **f)])
    seen = {}

    def grab(mod, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        if h.shape[1] > 1:
            seen["h"] = h.detach().clone()
    orig = ad._rope_override
    monkeypatch.setattr(ad, "_rope_override", lambda pos, deltas: (seen.__setitem__("pos", pos.clone()), orig(pos, deltas))[1])
    hd = ad._decoder_layers()[0].register_forward_pre_hook(grab, with_kwargs=True)
    slots = [VIS0 + k for k in range(len(BASE))]
    try:
        for name, (f, want) in sets.items():
            r = ad.generate_with_attention(_sample(), compressor=get_method(f"given-{name}", R9, pos_policy="gather"))
            assert r["kept"] == want and r["visual_idx"].tolist() == slots, name
            assert r["prefill_attn"].shape == (len(BASE),) and r["step_attn"].shape == (len(r["tokens"]), len(BASE))
            assert len(r["tokens"]) == ad.max_new_tokens - 1
            h, pos = seen["h"], seen["pos"]
            for k, v in enumerate(r["kept"]):
                emb_src = LAST[2] if (name == "poscopy" and v == 1) else v
                id_src = LAST[v] if (name == "poscopy" and v in ROW0) else v
                assert torch.equal(h[0, slots[k]], full[0, vidx[emb_src]]), (name, k)
                assert torch.equal(pos[:, :, slots[k]], P[:, :, vidx[id_src]]), (name, k)
        _write_set(tmp_path, "blk", [_line(BASE, block=[{"keys": ROW0, "queries": "text", "layers": [0, N_LAYERS]}])])
        with pytest.raises(NotImplementedError, match="does not apply"):
            ad.generate_with_attention(_sample(), compressor=get_method("given-blk", R9, pos_policy="gather"))
    finally:
        hd.remove()
