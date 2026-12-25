"""fastv_rows (memory-light FastV scoring) against the eager FastV path, on tiny random models (CPU, float32; one
bf16 same-kernel check).

fastv_rows recomputes only the last prompt token's attention row of layer K-1 from that layer's captured input
(Qwen25VL._layer_query_attention_rows) instead of reading the eager (B, H, L, L) map.  Checked here:
1. the recomputed rows equal the eager map's rows -- any query row, with the eager 4-D float mask, a bool mask or
   sdpa's None -- for Qwen2.5-VL (M-RoPE, 2-D image grids), Qwen3-VL (q / k norms, interleaved M-RoPE, DeepStack)
   and an InternVL-like Qwen3 LLM (1-D RoPE); the official FastV selection transcribed on the eager map
   (mean over heads, last row, image slice, topk) gives the fastv_rows keep-set;
2. through the adapters' own generation paths (Qwen25VL / Qwen3VL._generate_layer_pruned; InternVL._generate_pruned
   with a stand-in chat model), for both position policies, several random inputs, image layouts and two ratios:
   fastv_rows on the eager model and on the sdpa model give the same scores (max |d| asserted), the same kept
   indices and the same greedy decode as fastv on the eager model.  The sdpa-model equality is a float32 property
   only: in bf16 sdpa changes the hidden states of layers 0..K-2 (and, on Qwen, of the later layers) by rounding, so
   near-tie keep-sets and decodes can differ; in bf16 only the same-kernel (eager) fastv_rows run is bit-exact,
   which test_fastv_rows_bf16_same_kernel_is_bit_exact asserts (scores torch.equal, same kept indices and decode);
3. memory: fastv_rows never requests output_attentions, leaves attn_implementation = sdpa, no attention module
   returns weights, and no tensor produced while generating is as large as ONE head's L x L map (the eager path
   produces whole H x L x L maps).
Run as a script (python tests/test_fastv_rows.py) for the equivalence table.
"""
import functools
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen3_vl")
from torch.utils._python_dispatch import TorchDispatchMode     # noqa: E402
from torch.utils._pytree import tree_flatten                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_layer_hooks_tiny import _tiny as _q25_tiny          # noqa: E402  (tiny builders shared with those tests)
from test_qwen3_hooks_tiny import _tiny as _q3_tiny           # noqa: E402

N_NEW = 6
IMG, VSTART, VEND = 310, 312, 313
TPT = 16                                                     # InternVL-like: tokens per tile (4 x 4)
SEEDS = (0, 1, 2)
RATIOS = (0.25, 1 / 9)
Q_LAYOUTS = {"one": [(8, 12)], "two": [(6, 8), (4, 10)], "tall": [(10, 6)]}           # patch grids (merge 2)
IVL_LAYOUTS = {"2x1": [(2, 1, True)], "1x1": [(1, 1, False)], "3x2": [(3, 2, True)],
               "two": [(2, 1, True), (1, 1, False)]}                                  # (cols, rows, thumbnail)
TOL_SAME_KERNEL, TOL_SDPA = 1e-6, 1e-5
STATS = []


# ---------------------------------------------------------------------------------------------- models / adapters
@functools.lru_cache(maxsize=None)
def _model(family: str, attn: str, dtype: str = "float32"):
    if family == "q25":
        m = _q25_tiny(attn)
    elif family == "q3":
        m = _q3_tiny(attn)
    else:
        m = _ivl_lm(attn)
    if dtype != "float32":
        m = m.to(getattr(torch, dtype))
    cfg = m.config.text_config if hasattr(m.config, "text_config") else m.config
    assert cfg._attn_implementation == attn
    return m


def _ivl_lm(attn: str):
    """InternVL3.5's LLM in miniature: transformers' Qwen3ForCausalLM (q / k norms, GQA, 1-D RoPE)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, vocab_size=320, max_position_embeddings=1024,
                      rope_theta=10000.0)
    cfg._attn_implementation = attn
    return Qwen3ForCausalLM(cfg).eval()


def _fake_processor():
    return types.SimpleNamespace(
        batch_decode=lambda seqs, skip_special_tokens=True: [" ".join(str(int(t)) for t in s) for s in seqs])


def _mm_inputs(layouts, seed: int, patch: int):
    """Prompt with one <vision_start> <image> * n <vision_end> block per image (patch grid (h, w), merge 2) in random
    text, plus pixel_values / image_grid_thw for the tiny vision tower -> (inputs, merged grids)."""
    g = torch.Generator().manual_seed(seed)

    def txt(n):
        return torch.randint(0, 300, (n,), generator=g).tolist()
    ids = txt(5)
    for (h, w) in layouts:
        ids += [VSTART] + [IMG] * ((h // 2) * (w // 2)) + [VEND] + txt(4)
    ids += txt(7)
    input_ids = torch.tensor([ids])
    px = torch.randn(sum(h * w for h, w in layouts), 3 * 2 * patch * patch, generator=g)
    thw = torch.tensor([[1, h, w] for (h, w) in layouts])
    inputs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), pixel_values=px, image_grid_thw=thw)
    return inputs, [(1, h // 2, w // 2) for (h, w) in layouts]


def _qwen_adapter(family: str, model, inputs, grids):
    from eval.models.coords import ImageMeta
    from eval.models.qwen25vl import Qwen25VL
    from eval.models.qwen3vl import Qwen3VL
    ad = (Qwen25VL if family == "q25" else Qwen3VL).__new__(Qwen25VL if family == "q25" else Qwen3VL)
    ad.model, ad.image_token_id, ad.max_new_tokens, ad.processor = model, IMG, N_NEW, _fake_processor()
    metas = [ImageMeta(orig_w=w * 16, orig_h=h * 16) for (_, h, w) in grids]
    ad._prepare = lambda sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None: (inputs, metas, grids)
    return ad


class _FakeInternVLChat(torch.nn.Module):
    """Stand-in for the remote InternVLChatModel: extract_feature is the identity on 'pixel_values' (tiles, 16, C);
    chat() puts one <img> <IMG_CONTEXT> * (tiles * 16) </img> block per image into a random-text prompt and calls
    self.generate -- which InternVL._generate_pruned replaces by its pruned_generate -- and returns the ids as text."""

    def __init__(self, lm, seed: int):
        super().__init__()
        self.language_model = lm
        self.seed = seed

    def extract_feature(self, pixel_values):
        return pixel_values

    def generate(self, *a, **k):                       # the remote generate; the adapter patches it per call
        raise AssertionError("InternVL._generate_pruned must replace generate()")

    def chat(self, tokenizer, pixel_values, question, generation_config, num_patches_list=None, **kw):
        g = torch.Generator().manual_seed(self.seed)

        def txt(n):
            return torch.randint(0, 300, (n,), generator=g).tolist()
        ids = txt(6)
        for n_t in (num_patches_list or [pixel_values.shape[0]]):
            ids += [VSTART] + [IMG] * (n_t * TPT) + [VEND] + txt(3)
        ids += txt(8)
        input_ids = torch.tensor([ids])
        out = self.generate(pixel_values=pixel_values, input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                            eos_token_id=999, **generation_config)
        return " ".join(str(int(t)) for t in out[0])


def _ivl_adapter(lm, layouts, seed: int, attn_impl=None):
    from eval.models.coords import ImageMeta
    from eval.models.internvl import InternVL
    from eval.schema import Sample
    ad = InternVL.__new__(InternVL)
    ad.model = _FakeInternVLChat(lm, seed)
    ad.tokenizer = types.SimpleNamespace(eos_token_id=998, convert_tokens_to_ids=lambda t: 997)
    ad.tokens_per_tile, ad.side, ad.img_context_token_id, ad.im_end_id = TPT, 4, IMG, 999
    ad.max_new_tokens, ad.attn_impl = N_NEW, attn_impl
    n_tiles = [c * r + int(t) for (c, r, t) in layouts]
    pv = torch.randn(sum(n_tiles), TPT, 64, generator=torch.Generator().manual_seed(100 + seed))
    metas = []
    for (c, r, t) in layouts:
        m = ImageMeta(orig_w=448 * c, orig_h=448 * r)
        m.__dict__["tiles"] = (c, r, t)
        metas.append(m)
    grids = [(n, 4, 4) for n in n_tiles]
    ad._prepare_tiles = lambda sample, max_tiles=None: (pv, metas, n_tiles, grids)
    sample = Sample(bench_id="s", dataset="d", image_paths=[f"im{i}.png" for i in range(len(layouts))], prompt="x",
                    answers=[[0, 0, 1, 1]], answer_image_idx=[0], widths=[m.orig_w for m in metas],
                    heights=[m.orig_h for m in metas])
    return ad, sample


def _spy_scores(comp):
    """Record ctx.attn_to_visual handed to the selection."""
    rec = {}
    orig = comp.select_stage

    def wrapped(ctx, si):
        rec["scores"] = ctx.attn_to_visual.detach().clone()
        return orig(ctx, si)
    comp.select_stage = wrapped
    return rec


# ---------------------------------------------------------------------------------------------- one comparison
def _run(family, attn, method, policy, ratio, layout_key, seed, dtype="float32"):
    """One generation through the adapter's own path -> (text, kept, scores, generate kwargs or None)."""
    from eval.methods import get_method
    comp = get_method(method, ratio, pos_policy=policy)
    rec = _spy_scores(comp)
    if family == "ivl":
        lm = _model("ivl", "eager", dtype)                # the remote code builds the LLM eager
        ad, sample = _ivl_adapter(lm, IVL_LAYOUTS[layout_key], seed, attn_impl=None if attn == "eager" else attn)
        old = lm.config._attn_implementation
        try:
            ad._apply_llm_attn_impl()                     # what InternVL.load does with --attn-impl
            assert lm.config._attn_implementation == attn
            out = ad._generate_pruned(sample, False, comp)
        finally:
            lm.config._attn_implementation = old
        return out.text, out.kept_indices, rec["scores"], None
    model = _model(family, attn, dtype)
    inputs, grids = _mm_inputs(Q_LAYOUTS[layout_key], seed, 14 if family == "q25" else 16)
    if dtype != "float32":
        inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, dtype))
    ad = _qwen_adapter(family, model, inputs, grids)
    calls = []
    gen = model.generate

    def spy(*a, **k):
        calls.append(dict(k))
        return gen(*a, **k)
    model.generate = spy
    try:
        out = ad._generate_layer_pruned(None, False, comp)
    finally:
        del model.generate                                 # back to the class method
    return out.text, out.kept_indices, rec["scores"], calls[0]


def _compare_case(family, layout_key, policy, seed, ratio):
    a = _run(family, "eager", "fastv", policy, ratio, layout_key, seed)              # reference: eager FastV
    b = _run(family, "eager", "fastv_rows", policy, ratio, layout_key, seed)         # same kernels, rows scoring
    c = _run(family, "sdpa", "fastv_rows", policy, ratio, layout_key, seed)          # no eager anywhere
    d_ab = float((a[2].float() - b[2].float()).abs().max())
    d_ac = float((a[2].float() - c[2].float()).abs().max())
    row = dict(family=family, layout=layout_key, policy=policy, seed=seed, ratio=round(ratio, 4), n_vis=a[2].numel(),
               n_keep=len(a[1]), d_ab=d_ab, d_ac=d_ac, kept_ab=a[1] == b[1], kept_ac=a[1] == c[1],
               text_ab=a[0] == b[0], text_ac=a[0] == c[0])
    STATS.append(row)
    if a[3] is not None:                                   # Qwen adapters: what generate() was asked for
        assert a[3]["output_attentions"] is True
        assert b[3]["output_attentions"] is False and c[3]["output_attentions"] is False
    return row, a, b, c


@pytest.mark.parametrize("policy", ["reindex", "gather"])
@pytest.mark.parametrize("family,layout_key", [("q25", k) for k in Q_LAYOUTS] + [("q3", k) for k in Q_LAYOUTS]
                         + [("ivl", k) for k in IVL_LAYOUTS])
def test_fastv_rows_matches_eager_fastv(family, layout_key, policy):
    for seed in SEEDS:
        for ratio in RATIOS:
            row, a, b, c = _compare_case(family, layout_key, policy, seed, ratio)
            assert row["d_ab"] <= TOL_SAME_KERNEL and row["d_ac"] <= TOL_SDPA, row
            assert a[1] == b[1] == c[1], row                       # kept indices
            assert a[0] == b[0] == c[0], row                       # greedy decode
            assert len(a[1]) == len(set(a[1])) > 0


@pytest.mark.parametrize("policy", ["reindex", "gather"])
@pytest.mark.parametrize("family,layout_key", [("q25", "two"), ("q3", "two"), ("ivl", "two"), ("ivl", "3x2")])
def test_fastv_rows_bf16_same_kernel_is_bit_exact(family, layout_key, policy):
    """bf16 (the production dtype), both runs on the eager kernel: fastv_rows' scores are the eager map's row bit for
    bit, so kept indices and greedy decodes match.  (fastv_rows on an sdpa model is NOT asserted here: in bf16 sdpa
    rounds the hidden states of layers 0..K-2 -- and on Qwen of the later layers -- differently, so near-tie
    keep-sets / decodes can differ; that is the attention kernel, not the scoring.)"""
    for seed in SEEDS:
        for ratio in RATIOS:
            a = _run(family, "eager", "fastv", policy, ratio, layout_key, seed, "bfloat16")
            b = _run(family, "eager", "fastv_rows", policy, ratio, layout_key, seed, "bfloat16")
            assert a[2].dtype == b[2].dtype == torch.bfloat16
            assert torch.equal(a[2], b[2]), float((a[2].float() - b[2].float()).abs().max())
            assert a[1] == b[1] and a[0] == b[0]


# ---------------------------------------------------------------------------------------------- the rows themselves
def _capture_layer_io(family, seed=0, layout_key=None):
    """Eager forward of the full prompt; per decoder layer its input (hidden, kwargs) and its eager attention map."""
    model = _model(family, "eager")
    if family == "ivl":
        from eval.models.internvl import InternVL
        ad = InternVL.__new__(InternVL)
        ad.model = types.SimpleNamespace(language_model=model)
        g = torch.Generator().manual_seed(seed)
        L, v0, n = 70, 6, 48
        ids = torch.randint(0, 300, (1, L), generator=g)
        vis = torch.arange(v0, v0 + n)
        run = lambda: model.model(inputs_embeds=model.get_input_embeddings()(ids),            # noqa: E731
                                  position_ids=torch.arange(L).view(1, L), use_cache=True)
    else:
        inputs, grids = _mm_inputs(Q_LAYOUTS[layout_key or "two"], seed, 14 if family == "q25" else 16)
        ad = _qwen_adapter(family, model, inputs, grids)
        vis = torch.nonzero(inputs["input_ids"][0] == IMG).squeeze(-1)
        run = lambda: model(**inputs)                                                          # noqa: E731
    layers = ad._decoder_layers()
    io, maps, hs = {}, {}, []
    for j, lay in enumerate(layers):
        hs.append(lay.register_forward_pre_hook(
            lambda m, a, k, j=j: io.__setitem__(j, (k.get("hidden_states", a[0] if a else None), dict(k))),
            with_kwargs=True))
        hs.append(lay.self_attn.register_forward_hook(lambda m, a, o, j=j: maps.__setitem__(j, o[1])))
    try:
        with torch.no_grad():
            run()
    finally:
        for h in hs:
            h.remove()
    return ad, layers, io, maps, vis


@pytest.mark.parametrize("family", ["q25", "q3", "ivl"])
def test_recomputed_rows_equal_the_eager_map(family):
    for seed, key in ((0, "two"), (3, "one")):
        ad, layers, io, maps, vis = _capture_layer_io(family, seed, key)
        for j in (0, 1, 2, len(layers) - 1):
            hidden, kw = io[j]
            ref = maps[j]                                             # (1, H, L, L), eager
            L = ref.shape[-1]
            rows = [0, L // 3, L // 2, L - 2, L - 1]
            am = kw.get("attention_mask")
            assert am is not None and am.dim() == 4 and am.dtype == torch.float32      # eager's additive mask
            with torch.no_grad():
                for mask in (am, am == 0, None):                      # eager float / sdpa bool / sdpa is_causal
                    got = ad._layer_query_attention_rows(layers[j], hidden, {**kw, "attention_mask": mask}, rows)
                    assert got.shape == (1, ref.shape[1], len(rows), L)
                    assert torch.allclose(got, ref[:, :, rows], atol=1e-7, rtol=1e-5), (got - ref[:, :, rows]).abs().max()
                    assert torch.all(got[0, :, 0, 1:] == 0)            # causal: the first token sees itself only


@pytest.mark.parametrize("family", ["q25", "q3", "ivl"])
@pytest.mark.parametrize("ratio", [0.25, 1 / 9, 0.5])
def test_official_fastv_selection_on_the_recomputed_row(family, ratio):
    """Official FastV (pkunlp-icler/FastV @d165972, modeling_llama.py lines 739-748), transcribed on the eager map of
    layer K-1 (single image): last_layer_attention_avg = torch.mean(last_layer_attention, dim=1)[0], its last row,
    the image slice, topk -- versus fastv_rows' selection on the row recomputed from layer K-1's input."""
    from eval.methods import get_method
    from eval.methods.base import CompressionContext
    from eval.models import pruning_utils as pu
    K = 2
    for seed in (0, 1, 2):
        ad, layers, io, maps, vis = _capture_layer_io(family, seed, "one")
        s, n = int(vis[0]), int(vis.numel())
        assert bool((vis == torch.arange(s, s + n)).all())
        comp = get_method("fastv_rows", ratio)
        last_layer_attention_avg = torch.mean(maps[K - 1], dim=1)[0]
        last_tok_image = last_layer_attention_avg[-1][s:s + n]
        official = sorted(last_tok_image.topk(comp.n_keep(n)).indices.tolist())
        hidden, kw = io[K - 1]
        with torch.no_grad():
            rows = ad._layer_query_attention_rows(layers[K - 1], hidden, {**kw, "attention_mask": None},
                                                  [hidden.shape[1] - 1])
        a = pu.last_text_to_visual_attention(rows, vis.tolist(), 0)
        assert torch.allclose(a, last_tok_image, atol=1e-7)
        ctx = CompressionContext(stage="llm_layer", ratio=ratio, sample=None, metas=[], attn_to_visual=a,
                                 image_spans=[(0, n)])
        assert comp.select(ctx) == official


# ---------------------------------------------------------------------------------------------- memory
class _LargestTensor(TorchDispatchMode):
    """Largest storage produced by any aten op while active (bytes, op)."""

    def __init__(self):
        super().__init__()
        self.nbytes, self.op = 0, None

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                b = t.untyped_storage().nbytes()
                if b > self.nbytes:
                    self.nbytes, self.op = b, str(func)
        return out


def _long_prompt(L=448, v0=8, side=20):
    """Text-only prompt with side^2 <image> placeholder ids (no vision tower: positions stay 1-D on 3 axes)."""
    ids = torch.randint(0, 300, (1, L), generator=torch.Generator().manual_seed(5))
    ids[0, v0:v0 + side * side] = IMG
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids)), [(1, side, side)]


def _memory_run(attn, method, L=448):
    from eval.methods import get_method
    model = _model("q25", attn)
    inputs, grids = _long_prompt(L)
    ad = _qwen_adapter("q25", model, inputs, grids)
    comp = get_method(method, 0.25, pos_policy="gather")
    calls, weights, gen = [], [], model.generate

    def spy(*a, **k):
        calls.append(dict(k))
        return gen(*a, **k)
    model.generate = spy
    hs = [lay.self_attn.register_forward_hook(lambda m, a, o: weights.append(o[1] is not None))
          for lay in ad._decoder_layers()]
    track = _LargestTensor()
    try:
        with track:
            out = ad._generate_layer_pruned(None, False, comp)
    finally:
        del model.generate
        for h in hs:
            h.remove()
    return out, calls[0], weights, track, model


def test_fastv_rows_materialises_no_attention_maps():
    L = 448
    rows_out, rows_call, rows_w, rows_t, model = _memory_run("sdpa", "fastv_rows", L)
    eager_out, eager_call, eager_w, eager_t, emodel = _memory_run("eager", "fastv", L)
    H = model.config.text_config.num_attention_heads
    one_head_map = L * L * 4                                       # one head's fp32 L x L map
    assert rows_call["output_attentions"] is False and eager_call["output_attentions"] is True
    assert model.config.text_config._attn_implementation == "sdpa"            # never switched to eager
    assert rows_w and not any(rows_w)                                          # no layer returned weights
    assert all(eager_w)
    assert rows_t.nbytes < one_head_map, (rows_t.nbytes, rows_t.op)
    assert eager_t.nbytes >= H * one_head_map, (eager_t.nbytes, eager_t.op)    # the eager path does build maps
    assert rows_out.kept_indices == eager_out.kept_indices and rows_out.text == eager_out.text
    STATS.append(dict(memory=True, L=L, H=H, rows_max_bytes=rows_t.nbytes, rows_op=rows_t.op,
                      eager_max_bytes=eager_t.nbytes, eager_op=eager_t.op))


# ---------------------------------------------------------------------------------------------- registry / flags
def test_registry_tags_and_flags():
    from eval.methods import get_method
    r, g = get_method("fastv_rows", 1 / 9), get_method("fastv_rows", 1 / 9, pos_policy="gather")
    assert (r.tag, g.tag) == ("fastv_rows", "fastv_rows_kpid")
    assert r.needs_attention is False and r.needs_prev_layer_query_rows and r.layer == 2 and r.stage == "llm_layer"
    f = get_method("fastv", 1 / 9)                                  # the eager method is unchanged
    assert f.tag == "fastv" and f.needs_attention is True and not getattr(f, "needs_prev_layer_query_rows", False)
    comp = get_method("fastv_rows+ivc10", 0.25)
    assert comp.needs_prev_layer_query_rows and comp.needs_attention is False


def test_internvl_attn_impl_is_opt_in():
    lm = _ivl_lm("eager")
    for want, expect in ((None, "eager"), ("eager", "eager"), ("sdpa", "sdpa")):
        lm.config._attn_implementation = "eager"                   # what the remote code sets without flash-attn
        ad, _ = _ivl_adapter(lm, IVL_LAYOUTS["1x1"], 0, attn_impl=want)
        ad._apply_llm_attn_impl()
        assert lm.config._attn_implementation == expect
        assert lm.model.layers[0].self_attn.config._attn_implementation == expect     # the config the layers read


def test_chain_slurm4_attention_flags():
    """chain_slurm4.sh: fastv_rows* without --attn-impl (model default), fastv* still eager, others untouched."""
    import re
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash")
    root = Path(__file__).resolve().parents[1]
    text = (root / "scripts" / "chain_slurm4.sh").read_text()
    block = re.search(r"^  case \$M in\n.*?^  esac$", text, re.S | re.M).group(0)
    got = {}
    for m in ("fastv", "fastv_rows", "fastv_rows+ivc10", "pdrop", "late2-fastv"):
        out = subprocess.run([bash, "-c", f'M="{m}"; X="--kpid on"\n{block}\necho "$X"'], capture_output=True, text=True)
        got[m] = out.stdout.strip()
    assert got == {"fastv": "--kpid on --attn-impl eager", "fastv_rows": "--kpid on", "fastv_rows+ivc10": "--kpid on",
                   "pdrop": "--kpid on", "late2-fastv": "--kpid on"}
    old = (root / "scripts" / "chain_slurm3.sh").read_text()
    assert 'case $M in fastv*) X="$X --attn-impl eager";; esac' in old          # the running script is unchanged


# ---------------------------------------------------------------------------------------------- report
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for fam, keys in (("q25", Q_LAYOUTS), ("q3", Q_LAYOUTS), ("ivl", IVL_LAYOUTS)):
        for key in keys:
            for pol in ("reindex", "gather"):
                for sd in SEEDS:
                    for rt in RATIOS:
                        _compare_case(fam, key, pol, sd, rt)
    test_fastv_rows_materialises_no_attention_maps()
    cases = [s for s in STATS if "family" in s]
    for fam in ("q25", "q3", "ivl"):
        rs = [s for s in cases if s["family"] == fam]
        print(f"{fam}: cases {len(rs)}  max|d| eager-rows {max(s['d_ab'] for s in rs):.3g}  sdpa-rows "
              f"{max(s['d_ac'] for s in rs):.3g}  kept equal {sum(s['kept_ab'] for s in rs)}/{len(rs)} (eager rows), "
              f"{sum(s['kept_ac'] for s in rs)}/{len(rs)} (sdpa rows)  text equal {sum(s['text_ab'] for s in rs)}/"
              f"{len(rs)}, {sum(s['text_ac'] for s in rs)}/{len(rs)}  n_vis {sorted({s['n_vis'] for s in rs})}")
    print([s for s in STATS if s.get("memory")])
