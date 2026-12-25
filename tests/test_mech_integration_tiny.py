"""End to end: the P9 "mech" and P10 "strip" sets of scripts/make_role_sets.py run through given-<set> /
late<k>-given-<set> on a tiny random Qwen2.5-VL (CPU, float32, sdpa, 28 decoder layers = the default --n-layers), and
the E7 sets of scripts/make_xarch_sets.py through given-<set> on the tiny Qwen3-VL / stub InternVL adapters of
tests/test_xarch_sets.py, so the set builders and the adapter hooks (eval/methods/given.py, eval/models/qwen25vl.py)
agree, in the family of the round-2 decisions D1-D5 (no e2_*_rnd, e3_noop, count-matched divfill, bf16 IVC ranks,
E7 count-matched placebos).

A synthetic preds tree (baseline rows with visual_grids; official gather rows of divprune / fastv at 1/9 and 1/18) over
four single-box samples whose token grids the tiny model reproduces (pixel grid 2 gh x 2 gw): 'a' 20 x 5 (k = 5,
TOPKEEP's fill = k), 'b' 12 x 6 with the box in rows 0-1 (k = 4, |G U R0| = B: no fill; every e2_img_rndgw key follows
every image query), 'z' 6 x 4 with the box over rows 0-1 (k = 0: every row-0 manipulation a no-op; over budget), 'c'
3 x 6 with the box over rows 1-2, cols 0-4 (k = 6 but only 2 non-row-0 non-GT tokens: only_gall_rndgw short by 4,
divfill's add short by 4).  main() --families frame dissect mech strip builds the sets and plans; every roles_p9 spec
(26 cells) and the divprune / fastv roles_p10 specs run through
eval.run.run_one (tag given-<set>_kpid / late2-given-<set>_kpid, file retain0.111111), and the rows are checked:
(1) every row is error-free; no e2_*_rnd cell; e1_top* / e2_* (not the rndgw placebos) / e3_* (e3_noop included) keep
    exactly only_gall_top's keep (the set file and the given-only_gall_top_kpid row of the same sample), e1_rndgwrev /
    e2_*_rndgw only_gall_rndgw's, e1_bottom* their own; given_ops / given_added are as specified for every set type
    (counts = k, block [queries, lo, hi, n_keys] from the geometry: e2_*_rndgw n_keys = min(k, N - |G U R0|), e3_noop
    [all, 0, L, 0]; absent where a line has no such field); line / _meta n_short, add_short, n_layers;
(2) E0: given_added follows the add rule on the run's own ViT attention / projector input / M-RoPE cos-sin (div =
    vispruner_select over C = all - keep - exclude; ivc = D4: the means rounded to bf16 apart from given.py (numpy,
    round to nearest even, = the torch cast), ranked descending with ties to the lower index, cos / sin picks
    alternating; the tree has an ivcgw sample whose pick the pre-D4 float32 ranks would change); an add takes min(n,
    |C|) and divfill's line add_short = n - |C| if positive; D1 final sizes: divfill = only_gall_rndgw (also when
    short), divfilltop = only_gall_top, both max(B, |G| + k) unless short (add_short > 0 exactly when rndgw is short);
    divgw / ivcgw = rndgw's G U fill + min(k, |C|); unless short all six (rndgw, top, divgw, ivcgw, divfill,
    divfilltop) keep max(B, |G| + k);
(3) slot level: pos_src slots carry the sources' original M-RoPE ids, copy_src slots the sources' original LLM-input
    embeddings, order fills the image span in the given order (embedding and ids together, text untouched), and each
    run's block entry names the key slots, the query rows of its class and its layers;
(4) k = 0 lines are no-ops: e1_toplast / e1_toppos* / e1_topcopy* / E0 reproduce given-only_gall_top exactly, e2_* /
    e3_* up to the explicit-mask kernel; e3_noop reproduces given-only_gall_top on every sample (allclose 1e-5, same
    text: the CPU kernel no-op of D3); where k > 0 every other manipulation changes the logits against its plain keep
    (a block beyond atol 1e-4; an order / pos_src / copy_src op, on the same kernel path as its plain keep, at all:
    'c''s one-row pos_src shift moves them by only ~5e-5), except an image-query block whose keys all follow every
    image query (causally invisible: unchanged); e3_k0 =
    deleting R0' before the LLM (given- of TOPKEEP minus R0', original ids);
(5) masks: a recorder on every decoder layer's self_attn sees, at the prefill and at every decode step, no explicit
    mask in an unhooked run (sdpa's is_causal path) and, in a block run, an explicit mask exactly on the entry's layers
    [lo, hi) that is the causal mask minus exactly (query rows of the class x key columns, causal pairs only; a decode
    step is a text query): e3_noop is hooked on all 28 layers at every step and masks nothing;
(6) strip: one line run as given- and as late2-given- (both official pipelines) keeps exactly the set's keep and
    records no given_ops;
(7) E7 (D5): make_xarch_sets on a synthetic tree (Qwen3-VL: three 4 x 6 samples = the tiny adapter's grid, 'qa' over
    budget, 'qb' with the box in row 0, 'qc' whose placebo pool outside row 0 and G is 3 < k = 6; InternVL: 'v21' 2 x 1
    tiles + thumbnail, N = 768; 'v12' 1 x 2 tiles + thumbnail, N = 768, where imgtop and tiletop differ and the
    interior row 0 of tile 2 is background, so a fill not barred from TOPROWS would take some (the variants' own fill
    does); the single tile 'v11') writes the sets and e7_xarch.plan;
    every lane spec runs through run_one on the tiny Qwen3-VL (gather = the original M-RoPE ids of the kept tokens) or
    the stub InternVL of its layout (the kept tokens' own LLM-input embeddings, gather = their sequence positions) and
    keeps exactly the set's keep.  The lanes are D5's cells in D5's order, and every placebo follows D5:
    only_gall_q3_rndgw = make_role_sets' only_gall_rndgw token for token; only_gall_ivl_<V>_rnd = G + k_V tokens outside
    TOPROWS (row 0 of every tile and of the thumbnail) and G (n_short when fewer) + fill to B outside TOPROWS, so it
    keeps no TOPROWS token outside G and exactly V's token count unless short (k, n_short, n_added, budget,
    over_budget, _meta placebo_of / n_short).
"""
import json
import math
import shlex
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from analysis import row_profile as rp                                # noqa: E402  (bf16 rounding, numpy)
from eval.methods import get_method                                   # noqa: E402
from eval.methods.given import GivenSet                               # noqa: E402
from eval.methods.vispruner import vispruner_select                   # noqa: E402
from eval.schema import Sample, load_samples                          # noqa: E402

MODEL = "qwen2.5-vl-7b"                  # make_role_sets --model: names the preds dir (grids come from visual_grids)
CELL, VIS0, IM_END, L = 28, 6, 299, 28   # L = tiny decoder depth = make_role_sets' default --n-layers
R9 = 0.1111111111                        # roles_p9 / roles_p10 / e7_xarch --ratios
TINY = "qwen2.5-vl-tiny"
GEOM = {"a": (20, 5, (8, 8, 1, 2)),      # bench_id: gh, gw, box cells (r1, r2, c1, c2)
        "b": (12, 6, (0, 1, 2, 3)),
        "z": (6, 4, (0, 1, 0, 3)),
        "c": (3, 6, (1, 2, 0, 4))}
OFFICIAL = ("divprune", "fastv")         # official gather rows: encoder-stage given- / late2-given- pipelines
QN = {"img": "image", "txt": "text"}
SPANS = {"all": (0, L), "lo": (0, L // 2), "hi": (L // 2, L), "rndgw": (0, L)}
NOOP_EXACT = ("e1_toplast", "e1_topposmid", "e1_topposlast", "e1_topcopylast", "e1_topcopymid",
              "only_gall_divgw", "only_gall_ivcgw", "only_gall_divfill", "only_gall_divfilltop")


def _geo(bid):
    gh, gw, (r1, r2, c1, c2) = GEOM[bid]
    N = gh * gw
    g = np.arange(N).reshape(gh, gw)
    G = sorted(g[r1:r2 + 1, c1:c2 + 1].reshape(-1).tolist())
    R0, LR = list(range(gw)), g[-1].tolist()
    R0p, LRp = [i for i in R0 if i not in G], [i for i in LR if i not in G]
    M = N - len(set(G) | set(R0))                       # non-row-0 non-GT tokens: rndgw's extras pool
    return dict(gh=gh, gw=gw, N=N, G=G, R0=R0, R0p=R0p, k=len(R0p), LR=LR, LRp=LRp, B=max(1, math.ceil(N / 9)),
                mid_r=gh // 2, grid=(1, gh, gw), M=M, n_x=min(len(R0p), M))


def _samples():
    out = []
    for bid, (gh, gw, (r1, r2, c1, c2)) in GEOM.items():
        box = [c1 * CELL + 3, r1 * CELL + 3, (c2 + 1) * CELL - 3, (r2 + 1) * CELL - 3]
        out.append(Sample(bench_id=bid, dataset="d", image_paths=[f"{bid}.png"], prompt="obj", answers=[box],
                          answer_image_idx=[0], widths=[gw * CELL], heights=[gh * CELL], n_targets=1))
    return out


def _tree(tmp, samples):
    """split + preds tree: baseline rows (right) and official gather rows of OFFICIAL at 1/9, 1/18 (random keep plus
    one row-0 and one last-row token).  -> (split path, preds root, {(m, r, bid): K})"""
    split = tmp / "split.jsonl"
    with open(split, "w", encoding="utf-8", newline="\n") as f:
        for s in samples:
            f.write(json.dumps(s.to_json()) + "\n")
    root = tmp / "preds"

    def write(tag, r, rows):
        d = root / MODEL / tag
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"retain{r:g}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
    grid = {s.bench_id: _geo(s.bench_id) for s in samples}
    write("none", 1.0, [dict(bench_id=s.bench_id, model=MODEL, method="none", retain=1.0, keep_position_ids=False,
                             raw_text="", boxes=s.answers, n_visual_tokens_full=grid[s.bench_id]["N"],
                             visual_grids=[list(grid[s.bench_id]["grid"])]) for s in samples])
    rng = np.random.default_rng(3)
    official = {}
    for m in OFFICIAL:
        for r in (1 / 9, 1 / 18):
            rows = []
            for s in samples:
                g = grid[s.bench_id]
                K = set(rng.choice(g["N"], size=math.ceil(g["N"] * r), replace=False).tolist())
                K = sorted(K | {1, g["N"] - 2})
                official[(m, round(r, 4), s.bench_id)] = K
                rows.append(dict(bench_id=s.bench_id, model=MODEL, method=f"{m}_kpid", retain=r, keep_position_ids=True,
                                 raw_text="", boxes=s.answers, kept_indices=K, n_visual_tokens_full=g["N"],
                                 visual_grids=[list(g["grid"])]))
            write(f"{m}_kpid", r, rows)
    return split, root, official


def _inputs(gh, gw, seed):
    g = torch.Generator().manual_seed(seed)
    N = gh * gw
    pre = torch.randint(0, 290, (VIS0 - 1,), generator=g).tolist()
    post = torch.randint(0, 290, (8,), generator=g).tolist()
    ids = pre + [312] + [310] * N + [313] + post + [IM_END] + [7, 8]
    return {"input_ids": torch.tensor([ids]), "pixel_values": torch.randn(4 * N, 3 * 2 * 14 * 14, generator=g),
            "image_grid_thw": torch.tensor([[1, 2 * gh, 2 * gw]]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}


def _mask_recorder(layers):
    """Forward pre-hooks on every decoder layer's self_attn (registered before any block hook, which edits the layer's
    kwargs, so they see the mask attention receives): one record per call (layer, first cache position, q, explicit
    mask?, causal pairs the mask removes, non-causal pairs it allows)."""
    rec = []
    for j, layer in enumerate(layers):
        def hook(module, args, kwargs, j=j):
            am, cp = kwargs.get("attention_mask"), kwargs["cache_position"].cpu()
            if am is None:
                rec.append((j, int(cp[0]), int(cp.numel()), False, 0, 0))
                return
            allowed = (am[0, 0] > torch.finfo(am.dtype).min / 2).cpu()
            q, lk = allowed.shape
            causal = torch.arange(lk)[None, :] <= cp[:, None]
            rec.append((j, int(cp[0]), q, True, int((causal & ~allowed).sum()), int((allowed & ~causal).sum())))
        layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True)
    return rec


def _tiny_adapter():
    """tests/test_given_tiny.py's tiny Qwen2.5-VL (seed 0) with L decoder layers and one prompt per sample grid."""
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from eval.models.qwen25vl import Qwen25VL
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=L, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=320, max_position_embeddings=512, rope_theta=10000.0,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           fullatt_block_indexes=[0]),
        vocab_size=320, image_token_id=310, video_token_id=311, vision_start_token_id=312, vision_end_token_id=313)
    cfg._attn_implementation = "sdpa"
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    ad = Qwen25VL.__new__(Qwen25VL)
    ad.model, ad.image_token_id, ad.merge, ad.patch, ad.im_end_id = model, 310, 2, 14, IM_END
    ad.max_new_tokens, ad.name = 3, TINY

    class _Proc:
        @staticmethod
        def batch_decode(seqs, skip_special_tokens=True):
            return [" ".join(str(int(t)) for t in seqs[0])]
    ad.processor = _Proc()
    inputs = {bid: _inputs(gh, gw, seed=i) for i, (bid, (gh, gw, _)) in enumerate(GEOM.items())}
    ad._prepare = lambda sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None: (
        inputs[sample.bench_id], [], [_geo(sample.bench_id)["grid"]])
    logits = []
    model.lm_head.register_forward_hook(lambda m, a, out: logits.append(out[:, -1].detach().clone()))
    masks = _mask_recorder(ad._decoder_layers())
    return ad, inputs, logits, masks


def _plan_lanes(path):
    raw = path.read_bytes()
    assert b"\r" not in raw
    return [shlex.split(l) for l in raw.decode().splitlines() if l.strip() and not l.startswith("#")]


def _plan_specs(path):
    return [x for w in _plan_lanes(path) for x in w[7:]]


def _load(path):
    lines = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return {r["bench_id"]: r for r in lines if "_meta" not in r}


def _meta(path):
    with open(path, encoding="utf-8") as f:
        return json.loads(f.readline())["_meta"]


def _run_specs(run, ad, samples, specs, out_root):
    """every spec through run.run_one exactly as its plan states it (--ratios 0.1111111111 --kpid on: gather)."""
    rows, paths = {}, {}
    for spec in specs:
        method, args = spec.split(":", 1)
        args = args.split()
        ratio = float(args[args.index("--ratios") + 1])
        assert ratio == R9 and args[args.index("--kpid") + 1] == "on" and len(args) == 4, spec
        paths[method] = run.run_one(ad, samples, method, ratio, "gather", 0, out_root, log_every=10 ** 9)
        rows[method] = _load(paths[method])
    return rows, paths


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from eval import run
    from scripts import make_role_sets as mrs
    tmp = tmp_path_factory.mktemp("mech_integration")
    samples = _samples()
    split, root, official = _tree(tmp, samples)
    sets, plans = tmp / "sets", tmp / "plans"
    assert mrs.main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--sets-out", str(sets),
                     "--splits-out", str(tmp / "sub"), "--plans-out", str(plans),
                     "--families", "frame", "dissect", "mech", "strip"]) == 0
    S = {s.bench_id: s for s in load_samples(str(split))}
    top, rndgw = _load(sets / "only_gall_top.jsonl"), _load(sets / "only_gall_rndgw.jsonl")
    # reference set: TOPKEEP minus R0' (deleting R0' before the LLM, original ids under gather)
    with open(sets / "integ_top_nor0.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": {"set": "integ_top_nor0"}}) + "\n")
        for b in GEOM:
            keep = [i for i in top[b]["keep"] if i not in _geo(b)["R0p"]]
            f.write(json.dumps(dict(bench_id=b, keep=keep, n_full=_geo(b)["N"])) + "\n")
    mp = pytest.MonkeyPatch()
    mp.setenv("GRIP_SETS", str(sets))
    ext = {}
    orig_ext = GivenSet._apply_ext

    def spy_ext(self, ctx, r, keep, start, n):
        out = orig_ext(self, ctx, r, keep, start, n)
        ext[(self.setname, ctx.sample.bench_id)] = dict(ctx.extra)
        return out
    mp.setattr(GivenSet, "_apply_ext", spy_ext)
    ad, inputs, logits, masks = _tiny_adapter()
    runs = {}
    orig_gen = ad.generate_compressed

    def spy_gen(sample, multi_box, compressor):                 # Qwen25VL.predict -> self.generate_compressed
        logits.clear()
        masks.clear()
        out = orig_gen(sample, multi_box, compressor)
        runs[(compressor.tag, sample.bench_id)] = dict(out=out, logits=[t.clone() for t in logits],
                                                       stage=compressor.stage, block=ad._last_block,
                                                       order=ad._last_order, masks=list(masks))
        return out
    ad.generate_compressed = spy_gen
    p9, p10 = _plan_specs(plans / "roles_p9.plan"), _plan_specs(plans / "roles_p10.plan")
    strip = [x for x in p10 if any(x.split(":")[0].endswith(f"_{m}_1_9") for m in OFFICIAL)]
    extra = [f"{m}:--ratios 0.1111111111 --kpid on" for m in (
        "given-only_gall_top", "given-only_gall_rndgw", "given-integ_top_nor0", "late2-given-strip_top_divprune_1_9",
        "given-strip_top_fastv_1_9")]
    out_root = tmp / "out"
    try:
        rows, paths = _run_specs(run, ad, list(S.values()), p9 + strip + extra, out_root)
        yield dict(mrs=mrs, sets=sets, S=S, top=top, rndgw=rndgw, official=official, ad=ad, inputs=inputs, ext=ext,
                   runs=runs, rows=rows, paths=paths, p9=p9, strip=strip, out_root=out_root, logits=logits)
    finally:
        mp.undo()


def _row(w, method, b):
    r = w["rows"][method][b]
    assert r["error"] is None, (method, b, r["error"])
    return r


def _line(w, name, b):
    return _load(w["sets"] / f"{name}.jsonl")[b]


def _want_ops(name, g):
    """given_ops of a mech line from the geometry alone (None: no adapter op on the line)."""
    k = g["k"]
    if name.startswith("only_gall_") or name == "e1_bottom":
        return None
    z = dict(n_pos_src=0, n_copy_src=0, order=False, block=[])
    if name in ("e1_topposmid", "e1_topposlast"):
        z["n_pos_src"] = k
    elif name in ("e1_topcopylast", "e1_topcopymid"):
        z["n_copy_src"] = k
    elif name in ("e1_toplast", "e1_toprev", "e1_rndgwrev", "e1_bottomfirst"):
        z["order"] = True
    elif name == "e3_noop":
        z["block"] = [["all", 0, L, 0]]
    elif name.startswith("e2_"):
        _, q, s = name.split("_")
        z["block"] = [[QN[q], *SPANS[s], g["n_x"] if s == "rndgw" else k]]
    elif name.startswith("e3_k"):
        z["block"] = [["all", int(name[4:]), L, k]]
    else:
        raise AssertionError(name)
    return z


# ----------------------------------------------------------------------------- (1) every cell runs and records

def test_every_mech_cell_runs_with_the_specified_keep_and_record(world):
    w, mrs = world, world["mrs"]
    names = [x.split(":")[0][len("given-"):] for x in w["p9"]]
    assert sorted(names) == sorted(mrs.MECH) and len(names) == len(set(names)) == 26
    assert "e3_noop" in names and not {"e2_img_rnd", "e2_txt_rnd"} & set(names)
    assert [n for n in names if n.startswith("e2_") and n.endswith("_rndgw")] != []
    for name in names:
        method = f"given-{name}"
        assert w["paths"][method] == w["out_root"] / TINY / f"{method}_kpid" / "retain0.111111.jsonl"
        assert set(w["rows"][method]) == set(GEOM)
        meta = _meta(w["sets"] / f"{name}.jsonl")
        assert meta["family"] == "mech" and meta["n"] == len(GEOM)
        assert ("n_layers" in meta) == name.startswith(("e2_", "e3_")) and meta.get("n_layers", L) == L
        assert ("n_short" in meta) == name.endswith("_rndgw") and ("add_short" in meta) == (name == "only_gall_divfill")
        for b in GEOM:
            g, r, line = _geo(b), _row(w, method, b), _line(w, name, b)
            T, RW = w["top"][b]["keep"], w["rndgw"][b]["keep"]
            assert (line["k"], line["gh"], line["gw"]) == (g["k"], g["gh"], g["gw"]), (name, b)
            assert r["method"] == f"{method}_kpid" and r["keep_position_ids"] is True
            assert r["n_visual_tokens_full"] == g["N"] and r["visual_grids"] == [list(g["grid"])]
            run = w["runs"][(f"{method}_kpid", b)]
            assert run["stage"] == "encoder" and run["out"].kept_indices == r["kept_indices"]
            want = _want_ops(name, g)
            assert r.get("given_ops") == want, (name, b, r.get("given_ops"))
            assert ("given_ops" in r) == (want is not None)
            assert line.get("n_short") == (g["k"] - g["n_x"] if name.endswith("_rndgw") else None), (name, b)
            if name.startswith(("e1_top", "e2_", "e3_")) and not name.endswith("_rndgw"):
                assert r["kept_indices"] == T == line["keep"] == _row(w, "given-only_gall_top", b)["kept_indices"]
            elif name in ("e1_rndgwrev", "e2_img_rndgw", "e2_txt_rndgw"):
                assert r["kept_indices"] == RW == _row(w, "given-only_gall_rndgw", b)["kept_indices"]
            elif name.startswith("e1_bottom"):
                K = set(r["kept_indices"])
                assert r["kept_indices"] == line["keep"] == _line(w, "e1_bottom", b)["keep"]
                assert set(g["G"]) | set(g["LR"]) <= K and len(K) == max(g["B"], len(set(g["G"]) | set(g["LR"])))
            if name.startswith("only_gall_"):
                assert isinstance(r["given_added"], list)
                assert r["kept_indices"] == sorted(line["keep"] + r["given_added"])
            else:
                assert "given_added" not in r
            if "order" in line:
                assert run["order"] == line["order"] and sorted(line["order"]) == r["kept_indices"]
            else:
                assert run["order"] is None
            assert (run["block"] is not None) == ("block" in line)
        if name.endswith("_rndgw"):
            assert meta["n_short"] == sum(_geo(b)["n_x"] < _geo(b)["k"] for b in GEOM) == 1         # 'c'
    for b in GEOM:                                              # TOPKEEP = G U R0 + fill to B (frame family)
        g, T = _geo(b), set(w["top"][b]["keep"])
        assert set(g["G"]) | set(g["R0"]) <= T and len(T) == max(g["B"], len(set(g["G"]) | set(g["R0"])))
        RW = set(w["rndgw"][b]["keep"])                         # RNDGWKEEP = G + min(k, M) extras + fill, no row 0
        assert set(g["G"]) <= RW and not (RW - set(g["G"])) & set(g["R0"])
        assert len(RW) == len(g["G"]) + min(max(g["B"] - len(g["G"]), g["k"]), g["M"])
    assert [_geo(b)["k"] for b in GEOM] == [5, 4, 0, 6] and len(w["top"]["a"]["keep"]) == 12
    assert (_geo("c")["n_x"], len(w["rndgw"]["c"]["keep"]), len(w["top"]["c"]["keep"])) == (2, 12, 16)


# ----------------------------------------------------------------------------- (2) E0 add rules and 2 x 2 sizes

def _bf16(a):
    """D4 precision apart from given.py: float32 mean rounded to bfloat16 with numpy (round to nearest even)."""
    return rp.to_bf16(np.asarray(a, dtype=np.float32)).astype(np.float64)


def _ivc_reference(cos, sin, cand, n, score=_bf16):
    """score(mean) descending (D4: bf16), ties by the lower index; the best not-yet-taken of the cos ranking, then of
    the sin ranking, alternately, until min(n, |cand|) are taken."""
    by = [sorted(cand, key=lambda i: (-float(a[i]), i)) for a in (score(cos), score(sin))]
    out = []
    while len(out) < min(n, len(cand)):
        for rank in by:
            if len(out) < min(n, len(cand)):
                out.append(next(i for i in rank if i not in out))
    return sorted(out)


def test_e0_add_rules_follow_the_run_inputs(world):
    w = world
    f32_differs = []                                            # samples where the pre-D4 float32 ranks pick otherwise
    for b in GEOM:
        g = _geo(b)
        RW = w["rndgw"][b]["keep"]
        G, GR = set(g["G"]), set(g["G"]) | set(g["R0"])
        for name in w["mrs"].MECH_E0:
            line, r = _line(w, name, b), _row(w, f"given-{name}", b)
            add = line["add"]
            assert w["runs"][(f"given-{name}_kpid", b)]["block"] is None
            want_n = {"only_gall_divgw": g["k"], "only_gall_ivcgw": g["k"],
                      "only_gall_divfill": max(g["B"], len(G) + g["k"]) - len(G),           # D1: sized as rndgw
                      "only_gall_divfilltop": max(0, g["B"] - len(GR))}[name]
            assert add["n"] == want_n and add["rule"] == ("ivc" if "ivc" in name else "div")
            assert add["exclude"] == ([] if name.endswith("gw") else g["R0"])
            cand = [i for i in range(g["N"]) if i not in set(line["keep"]) | set(add["exclude"])]
            assert line.get("add_short") == (max(0, add["n"] - len(cand)) if name == "only_gall_divfill" else None)
            x = w["ext"][(name, b)]
            if add["rule"] == "ivc":
                for a in (x["ivc_cos"], x["ivc_sin"]):          # numpy rounding == the torch cast of D4
                    t = torch.tensor(np.asarray(a, dtype=np.float32)).to(torch.bfloat16).double().numpy()
                    assert np.array_equal(_bf16(a), t)
                want = _ivc_reference(x["ivc_cos"], x["ivc_sin"], cand, add["n"])
                f32 = _ivc_reference(x["ivc_cos"], x["ivc_sin"], cand, add["n"],
                                     score=lambda a: np.asarray(a, dtype=np.float32).astype(np.float64))
                if f32 != want:
                    f32_differs.append(b)
            elif add["n"] >= len(cand):
                want = cand
            elif add["n"] == 0:
                want = []
            else:
                ct = torch.as_tensor(cand)
                want = sorted(cand[i] for i in vispruner_select(x["vit_attn_received"][ct], x["vit_features"][ct],
                                                               add["n"], 0.0))
            assert r["given_added"] == want and len(want) == min(add["n"], len(cand)), (name, b)
            K = set(r["kept_indices"])
            assert K == set(line["keep"]) | set(want) and not set(want) & set(add["exclude"])
            assert G <= K
            if name == "only_gall_divfilltop":
                assert GR <= K
            if name == "only_gall_divfill":
                assert not (K - G) & set(g["R0"])
            if name.endswith("gw"):                             # rndgw's G U fill, k extras chosen by the rule
                assert set(line["keep"]) <= set(RW) and len(set(RW) - set(line["keep"])) == g["n_x"]
                assert len(K) == len(line["keep"]) + min(g["k"], len(cand))
                assert (len(K) == len(RW)) == (g["n_x"] == g["k"])
        # D1: the count-matched 2 x 2 {rndgw, top, divfill, divfilltop}
        size = {n: len(_row(w, f"given-{n}", b)["kept_indices"]) for n in w["mrs"].MECH_E0}
        short = _line(w, "only_gall_divfill", b)["add_short"]
        assert size["only_gall_divfill"] == len(RW) == len(G) + min(max(g["B"] - len(G), g["k"]), g["M"])
        assert size["only_gall_divfilltop"] == len(w["top"][b]["keep"]) == max(g["B"], len(GR)) == max(g["B"], len(G) + g["k"])
        assert (short > 0) == (g["n_x"] < g["k"]) == (size["only_gall_divfill"] < max(g["B"], len(G) + g["k"]))
        if short:
            assert size["only_gall_divfill"] == max(g["B"], len(G) + g["k"]) - short
        else:                                                   # the 2 x 2 keeps one count: max(B, |G| + k)
            assert set(size.values()) | {len(RW), len(w["top"][b]["keep"])} == {max(g["B"], len(G) + g["k"])}, b
        if b == "a":
            assert all(v == g["B"] == 12 for v in size.values())
    assert _line(w, "only_gall_divfill", "c")["add_short"] == 4 and len(w["rndgw"]["c"]["keep"]) == 12
    assert _meta(w["sets"] / "only_gall_divfill.jsonl")["add_short"] == 1                     # 'c'
    assert w["ext"][("only_gall_divgw", "a")]["vit_features"].shape[0] == _geo("a")["N"]
    assert f32_differs, "the tree no longer tells the D4 bf16 ranks from the float32 ranks"


# ----------------------------------------------------------------------------- (3) slot level

def test_slots_carry_the_specified_ids_embeddings_order_and_masks(world):
    w, ad = world, world["ad"]
    for b in ("a", "b", "c"):
        g, inputs, s = _geo(b), w["inputs"][b], w["S"][b]
        with torch.inference_mode():
            full, _, vidx, P = ad._prefill_embeds(inputs)

        def prune(name):
            with torch.inference_mode():
                comp = get_method(f"given-{name}", R9, pos_policy="gather")
                return ad._encoder_prune(s, inputs, [], [g["grid"]], comp, block_ok=True)
        assert torch.equal(vidx, torch.arange(VIS0, VIS0 + g["N"]))
        e0, p0, T, _ = prune("only_gall_top")
        slot = {v: VIS0 + k for k, v in enumerate(T)}
        assert T == w["top"][b]["keep"]
        for name in ("e1_topposmid", "e1_topposlast", "e1_topcopylast", "e1_topcopymid"):
            line = _line(w, name, b)
            src_row = g["mid_r"] if name.endswith("mid") else g["gh"] - 1
            pairs = line.get("pos_src", line.get("copy_src"))
            assert pairs == [[c, src_row * g["gw"] + c] for c in g["R0p"]]
            e, p, keep, _ = prune(name)
            assert keep == T
            want_e, want_p = e0.clone(), p0.clone()
            for i, j in pairs:
                if "pos" in name:
                    want_p[:, :, slot[i]] = P[:, :, VIS0 + j]
                else:
                    want_e[0, slot[i]] = full[0, VIS0 + j]
            assert torch.equal(e, want_e) and torch.equal(p, want_p) and not (torch.equal(e, e0) and torch.equal(p, p0))
        for name, plain in (("e1_toplast", "only_gall_top"), ("e1_toprev", "only_gall_top"),
                            ("e1_rndgwrev", "only_gall_rndgw"), ("e1_bottomfirst", "e1_bottom")):
            order = _line(w, name, b)["order"]
            e, p, keep, _ = prune(name)
            eb, pb, kb, _ = prune(plain)
            assert keep == kb == sorted(order)
            if name == "e1_toplast":
                assert order == [i for i in T if i not in g["R0p"]] + g["R0p"]
            if name == "e1_bottomfirst":
                assert order[:len(g["LRp"])] == g["LRp"]
            for k, v in enumerate(order):
                assert torch.equal(e[0, VIS0 + k], full[0, VIS0 + v])
                assert torch.equal(p[:, :, VIS0 + k], P[:, :, VIS0 + v])
            other = [i for i in range(e.shape[1]) if not VIS0 <= i < VIS0 + len(keep)]
            assert torch.equal(e[0, other], eb[0, other]) and torch.equal(p[:, :, other], pb[:, :, other])
        # block: each run's entry (the masks generate() installed) from the line's keys / class / layers
        for name in w["mrs"].MECH_E2 + w["mrs"].MECH_E3:
            line = _line(w, name, b)
            (blk,) = line["block"]
            run = w["runs"][(f"given-{name}_kpid", b)]
            keep = run["out"].kept_indices
            sl = {v: VIS0 + k for k, v in enumerate(keep)}
            (ent,) = run["block"]
            Lp = VIS0 + len(keep) + 1 + 8 + 1 + 2
            vis, keys = set(range(VIS0, VIS0 + len(keep))), {sl[v] for v in blk["keys"]}
            rows = {"image": vis - keys, "text": set(range(Lp)) - vis, "all": set(range(Lp)) - keys}[blk["queries"]]
            assert ent["cols"].tolist() == [sl[v] for v in blk["keys"]]
            assert (ent["lo"], ent["hi"]) == tuple(blk["layers"])
            assert set(torch.nonzero(ent["rows"]).squeeze(-1).tolist()) == rows and ent["rows"].shape == (Lp,)
            assert ent["text"] == (blk["queries"] != "image")
            if name == "e3_noop":
                assert blk == {"keys": [], "queries": "all", "layers": [0, L]} and rows == set(range(Lp))
            elif name.endswith("_rndgw"):                       # rndgw's extras: outside row 0 and G, kept
                assert set(blk["keys"]) == set(w["rndgw"][b]["keep"]) - set(g["G"]) - set(
                    _load(w["sets"] / "only_gall_divgw.jsonl")[b]["keep"]) and len(blk["keys"]) == g["n_x"]
            else:
                assert blk["keys"] == g["R0p"]


# ----------------------------------------------------------------------------- (4) no-ops and deletion

def _logits(w, method, b):
    run = w["runs"][(f"{method}_kpid", b)]
    return run["out"].text, run["logits"]


def test_k0_lines_are_noops_and_k_lines_are_not(world):
    w = world
    ref = _logits(w, "given-only_gall_top", "z")
    assert len(ref[1]) == w["ad"].max_new_tokens and _geo("z")["k"] == 0
    for name in w["mrs"].MECH:
        text, lg = _logits(w, f"given-{name}", "z")
        if name in NOOP_EXACT:
            assert text == ref[0] and all(torch.equal(x, y) for x, y in zip(lg, ref[1])), name
        elif name.startswith(("e2_", "e3_")):                   # hooked, nothing masked: the kernel placebo
            assert _line(w, name, "z")["block"][0]["keys"] == [] and text == ref[0], name
            assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(lg, ref[1])), name
    assert _line(w, "e1_toplast", "z")["order"] == w["top"]["z"]["keep"]
    for b in GEOM:                                              # D3: e3_noop = given-only_gall_top on every sample
        (tn, ln), (tt, lt) = _logits(w, "given-e3_noop", b), _logits(w, "given-only_gall_top", b)
        assert tn == tt and len(ln) == len(lt) > 0 and all(torch.allclose(x, y, atol=1e-5) for x, y in zip(ln, lt)), b
    for b in ("a", "b", "c"):                                   # k > 0: each manipulation vs its own plain keep
        for name in w["mrs"].MECH:
            if name in w["mrs"].MECH_E0 or name in ("e1_bottom", "e3_noop"):
                continue
            plain = ("only_gall_rndgw" if name.endswith("_rndgw") or name == "e1_rndgwrev" else
                     "e1_bottom" if name == "e1_bottomfirst" else "only_gall_top")
            ref_b, got = _logits(w, f"given-{plain}", b)[1][0], _logits(w, f"given-{name}", b)[1][0]
            line = _line(w, name, b)
            if "block" in line and line["block"][0]["queries"] == "image":
                K = line["block"][0]["keys"]                     # raster slots: a key reaches an image query only
                Q = sorted(set(line["keep"]) - set(K))           # if it precedes one (causal attention)
                if not K or min(K) > Q[-1]:
                    assert torch.allclose(got, ref_b, atol=1e-5), (name, b)
                    continue
            if "block" in line:                                 # hooked vs unhooked: beyond the kernel noise
                assert not torch.allclose(got, ref_b, atol=1e-4), (name, b)
            else:                                               # one kernel path: an exact no-op is bit-identical
                assert not torch.equal(got, ref_b), (name, b)
        # e3_k0 (R0' blocked for every query class on every layer) == R0' deleted before the LLM, ids kept
        t0, l0 = _logits(w, "given-e3_k0", b)
        td, ld = _logits(w, "given-integ_top_nor0", b)
        assert t0 == td and len(l0) == len(ld) and all(torch.allclose(x, y, atol=1e-5) for x, y in zip(l0, ld)), b
        assert not torch.allclose(_logits(w, "given-e3_k16", b)[1][0], ld[0], atol=1e-4)
    K, Q = _line(w, "e2_img_rndgw", "b")["block"][0]["keys"], set(_line(w, "e2_img_rndgw", "b")["keep"])
    assert K and min(K) > max(Q - set(K))                       # 'b': the causally invisible placebo case is exercised


# ----------------------------------------------------------------------------- (5) masks per layer and step

def test_block_masks_sit_exactly_on_their_layers(world):
    w = world
    unhooked = ["only_gall_top", "only_gall_rndgw", "integ_top_nor0"] + [n for n in w["mrs"].MECH if n.startswith(
        ("only_gall_", "e1_"))]
    for b in GEOM:
        for name in unhooked:                                   # sdpa is_causal path: no explicit mask anywhere
            run = w["runs"][(f"given-{name}_kpid", b)]
            calls = run["masks"]
            assert len(calls) == L * len(run["logits"]) and not any(c[3] for c in calls), (name, b)
        for name in w["mrs"].MECH_E2 + w["mrs"].MECH_E3:
            run = w["runs"][(f"given-{name}_kpid", b)]
            (ent,) = run["block"]
            cols, rows = ent["cols"].tolist(), torch.nonzero(ent["rows"]).squeeze(-1).tolist()
            Lp, calls, n_steps = ent["rows"].shape[0], run["masks"], len(run["logits"])
            assert len(calls) == L * n_steps and n_steps == w["ad"].max_new_tokens
            assert sorted({c[1] for c in calls}) == [0] + list(range(Lp, Lp + n_steps - 1))
            prefill = sum(1 for r in rows for c in cols if c <= r)
            for j, p0, q, explicit, n_blk, n_acausal in calls:
                assert q == (Lp if p0 == 0 else 1) and n_acausal == 0, (name, b, j, p0)
                assert explicit == (ent["lo"] <= j < ent["hi"]), (name, b, j, p0)
                want = 0 if not explicit else prefill if p0 == 0 else len(cols) if ent["text"] else 0
                assert n_blk == want, (name, b, j, p0, n_blk, want)
            if cols and name != "e3_noop" and (ent["text"] or prefill):
                assert any(c[4] for c in calls), (name, b)
        noop = w["runs"][("given-e3_noop_kpid", b)]["masks"]        # D3: hooked on all 28 layers, nothing masked
        assert sorted(c[0] for c in noop if c[3]) == sorted(list(range(L)) * w["ad"].max_new_tokens)
        assert not any(c[4] or c[5] for c in noop)


# ----------------------------------------------------------------------------- (6) strip through given- / late2-given-

def test_strip_lines_run_in_both_pipelines(world):
    w, mrs = world, world["mrs"]
    want = sorted(f"{mrs.PIPE[m]}given-strip_{a}_{m}_1_9:--ratios 0.1111111111 --kpid on"
                  for m in OFFICIAL for a in mrs.STRIP)
    assert sorted(w["strip"]) == want and mrs.PIPE["fastv"] == "late2-" and mrs.PIPE["divprune"] == ""
    methods = [x.split(":")[0] for x in w["strip"]]
    methods += ["late2-given-strip_top_divprune_1_9", "given-strip_top_fastv_1_9"]       # the other pipeline
    for method in methods:
        name = method.split("given-", 1)[1]
        m = name.split("_")[2]
        assert w["paths"][method] == w["out_root"] / TINY / f"{method}_kpid" / "retain0.111111.jsonl"
        assert set(w["rows"][method]) == set(GEOM)
        for b in GEOM:
            g, line, r = _geo(b), _line(w, name, b), _row(w, method, b)
            K = set(w["official"][(m, round(1 / 9, 4), b)])
            run = w["runs"][(f"{method}_kpid", b)]
            assert run["stage"] == ("llm_layer" if method.startswith("late2-") else "encoder")
            assert r["kept_indices"] == line["keep"] and "given_ops" not in r and "given_added" not in r
            assert len(set(line["keep"]) ^ K) == line["n_removed"] + line["n_added"]
            if "_top_" in name:
                assert K & set(g["R0"]) and not set(line["keep"]) & set(g["R0"])
                assert line["n_removed"] == len(K & set(g["R0"]))
    late, enc = _row(w, "late2-given-strip_top_divprune_1_9", "a"), _row(w, "given-strip_top_divprune_1_9", "a")
    assert late["kept_indices"] == enc["kept_indices"]


# ----------------------------------------------------------------------------- (7) E7 sets on Qwen3-VL / InternVL

Q3, IVL = "qwen3-vl-8b", "internvl3.5-8b"
E7_CELLS = {Q3: ["only_gall_q3", "only_gall_q3_top", "only_gall_q3_rndgw"],                       # D5, plan order
            IVL: ["only_gall_ivl", "only_gall_ivl_imgtop", "only_gall_ivl_imgtop_rnd", "only_gall_ivl_thumbtop",
                  "only_gall_ivl_thumbtop_rnd", "only_gall_ivl_tiletop", "only_gall_ivl_tiletop_rnd"]}
E7_KIND = {"only_gall_q3": None, "only_gall_q3_top": "top", "only_gall_ivl": None, "only_gall_ivl_imgtop": "imgtop",
           "only_gall_ivl_thumbtop": "thumbtop", "only_gall_ivl_tiletop": "tiletop"}
E7_PLACEBO = {"only_gall_q3_rndgw": "only_gall_q3_top", "only_gall_ivl_imgtop_rnd": "only_gall_ivl_imgtop",
              "only_gall_ivl_thumbtop_rnd": "only_gall_ivl_thumbtop", "only_gall_ivl_tiletop_rnd": "only_gall_ivl_tiletop"}
Q3_BOX = {"qa": [98.0, 66.0, 126.0, 94.0],      # cell (2, 3): G = 1, k = 6, |G| + k = 7 > B = 3 (over budget)
          "qb": [34.0, 2.0, 94.0, 60.0],        # rows 0-1, cols 1-2: the box takes part of row 0
          "qc": [2.0, 34.0, 158.0, 126.0]}      # rows 1-3, cols 0-4: 3 tokens outside row 0 and G < k = 6
IVL_S = {"v21": ((2, 1, True), 896, 448, [560.0, 112.0, 672.0, 224.0]),     # N = 768, G in a tile and the thumbnail
         "v12": ((1, 2, True), 448, 896, [200.0, 600.0, 240.0, 640.0]),     # N = 768: imgtop != tiletop, and tile 2's
         "v11": ((1, 1, False), 300, 300, [140.0, 140.0, 160.0, 160.0])}     # row 0 is interior (bg: a fill tier)


def _ivl_geo(s, layout):
    from analysis.token_roles import ROLES, role_map_tiled
    tc, tr, th = layout
    Rf, part = role_map_tiled(s, tc, tr, th)
    N = len(Rf)
    G = set(np.flatnonzero(np.isin(Rf, [ROLES["g_edge"], ROLES["g_core"]])).tolist())
    T = {blk * 256 + c for blk in range(N // 256) for c in range(16)}             # TOPROWS: every block's row 0
    return dict(N=N, G=G, T=T, part=part, Rf=Rf, B=math.ceil(N / 9))


def _ivl_extras(layout, kind):
    from analysis.token_roles import mosaic_seq_index
    tc, tr, th = layout
    n_t = tc * tr
    if kind is None:
        return set()
    if kind == "thumbtop":
        return {n_t * 256 + c for c in range(16)} if th else set(range(16))
    if kind == "tiletop":
        return {t * 256 + c for t in range(n_t) for c in range(16)}
    return set(mosaic_seq_index(tc, tr)[0].tolist())                                 # imgtop: mosaic row 0


@pytest.fixture(scope="module")
def e7(tmp_path_factory):
    import test_xarch_sets as tx
    from analysis.token_roles import n_tiled_tokens
    from eval import run
    from eval.models import pruning_utils as pu
    from scripts import make_role_sets as mrs
    from scripts import make_xarch_sets as xs
    pytest.importorskip("transformers.models.qwen3_vl")
    pytest.importorskip("transformers.models.qwen3")
    tmp = tmp_path_factory.mktemp("e7_integration")
    q3s = [tx._sample(b, 192, 128, box) for b, box in Q3_BOX.items()]              # 4 x 6 grid of 32-px cells
    ivs = {b: tx._sample(b, W, H, box) for b, (lay, W, H, box) in IVL_S.items()}
    split, root, sets, plans = tmp / "split.jsonl", tmp / "preds", tmp / "sets", tmp / "plans"
    tx._write(split, [s.to_json() for s in q3s + list(ivs.values())])
    tx._write(root / Q3 / "none" / "retain1.jsonl", [tx._base(Q3, s.bench_id, tx.Q3_NVIS, tx.Q3_GRID) for s in q3s])
    tx._write(root / IVL / "none" / "retain1.jsonl", [tx._base(IVL, b, n_tiled_tokens(*IVL_S[b][0])) for b in ivs])
    assert xs.main(["--preds", str(root), "--split", str(split), "--sets-out", str(sets),
                    "--plans-out", str(plans)]) == 0
    lanes = {w[3]: w for w in _plan_lanes(plans / "e7_xarch.plan")}
    assert sorted(lanes) == sorted(xs.MODELS)
    mp = pytest.MonkeyPatch()
    mp.setenv("GRIP_SETS", str(sets))
    runs, rows, paths, out_root = {}, {}, {}, tmp / "out"
    try:
        # Qwen3-VL lane on the tiny Qwen3-VL: one 4 x 6 input for every sample
        ad, inputs, rec = tx._q3_adapter()
        with torch.inference_mode():
            full_pos = ad.model.model.get_rope_index(inputs["input_ids"], inputs["image_grid_thw"], None,
                                                     inputs["attention_mask"])[0]
        orig = ad.generate_compressed

        def spy_q3(sample, multi_box, comp, orig=orig, rec=rec):
            rec["logits"].clear(); rec["lm"].clear()
            out = orig(sample, multi_box, comp)
            runs[(Q3, comp.tag, sample.bench_id)] = dict(out=out, lm=list(rec["lm"]))
            return out
        ad.generate_compressed = spy_q3
        r, p = _run_specs(run, ad, q3s, lanes[Q3][8:], out_root)
        rows[Q3], paths[Q3] = r, p
        q3 = dict(ad=ad, L=inputs["input_ids"].shape[1], vis=list(range(tx.Q3_VIS0, tx.Q3_VIS0 + tx.Q3_NVIS)),
                  full_pos=full_pos)
        # InternVL lane on the stub InternVL, one adapter per tile layout
        ivl = {}
        for b, (lay, _, _, _) in IVL_S.items():
            ad, stub, pv, rec = tx._ivl_adapter(lay)
            ad.name = f"internvl-tiny-{b}"
            ids = stub.ids(lay[0] * lay[1] + int(lay[2]))
            vis = [i for i, t in enumerate(ids) if t == tx.IMG_CTX]
            with torch.inference_mode():
                emb = stub.language_model.get_input_embeddings()(torch.tensor([ids])).clone()
                emb[0, vis] = stub.extract_feature(pv).reshape(len(vis), -1)
            orig = ad.generate_compressed

            def spy_ivl(sample, multi_box, comp, orig=orig, rec=rec):
                rec["logits"].clear(); rec["core"].clear()
                out = orig(sample, multi_box, comp)
                runs[(IVL, comp.tag, sample.bench_id)] = dict(out=out, core=list(rec["core"]))
                return out
            ad.generate_compressed = spy_ivl
            r, p = _run_specs(run, ad, [ivs[b]], lanes[IVL][8:], out_root)
            for m in r:
                rows.setdefault(IVL, {}).setdefault(m, {}).update(r[m])
                paths.setdefault(IVL, {}).setdefault(m, []).append(p[m])
            ivl[b] = dict(ad=ad, L=len(ids), vis=vis, emb=emb)
        yield dict(tx=tx, xs=xs, mrs=mrs, pu=pu, sets=sets, lanes=lanes, runs=runs, rows=rows, paths=paths,
                   out_root=out_root, q3=q3, ivl=ivl, q3s={s.bench_id: s for s in q3s}, ivs=ivs)
    finally:
        mp.undo()


def _e7_set(e, name):
    return _meta(e["sets"] / f"{name}.jsonl"), _load(e["sets"] / f"{name}.jsonl")


def _q3_geo(e, b):
    it = e["mrs"].Item(e["q3s"][b], 4, 6)
    G = set(it.G.tolist())
    return dict(it=it, N=24, G=G, T=set(range(6)), B=math.ceil(24 / 9))


def test_e7_cells_run_with_the_set_keeps(e7):
    e = e7
    for model in (Q3, IVL):
        lane = e["lanes"][model]
        assert lane[2] == "scripts/chain_slurm4.sh" and lane[3:8] == [model, e["xs"].MODEL_PATH[model],
                                                                      "$E/data/v2_dev_singlebox.jsonl",
                                                                      "$E/preds/v2_roles", e["xs"].LANE_TAG[model]]
        names = [s.split(":")[0][len("given-"):] for s in lane[8:]]
        assert names == list(e["xs"].SETS[model]) and set(e["rows"][model]) == {f"given-{n}" for n in names}
        for name in names:
            method = f"given-{name}"
            meta, lines = _e7_set(e, name)
            assert meta["model"] == model and meta["family"] == "xarch" and meta["policy_hint"] == "gather"
            want_samples = set(e["q3s"]) if model == Q3 else set(e["ivs"])
            assert set(lines) == want_samples and set(e["rows"][model][method]) == want_samples
            for b in sorted(want_samples):
                r, line = e["rows"][model][method][b], lines[b]
                keep = line["keep"]
                assert r["error"] is None, (model, name, b, r["error"])
                assert r["method"] == f"{method}_kpid" and r["keep_position_ids"] is True
                assert r["kept_indices"] == keep and r["n_visual_tokens_full"] == line["n_full"]
                run = e["runs"][(model, f"{method}_kpid", b)]
                assert run["out"].kept_indices == keep and run["out"].n_visual_kept == len(keep)
                if model == Q3:
                    q = e["q3"]
                    assert e["paths"][model][method] == e["out_root"] / "qwen3-vl-tiny" / f"{method}_kpid" / "retain0.111111.jsonl"
                    keep_seq = e["pu"].sequence_keep_index(q["L"], q["vis"], keep)
                    Lp, pos, n_vis = run["lm"][0]
                    assert Lp == q["L"] - len(q["vis"]) + len(keep) and n_vis == len(keep)
                    assert torch.equal(pos.long(), q["full_pos"][:, :, keep_seq].long())     # gather: original ids
                    g = _q3_geo(e, b)
                    assert (line["gh"], line["gw"], line["n_full"]) == (4, 6, 24)
                else:
                    q = e["ivl"][b]
                    assert e["out_root"] / f"internvl-tiny-{b}" / f"{method}_kpid" / "retain0.111111.jsonl" in e["paths"][model][method]
                    keep_seq = e["pu"].sequence_keep_index(q["L"], q["vis"], keep)
                    e0, p0 = run["core"][0]
                    assert torch.equal(e0, q["emb"][:, keep_seq])                         # the kept tokens' own embeddings
                    assert torch.equal(p0.long(), keep_seq.view(1, -1).long())            # gather: sequence positions
                    g = _ivl_geo(e["ivs"][b], IVL_S[b][0])
                    assert (line["tile_cols"], line["tile_rows"], line["thumbnail"]) == tuple(
                        int(v) for v in IVL_S[b][0]) and line["n_full"] == g["N"]
                assert g["G"] <= set(keep) and line["budget"] == g["B"]
                if name in E7_KIND:                             # control / top variants: G U extras + fill to B
                    X = (set(range(6)) if E7_KIND[name] == "top" else set()) if model == Q3 else _ivl_extras(
                        IVL_S[b][0], E7_KIND[name])
                    assert X | g["G"] <= set(keep) and len(keep) == max(g["B"], len(X | g["G"]))
                    assert line["n_added"] == len(X - g["G"]) and line["over_budget"] == int(len(X | g["G"]) > g["B"])
    assert e["rows"][IVL]["given-only_gall_ivl"]["v21"]["n_visual_tokens_full"] == 768


def test_e7_placebos_are_the_d5_cells(e7):
    """D5: the E7 lanes hold exactly D5's cells in D5's order, and every placebo is the count-matched rule."""
    e = e7
    for model in (Q3, IVL):
        got = [s.split(":")[0][len("given-"):] for s in e["lanes"][model][8:]]
        assert got == E7_CELLS[model], (model, "make_xarch_sets.SETS / e7_xarch.plan lack the D5 placebo cells", got)
    n_short_seen = {}
    for name, var in E7_PLACEBO.items():
        model = Q3 if "_q3_" in name else IVL
        meta, lines = _e7_set(e, name)
        _, vlines = _e7_set(e, var)
        assert meta["placebo_of"] == var and meta["model"] == model and meta["control"] == E7_CELLS[model][0]
        for b, line in lines.items():
            keep, vkeep = set(line["keep"]), set(vlines[b]["keep"])
            if model == Q3:
                g = _q3_geo(e, b)
                X = set(range(6))
                rk, ex = e["mrs"].dissect_keep(g["it"], "rndgw", e["mrs"].rng_for(b, 0))     # token for token
                assert line["keep"] == sorted(int(i) for i in rk) and line["n_added"] == ex["n_added"]
                assert line["k"] == ex["n_match"] and (line["gh"], line["gw"]) == (4, 6)
            else:
                g = _ivl_geo(e["ivs"][b], IVL_S[b][0])
                X = _ivl_extras(IVL_S[b][0], E7_KIND[var])
                tc, tr, th = IVL_S[b][0]
                assert (line["tile_cols"], line["tile_rows"], line["thumbnail"]) == (tc, tr, int(th))
                assert line["n_g_thumb"] == len([i for i in g["G"] if g["part"][i] == 1])
                assert 0 <= line["n_added_thumb"] <= len([i for i in keep - g["G"] if g["part"][i] == 1])
                assert ("thumb_fallback" in line) == name.startswith("only_gall_ivl_thumbtop")
                if "thumb_fallback" in line:
                    assert line["thumb_fallback"] == int(not th)
            k = len(X - g["G"])
            pool = g["N"] - len(g["T"] | g["G"])
            n_short = max(0, k - pool)
            assert (line["k"], line["n_short"], line["n_added"]) == (k, n_short, k - n_short), (name, b)
            assert g["G"] <= keep and not (keep - g["G"]) & g["T"], (name, b)            # no TOPROWS token outside G
            assert len(keep) == max(g["B"], len(g["G"]) + k - n_short), (name, b)
            assert line["budget"] == g["B"] and line["over_budget"] == int(len(g["G"]) + k - n_short > g["B"])
            if n_short == 0:
                assert len(keep) == len(vkeep), (name, b)                                # count-matched with V
            n_short_seen[(name, b)] = n_short
        assert meta["n_short"] == sum(v > 0 for (n, _), v in n_short_seen.items() if n == name)
    assert n_short_seen[("only_gall_q3_rndgw", "qc")] == 3 and n_short_seen[("only_gall_q3_rndgw", "qa")] == 0
    lay = IVL_S["v12"][0]                                       # the TOPROWS bar on the placebo fill is exercised:
    g = _ivl_geo(e["ivs"]["v12"], lay)                          # the variants' own (unbarred) fill takes T tokens
    assert _ivl_extras(lay, "imgtop") < _ivl_extras(lay, "tiletop") and any(
        (set(_e7_set(e, v)[1]["v12"]["keep"]) - g["G"] - _ivl_extras(lay, E7_KIND[v])) & g["T"]
        for v in E7_PLACEBO.values() if v in E7_KIND and "_ivl_" in v)
    assert len(_e7_set(e, "only_gall_q3_rndgw")[1]["qa"]["keep"]) == 7 == len(_e7_set(e, "only_gall_q3_top")[1]["qa"]["keep"])
    assert len(_e7_set(e, "only_gall_ivl_imgtop_rnd")[1]["v21"]["keep"]) == 86
