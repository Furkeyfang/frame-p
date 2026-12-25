"""Given keep-sets (eval/methods/given.py), embedding blanking (Qwen2.5-VL adapter) and scripts/make_role_sets.py.

(a) GivenSet returns exactly the stored indices, is never truncated by the ratio, raises on a missing sample, applies
    at ratio 1, and run.py runs only the set's samples;
(b) on a tiny random Qwen2.5-VL (CPU), given-<set> holding random's seed-0 indices reproduces random exactly
    (encoder stage and late2-, both position policies);
(c) embed_blank replaces the named tokens' LLM-input embeddings by the image mean (and changes the logits); an empty
    blank list changes nothing; late-drop refuses blanking;
(d) make_role_sets on a synthetic preds tree builds every family with the documented sizes, repair sets hold only
    broken samples, and PLAN_LINES / plan files are well-formed.
"""
import json
import math
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from eval.methods import get_method
from eval.methods.base import CompressionContext
from eval.schema import Sample


def _sample(bid="s0", w=168, h=112, box=(30, 20, 90, 70)):
    return Sample(bench_id=bid, dataset="d", image_paths=["im.png"], prompt="x", answers=[list(box)],
                  answer_image_idx=[0], widths=[w], heights=[h])


def _write_set(d: Path, name: str, rows, meta=None):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta or {"set": name}}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _ctx(s, n=24, grid=(1, 4, 6), visual=None):
    return CompressionContext(stage="encoder", ratio=1 / 9, sample=s, metas=[], visual=visual,
                              image_spans=[(0, n)], grids=[grid])


# ----------------------------------------------------------------------------- (a)

def test_given_returns_stored_indices_and_raises_on_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    keep = [0, 3, 4, 9, 10, 11, 17, 23]                      # 8 > ceil(24 / 9) = 3: never truncated
    _write_set(tmp_path, "foo", [{"bench_id": "s0", "keep": keep, "n_full": 24}])
    m = get_method("given-foo", 1 / 9, pos_policy="gather")
    assert m.stage == "encoder" and m.tag == "given-foo_kpid" and m.always_apply and m.bench_ids == {"s0"}
    assert get_method("given-foo", 1.0).tag == "given-foo"
    assert m.select(_ctx(_sample("s0"))) == keep
    with pytest.raises(KeyError, match="not in given set"):
        m.select(_ctx(_sample("missing")))
    with pytest.raises(ValueError, match="n_full"):
        m.select(_ctx(_sample("s0"), n=30, grid=(1, 5, 6)))
    with pytest.raises(FileNotFoundError):
        get_method("given-nothere", 1 / 9)
    late = get_method("late2-given-foo", 1 / 9, pos_policy="reindex")
    assert late.stage == "llm_layer" and late.layer == 2 and late.tag == "late2-given-foo"
    assert late.always_apply and late.bench_ids == {"s0"}
    lctx = _ctx(_sample("s0"))
    lctx.extra["visual_layer0_input"] = np.zeros((24, 4))
    assert late.select(lctx) == keep
    assert get_method("late0-given-foo", 1 / 9).stage == "encoder"


def test_given_applies_at_ratio_one_and_run_restricts_to_the_set(tmp_path, monkeypatch):
    from eval import run
    from eval.models.dummy import DummyVLM
    monkeypatch.setenv("GRIP_SETS", str(tmp_path / "sets"))
    split = tmp_path / "split.jsonl"
    with open(split, "w", encoding="utf-8") as f:
        for i in range(3):
            f.write(json.dumps(_sample(f"s{i}").to_json()) + "\n")
    _write_set(tmp_path / "sets", "foo", [{"bench_id": "s1", "keep": list(range(24)), "n_full": 24}])
    calls = []
    orig = DummyVLM.generate_compressed

    def spy(self, sample, multi_box, compressor):
        calls.append(sample.bench_id)
        return orig(self, sample, multi_box, compressor)
    monkeypatch.setattr(DummyVLM, "generate_compressed", spy)
    run.main(["--model", "dummy", "--method", "given-foo", "--ratios", "1", "--kpid", "both", "--split", str(split),
              "--out", str(tmp_path / "preds")])
    for tag in ("given-foo", "given-foo_kpid"):
        rows = [json.loads(l) for l in open(tmp_path / "preds" / "dummy" / tag / "retain1.jsonl", encoding="utf-8")]
        assert [r["bench_id"] for r in rows] == ["s1"]
    assert calls == ["s1", "s1"]                              # the compressed path, not the baseline, at ratio 1


# ----------------------------------------------------------------------------- tiny Qwen2.5-VL

PIX_GRID, GRID = (1, 8, 12), (1, 4, 6)                     # 96 ViT patches -> 24 merged visual tokens
N_VIS, VIS0, IM_END = 24, 6, 299


def _tiny_adapter(n_layers=4):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from eval.models.qwen25vl import Qwen25VL
    torch.manual_seed(0)                              # the tiny config of tests/test_layer_hooks_tiny.py
    cfg = Qwen2_5_VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=n_layers, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=320, max_position_embeddings=512, rope_theta=10000.0,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           fullatt_block_indexes=[0]),
        vocab_size=320, image_token_id=310, video_token_id=311, vision_start_token_id=312, vision_end_token_id=313)
    cfg._attn_implementation = "sdpa"
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    ad = Qwen25VL.__new__(Qwen25VL)
    ad.model, ad.image_token_id, ad.merge, ad.patch, ad.im_end_id = model, 310, 2, 14, IM_END
    ad.max_new_tokens, ad.name = 3, "qwen2.5-vl-tiny"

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


def _run(ad, logits, comp, sample):
    logits.clear()
    out = ad.generate_compressed(sample, False, comp)
    return out, [t.clone() for t in logits]


@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_given_reproduces_random_on_tiny_qwen(tmp_path, monkeypatch, policy):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    s = _sample("tiny")
    rnd = get_method("random", 1 / 3, seed=0, pos_policy=policy)
    keep = rnd.select(_ctx(s))
    _write_set(tmp_path, "rnd", [{"bench_id": "tiny", "keep": keep, "n_full": N_VIS}])
    for prefix in ("", "late2-"):
        a, la = _run(ad, logits, get_method(f"{prefix}random", 1 / 3, seed=0, pos_policy=policy), s)
        b, lb = _run(ad, logits, get_method(f"{prefix}given-rnd", 1 / 3, pos_policy=policy), s)
        assert a.kept_indices == b.kept_indices == keep
        assert a.text == b.text and len(la) == len(lb) == ad.max_new_tokens
        for x, y in zip(la, lb):
            assert torch.equal(x, y)
    with torch.inference_mode():                     # encoder stage: identical LLM inputs and position ids
        e1, p1, k1, _ = ad._encoder_prune(s, inputs, [], [GRID], get_method("random", 1 / 3, seed=0, pos_policy=policy))
        e2, p2, k2, _ = ad._encoder_prune(s, inputs, [], [GRID], get_method("given-rnd", 1 / 3, pos_policy=policy))
    assert k1 == k2 and torch.equal(e1, e2) and torch.equal(p1, p2)


def test_embed_blank_uses_the_image_mean(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("GRIP_SETS", str(tmp_path))
    ad, inputs, logits = _tiny_adapter()
    s = _sample("tiny")
    full = list(range(N_VIS))
    part = [3, 4, 9, 10]
    _write_set(tmp_path, "keepall", [{"bench_id": "tiny", "keep": full, "n_full": N_VIS}])
    _write_set(tmp_path, "blank0", [{"bench_id": "tiny", "keep": full, "n_full": N_VIS, "blank": []}])
    _write_set(tmp_path, "blankall", [{"bench_id": "tiny", "keep": full, "n_full": N_VIS, "blank": full}])
    _write_set(tmp_path, "blankpart", [{"bench_id": "tiny", "keep": full, "n_full": N_VIS, "blank": part}])
    with torch.inference_mode():
        ref, image_embeds, vis_idx, _ = ad._prefill_embeds(inputs)
        mean = image_embeds.float().mean(0)
        emb = {}
        for name in ("keepall", "blank0", "blankall", "blankpart"):
            emb[name] = ad._encoder_prune(s, inputs, [], [GRID], get_method(f"given-{name}", 1.0, pos_policy="gather"))[0]
    assert torch.equal(emb["keepall"], ref) and torch.equal(emb["blank0"], ref)
    vis = emb["blankall"][0, vis_idx]
    assert torch.allclose(vis, mean.expand_as(vis), atol=1e-6)
    non_vis = torch.ones(ref.shape[1], dtype=torch.bool); non_vis[vis_idx] = False
    assert torch.equal(emb["blankall"][0, non_vis], ref[0, non_vis])          # text untouched
    bp = emb["blankpart"][0, vis_idx]
    other = [i for i in full if i not in part]
    assert torch.allclose(bp[part], mean.expand(len(part), -1), atol=1e-6)
    assert torch.equal(bp[other], ref[0, vis_idx][other])
    # outputs: an empty blank list changes nothing, blanking every visual token changes the logits
    o0, l0 = _run(ad, logits, get_method("given-keepall", 1.0, pos_policy="gather"), s)
    o1, l1 = _run(ad, logits, get_method("given-blank0", 1.0, pos_policy="gather"), s)
    o2, l2 = _run(ad, logits, get_method("given-blankall", 1.0, pos_policy="gather"), s)
    assert o0.text == o1.text and all(torch.equal(x, y) for x, y in zip(l0, l1))
    assert not torch.allclose(l0[0], l2[0])
    assert o2.extra["blank_indices"] == full and o0.extra["blank_indices"] is None
    with pytest.raises(NotImplementedError, match="encoder-stage"):
        lctx = _ctx(s)
        lctx.extra["visual_layer0_input"] = np.zeros((N_VIS, 4))
        get_method("late2-given-blankall", 1.0).select(lctx)


# ----------------------------------------------------------------------------- (d) make_role_sets

MODEL = "qwen2.5-vl-7b"
TAGS = ["ivcprune_kpid", "fastv_kpid", "divprune_kpid", "ivcprune", "fastv", "divprune"]


def _build_tree(tmp_path):
    """8 single-box samples on (gh, gw) grids given by visual_grids, plus a two-box sample and one without a
    baseline (both outside the population).  Baseline right except s7.  Compressed cells: kept_indices random at
    ceil(N r); a sample is 'wrong' in a cell with probability 1/2 (seeded)."""
    rng = np.random.default_rng(0)
    grids = [(6, 8), (7, 9), (5, 5), (8, 10), (6, 6), (9, 7), (10, 12), (6, 8)]
    samples, base_rows = [], []
    for i, (gh, gw) in enumerate(grids):
        W, H = gw * 28, gh * 28
        x1, y1 = 28 * (1 + i % 3) + 5, 28 * (1 + i % 2) + 3
        box = [x1, y1, x1 + 28 * (1 + i % 3) + 10, y1 + 28 * 2 + 7]
        dis = [[W - 70, H - 60, W - 10, H - 5]] if i % 2 == 0 else []
        s = Sample(bench_id=f"s{i}", dataset="d", image_paths=[f"im{i}.png"], prompt="obj", answers=[box],
                   answer_image_idx=[0], widths=[W], heights=[H], distractor_boxes=dis, n_targets=1)
        samples.append(s)
        pb = box if i != 7 else [0, 0, 5, 5]
        base_rows.append(dict(bench_id=s.bench_id, model=MODEL, method="none", retain=1.0, keep_position_ids=False,
                              raw_text="", boxes=[pb], n_visual_tokens_full=gh * gw, visual_grids=[[1, gh, gw]]))
    samples.append(Sample(bench_id="multi", dataset="d", image_paths=["m.png"], prompt="o", answers=[[0, 0, 9, 9],
                          [20, 20, 40, 40]], answer_image_idx=[0, 0], widths=[224], heights=[224], n_targets=2))
    samples.append(Sample(bench_id="nobase", dataset="d", image_paths=["n.png"], prompt="o", answers=[[0, 0, 9, 9]],
                          answer_image_idx=[0], widths=[224], heights=[224]))
    split = tmp_path / "split.jsonl"
    with open(split, "w", encoding="utf-8", newline="\n") as f:
        for s in samples:
            f.write(json.dumps(s.to_json()) + "\n")
    root = tmp_path / "preds"

    def write(tag, r, rows):
        d = root / MODEL / tag; d.mkdir(parents=True, exist_ok=True)
        with open(d / f"retain{r:g}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
    write("none", 1.0, base_rows)
    official, wrong = {}, {}
    for tag in TAGS:
        for r in (2 / 9, 1 / 9):
            rows = []
            for s, (gh, gw) in zip(samples, grids):
                N = gh * gw
                kept = sorted(rng.choice(N, size=math.ceil(N * r), replace=False).tolist())
                bad = bool(rng.random() < 0.5)
                official[(tag, round(r, 4), s.bench_id)] = kept
                wrong[(tag, round(r, 4), s.bench_id)] = bad
                rows.append(dict(bench_id=s.bench_id, model=MODEL, method=tag, retain=r, keep_position_ids="_kpid" in tag,
                                 raw_text="", boxes=[[0, 0, 3, 3]] if bad else s.answers, kept_indices=kept,
                                 n_visual_tokens_full=N, visual_grids=[[1, gh, gw]]))
            write(tag, r, rows)
    return split, root, samples[:8], grids, official, wrong


def test_make_role_sets_synthetic(tmp_path, monkeypatch, capsys):
    from scripts import make_role_sets as mrs
    from analysis.token_roles import role_map, role_indices
    split, root, samples, grids, official, wrong = _build_tree(tmp_path)
    sets, subsets, plans = tmp_path / "sets", tmp_path / "subsets", tmp_path / "plans"
    assert mrs.main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--sets-out", str(sets),
                     "--splits-out", str(subsets), "--plans-out", str(plans)]) == 0
    printed = capsys.readouterr().out
    assert "population: 8 " in printed and "loro_gall" in printed

    def load(name):
        lines = [json.loads(l) for l in open(sets / f"{name}.jsonl", encoding="utf-8")]
        assert lines[0]["_meta"]["set"] == name and lines[0]["_meta"]["n"] == len(lines) - 1
        return lines[0]["_meta"], {r["bench_id"]: r for r in lines[1:]}

    names = list(mrs.all_set_names(mrs.FAMILIES))
    assert len(names) == 11 + 7 + 2 + 6 + 12 + 3 + 30 + 3 + 4 + (54 + 10) + 54 + 1 + 33   # ... refill, keepall, dissect
    for n in names:
        assert (sets / f"{n}.jsonl").exists(), n
    S = {s.bench_id: (s, g) for s, g in zip(samples, grids)}
    R = {b: role_map(s, *g) for b, (s, g) in S.items()}

    def roles(b, names_):
        return set(role_indices(R[b], names_).tolist())

    # loro / ctrl / blank: every population sample
    _, lg = load("loro_gall"); _, cg = load("ctrl_gall"); _, cd = load("ctrl_d"); _, bl = load("blank_gall")
    _, lb = load("loro_before")
    assert set(lg) == set(cg) == set(bl) == set(S)
    for b, (s, (gh, gw)) in S.items():
        N, G = gh * gw, roles(b, ["g_edge", "g_core"])
        assert lg[b]["n_full"] == N and len(lg[b]["keep"]) == N - len(G) and not G & set(lg[b]["keep"])
        dele = set(range(N)) - set(cg[b]["keep"])
        assert len(dele) + cg[b]["ctrl_missing"] == len(G)
        if cg[b]["ctrl_short"] == 0:
            assert dele <= roles(b, ["bg"])
        assert len(set(range(N)) - set(cd[b]["keep"])) == len(roles(b, ["d"]))
        assert bl[b]["keep"] == list(range(N)) and set(bl[b]["blank"]) == G
        assert set(lb[b]["keep"]) == set(range(min(G), N))
    assert any(len(roles(b, ["d"])) for b in S)
    # only: budget ceil(N / 9) unless the named roles exceed it
    for name, rl in mrs.ONLY.items():
        meta, rows = load(name)
        assert meta["nominal_ratio"] == pytest.approx(1 / 9)
        for b, r in rows.items():
            N = r["n_full"]; named = roles(b, rl); B = math.ceil(N / 9)
            fill = set(r["keep"]) - named
            avail = roles(b, mrs.ONLY_FILL_TIERS) - named
            assert named <= set(r["keep"]) and len(r["keep"]) == max(len(named), min(B, len(named) + len(avail)))
            assert fill <= avail and r["fill_short"] == len(fill - roles(b, ["bg"]))
            if r["fill_short"]:
                assert roles(b, ["bg"]) - named <= fill                  # fallback only once bg is used up
            assert r["over_budget"] == int(len(named) > B)
    # frame: only_gall's rule with one extra frame kept entirely
    for kind in ("top", "bottom", "lr", "above"):
        meta, rows = load(f"only_gall_{kind}")
        assert meta["family"] == "frame" and meta["policy_hint"] == "both"
        assert meta["nominal_ratio"] == pytest.approx(1 / 9) and set(rows) == set(S)
    _, og = load("only_gall")
    _, ft = load("only_gall_top"); _, fb = load("only_gall_bottom"); _, fl = load("only_gall_lr")
    _, fa = load("only_gall_above")
    for b, (s, (gh, gw)) in S.items():
        N, G = gh * gw, roles(b, ["g_edge", "g_core"])
        grid = np.arange(N).reshape(gh, gw)
        r1 = min(G) // gw
        frames = {"top": (ft, set(grid[0])), "bottom": (fb, set(grid[-1])),
                  "lr": (fl, set(grid[:, 0]) | set(grid[:, -1])), "above": (fa, set(grid[max(r1 - 1, 0)]))}
        for kind, (rows, F) in frames.items():
            r = rows[b]; K = set(r["keep"])
            assert G <= K and F <= K, (kind, b)
            named = G | F
            assert r["budget"] == og[b]["budget"] == math.ceil(N / 9)
            assert len(K) == max(len(named), r["budget"]) or r["fill_short"] > 0 or len(K) == N
            assert r["over_budget"] == int(len(named) > r["budget"])
            if not r["over_budget"]:
                assert len(K) == r["budget"]                              # fill tops the set up to the budget
            assert K - named <= roles(b, mrs.ONLY_FILL_TIERS) - named
            assert r["fill_short"] == len((K - named) - roles(b, ["bg"]))
            assert ("above_fallback" in r) == (kind == "above")
        assert fa[b]["above_fallback"] == int(r1 == 0)
    assert any(fa[b]["above_fallback"] == 0 for b in S)
    # prog: keep ceil(N (1 - f)); far deletes the farthest tokens first, near the nearest
    for order in ("far", "near", "rand"):
        for pct in mrs.PROG:
            meta, rows = load(f"prog_{order}_{pct}")
            assert meta["policy_hint"] == "gather" and meta["nominal_ratio"] == pytest.approx(1 - pct / 100)
            for b, r in rows.items():
                N = r["n_full"]
                assert len(r["keep"]) == math.ceil(N * (100 - pct) / 100)
                if order == "rand":
                    continue
                s, (gh, gw) = S[b]
                from analysis.token_anatomy import box_cells
                r1, r2, c1, c2 = box_cells(s.answers[0], s.widths[0], s.heights[0], gh, gw)
                rr, cc = np.divmod(np.arange(N), gw)
                dist = np.maximum(np.abs(rr - (r1 + r2) / 2), np.abs(cc - (c1 + c2) / 2))
                kept = np.zeros(N, dtype=bool); kept[r["keep"]] = True
                if order == "far":
                    assert dist[~kept].min() >= dist[kept].max()
                else:
                    assert dist[~kept].max() <= dist[kept].min()
    _, p50 = load("prog_far_50")
    assert all(len(r["keep"]) == math.ceil(r["n_full"] / 2) for r in p50.values())
    # transplant = the official 1/9 sets of the gather tags
    for m in mrs.METHODS:
        _, rows = load(f"set_{mrs.SHORT[m]}9")
        assert set(rows) == set(S)
        for b, r in rows.items():
            assert r["keep"] == official[(f"{m}_kpid", round(1 / 9, 4), b)]
    # repair: only broken samples (baseline right, compressed wrong), split subsets verbatim
    split_lines = {json.loads(l)["bench_id"]: l for l in open(split, encoding="utf-8")}
    n_rep = 0
    for m in mrs.METHODS:
        for rl, r in mrs.REP_R.items():
            for tag, kinds in ((f"{m}_kpid", ("base", "addg", "addedge", "deld")), (m, ("fixpos",))):
                broken = {b for b in S if b != "s7" and wrong[(tag, round(r, 4), b)]}
                for k in kinds:
                    name = f"rep_{k}_{m}_{rl}"
                    meta, rows = load(name)
                    assert meta["policy_hint"] == "gather" and set(rows) <= broken
                    if k != "deld":
                        assert set(rows) == broken
                    sub = open(subsets / f"{name}.jsonl", encoding="utf-8").read().splitlines(keepends=True)
                    assert sorted(sub) == sorted(split_lines[b] for b in rows)
                    n_rep += len(rows)
                    for b, row in rows.items():
                        K = official[(tag, round(r, 4), b)]
                        G = roles(b, ["g_edge", "g_core"])
                        if k in ("base", "fixpos"):
                            assert row["keep"] == K
                        elif k == "addg":
                            assert G <= set(row["keep"])
                            assert len(row["keep"]) == len(K) + row["n_added"] - row["n_removed"]
                            assert set(K) - set(row["keep"]) <= roles(b, mrs.REMOVE_TIERS)
                            if row["n_added"] == row["n_removed"]:
                                assert len(row["keep"]) == len(K)
                        elif k == "addedge":
                            assert roles(b, ["g_edge"]) <= set(row["keep"])
                        elif k == "deld":
                            D = roles(b, ["d"])
                            assert D & set(K) and not D & set(row["keep"]) and set(row["keep"]) == set(K) - D
    assert n_rep > 0
    # realloc: budget unchanged, k = missing GT tokens swapped in (g_edge first)
    for m in mrs.METHODS:
        _, rows = load(f"realloc_{m}")
        for b, row in rows.items():
            K = official[(f"{m}_kpid", round(1 / 9, 4), b)]
            G = roles(b, ["g_edge", "g_core"])
            assert len(row["keep"]) == len(K)
            assert row["n_missing_g"] == len(G - set(K))
            gain = len(G & set(row["keep"])) - len(G & set(K))
            assert gain == row["n_swapped"]
    # PLAN_LINES: method part without ':', resolvable by the registry; plans: LF, 4 lanes, every spec once
    monkeypatch.setenv("GRIP_SETS", str(sets))
    lines = (sets / "PLAN_LINES.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(names) + 3 * 3 + 3             # transplant sets and all_keep run at 4 layers
    for spec in lines:
        method, extra = spec.split(":", 1)
        assert re.fullmatch(r"(late\d+-)?given-[A-Za-z0-9_]+", method), spec
        assert "--ratios" in extra and "--split" not in extra
        assert get_method(method, 1 / 9).bench_ids is not None
    assert "given-loro_gcore:--ratios 1" in lines
    assert "late2-given-rep_addg_fastv_1_9:--ratios 0.1111111111 --kpid on" in lines
    assert "late16-given-rep_fixpos_ivcprune_2_9:--ratios 0.2222222222 --kpid on" in lines
    assert "given-rep_deld_divprune_1_9:--ratios 0.1111111111 --kpid on" in lines
    assert "late8-given-set_fastv9:--ratios 0.1111111111" in lines
    assert "given-prog_far_50:--ratios 0.5 --kpid on" in lines
    assert "late8-given-all_keep:--ratios 1" in lines
    seen = []
    for plan in ("roles_p2", "roles_p3", "roles_p4", "roles_p5", "roles_p6", "roles_p7", "roles_p8"):
        raw = (plans / f"{plan}.plan").read_bytes()
        assert b"\r" not in raw
        lanes = [l for l in raw.decode().splitlines() if l.strip() and not l.startswith("#")]
        assert len(lanes) == 4
        for i, lane in enumerate(lanes):
            w = shlex.split(lane)
            assert w[0] == "GRIP_SETS=$E/sets" and w[1] == "scripts/chain_slurm3.sh"
            assert w[6] == f"r_rp{plan[-1]}{'abcd'[i]}"
            seen += w[7:]
    assert sorted(seen) == sorted(lines)
    p5 = [l for l in (plans / "roles_p5.plan").read_text(encoding="utf-8").splitlines() if l.startswith("GRIP_SETS")]
    assert [shlex.split(l)[7:] for l in p5] == [[f"given-only_gall_{k}:--ratios 0.1111111111"] for k in
                                                ("above", "bottom", "lr", "top")]
    assert all(shlex.split(l)[5] == "$E/preds/v2_roles" for l in p5)
    # --families frame writes only roles_p5 (the other plans stay untouched)
    before = {p: (plans / f"{p}.plan").read_bytes() for p in ("roles_p2", "roles_p3", "roles_p4", "roles_p6",
                                                              "roles_p7", "roles_p8")}
    for p in before:
        (plans / f"{p}.plan").write_bytes(b"sentinel\n")
    assert mrs.main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--sets-out", str(sets),
                     "--splits-out", str(subsets), "--plans-out", str(plans), "--families", "frame"]) == 0
    assert all((plans / f"{p}.plan").read_bytes() == b"sentinel\n" for p in before)
    assert len(p5) == 4 and (plans / "roles_p5.plan").read_text(encoding="utf-8").count("GRIP_SETS") == 4
