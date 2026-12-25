"""scripts/make_xarch_sets.py (E7 cross-architecture pair) and given-<set> on the Qwen3-VL / InternVL adapters.

(a) Qwen3-VL sets on a synthetic preds tree equal make_role_sets' only_gall / only_gall_top / only_gall_rndgw token for
    token on the same Items (grid from the baseline's visual_grids, else token_grid); n mismatches and recorded-grid
    conflicts are skipped (resize rows ignored), errored / multi-box / missing-baseline samples are not in the
    population;
(b) InternVL sets on hand-built tiled samples (2 x 1, 1 x 2 and 4 x 3 tiles + thumbnail, two single tiles): G spans
    every tile and the thumbnail, the exact row-0 extras (thumbnail row 0, row 0 of every tile, mosaic row 0), the
    single-tile fallback, budget ceil(N / 9) with the bg-first fill, over_budget, the line fields and skips;
(b2) the D5 count-matched placebos on both trees, against an independent re-derivation of the rule: k = the variant's
    n_added, P = the first k of rng_for(bench_id, 0)'s permutation of the tokens outside T (Qwen3-VL row 0; InternVL
    TOPROWS = row 0 of every tile and of the thumbnail) and G, kept with G, then the bg-first fill to B outside T and P
    (the same generator); no token of T outside G; |keep| and over_budget equal the variant's whenever the pool is not
    short; n_short exercised (q6: 3, v11full: 16) and counted in _meta; the three InternVL placebos' P are prefixes of
    one permutation;
(b3) the six non-placebo sets of both trees are byte for byte those of the first E7 build (md5 recorded with its script,
    md5 73e7729e9560729953e690a8f107adb8), and the placebo files are exactly PLACEBO's;
(c) e7_xarch.plan as --plans-only writes it: LF, Qwen3-VL and InternVL in one lane each, every
    set once in the D5 order, gather-only specs that resolve to given-<set>_kpid / retain0.111111;
(d) tiny random Qwen3-VL (CPU): given-<set> holding random's seed-0 indices reproduces random (both policies), and every
    set written by make_xarch_sets runs with n_full = N, the image span (0, N) and gather = the original M-RoPE ids;
(e) the InternVL adapter around a stub of the remote-code model (extract_feature / chat) and a tiny random Qwen3 LLM:
    the same checks with 1-D ids (gather = original sequence positions, reindex = 0..L'-1, decode continuing after
    them) on a 2 x 1 + thumbnail sample (768 visual tokens).
"""
import hashlib
import json
import math
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from analysis.token_roles import ROLES, mosaic_seq_index, role_map_tiled
from eval.methods import get_method
from eval.schema import Sample

Q3, IVL = "qwen3-vl-8b", "internvl3.5-8b"
G_CODES = (ROLES["g_edge"], ROLES["g_core"])
D5_LANES = {Q3: ["only_gall_q3", "only_gall_q3_top", "only_gall_q3_rndgw"],
            IVL: ["only_gall_ivl", "only_gall_ivl_imgtop", "only_gall_ivl_imgtop_rnd", "only_gall_ivl_thumbtop",
                  "only_gall_ivl_thumbtop_rnd", "only_gall_ivl_tiletop", "only_gall_ivl_tiletop_rnd"]}
D5_PLACEBO = {"only_gall_q3_rndgw": "only_gall_q3_top", "only_gall_ivl_imgtop_rnd": "only_gall_ivl_imgtop",
              "only_gall_ivl_thumbtop_rnd": "only_gall_ivl_thumbtop",
              "only_gall_ivl_tiletop_rnd": "only_gall_ivl_tiletop"}


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _sample(bid, W, H, box, dis=(), n_box=1):
    answers = [list(box)] * n_box
    return Sample(bench_id=bid, dataset="d", image_paths=[f"{bid}.png"], prompt="obj", answers=answers,
                  answer_image_idx=[0] * n_box, widths=[W], heights=[H], distractor_boxes=[list(d) for d in dis],
                  n_targets=n_box)


def _base(model, bid, n, grid=None, error=None):
    d = dict(bench_id=bid, model=model, method="none", retain=1.0, keep_position_ids=False, raw_text="", boxes=[],
             n_visual_tokens_full=n, error=error)
    if grid:
        d["visual_grids"] = [list(grid)]
    return d


def _cell(model, bid, n, grid, tag):
    return dict(bench_id=bid, model=model, method=tag, retain=1 / 9, keep_position_ids=True, raw_text="", boxes=[],
                n_visual_tokens_full=n, kept_indices=[0], visual_grids=[list(grid)])


def _load(sets, name):
    lines = [json.loads(l) for l in open(sets / f"{name}.jsonl", encoding="utf-8")]
    meta = lines[0]["_meta"]
    assert meta["set"] == name and meta["n"] == len(lines) - 1 and meta["policy_hint"] == "gather"
    assert meta["nominal_ratio"] == pytest.approx(1 / 9) and meta["family"] == "xarch"
    return meta, {r["bench_id"]: r for r in lines[1:]}


# ----------------------------------------------------------------------------- (a) Qwen3-VL

Q3_GRIDS = {"q0": (6, 8), "q1": (7, 9), "q2": (5, 5), "q3": (10, 12), "q4": (4, 6)}


def _q3_tree(tmp_path):
    """q0..q4: grids from the baseline's visual_grids (32-px cells), q4's box touching row 0; q5: no visual_grids (grid =
    token_grid of a 640 x 480 image); q6: 4 x 6, box on rows 1-3 / cols 0-4 (3 tokens outside row 0 and G < k = 6: the
    placebo pool is short); qbad: n mismatch; qconf: another cell recorded a different grid; qres: only a resize row
    disagrees (ignored); qerr: baseline error; qmulti: two boxes; qnobase: no baseline row."""
    from analysis.token_anatomy import token_grid
    samples, base, cells = [], [], []
    for i, (bid, (gh, gw)) in enumerate(Q3_GRIDS.items()):
        W, H = gw * 32, gh * 32
        y1 = 2.0 if bid == "q4" else 32.0 * (1 + i % 2) + 3
        box = [32.0 * (1 + i % 3) + 5, y1, 32.0 * (1 + i % 3) + 75, y1 + 70]
        dis = [[W - 70, H - 60, W - 10, H - 5]] if i % 2 == 0 else []
        samples.append(_sample(bid, W, H, box, dis))
        base.append(_base(Q3, bid, gh * gw, (1, gh, gw)))
        cells.append(_cell(Q3, bid, gh * gw, (1, gh, gw), "fastv_kpid"))
    s5 = _sample("q5", 640, 480, [100, 120, 260, 300])
    gh5, gw5 = token_grid(s5, Q3)
    samples.append(s5); base.append(_base(Q3, "q5", gh5 * gw5))
    samples.append(_sample("q6", 192, 128, [2.0, 34.0, 158.0, 126.0])); base.append(_base(Q3, "q6", 24, (1, 4, 6)))
    for bid, n in (("qbad", 47), ("qconf", 48), ("qres", 48), ("qerr", 48)):
        samples.append(_sample(bid, 256, 192, [40, 40, 120, 120]))
        base.append(_base(Q3, bid, n, (1, 6, 8), error="boom" if bid == "qerr" else None))
    cells.append(_cell(Q3, "qconf", 48, (1, 8, 6), "divprune_kpid"))
    cells.append(_cell(Q3, "qres", 48, (1, 3, 4), "resize"))
    samples.append(_sample("qmulti", 256, 192, [40, 40, 120, 120], n_box=2)); base.append(_base(Q3, "qmulti", 48, (1, 6, 8)))
    samples.append(_sample("qnobase", 256, 192, [40, 40, 120, 120]))
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json() for s in samples])
    root = tmp_path / "preds"
    _write(root / Q3 / "none" / "retain1.jsonl", base)
    for tag in ("fastv_kpid", "divprune_kpid", "resize"):
        _write(root / Q3 / tag / "retain0.111111.jsonl", [c for c in cells if c["method"] == tag])
    return split, root, {s.bench_id: s for s in samples}, (gh5, gw5)


def test_q3_sets_equal_make_role_sets_rules(tmp_path, capsys):
    from scripts import make_role_sets as mrs
    from scripts import make_xarch_sets as xs
    split, root, S, g5 = _q3_tree(tmp_path)
    sets = tmp_path / "sets"
    assert xs.main(["--preds", str(root), "--split", str(split), "--sets-out", str(sets), "--models", Q3,
                    "--plans-out", ""]) == 0
    assert "qwen3-vl-8b: population 8 " in capsys.readouterr().out
    assert sorted(p.name for p in sets.glob("*.jsonl")) == ["only_gall_q3.jsonl", "only_gall_q3_rndgw.jsonl",
                                                            "only_gall_q3_top.jsonl"]
    want_ids = {"q0", "q1", "q2", "q3", "q4", "q5", "q6", "qres"}
    items, _, _ = mrs.population(str(split), {"none": {1.0: {b["bench_id"]: b for b in
                                  map(json.loads, open(root / Q3 / "none" / "retain1.jsonl"))}}}, Q3)
    items = [it for it in items if it.bid in want_ids]
    ref = {"only_gall_q3": mrs.fam_only(items, 0)["only_gall"]["rows"],
           "only_gall_q3_top": mrs.fam_frame(items, 0)["only_gall_top"]["rows"],
           "only_gall_q3_rndgw": mrs.fam_dissect_frame(items, 0)["only_gall_rndgw"]["rows"]}
    for name, rrows in ref.items():
        meta, rows = _load(sets, name)
        assert meta["model"] == Q3 and meta["control"] == "only_gall_q3"
        assert meta["skipped"] == {"grid_mismatch": 1, "grid_conflict": 1} and set(rows) == want_ids
        assert len(rrows) == len(rows)
        for r in rrows:
            mine = rows[r["bench_id"]]
            fields = ("keep", "n_full", "budget", "over_budget", "fill_short") + (("n_added",) if "rndgw" in name else ())
            for k in fields:
                assert mine[k] == r[k], (name, r["bench_id"], k)
            assert mine["nominal_ratio"] == pytest.approx(1 / 9)
            if "rndgw" in name:                                       # k = dissect's n_match
                assert mine["k"] == r["n_match"] and mine["n_short"] == r["n_match"] - r["n_added"]
    _, top = _load(sets, "only_gall_q3_top"); _, og = _load(sets, "only_gall_q3")
    assert (top["q5"]["gh"], top["q5"]["gw"]) == g5 and top["q5"]["n_full"] == g5[0] * g5[1]
    for b, r in top.items():
        gh, gw = r["gh"], r["gw"]
        G = set(mrs.Item(S[b], gh, gw).G.tolist())
        assert G <= set(og[b]["keep"]) and G | set(range(gw)) <= set(r["keep"])
        assert r["budget"] == og[b]["budget"] == math.ceil(gh * gw / 9) and og[b]["n_added"] == 0
        assert r["n_added"] == len(set(range(gw)) - G)
    assert top["q4"]["n_added"] < top["q4"]["gw"]                    # the box reaches row 0


# ----------------------------------------------------------------------------- (b) InternVL

# 896 x 448: 2 x 1 tiles + thumbnail (N = 768); mosaic 16 x 32 cells of 28 px, thumbnail cells 56 x 28 px
BOX_R = [560.0, 112.0, 672.0, 224.0]               # mosaic rows 4-7, cols 20-23 = right tile local cols 4-7
G_2X1 = sorted([256 + r * 16 + c for r in range(4, 8) for c in range(4, 8)] +
               [512 + r * 16 + c for r in range(4, 8) for c in range(10, 12)])
IVL_SAMPLES = {"v21": (896, 448, BOX_R), "v12": (448, 896, [100.0, 500.0, 200.0, 600.0]),
               "v43": (640, 480, [300.0, 200.0, 360.0, 260.0]), "v43big": (640, 480, [0.0, 0.0, 640.0, 300.0]),
               "v11": (300, 300, [140.0, 140.0, 160.0, 160.0]),
               "v11full": (300, 300, [0.0, 20.0, 300.0, 300.0])}      # G = rows 1-15: no placebo pool, n_short 16
LAYOUT = {"v21": (2, 1, True), "v12": (1, 2, True), "v43": (4, 3, True), "v43big": (4, 3, True), "v11": (1, 1, False),
          "v11full": (1, 1, False)}


def _ivl_tree(tmp_path):
    from analysis.token_roles import n_tiled_tokens
    samples, base, cells = [], [], []
    for bid, (W, H, box) in IVL_SAMPLES.items():
        samples.append(_sample(bid, W, H, box))
        n = n_tiled_tokens(*LAYOUT[bid])
        base.append(_base(IVL, bid, n))
        cells.append(_cell(IVL, bid, n, (LAYOUT[bid][0] * LAYOUT[bid][1] + int(LAYOUT[bid][2]), 16, 16), "fastv"))
    samples.append(_sample("vbad", 896, 448, BOX_R)); base.append(_base(IVL, "vbad", 512))
    samples.append(_sample("vconf", 896, 448, BOX_R)); base.append(_base(IVL, "vconf", 768))
    cells.append(_cell(IVL, "vconf", 768, (2, 16, 16), "fastv"))
    samples.append(_sample("vgrid", 896, 448, BOX_R)); base.append(_base(IVL, "vgrid", 768, (4, 16, 16)))
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json() for s in samples])
    root = tmp_path / "preds"
    _write(root / IVL / "none" / "retain1.jsonl", base)
    _write(root / IVL / "fastv" / "retain0.111111.jsonl", cells)
    _write(root / IVL / "resize" / "retain0.111111.jsonl", [_cell(IVL, "v21", 768, (1, 16, 16), "resize")])
    return split, root, {s.bench_id: s for s in samples}


def _extra_want(bid):
    tc, tr, th = LAYOUT[bid]
    k = tc * tr
    tiles = {t * 256 + c for t in range(k) for c in range(16)}
    return {"only_gall_ivl": set(),
            "only_gall_ivl_thumbtop": {k * 256 + c for c in range(16)} if th else set(range(16)),
            "only_gall_ivl_tiletop": tiles,
            "only_gall_ivl_imgtop": set(mosaic_seq_index(tc, tr)[0].tolist())}


def test_ivl_sets(tmp_path, capsys):
    from scripts import make_xarch_sets as xs
    from scripts.make_role_sets import ONLY_FILL_TIERS
    split, root, S = _ivl_tree(tmp_path)
    sets = tmp_path / "sets"
    assert xs.main(["--preds", str(root), "--split", str(split), "--sets-out", str(sets), "--models", IVL,
                    "--plans-out", ""]) == 0
    assert "single-tile 2" in capsys.readouterr().out
    assert _extra_want("v12")["only_gall_ivl_imgtop"] == set(range(16))                 # 1 x 2: top tile only
    assert _extra_want("v21")["only_gall_ivl_imgtop"] == set(range(16)) | set(range(256, 272))
    assert len(_extra_want("v43")["only_gall_ivl_tiletop"]) == 192 and len(_extra_want("v43")["only_gall_ivl_imgtop"]) == 64
    fills = {}
    for name in [n for n in xs.SETS[IVL] if n not in xs.PLACEBO]:
        meta, rows = _load(sets, name)
        assert meta["model"] == IVL and meta["n_single_tile"] == 2 and meta["control"] == "only_gall_ivl"
        assert "placebo_of" not in meta and "n_short" not in meta
        assert meta["skipped"] == {"grid_mismatch": 2, "grid_conflict": 1} and set(rows) == set(IVL_SAMPLES)
        for b, r in rows.items():
            tc, tr, th = LAYOUT[b]
            Rf, part = role_map_tiled(S[b], tc, tr, th)
            N = len(Rf)
            G = set(np.flatnonzero(np.isin(Rf, G_CODES)).tolist())
            K, X = set(r["keep"]), _extra_want(b)[name]
            named = G | X
            assert (r["n_full"], r["tile_cols"], r["tile_rows"], r["thumbnail"]) == (N, tc, tr, int(th))
            assert r["n_g_thumb"] == len([i for i in G if part[i] == 1]) and (r["n_g_thumb"] > 0) == th
            assert named <= K and r["n_added"] == len(named) - len(G)
            B = math.ceil(N / 9)
            assert r["budget"] == B and r["over_budget"] == int(len(named) > B)
            assert len(K) == max(len(named), B)
            fill = K - named
            tier_ok = set(np.flatnonzero(np.isin(Rf, [ROLES[t] for t in ONLY_FILL_TIERS])).tolist())
            bg = set(np.flatnonzero(Rf == ROLES["bg"]).tolist())
            assert fill <= tier_ok and r["fill_short"] == len(fill - bg)
            if r["fill_short"]:
                assert bg - named <= fill
            assert ("thumb_fallback" in r) == (name == "only_gall_ivl_thumbtop")
            if name == "only_gall_ivl_thumbtop":
                assert r["thumb_fallback"] == int(not th)
            assert not {"k", "n_short", "n_added_thumb"} & set(r)
            fills[(name, b)] = fill
    _, og = _load(sets, "only_gall_ivl")
    assert set(og["v21"]["keep"]) >= set(G_2X1) and og["v21"]["n_g_thumb"] == 8
    G21 = set(np.flatnonzero(np.isin(role_map_tiled(S["v21"], 2, 1, True)[0], G_CODES)).tolist())
    assert G21 == set(G_2X1)
    _, tt = _load(sets, "only_gall_ivl_tiletop")
    assert tt["v43big"]["over_budget"] == 1 and len(tt["v43big"]["keep"]) > tt["v43big"]["budget"]
    for name in [n for n in xs.SETS[IVL] if n not in xs.PLACEBO]:   # one generator per (set, sample): same draws,
        assert fills[(name, "v11")] == fills[("only_gall_ivl_tiletop", "v11")] or name == "only_gall_ivl"   # same fill
    _, im = _load(sets, "only_gall_ivl_imgtop")
    assert im["v21"]["keep"] == tt["v21"]["keep"]                                     # one tile row: same named set


# ----------------------------------------------------------------------------- (b2) D5 placebos, (b3) byte identity

def _build_both(tmp_path):
    """Both synthetic trees built into one sets dir.  -> (sets dir, {model: samples by bench_id})."""
    from scripts import make_xarch_sets as xs
    sets, S = tmp_path / "sets", {}
    for model, tree in ((Q3, _q3_tree), (IVL, _ivl_tree)):
        split, root, S[model] = tree(tmp_path / model)[:3]
        assert xs.main(["--preds", str(root), "--split", str(split), "--sets-out", str(sets), "--models", model,
                        "--plans-out", ""]) == 0
    return sets, S


def _geo(model, s, line):
    """-> (N, G, T, flat role codes, part) of a line's sample, re-derived from its geometry; T = the tokens no placebo
    token may take outside G (Qwen3-VL row 0; InternVL row 0 of every 256-token block)."""
    from scripts import make_role_sets as mrs
    if model == Q3:
        it = mrs.Item(s, line["gh"], line["gw"])
        return it.N, set(it.G.tolist()), set(range(line["gw"])), it.Rf, np.zeros(it.N, dtype=int)
    tc, tr, th = line["tile_cols"], line["tile_rows"], bool(line["thumbnail"])
    Rf, part = role_map_tiled(s, tc, tr, th)
    T = {blk * 256 + c for blk in range(tc * tr + int(th)) for c in range(16)}
    return len(Rf), set(np.flatnonzero(np.isin(Rf, G_CODES)).tolist()), T, Rf, part


def test_d5_placebos(tmp_path):
    from scripts import make_xarch_sets as xs
    from scripts.make_role_sets import ONLY_FILL_TIERS, rng_for
    sets, S = _build_both(tmp_path)
    assert xs.PLACEBO == D5_PLACEBO and {m: list(xs.SETS[m]) for m in xs.MODELS} == D5_LANES
    P_of, short_seen = {}, {}
    for name, var in D5_PLACEBO.items():
        model = Q3 if "_q3_" in name else IVL
        assert xs.SETS[model][name] == xs.SETS[model][var]
        meta, rows = _load(sets, name)
        vmeta, vrows = _load(sets, var)
        assert meta["placebo_of"] == var and meta["control"] == D5_LANES[model][0] and meta["model"] == model
        assert ({k: v for k, v in meta.items() if k not in ("set", "placebo_of", "n_short")}
                == {k: v for k, v in vmeta.items() if k != "set"})              # same population / skips / seed
        assert set(rows) == set(vrows)
        for b, r in rows.items():
            v = vrows[b]
            N, G, T, Rf, part = _geo(model, S[model][b], r)
            assert set(r) == set(v) | {"k", "n_short"} | ({"n_added_thumb"} if model == IVL else set())
            assert all(r[f] == v[f] for f in ("n_full", "budget", "gh", "gw", "tile_cols", "tile_rows", "thumbnail",
                                              "n_g_thumb", "thumb_fallback") if f in v)
            k = v["n_added"]                                                    # k_V = |X_V minus G|
            ok = np.ones(N, dtype=bool); ok[sorted(T | G)] = False              # outside T and the GT box
            rng = rng_for(b, 0)
            perm = rng.permutation(np.flatnonzero(ok))
            P = set(perm[:k].tolist())
            n_short = k - len(P)
            assert n_short == max(0, k - int(ok.sum()))
            assert (r["k"], r["n_short"], r["n_added"]) == (k, n_short, len(P)), (name, b)
            K, B = set(r["keep"]), math.ceil(N / 9)
            assert G | P <= K and not (K - G) & T, (name, b)                    # no token of T outside G
            assert r["budget"] == B and r["over_budget"] == int(len(G | P) > B) and len(K) == max(B, len(G | P))
            want_fill = []                                                      # the same generator: bg first
            pool = np.ones(N, dtype=bool); pool[sorted(T | G | P)] = False
            for t in ONLY_FILL_TIERS:
                if len(G | P) + len(want_fill) >= B:
                    break
                cand = np.flatnonzero((Rf == ROLES[t]) & pool)
                want_fill += rng.permutation(cand)[:B - len(G | P) - len(want_fill)].tolist()
            fill = K - G - P
            assert fill == set(want_fill), (name, b)
            assert r["fill_short"] == len(fill - set(np.flatnonzero(Rf == ROLES["bg"]).tolist()))
            if n_short == 0:                                                    # count-matched with the variant
                assert len(K) == len(v["keep"]) and r["over_budget"] == v["over_budget"], (name, b)
            if model == IVL:
                assert r["n_added_thumb"] == sum(int(part[i] == 1) for i in P)
                assert perm[:k].tolist() == [i for i in perm.tolist() if i in P]   # a prefix of the permutation
            P_of[(name, b)], short_seen[(name, b)] = P, n_short
        assert meta["n_short"] == sum(v > 0 for (n, _), v in short_seen.items() if n == name)
    assert short_seen[("only_gall_q3_rndgw", "q6")] == 3 and short_seen[("only_gall_q3_rndgw", "q0")] == 0
    assert all(short_seen[(n, "v11full")] == 16 for n in D5_PLACEBO if "_ivl_" in n)
    assert sum(v > 0 for v in short_seen.values()) == 4                         # q6 + v11full x 3, nothing else
    for b in IVL_SAMPLES:                           # one permutation per sample: nested P (common random numbers)
        assert P_of[("only_gall_ivl_imgtop_rnd", b)] <= P_of[("only_gall_ivl_tiletop_rnd", b)]
    assert any(P_of[("only_gall_ivl_thumbtop_rnd", b)] for b in IVL_SAMPLES if LAYOUT[b][2])
    _, q3 = _load(sets, "only_gall_q3_rndgw")
    assert q3["q4"]["k"] < q3["q4"]["gw"]                                       # the box reaches row 0


# md5 of the six non-placebo set files built from _q3_tree / _ivl_tree (_build_both) by the first E7 build's script
# (scripts/make_xarch_sets.py md5 73e7729e9560729953e690a8f107adb8, before the D5 placebos)
R1_MD5 = {"only_gall_q3": "0e81b27d2d2dadeed3e6a45d0de0a75e", "only_gall_q3_top": "4cc633fa17054a54362d135b4638741d",
          "only_gall_ivl": "12c56caa229a824154137225b627f557",
          "only_gall_ivl_imgtop": "26e2c013c111a4152e0a5a11c61a74aa",
          "only_gall_ivl_thumbtop": "e5bc498d4398ef425ea9e7344ff741f2",
          "only_gall_ivl_tiletop": "2461d1523750b440cb4028270c6245cd"}


def test_non_placebo_sets_are_byte_identical_to_the_first_build(tmp_path):
    from scripts import make_xarch_sets as xs
    sets, _ = _build_both(tmp_path)
    assert sorted(p.stem for p in sets.glob("*.jsonl")) == sorted(n for m in xs.MODELS for n in xs.SETS[m])
    assert sorted(set(n for m in xs.MODELS for n in xs.SETS[m]) - set(xs.PLACEBO)) == sorted(R1_MD5)
    assert {n: hashlib.md5((sets / f"{n}.jsonl").read_bytes()).hexdigest() for n in R1_MD5} == R1_MD5


# ----------------------------------------------------------------------------- (c) plan

# ----------------------------------------------------------------------------- (d) tiny Qwen3-VL

Q3_VIS0, Q3_NVIS, Q3_GRID, IM_END = 6, 24, (1, 4, 6), 299


def _q3_adapter():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_vl")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from eval.models.qwen3vl import Qwen3VL
    torch.manual_seed(0)                              # the tiny config of tests/test_qwen3_hooks_tiny.py, sdpa
    cfg = Qwen3VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=320, max_position_embeddings=512,
                         rope_theta=10000.0, rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2],
                                                           "mrope_interleaved": True}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           deepstack_visual_indexes=[0], num_position_embeddings=64),
        image_token_id=310, video_token_id=311, vision_start_token_id=312, vision_end_token_id=313)
    cfg._attn_implementation = "sdpa"
    for sub in (cfg.text_config, cfg.vision_config):
        sub._attn_implementation = "sdpa"
    model = Qwen3VLForConditionalGeneration(cfg).eval()
    ad = Qwen3VL.__new__(Qwen3VL)
    ad.model, ad.image_token_id, ad.merge, ad.patch, ad.im_end_id = model, 310, 2, 16, IM_END
    ad.max_new_tokens, ad.name = 3, "qwen3-vl-tiny"

    class _Tok:
        eos_token_id = 298

        @staticmethod
        def decode(ids, skip_special_tokens=True):
            return " ".join(str(int(t)) for t in ids)

    class _Proc:
        tokenizer = _Tok()
    ad.processor = _Proc()
    g = torch.Generator().manual_seed(5)
    pre = torch.randint(0, 290, (Q3_VIS0 - 1,), generator=g).tolist()
    post = torch.randint(0, 290, (8,), generator=g).tolist()
    ids = pre + [312] + [310] * Q3_NVIS + [313] + post + [IM_END] + [7, 8]
    inputs = {"input_ids": torch.tensor([ids]), "pixel_values": torch.randn(96, 3 * 2 * 16 * 16, generator=g),
              "image_grid_thw": torch.tensor([[1, 8, 12]]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
    ad._prepare = lambda sample, multi_box, max_pixels=None, resize_ratio=None, answer_prefix=None, probe=None: (inputs, [], [Q3_GRID])
    rec = {"logits": [], "lm": []}
    model.lm_head.register_forward_hook(lambda m, a, out: rec["logits"].append(out.detach().clone()))

    def cap(m, a, k):
        rec["lm"].append((k["inputs_embeds"].shape[1], k["position_ids"].clone(),
                          None if k.get("visual_pos_masks") is None else int(k["visual_pos_masks"].sum())))
    model.model.language_model.register_forward_pre_hook(cap, with_kwargs=True)
    return ad, inputs, rec


@pytest.fixture
def spans_seen(monkeypatch):
    from eval.methods.given import GivenSet
    seen = []
    orig = GivenSet._select_single

    def spy(self, ctx, start, end):
        seen.append((start, end, list(ctx.image_spans)))
        return orig(self, ctx, start, end)
    monkeypatch.setattr(GivenSet, "_select_single", spy)
    return seen


def _q3_run(ad, rec, comp, s):
    rec["logits"].clear(); rec["lm"].clear()
    out = ad.generate_compressed(s, False, comp)
    return out, list(rec["logits"]), list(rec["lm"])


@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_given_on_tiny_qwen3(tmp_path, monkeypatch, spans_seen, policy):
    torch = pytest.importorskip("torch")
    from eval.models import pruning_utils as pu
    from scripts import make_xarch_sets as xs
    ad, inputs, rec = _q3_adapter()
    s = _sample("t0", 192, 128, [98.0, 66.0, 126.0, 94.0])          # the cell (row 2, col 3) of a 4 x 6 grid
    with torch.inference_mode():
        full_pos = ad.model.model.get_rope_index(inputs["input_ids"], inputs["image_grid_thw"], None,
                                                 inputs["attention_mask"])[0]
    vis = list(range(Q3_VIS0, Q3_VIS0 + Q3_NVIS))
    L = inputs["input_ids"].shape[1]
    # given = random's seed-0 indices -> identical outputs
    rnd = get_method("random", 1 / 3, seed=0, pos_policy=policy)
    a, la, pa = _q3_run(ad, rec, rnd, s)
    sets = tmp_path / "sets"
    _write(sets / "rnd.jsonl", [{"bench_id": "t0", "keep": a.kept_indices, "n_full": Q3_NVIS}])
    monkeypatch.setenv("GRIP_SETS", str(sets))
    b, lb, pb = _q3_run(ad, rec, get_method("given-rnd", 1 / 3, pos_policy=policy), s)
    assert a.kept_indices == b.kept_indices and a.text == b.text and len(la) == len(lb) > 0
    assert all(torch.equal(x, y) for x, y in zip(la, lb))
    assert all(x[0] == y[0] and torch.equal(x[1], y[1]) for x, y in zip(pa, pb))
    # a set written by make_xarch_sets
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json()])
    root = tmp_path / "preds"
    _write(root / Q3 / "none" / "retain1.jsonl", [_base(Q3, "t0", Q3_NVIS, Q3_GRID)])
    assert xs.main(["--preds", str(root), "--split", str(split), "--sets-out", str(sets), "--models", Q3,
                    "--plans-out", ""]) == 0
    for name in xs.SETS[Q3]:
        _, rows = _load(sets, name)
        keep = rows["t0"]["keep"]
        spans_seen.clear()
        out, logits, lm = _q3_run(ad, rec, get_method(f"given-{name}", 1 / 9, pos_policy=policy), s)
        assert out.kept_indices == keep and out.n_visual_full == Q3_NVIS and out.n_visual_kept == len(keep)
        assert spans_seen == [(0, Q3_NVIS, [(0, Q3_NVIS)])]
        keep_seq = pu.sequence_keep_index(L, vis, keep)
        Lp, pos, n_vis = lm[0]
        assert Lp == L - Q3_NVIS + len(keep) and n_vis == len(keep)
        want = full_pos[:, :, keep_seq] if policy == "gather" else torch.arange(Lp).view(1, 1, Lp).expand(3, 1, Lp)
        assert torch.equal(pos.long(), want.long())
        for t, (_, p, _) in enumerate(lm[1:], 1):                    # decode steps continue after the last id
            assert int(p.reshape(-1)[0]) == int(want.max()) + t
    _, top = _load(sets, "only_gall_q3_top")
    assert top["t0"]["keep"] == [0, 1, 2, 3, 4, 5, 15] and top["t0"]["over_budget"] == 1
    _, rg = _load(sets, "only_gall_q3_rndgw")                       # G + 6 random tokens outside row 0
    r = rg["t0"]
    assert (r["k"], r["n_short"], r["n_added"], r["over_budget"]) == (6, 0, 6, 1)
    assert 15 in r["keep"] and len(r["keep"]) == 7 and not set(r["keep"]) & set(range(6))


# ----------------------------------------------------------------------------- (e) InternVL adapter, stub remote code

IMG_CTX, IMG_START, IMG_END, IVL_EOS, PIX = 310, 311, 312, 298, 12


class _IvlTok:
    eos_token_id = IVL_EOS

    @staticmethod
    def convert_tokens_to_ids(t):
        return {"</img>": IMG_END, "<|im_end|>": IM_END, "<IMG_CONTEXT>": IMG_CTX}[t]

    @staticmethod
    def batch_decode(seqs, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in seqs[0])]


class _StubChat:
    """Stand-in for the remote-code InternVLChatModel: extract_feature = a fixed random projection of each tile's pixels
    to 256 tokens; chat = the official prompt layout [text, <img>, <IMG_CONTEXT> x 256 per tile, </img>, question,
    <|im_end|>, assistant text] handed to self.generate (which the adapter replaces); language_model = a tiny Qwen3."""

    def __init__(self, lm, C):
        import torch
        self.language_model, self.num_image_token = lm, 256
        self.proj = torch.randn(PIX, 256 * C, generator=torch.Generator().manual_seed(11)) / PIX ** 0.5
        g = torch.Generator().manual_seed(12)
        self.pre = torch.randint(0, 290, (5,), generator=g).tolist()
        self.post = torch.randint(0, 290, (7,), generator=g).tolist()

    def extract_feature(self, pixel_values):
        return (pixel_values.flatten(1) @ self.proj).view(pixel_values.shape[0], 256, -1)

    def ids(self, n_tiles):
        return self.pre + [IMG_START] + [IMG_CTX] * (256 * n_tiles) + [IMG_END] + self.post + [IM_END] + [7, 8]

    def chat(self, tokenizer, pixel_values, question, generation_config, num_patches_list=None):
        import torch
        ids = torch.tensor([self.ids(pixel_values.shape[0])])
        out = self.generate(pixel_values=pixel_values, input_ids=ids, attention_mask=torch.ones_like(ids),
                            eos_token_id=IM_END, **generation_config)
        return tokenizer.batch_decode(out, skip_special_tokens=True)[0]

    def generate(self, **kw):
        raise AssertionError("the adapter replaces generate")


def _ivl_adapter(layout=(2, 1, True)):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from eval.models.coords import ImageMeta
    from eval.models.internvl import InternVL
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, rope_theta=10000.0)
    cfg._attn_implementation = "eager"                # what the remote code forces without flash-attn
    lm = Qwen3ForCausalLM(cfg).eval()
    stub = _StubChat(lm, 64)
    ad = InternVL.__new__(InternVL)
    ad.model, ad.tokenizer, ad.tokens_per_tile, ad.side = stub, _IvlTok(), 256, 16
    ad.img_context_token_id, ad.im_end_id, ad.max_new_tokens, ad.name = IMG_CTX, IM_END, 3, "internvl-tiny"
    ad.max_tiles, ad.tile, ad.attn_impl = 12, 448, None
    n_t = layout[0] * layout[1] + int(layout[2])
    pv = torch.randn(n_t, PIX, generator=torch.Generator().manual_seed(13))

    def prep(sample, max_tiles=None):
        m = ImageMeta(orig_w=sample.widths[0], orig_h=sample.heights[0], grid_h=None, grid_w=None)
        m.__dict__["tiles"] = layout
        return pv, [m], [n_t], [(n_t, 16, 16)]
    ad._prepare_tiles = prep
    rec = {"logits": [], "core": []}
    lm.lm_head.register_forward_hook(lambda m, a, out: rec["logits"].append(out.detach().clone()))
    lm.model.register_forward_pre_hook(
        lambda m, a, k: rec["core"].append((k["inputs_embeds"].clone(), k["position_ids"].clone())), with_kwargs=True)
    return ad, stub, pv, rec


def _ivl_run(ad, rec, comp, s):
    rec["logits"].clear(); rec["core"].clear()
    out = ad.generate_compressed(s, False, comp)
    return out, list(rec["logits"]), list(rec["core"])


@pytest.mark.parametrize("policy", ["gather", "reindex"])
def test_given_on_internvl_adapter(tmp_path, monkeypatch, spans_seen, policy):
    torch = pytest.importorskip("torch")
    from eval.models import pruning_utils as pu
    from scripts import make_xarch_sets as xs
    ad, stub, pv, rec = _ivl_adapter()
    s = _sample("v21", 896, 448, BOX_R)
    N = 768
    ids = stub.ids(3)
    L = len(ids)
    vis = [i for i, t in enumerate(ids) if t == IMG_CTX]
    with torch.inference_mode():
        emb = stub.language_model.get_input_embeddings()(torch.tensor([ids])).clone()
        emb[0, vis] = stub.extract_feature(pv).reshape(N, -1)
    rnd = get_method("random", 1 / 9, seed=0, pos_policy=policy)
    a, la, ca = _ivl_run(ad, rec, rnd, s)
    sets = tmp_path / "sets"
    _write(sets / "rnd.jsonl", [{"bench_id": "v21", "keep": a.kept_indices, "n_full": N}])
    monkeypatch.setenv("GRIP_SETS", str(sets))
    b, lb, cb = _ivl_run(ad, rec, get_method("given-rnd", 1 / 9, pos_policy=policy), s)
    assert a.kept_indices == b.kept_indices and a.text == b.text and len(la) == len(lb) > 0
    assert all(torch.equal(x, y) for x, y in zip(la, lb))
    assert all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(ca, cb))
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json()])
    root = tmp_path / "preds"
    _write(root / IVL / "none" / "retain1.jsonl", [_base(IVL, "v21", N)])
    assert xs.main(["--preds", str(root), "--split", str(split), "--sets-out", str(sets), "--models", IVL,
                    "--plans-out", ""]) == 0
    for name in xs.SETS[IVL]:
        _, rows = _load(sets, name)
        keep = rows["v21"]["keep"]
        spans_seen.clear()
        out, logits, core = _ivl_run(ad, rec, get_method(f"given-{name}", 1 / 9, pos_policy=policy), s)
        assert out.kept_indices == keep and out.n_visual_full == N and out.n_visual_kept == len(keep)
        assert out.extra["grids"] == [[3, 16, 16]] and out.extra["tiles"] == [[2, 1, True]]
        assert spans_seen == [(0, N, [(0, N)])]
        keep_seq = pu.sequence_keep_index(L, vis, keep)
        e0, p0 = core[0]
        assert torch.equal(e0, emb[:, keep_seq])                       # the kept tokens' own LLM-input embeddings
        want = keep_seq.view(1, -1) if policy == "gather" else torch.arange(len(keep_seq)).view(1, -1)
        assert torch.equal(p0.long(), want.long())
        for t, (_, p) in enumerate(core[1:], 1):
            assert int(p.reshape(-1)[0]) == int(want.max()) + t
    _, im = _load(sets, "only_gall_ivl_imgtop")
    assert set(range(16)) | set(range(256, 272)) <= set(im["v21"]["keep"]) and set(G_2X1) <= set(im["v21"]["keep"])
    _, ir = _load(sets, "only_gall_ivl_imgtop_rnd")                 # G + 32 random tokens outside TOPROWS, + fill
    r, toprows = ir["v21"], {blk * 256 + c for blk in range(3) for c in range(16)}
    assert (r["k"], r["n_short"], r["n_added"]) == (32, 0, 32) == (im["v21"]["n_added"], 0, 32)
    assert len(r["keep"]) == len(im["v21"]["keep"]) == 86 and set(G_2X1) <= set(r["keep"])
    assert not (set(r["keep"]) - set(G_2X1)) & toprows
