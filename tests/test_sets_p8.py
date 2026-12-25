"""scripts/make_role_sets.py family "dissect" (P8 mechanism dissections; GT roles allowed).

Unit tests on hand-built grids pin each set's exact composition: the frame dissection only_gall_<tok0|corners|topmid|
left|right|topblank|bimgrnd|rndgw> (only_gall's budget and bg-first fill that never takes row 0, n_added, count
matching to only_gall_top with bimgrnd's b_img -> border -> border-distractor tiers and n_short, the blank list), the
before / after decomposition (keep row 0 / token 0, blank_before, count-matched random ctrl_before / ctrl_after as
nested draws, near / far as disjoint k-subsets of the before tokens with n_row0_deleted / row0_mixed, the |before| < gw
skip) and the repair placebo
(rep_rndswap removes exactly rep_addedge's removed tokens and adds as many unkept non-GT tokens) plus the _all break-rate
sets.  On a synthetic preds tree: every set is written with its metadata, roles_p8.plan has lanes r_rp8a..d on the
single-box split with resolvable specs, --families dissect leaves the other plans untouched.
"""
import json
import math
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from eval.methods import get_method
from eval.schema import Sample

MODEL = "qwen2.5-vl-7b"
CELL = 28
OTHERS = ("roles_p2", "roles_p3", "roles_p4", "roles_p5", "roles_p6", "roles_p7")


def _sample(bid, gh, gw, r1, r2, c1, c2, dis=()):
    """Single-box sample whose GT box covers exactly token rows r1..r2 and columns c1..c2 (28-px cells)."""
    box = [c1 * CELL + 2, r1 * CELL + 2, (c2 + 1) * CELL - 2, (r2 + 1) * CELL - 2]
    return Sample(bench_id=bid, dataset="d", image_paths=[f"{bid}.png"], prompt="obj", answers=[box],
                  answer_image_idx=[0], widths=[gw * CELL], heights=[gh * CELL], distractor_boxes=list(dis),
                  n_targets=1)


def _item(mrs, bid, gh, gw, r1, r2, c1, c2, dis=()):
    it = mrs.Item(_sample(bid, gh, gw, r1, r2, c1, c2, dis), gh, gw)
    g = np.arange(gh * gw).reshape(gh, gw)
    assert set(it.G.tolist()) == set(g[r1:r2 + 1, c1:c2 + 1].reshape(-1).tolist())
    return it


def _rows(out, name):
    return {r["bench_id"]: r for r in out[name]["rows"]}


def _roles(it, names):
    return set(it.roles(names).tolist())


# ----------------------------------------------------------------------------- frame dissection

def test_frame_dissect_cells():
    """12 x 15 grid (N = 180, budget 20): 'a' has a 2 x 2 box at rows 4-5 / cols 6-7, 'b' a 2 x 2 box touching row 0
    (rows 0-1 / cols 3-4), 'c' a box over half the image (over budget)."""
    from scripts import make_role_sets as mrs
    gh, gw = 12, 15
    items = [_item(mrs, "a", gh, gw, 4, 5, 6, 7), _item(mrs, "b", gh, gw, 0, 1, 3, 4),
             _item(mrs, "c", gh, gw, 2, 9, 2, 11)]
    out = mrs.fam_dissect_frame(items, 0)
    assert sorted(out) == sorted(f"only_gall_{k}" for k in mrs.DIS_FRAME)
    frame = mrs.fam_frame(items, 0)
    g = np.arange(gh * gw).reshape(gh, gw)
    row0 = set(g[0].tolist())
    for name, d in out.items():
        assert d["family"] == "dissect" and d["policy_hint"] == "both" and d["nominal_ratio"] == pytest.approx(1 / 9)
        assert len(d["rows"]) == len(items)
    top = _rows(frame, "only_gall_top")
    n_short = 0
    for it in items:
        b, G, bg = it.bid, set(it.G.tolist()), _roles(it, ["bg"])
        B = math.ceil(it.N / 9)
        exp = {"tok0": {0}, "corners": {0, gw - 1}, "topmid": set(g[0, 1:-1].tolist()),
               "left": set(g[:, 0].tolist()), "right": set(g[:, -1].tolist()), "topblank": row0}
        for kind, F in exp.items():
            r = _rows(out, f"only_gall_{kind}")[b]
            K = set(r["keep"])
            assert r["keep"] == sorted(K) and r["n_full"] == it.N and r["budget"] == B
            assert G <= K and F <= K, (kind, b)
            named = G | F
            assert r["n_added"] == len(named - G)
            assert r["over_budget"] == int(len(named) > B)
            assert len(K) == max(len(named), B)                     # bg is plentiful: fill tops up to B
            assert K - named <= bg and r["fill_short"] == 0          # fill from bg only
            assert not (K - named) & row0                            # never a row-0 fill token
            assert ("blank" in r) == (kind == "topblank") and "n_match" not in r and "n_bimg" not in r
            if kind == "topmid":
                assert not {0, gw - 1} & (K - G)                     # the corners stay out (not bg)
            if kind in ("left", "right"):
                other = set(g[:, -1 if kind == "left" else 0].tolist())
                assert not (other - G) & K                           # the opposite column stays out
        # topblank = only_gall_top's keep (same fill draws), row-0 tokens outside the GT box blanked
        tb = _rows(out, "only_gall_topblank")[b]
        assert tb["keep"] == top[b]["keep"] and tb["blank"] == sorted(row0 - G)
        assert set(tb["blank"]) <= set(tb["keep"]) and not set(tb["blank"]) & G
        # placebos of only_gall_top: k = |row 0 minus GT| tokens outside row 0
        k = len(row0 - G)
        bim = _roles(it, ["b_img"]) - row0
        border = (set(g[-1].tolist()) | set(g[:, 0].tolist()) | set(g[:, -1].tolist())) - row0 - G
        for kind in ("bimgrnd", "rndgw"):
            r = _rows(out, f"only_gall_{kind}")[b]
            K = set(r["keep"])
            ext, _, info = mrs.dissect_extra(it, kind, mrs.rng_for(b, 0))
            ext = set(ext.tolist())
            pool = (bim | border) if kind == "bimgrnd" else set(range(it.N)) - G - row0
            assert r["n_match"] == info["n_match"] == k and r["n_added"] == len(ext) == min(k, len(pool))
            if kind == "bimgrnd":                                      # b_img first, then the other border cells
                assert r["n_bimg"] == info["n_bimg"] == len(ext & bim) == min(k, len(bim))
                assert r["n_border_d"] == info["n_border_d"] == 0                 # no distractors here
            else:
                assert "n_bimg" not in r and "n_border_d" not in r
            assert G <= K and ext <= K and ext <= pool and not ext & G
            assert len(K) == max(len(G) + len(ext), B) and K - G - ext <= bg
            n_short += len(ext) < k
            assert not (K - G) & row0                                  # nothing of row 0 comes in
    assert n_short == 0 and out["only_gall_bimgrnd"]["n_short"] == out["only_gall_rndgw"]["n_short"] == 0
    assert "n_short" not in out["only_gall_tok0"]
    # 'c': only 9 b_img outside row 0 (the box's rows / columns / ring take the rest); 6 more border cells top it up
    c = _rows(out, "only_gall_bimgrnd")["c"]
    assert c["n_bimg"] == 9 and c["n_added"] == c["n_match"] == gw
    assert _rows(out, "only_gall_topblank")["b"]["blank"] == sorted(set(range(gw)) - {3, 4})
    assert _rows(out, "only_gall_bimgrnd")["a"]["n_match"] == gw
    assert _rows(out, "only_gall_bimgrnd")["b"]["n_match"] == gw - 2
    assert _rows(out, "only_gall_tok0")["c"]["over_budget"] == 1
    assert _rows(out, "only_gall_corners")["a"]["n_added"] == 2 and _rows(out, "only_gall_tok0")["a"]["n_added"] == 1
    # the corner token 0 already in the GT box adds nothing
    it0 = _item(mrs, "z", gh, gw, 0, 1, 0, 1)
    assert _rows(mrs.fam_dissect_frame([it0], 0), "only_gall_tok0")["z"]["n_added"] == 0


def test_frame_placebo_short_pool():
    """A box over every non-row-0 token leaves no pool at all: both placebos add none and count as short."""
    from scripts import make_role_sets as mrs
    it = _item(mrs, "w", 6, 6, 1, 5, 0, 5)
    out = mrs.fam_dissect_frame([it], 0)
    r = _rows(out, "only_gall_bimgrnd")["w"]
    assert r["n_match"] == 6 and r["n_added"] == 0 and r["n_bimg"] == 0
    r = _rows(out, "only_gall_rndgw")["w"]
    assert r["n_added"] == 0                              # every non-row-0 token is GT
    assert out["only_gall_bimgrnd"]["n_short"] == out["only_gall_rndgw"]["n_short"] == 1


def test_frame_placebo_border_fallback():
    """8 x 8, box rows 1-6 / cols 1-6: its ring covers the whole border, so there is no b_img at all; bimgrnd takes
    gw = 8 border cells outside row 0 instead (bottom row, columns 0 / 7); the distractor at (7, 7) comes last and is
    not needed.  6 x 6, box rows / cols 1-4 with distractors over columns 0 and 5 (rows 1-5): only 4 non-d border cells
    outside row 0, so 2 distractor cells complete k = 6 (n_border_d)."""
    from scripts import make_role_sets as mrs
    gh = gw = 8
    it = _item(mrs, "v", gh, gw, 1, 6, 1, 6, dis=[[7 * CELL + 2, 7 * CELL + 2, 8 * CELL - 2, 8 * CELL - 2]])
    assert not len(it.idx["b_img"]) and it.Rf[63] == mrs.ROLES["d"]
    g = np.arange(gh * gw).reshape(gh, gw)
    border = (set(g[-1].tolist()) | set(g[:, 0].tolist()) | set(g[:, -1].tolist())) - set(range(gw)) - {63}
    r = _rows(mrs.fam_dissect_frame([it], 0), "only_gall_bimgrnd")["v"]
    K = set(r["keep"])
    assert r["n_match"] == r["n_added"] == gw and r["n_bimg"] == 0 and r["n_border_d"] == 0
    assert K - set(it.G.tolist()) <= border and 63 not in K
    it = _item(mrs, "t", 6, 6, 1, 4, 1, 4, dis=[[2, CELL + 2, CELL - 2, 6 * CELL - 2],
                                                 [5 * CELL + 2, CELL + 2, 6 * CELL - 2, 6 * CELL - 2]])
    d = _roles(it, ["d"])
    assert d == {6 * i for i in range(1, 6)} | {6 * i + 5 for i in range(1, 6)} and not len(it.idx["b_img"])
    r = _rows(mrs.fam_dissect_frame([it], 0), "only_gall_bimgrnd")["t"]
    ext = set(r["keep"]) - set(it.G.tolist())
    assert r["n_match"] == r["n_added"] == 6 and r["n_bimg"] == 0 and r["n_border_d"] == 2
    assert {31, 32, 33, 34} <= ext and len(ext & d) == 2


def test_frame_fill_no_row0():
    """6 x 6, one-cell box at (3, 3) inside a distractor over rows / cols 1-4: no bg, so the fill (budget 4) falls to
    b_img -- never in row 0, whatever the named part."""
    from scripts import make_role_sets as mrs
    it = _item(mrs, "u", 6, 6, 3, 3, 3, 3, dis=[[1 * CELL + 2, 1 * CELL + 2, 5 * CELL - 2, 5 * CELL - 2]])
    assert not len(it.idx["bg"])
    out = mrs.fam_dissect_frame([it], 0)
    for kind in ("tok0", "corners", "left", "right", "bimgrnd", "rndgw"):
        r = _rows(out, f"only_gall_{kind}")["u"]
        named = set(it.G.tolist()) | set(mrs.dissect_extra(it, kind, mrs.rng_for("u", 0))[0].tolist())
        fill = set(r["keep"]) - named
        assert len(r["keep"]) == max(len(named), 4) and r["fill_short"] == len(fill), kind   # all fill past bg
        assert not fill & set(range(6)), kind
    r = _rows(out, "only_gall_tok0")["u"]
    assert set(r["keep"]) & set(range(6)) == {0} and r["fill_short"] == 2


# ----------------------------------------------------------------------------- before / after decomposition

def test_before_after_cells():
    """12 x 15: 'a' box rows 4-5 / cols 6-7 (first GT token 66, last 82), 'b' box in row 0 (|before| = 3 < gw:
    skipped by near / far only), 'c' box rows 10-11 / cols 6-7 (|before| = 156, k capped at 3 gw = 45), 'e' box rows
    1-2 / cols 6-7 (|before| = 21 < 2 gw, k = 10: near reaches row 0, far takes only part of it -> row0_mixed)."""
    from scripts import make_role_sets as mrs
    gh, gw = 12, 15
    items = [_item(mrs, "a", gh, gw, 4, 5, 6, 7), _item(mrs, "b", gh, gw, 0, 1, 3, 4),
             _item(mrs, "c", gh, gw, 10, 11, 6, 7), _item(mrs, "e", gh, gw, 1, 2, 6, 7)]
    out = mrs.fam_dissect_ba(items, 0)
    assert sorted(out) == sorted(mrs.DIS_BA)
    for name, d in out.items():
        assert d["family"] == "dissect" and d["policy_hint"] == "gather" and d["nominal_ratio"] == 1.0
        if name in ("loro_before_near", "loro_before_far"):
            assert d["skipped"] == {"before_lt_gw": 1} and {r["bench_id"] for r in d["rows"]} == {"a", "c", "e"}
            assert d["row0_mixed"] == 1
        else:
            assert "skipped" not in d and "row0_mixed" not in d and len(d["rows"]) == 4
    N = gh * gw
    full = set(range(N))
    first = {"a": 66, "b": 3, "c": 156, "e": 21}
    last = {"a": 82, "b": 19, "c": 172, "e": 37}
    for it in items:
        b, G = it.bid, set(it.G.tolist())
        before, after = set(range(first[b])), set(range(last[b] + 1, N))
        non_g = full - G
        k0 = _rows(out, "loro_before_keep0")[b]
        assert full - set(k0["keep"]) == before - set(range(gw)) and k0["n_deleted"] == len(before - set(range(gw)))
        kt = _rows(out, "loro_before_keeptok0")[b]
        assert full - set(kt["keep"]) == before - {0} and kt["n_before"] == len(before)
        bb = _rows(out, "blank_before")[b]
        assert bb["keep"] == list(range(N)) and bb["blank"] == sorted(before)
        for key, ref in (("ctrl_before", before), ("ctrl_after", after)):
            r = _rows(out, key)[b]
            dele = full - set(r["keep"])
            assert len(dele) == r["n_deleted"] == len(ref) and dele <= non_g and G <= set(r["keep"])
            assert r["n_in_role"] == len(dele & ref)
        if b == "b":
            continue
        k = min(len(before) // 2, 3 * gw)
        near = full - set(_rows(out, "loro_before_near")[b]["keep"])
        far = full - set(_rows(out, "loro_before_far")[b]["keep"])
        assert len(near) == len(far) == k and near <= before and far <= before and not near & far
        assert near == set(range(first[b] - k, first[b])) and far == set(range(k))
        assert _rows(out, "loro_before_near")[b]["n_deleted"] == k
        row0 = set(range(gw))
        assert _rows(out, "loro_before_near")[b]["n_row0_deleted"] == len(near & row0)
        assert _rows(out, "loro_before_far")[b]["n_row0_deleted"] == len(far & row0)
    assert min(66 // 2, 45) == 33 and min(156 // 2, 45) == 45 and min(21 // 2, 45) == 10
    for b in ("a", "c"):                                     # |before| >= 2 gw: far takes all of row 0, near none
        assert _rows(out, "loro_before_far")[b]["n_row0_deleted"] == gw
        assert _rows(out, "loro_before_near")[b]["n_row0_deleted"] == 0
    assert _rows(out, "loro_before_near")["e"]["n_row0_deleted"] == 4      # tokens 11-14
    assert _rows(out, "loro_before_far")["e"]["n_row0_deleted"] == 10     # tokens 0-9
    # ctrl_before / ctrl_after: one permutation per sample (nested draws, as in ctrl)
    for b in "ace":
        db = full - set(_rows(out, "ctrl_before")[b]["keep"])
        da = full - set(_rows(out, "ctrl_after")[b]["keep"])
        assert db <= da or da <= db
    # the ctrl draws differ from the role itself (uniform over non-GT tokens)
    assert _rows(out, "ctrl_before")["c"]["n_in_role"] < 156
    # loro_before_keep0 of a box in row 0 deletes nothing
    assert _rows(out, "loro_before_keep0")["b"]["n_deleted"] == 0


# ----------------------------------------------------------------------------- repair placebo / break rates

def _pr(K, N, boxes):
    return dict(kept_indices=sorted(int(i) for i in K), n_visual_tokens_full=N, boxes=boxes, format_ok=True)


def test_rndswap_and_all():
    """10 x 12 grids; official fastv_kpid / divprune_kpid sets at 2/9 and 1/9 that miss part of the GT box."""
    from scripts import make_role_sets as mrs
    gh, gw = 10, 12
    N = gh * gw
    items = [_item(mrs, f"s{i}", gh, gw, 2 + i % 3, 5 + i % 3, 3 + i % 4, 6 + i % 4) for i in range(8)]
    rng = np.random.default_rng(3)
    P, base_fate = {}, {}
    for it in items:
        base_fate[it.bid] = "wrong_location" if it.bid == "s7" else "right"
    for m in mrs.METHODS:
        P[f"{m}_kpid"] = {}
        for r in mrs.REP_R.values():
            rows = {}
            for i, it in enumerate(items):
                K = rng.choice(N, size=math.ceil(N * r), replace=False)
                bad = (i + len(m)) % 3 != 0 or i == 7
                rows[it.bid] = _pr(K, N, [[0, 0, 5, 5]] if bad else it.s.answers)
            P[f"{m}_kpid"][r] = rows
    rep = mrs.fam_repair(items, 0, P, base_fate)
    out = mrs.fam_dissect_rep(items, 0, P, base_fate)
    assert len(out) == len(mrs.DIS_REP) * len(mrs.METHODS) * len(mrs.REP_R)
    n_swapped = n_right_all = 0
    for m in mrs.METHODS:
        for rl, r in mrs.REP_R.items():
            for k in mrs.DIS_REP:
                d = out[f"rep_{k}_{m}_{rl}"]
                assert d["family"] == "dissect" and d["policy_hint"] == "gather" and d["method"] == m
                assert d["source_tag"] == f"{m}_kpid" and d["subset"] == (k == "rndswap")
                assert d["nominal_ratio"] == pytest.approx(r)
            edge = _rows(rep, f"rep_addedge_{m}_{rl}")
            addg = _rows(rep, f"rep_addg_{m}_{rl}")
            rnd = _rows(out, f"rep_rndswap_{m}_{rl}")
            ea, ga = _rows(out, f"rep_addedge_all_{m}_{rl}"), _rows(out, f"rep_addg_all_{m}_{rl}")
            assert set(rnd) == set(edge) and set(ea) == set(ga) == {it.bid for it in items}
            assert "s7" not in rnd and "s7" in ea                         # base-wrong samples only in _all
            for it in items:
                b = it.bid
                K = set(P[f"{m}_kpid"][r][b]["kept_indices"])
                G = set(it.G.tolist())
                for allrows, ref in ((ea, edge), (ga, addg)):
                    a = allrows[b]
                    off_right = P[f"{m}_kpid"][r][b]["boxes"] == it.s.answers
                    assert a["base_fate"] == base_fate[b] and (a["off_fate"] == "right") == off_right
                    assert (b in edge) == (base_fate[b] == "right" and not off_right)
                    if b in ref:                                          # the same construction as rep_add*
                        assert a["keep"] == ref[b]["keep"] and a["n_added"] == ref[b]["n_added"]
                assert _roles(it, ["g_edge"]) <= set(ea[b]["keep"]) and G <= set(ga[b]["keep"])
                n_right_all += ea[b]["off_fate"] == "right" and ea[b]["base_fate"] == "right"
                if b not in rnd:
                    continue
                e, x = edge[b], rnd[b]
                ke, kx = set(e["keep"]), set(x["keep"])
                assert K - kx == K - ke and x["n_removed"] == e["n_removed"]  # exactly rep_addedge's removal
                added = kx - K
                assert len(added) == x["n_added"] == x["n_added_edge"] == e["n_added"]
                assert not added & G and not added & K and len(kx) == len(ke)
                n_swapped += bool(added)
    assert n_swapped > 0 and n_right_all > 0


# ----------------------------------------------------------------------------- main(): files and plans

GRIDS = [(12, 16), (14, 20), (10, 10), (16, 12), (11, 17), (18, 24), (9, 13), (13, 13)]


def _build(tmp_path, mrs):
    rng = np.random.default_rng(1)
    samples = []
    for i, (gh, gw) in enumerate(GRIDS):
        samples.append(_sample(f"s{i}", gh, gw, i % 4, i % 4 + 2, 2 + i % 3, 4 + i % 3,
                               dis=[[(gw - 3) * CELL, (gh - 3) * CELL, gw * CELL - 5, gh * CELL - 5]] if i % 2 else []))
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
    write("none", 1.0, [dict(bench_id=s.bench_id, model=MODEL, method="none", retain=1.0, raw_text="",
                             boxes=s.answers, n_visual_tokens_full=gh * gw, visual_grids=[[1, gh, gw]])
                        for s, (gh, gw) in zip(samples, GRIDS)])
    for m in mrs.METHODS:
        for r in mrs.REP_R.values():
            rows = []
            for i, (s, (gh, gw)) in enumerate(zip(samples, GRIDS)):
                N = gh * gw
                kept = sorted(rng.choice(N, size=math.ceil(N * r), replace=False).tolist())
                rows.append(dict(bench_id=s.bench_id, model=MODEL, method=f"{m}_kpid", retain=r,
                                 keep_position_ids=True, raw_text="",
                                 boxes=[[0, 0, 3, 3]] if rng.random() < 0.5 else s.answers, kept_indices=kept,
                                 n_visual_tokens_full=N, visual_grids=[[1, gh, gw]]))
            write(f"{m}_kpid", r, rows)
    return split, root, samples


def _run(mrs, split, root, sets, subsets, plans, families=("dissect",)):
    return mrs.main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--sets-out", str(sets),
                     "--splits-out", str(subsets), "--plans-out", str(plans), "--families", *families])


def _load(sets, name):
    lines = [json.loads(l) for l in open(sets / f"{name}.jsonl", encoding="utf-8")]
    assert lines[0]["_meta"]["set"] == name and lines[0]["_meta"]["n"] == len(lines) - 1
    return lines[0]["_meta"], {r["bench_id"]: r for r in lines[1:]}


def _names(mrs):
    return list(mrs.all_set_names(["dissect"]))


def test_dissect_main_and_plan(tmp_path, monkeypatch, capsys):
    from scripts import make_role_sets as mrs
    split, root, samples = _build(tmp_path, mrs)
    sets, subsets, plans = tmp_path / "sets", tmp_path / "sub", tmp_path / "plans"
    plans.mkdir()
    for p in OTHERS:
        (plans / f"{p}.plan").write_bytes(b"sentinel\n")
    assert _run(mrs, split, root, sets, subsets, plans) == 0
    assert "population: 8 " in capsys.readouterr().out
    assert all((plans / f"{p}.plan").read_bytes() == b"sentinel\n" for p in OTHERS)
    names = _names(mrs)
    assert len(names) == 8 + 7 + 3 * 3 * 2 == 33
    assert sorted(p.name[:-6] for p in sets.glob("*.jsonl")) == sorted(names)
    bids = {s.bench_id for s in samples}
    for n in names:
        meta, rows = _load(sets, n)
        assert meta["family"] == "dissect" and meta["seed"] == 0
        if n.startswith("only_gall_"):
            assert meta["policy_hint"] == "both" and meta["nominal_ratio"] == pytest.approx(1 / 9) and set(rows) == bids
        elif n.startswith("rep_"):
            assert meta["policy_hint"] == "gather" and meta["method"] in mrs.METHODS
            if "_all_" in n:
                assert set(rows) == bids and not (subsets / f"{n}.jsonl").exists()
            else:
                assert (subsets / f"{n}.jsonl").exists()
                sub = [json.loads(l)["bench_id"] for l in open(subsets / f"{n}.jsonl", encoding="utf-8")]
                assert sorted(sub) == sorted(rows)
        else:
            assert meta["policy_hint"] == "gather" and meta["nominal_ratio"] == 1.0
    # rep_rndswap's samples = the repair family's rep_addedge samples (built by fam_repair on the same tree)
    P = mrs.load_preds(root, MODEL)
    items, base_fate, _ = mrs.population(str(split), P, MODEL)
    rep = mrs.fam_repair(items, 0, P, base_fate)
    for m in mrs.METHODS:
        for rl in mrs.REP_R:
            _, rnd = _load(sets, f"rep_rndswap_{m}_{rl}")
            assert set(rnd) == {r["bench_id"] for r in rep[f"rep_addedge_{m}_{rl}"]["rows"]}
    # plan: LF, 4 lanes r_rp8a..d on the single-box split, every dissect spec once, specs resolvable
    raw = (plans / "roles_p8.plan").read_bytes()
    assert b"\r" not in raw and raw.startswith(b"# P8 ")
    text = raw.decode().splitlines()
    lanes = [l for l in text if l.strip() and not l.startswith("#")]
    assert len(lanes) == 4
    seen = []
    for i, lane in enumerate(lanes):
        w = shlex.split(lane)
        assert w[0] == "GRIP_SETS=$E/sets" and w[1] == "scripts/chain_slurm3.sh" and w[2] == MODEL
        assert w[4] == "$E/data/v2_dev_singlebox.jsonl" and w[5] == "$E/preds/v2_roles" and w[6] == f"r_rp8{'abcd'[i]}"
        seen += w[7:]
    lines = (sets / "PLAN_LINES.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(seen) == sorted(lines) and len(lines) == len(names)
    cells = sum(1 if "--kpid on" in x else 2 for x in seen)
    assert cells == 8 * 2 + 7 + 18 == 41 and f"{cells} cells, 4 lanes" in text[0]
    monkeypatch.setenv("GRIP_SETS", str(sets))
    for spec in seen:
        method, extra = spec.split(":", 1)
        assert re.fullmatch(r"(late(2|16)-)?given-[a-z0-9_]+", method), spec
        name = method.split("given-", 1)[1]
        if name.startswith("rep_"):
            m = name.split("_")[-3]
            assert method.startswith(mrs.PIPE[m] + "given-") and extra == f"--ratios {mrs.ratio_str(mrs.REP_R[name[-3:]])} --kpid on"
        elif name.startswith("only_gall_"):
            assert method == f"given-{name}" and extra == "--ratios 0.1111111111"
        else:
            assert method == f"given-{name}" and extra == "--ratios 1 --kpid on"
        r = float(extra.split()[1])
        c = get_method(method, r)
        assert c.bench_ids is not None and c.always_apply is True
    for spec in ("given-only_gall_topblank:--ratios 0.1111111111", "given-blank_before:--ratios 1 --kpid on",
                 "given-loro_before_near:--ratios 1 --kpid on",
                 "late2-given-rep_rndswap_fastv_2_9:--ratios 0.2222222222 --kpid on",
                 "late16-given-rep_addedge_all_ivcprune_1_9:--ratios 0.1111111111 --kpid on",
                 "given-rep_addg_all_divprune_1_9:--ratios 0.1111111111 --kpid on"):
        assert spec in seen, spec

