"""scripts/make_role_sets.py families "mech" (P9 row-0 mechanism E0-E3) and "strip" (P10 = E8, GT-free).

Unit tests on hand-built grids pin every mech set: E0 (divgw / ivcgw = GT + only_gall_rndgw's own fill, token for
token, + an online add of n = k, so they differ from rndgw only in its k extras; divfill's add n = max(B, |G| + k) - |G|
with add_short, so the count-matched 2 x 2 has final sizes divfill = rndgw, divfilltop = only_gall_top, both
max(B, |G| + k) unless short), E1 (keep = only_gall_top's keep token for token, rndgwrev = only_gall_rndgw's; orders
are permutations of the keep; pos_src / copy_src targets; e1_bottom's non-row-0 fill), E2 / E3 (block keys, query
classes and layer ranges, --n-layers; the count-matched rndgw placebo = only_gall_rndgw with its k extras blocked,
n_short; no e2_*_rnd placebo; the e3_noop kernel no-op = TOPKEEP + an empty block on every layer), R0' never
holds a GT token, k = 0 lines stay as no-ops; and every strip arm (removed / added counts, added tokens never in
R0 U LR U K, strip_rnd / rndb never remove a row-0 or last-row token, nested adds, skips and n_short).  On a synthetic
preds tree: main() writes every set with its metadata, roles_p9 / roles_p10 have lanes r_rp9a..d / r_rp10a..d on the
single-box split with resolvable specs, --strip-methods / --strip-ratios restrict roles_p10 only, the mech / strip
families are not in the --families default and leave the other plans untouched.
"""
import json
import math
import re
import shlex
from pathlib import Path

import numpy as np
import pytest

from eval.methods import get_method
from test_sets_p8 import _item, _rows

MODEL = "qwen2.5-vl-7b"
OTHERS = ("roles_p2", "roles_p3", "roles_p4", "roles_p5", "roles_p6", "roles_p7", "roles_p8")
OPS = ("add", "order", "pos_src", "copy_src", "block")


def _grid_sets(it):
    g = np.arange(it.N).reshape(it.gh, it.gw)
    G = set(it.G.tolist())
    return g, G, set(g[0].tolist()), set(g[-1].tolist())


def _ops(r):
    return {k for k in OPS if k in r}


# ----------------------------------------------------------------------------- mech

def _mech_items(mrs):
    """12 x 15 (N = 180, B = 20): 'a' box rows 4-5 / cols 6-7 (TOPKEEP's fill: 1 token); 'b' box touching row 0
    (rows 0-1 / cols 3-4, k = 13); 'c' a box over half the image (over budget); 'z' a box over the two top rows
    (k = 0); 'w' 6 x 6 with the box over every non-row-0 token (no fill at all); 'v' 16 x 8, a one-cell box inside a
    distractor over columns 1-6 / rows 2-14 (fills past bg); 't' 30 x 10 (B = 34: TOPKEEP's fill of 20 covers k = 10)."""
    return [_item(mrs, "a", 12, 15, 4, 5, 6, 7), _item(mrs, "b", 12, 15, 0, 1, 3, 4),
            _item(mrs, "c", 12, 15, 2, 9, 2, 11), _item(mrs, "z", 12, 15, 0, 1, 0, 14),
            _item(mrs, "w", 6, 6, 1, 5, 0, 5),
            _item(mrs, "v", 16, 8, 8, 8, 3, 3, dis=[[1 * 28 + 2, 2 * 28 + 2, 7 * 28 - 2, 15 * 28 - 2]]),
            _item(mrs, "t", 30, 10, 10, 11, 4, 5)]


def test_mech_cells():
    from scripts import make_role_sets as mrs
    items = _mech_items(mrs)
    out = mrs.fam_mech(items, 0)
    assert list(out) == mrs.MECH and len(mrs.MECH) == 4 + 9 + 8 + 5 == 26
    assert mrs.E2_PLACEBO == ["e2_img_rndgw", "e2_txt_rndgw"] and mrs.MECH_E3[-1] == "e3_noop"
    assert not {"e2_img_rnd", "e2_txt_rnd"} & set(mrs.MECH)
    top = _rows(mrs.fam_frame(items, 0), "only_gall_top")
    rndgw = _rows(mrs.fam_dissect_frame(items, 0), "only_gall_rndgw")
    og = _rows(mrs.fam_only(items, 0), "only_gall")
    for name, d in out.items():
        assert d["family"] == "mech" and d["policy_hint"] == "gather" and d["nominal_ratio"] == pytest.approx(1 / 9)
        assert len(d["rows"]) == len(items)
        assert d["exp"] == ("E0" if name.startswith("only_gall_") else name[:2].upper())
        assert ("n_layers" in d) == name.startswith(("e2_", "e3_")) and d.get("n_layers", 28) == 28
        assert ("n_short" in d) == name.endswith("_rndgw") and ("add_short" in d) == (name == "only_gall_divfill")
        for r in d["rows"]:
            assert json.loads(json.dumps(r)) == r                     # plain ints / lists only
            assert not ("add" in r and "order" in r) and len(_ops(r)) <= 1
            assert r["keep"] == sorted(set(r["keep"])) and r["n_full"] == r["gh"] * r["gw"]
    n_short_gw = n_add_short = 0
    for it in items:
        b = it.bid
        g, G, R0, LR = _grid_sets(it)
        gh, gw, N = it.gh, it.gw, it.N
        B = math.ceil(N / 9)
        R0p = sorted(R0 - G)
        k = len(R0p)
        mid_r = gh // 2
        assert not set(R0p) & G
        rows = {name: _rows(out, name)[b] for name in mrs.MECH}
        for name, r in rows.items():
            assert (r["k"], r["gh"], r["gw"]) == (k, gh, gw), name
            assert ("mid_r" in r) == (name in ("e1_topposmid", "e1_topcopymid"))
        # E0: G + only_gall_rndgw's own fill F (rndgw = G U X U F, X = its k random non-row-0 non-GT extras, the
        # generator's first draw), the add n = k in place of X
        bg = set(it.roles(["bg"]).tolist())
        rw = rndgw[b]
        X = set(mrs.dissect_extra(it, "rndgw", mrs.rng_for(b, 0))[0].tolist())
        F = set(rw["keep"]) - G - X
        assert X <= set(rw["keep"]) and len(X) == rw["n_added"] and not X & (G | R0) and not F & (G | R0)
        for rule in ("div", "ivc"):
            r = rows[f"only_gall_{rule}gw"]
            K = set(r["keep"])
            assert K == G | F and len(r["keep"]) == len(G) + len(F)              # exactly rndgw's fill
            assert len(F) == max(0, B - len(G) - k) or len(X) < k
            assert r["add"] == {"rule": rule, "n": k, "exclude": []} and r["n_match"] == k and r["budget"] == B
            assert r["fill_short"] == rw["fill_short"] == len(F - bg) and (F <= bg or b == "v")
            if len(X) == k:
                assert len(K) + k == len(rw["keep"]) == max(B, len(G) + k)
        assert rows["only_gall_divgw"]["keep"] == rows["only_gall_ivcgw"]["keep"]       # one fill draw
        r = rows["only_gall_divfill"]
        n_div = max(B, len(G) + k) - len(G)
        assert r["keep"] == sorted(G) and r["add"] == {"rule": "div", "n": n_div, "exclude": list(range(gw))}
        assert r["add_short"] == max(0, n_div - (N - len(G | R0))) and r["budget"] == B
        n_add_short += r["add_short"] > 0
        r = rows["only_gall_divfilltop"]
        assert r["keep"] == sorted(G | R0) and "add_short" not in r
        assert r["add"] == {"rule": "div", "n": max(0, B - len(G | R0)), "exclude": list(range(gw))}

        def final(r):                     # |keep| after the online add: n capped by the candidates
            return len(r["keep"]) + min(r["add"]["n"], N - len(set(r["keep"]) | set(r["add"]["exclude"])))
        # count-matched 2 x 2: divfill ~ only_gall_rndgw (also when short), divfilltop ~ only_gall_top
        a_short = rows["only_gall_divfill"]["add_short"]
        assert final(rows["only_gall_divfill"]) == len(rw["keep"]) == len(G) + n_div - a_short
        assert final(rows["only_gall_divfilltop"]) == len(top[b]["keep"]) == max(B, len(G | R0)) == max(B, len(G) + k)
        assert final(rows["only_gall_divfill"]) == max(B, len(G) + k) - a_short
        assert (a_short > 0) == (len(X) < k)              # short only where rndgw's extras are (B <= N / 2)
        assert final(rows["only_gall_divgw"]) == len(rw["keep"]) or len(X) < k
        # E1 / E2 / E3: TOPKEEP token for token (the rndgw placebos: RNDGWKEEP); orders are permutations of the keep
        T = top[b]["keep"]
        for name, r in rows.items():
            if name.startswith(("e1_top", "e2_", "e3_")):
                assert r["keep"] == (rw["keep"] if name.endswith("_rndgw") else T), name
            if "order" in r:
                assert sorted(r["order"]) == r["keep"] and len(r["order"]) == len(r["keep"]), name
        rest = [i for i in T if i not in set(R0p)]
        assert rows["e1_toplast"]["order"] == rest + R0p
        assert rows["e1_toprev"]["order"] == T[::-1]
        assert rows["e1_rndgwrev"]["keep"] == rw["keep"] and rows["e1_rndgwrev"]["order"] == rw["keep"][::-1]
        mid = [[c, mid_r * gw + c] for c in R0p]
        last = [[c, (gh - 1) * gw + c] for c in R0p]
        assert rows["e1_topposmid"]["pos_src"] == mid and rows["e1_topposmid"]["mid_r"] == mid_r
        assert rows["e1_topposlast"]["pos_src"] == last
        assert rows["e1_topcopylast"]["copy_src"] == last
        assert rows["e1_topcopymid"]["copy_src"] == mid and rows["e1_topcopymid"]["mid_r"] == mid_r
        for name in ("e1_topposmid", "e1_topposlast", "e1_topcopylast", "e1_topcopymid"):
            src = rows[name].get("pos_src", rows[name].get("copy_src"))
            tgt = [i for i, _ in src]
            assert len(set(tgt)) == len(tgt) and set(tgt) <= set(T) and not set(tgt) & G and set(tgt) <= R0
            assert all(0 <= j < N for _, j in src)
        # e1_bottom: G U LR + non-row-0 fill to B; bottomfirst = its keep with LR' first
        bt, bf = rows["e1_bottom"], rows["e1_bottomfirst"]
        Kb = set(bt["keep"])
        named = G | LR
        assert named <= Kb and not (Kb - named) & R0 and not _ops(bt)
        assert len(Kb) == max(len(named), B) and bt["over_budget"] == int(len(named) > B) and bt["budget"] == B
        assert bt["kL"] == len(LR - G) and bf["keep"] == bt["keep"]
        LRp = sorted(LR - G)
        assert bf["order"] == LRp + [i for i in bt["keep"] if i not in set(LRp)]
        # E2: keys R0', layers all / lo / hi (no e2_*_rnd placebo)
        for q, qn in (("img", "image"), ("txt", "text")):
            for s, lohi in (("all", [0, 28]), ("lo", [0, 14]), ("hi", [14, 28])):
                assert rows[f"e2_{q}_{s}"]["block"] == [{"keys": R0p, "queries": qn, "layers": lohi}]
        # count-matched placebo: RNDGWKEEP with its extras X blocked (G + |X| blocked + fill, as TOPKEEP with R0')
        for q, qn in (("img", "image"), ("txt", "text")):
            r = rows[f"e2_{q}_rndgw"]
            assert r["keep"] == rw["keep"] and r["block"] == [{"keys": sorted(X), "queries": qn, "layers": [0, 28]}]
            assert r["n_short"] == k - len(X) == k - rw["n_added"]
            assert set(r["block"][0]["keys"]) == set(r["keep"]) - set(rows["only_gall_divgw"]["keep"])
        n_short_gw += len(X) < k
        for kk in mrs.E3_K:
            assert rows[f"e3_k{kk}"]["block"] == [{"keys": R0p, "queries": "all", "layers": [kk, 28]}]
        # kernel no-op: TOPKEEP + an empty block on every layer
        assert rows["e3_noop"]["block"] == [{"keys": [], "queries": "all", "layers": [0, 28]}]
        assert rows["e3_noop"]["keep"] == T and set(rows["e3_noop"]) == set(rows["e3_k0"])      # same fields
    assert out["e2_img_rndgw"]["n_short"] == out["e2_txt_rndgw"]["n_short"] == n_short_gw == 1     # w only
    assert out["only_gall_divfill"]["add_short"] == n_add_short == 1                               # w only
    w = {name: _rows(out, name)["w"] for name in ("e2_img_rndgw", "only_gall_divfill")}
    assert w["e2_img_rndgw"]["k"] == 6 and w["e2_img_rndgw"]["n_short"] == 6 and w["e2_img_rndgw"]["block"][0]["keys"] == []
    assert w["only_gall_divfill"]["add"]["n"] == 6 and w["only_gall_divfill"]["add_short"] == 6    # no candidate at all
    # the rndgw placebo blocks all k keys, also where TOPKEEP's fill (the dropped rnd placebo's pool) is short (a: 1
    # token, b: 3) or empty (c: over budget)
    for b in ("a", "b", "c", "t"):
        k = _rows(out, "e2_img_rndgw")[b]["k"]
        assert len(_rows(out, "e2_img_rndgw")[b]["block"][0]["keys"]) == k and _rows(out, "e2_img_rndgw")[b]["n_short"] == 0
        assert _rows(out, "only_gall_divfill")[b]["add_short"] == 0
    # c (over budget): divfill is sized as rndgw (|G| + k), not as only_gall (|G|)
    dc = _rows(out, "only_gall_divfill")["c"]
    assert len(dc["keep"]) + dc["add"]["n"] == len(rndgw["c"]["keep"]) == len(og["c"]["keep"]) + 15 == 95
    assert _rows(out, "e1_toplast")["b"]["k"] == 13 and _rows(out, "e1_toplast")["a"]["k"] == 15
    # k = 0: the lines stay, as no-op manipulations
    z = {name: _rows(out, name)["z"] for name in mrs.MECH}
    assert all(r["k"] == 0 for r in z.values())
    assert z["e1_topposmid"]["pos_src"] == [] and z["e1_topcopylast"]["copy_src"] == []
    assert z["e1_toplast"]["order"] == z["e1_toplast"]["keep"] and z["e3_k8"]["block"][0]["keys"] == []
    assert z["e3_noop"]["block"] == [{"keys": [], "queries": "all", "layers": [0, 28]}]
    assert z["only_gall_divgw"]["add"]["n"] == 0


def test_mech_layers_and_seed():
    from scripts import make_role_sets as mrs
    items = _mech_items(mrs)[:2]
    out = mrs.fam_mech(items, 0, n_layers=36)
    assert out["e2_img_lo"]["n_layers"] == 36
    r = _rows(out, "e2_txt_hi")["a"]["block"][0]
    assert r["layers"] == [18, 36] and _rows(out, "e2_img_lo")["a"]["block"][0]["layers"] == [0, 18]
    assert _rows(out, "e3_k16")["a"]["block"][0]["layers"] == [16, 36]
    assert _rows(out, "e3_noop")["a"]["block"] == [{"keys": [], "queries": "all", "layers": [0, 36]}]
    assert out["e3_noop"]["n_layers"] == 36
    with pytest.raises(ValueError):
        mrs.fam_mech(items, 0, n_layers=16)
    # another seed: TOPKEEP follows only_gall_top at that seed
    o1 = mrs.fam_mech(items, 1)
    t1 = _rows(mrs.fam_frame(items, 1), "only_gall_top")
    assert _rows(o1, "e1_toprev")["a"]["keep"] == t1["a"]["keep"] != _rows(out, "e1_toprev")["a"]["keep"]


# ----------------------------------------------------------------------------- strip

def _pr(K, N):
    return dict(kept_indices=sorted(int(i) for i in K), n_visual_tokens_full=N, boxes=[[0, 0, 5, 5]])


def _strip_tree(mrs):
    """P6Items: 'a' 12 x 15 with K random plus 5 row-0 / 3 last-row tokens; 'b' 8 x 8 with K = row 0 + last row
    entirely (no inner token: rnd / rndb remove none); 'c' 3 x 4 whose K holds the whole middle row plus 2 row-0 tokens
    (pool_add empty: short); 'd' 2 x 5 with K in row 0 only (nothing left: empty_keep); 'e' 1 x 9 (gh < 2); 'f' without
    an official row.  Every method / ratio gets the same K."""
    rng = np.random.default_rng(5)
    items = [mrs.P6Item(b, gh, gw, gw * 28, gh * 28) for b, gh, gw in
             (("a", 12, 15), ("b", 8, 8), ("c", 3, 4), ("d", 2, 5), ("e", 1, 9), ("f", 6, 6))]
    Ka = set(rng.choice(np.arange(15, 165), 14, replace=False).tolist()) | {0, 3, 7, 9, 14, 165, 170, 179}
    Ks = {"a": sorted(Ka), "b": list(range(8)) + list(range(56, 64)), "c": [1, 2, 4, 5, 6, 7], "d": [0, 2],
          "e": [3]}
    P = {mrs.gather_tag(m): {r: {it.bid: _pr(Ks[it.bid], it.N) for it in items if it.bid in Ks}
                             for r in mrs.P6_R.values()} for m in mrs.P6_METHODS}
    return items, Ks, P


def test_strip_cells():
    from scripts import make_role_sets as mrs
    items, Ks, P = _strip_tree(mrs)
    out = mrs.fam_strip(items, 0, P)
    assert len(out) == 4 * 9 * 2
    for m in mrs.P6_METHODS:
        for rl, r in mrs.P6_R.items():
            arms = {a: out[f"strip_{a}_{m}_{rl}"] for a in mrs.STRIP}
            for a, d in arms.items():
                assert d["family"] == "strip" and d["policy_hint"] == "gather" and d["method"] == m
                assert d["source_tag"] == mrs.gather_tag(m) and d["nominal_ratio"] == pytest.approx(r)
                assert d["population"] == "p6_single_image"
                assert d["skipped"] == {"no_kept": 1, "gh_lt_2": 1, "empty_keep": int(a == "top")}
                assert d["n_short"] == sum(x["n_added"] < x["n_removed"] for x in d["rows"])
            rows = {a: {x["bench_id"]: x for x in d["rows"]} for a, d in arms.items()}
            assert set(rows["top"]) == {"a", "b", "c"} and set(rows["bot"]) == {"a", "b", "c", "d"}
            for it in items:
                b = it.bid
                if b not in rows["bot"]:
                    continue
                K = set(Ks[b])
                R0, LR = set(range(it.gw)), set(range(it.N - it.gw, it.N))
                pool_add = set(range(it.N)) - K - R0 - LR
                inner = K - R0 - LR
                k0, kL = len(K & R0), len(K & LR)
                added = {}
                for a in mrs.STRIP:
                    x = rows[a].get(b)
                    if x is None:
                        assert a == "top" and b == "d"
                        continue
                    kept = set(x["keep"])
                    rem, add = K - kept, kept - K
                    assert x["k0"] == k0 and x["kL"] == kL and (x["gh"], x["gw"]) == (it.gh, it.gw)
                    assert len(rem) == x["n_removed"] and len(add) == x["n_added"]
                    assert not add & (R0 | LR | K) and add <= pool_add
                    assert x["n_added"] == min(x["n_removed"], len(pool_add))
                    assert len(kept) == len(K) - x["n_removed"] + x["n_added"]
                    if a == "top":
                        assert rem == K & R0
                    elif a == "bot":
                        assert rem == K & LR
                    else:                                  # never a row-0 / last-row token
                        assert rem <= inner and not rem & (R0 | LR)
                        assert x["n_removed"] == min(k0 if a == "rnd" else kL, len(inner))
                    added[a] = add
                for a in added:                            # nested adds: prefixes of one permutation
                    for a2 in added:
                        if len(added[a]) <= len(added[a2]):
                            assert added[a] <= added[a2]
            ra, rb = rows["rnd"]["a"], rows["rndb"]["a"]
            assert set(Ks["a"]) - set(rb["keep"]) <= set(Ks["a"]) - set(ra["keep"])          # nested removals
            assert rows["top"]["a"]["n_removed"] == 5 and rows["bot"]["a"]["n_removed"] == 3
            assert rows["rnd"]["b"]["n_removed"] == rows["rndb"]["b"]["n_removed"] == 0       # no inner token
            assert rows["top"]["b"]["n_added"] == 8 and len(rows["top"]["b"]["keep"]) == 16
            c = rows["top"]["c"]
            assert c["n_removed"] == 2 and c["n_added"] == 0 and c["keep"] == [4, 5, 6, 7]
            assert arms["top"]["n_short"] == 1 and arms["rnd"]["n_short"] == 1 and arms["bot"]["n_short"] == 0
            assert rows["bot"]["d"]["keep"] == [0, 2] and rows["bot"]["d"]["n_removed"] == 0
    # GT-free and seeded: another seed changes the draws, not the counts
    o1 = mrs.fam_strip(items, 1, P)
    x0, x1 = _rows(out, "strip_top_divprune_1_9")["a"], _rows(o1, "strip_top_divprune_1_9")["a"]
    assert x0["n_added"] == x1["n_added"] and x0["keep"] != x1["keep"]


# ----------------------------------------------------------------------------- main(): files and plans

def _run(mrs, split, root, sets, subsets, plans, families=("mech", "strip"), extra=()):
    return mrs.main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--sets-out", str(sets),
                     "--splits-out", str(subsets), "--plans-out", str(plans), "--families", *families, *extra])


def _lanes(path):
    raw = path.read_bytes()
    assert b"\r" not in raw
    text = raw.decode().splitlines()
    return text, [shlex.split(l) for l in text if l.strip() and not l.startswith("#")]


def test_mech_strip_main_and_plans(tmp_path, monkeypatch, capsys):
    from scripts import make_role_sets as mrs
    from test_sets_p6 import _build, _load
    assert "mech" not in mrs.FAMILIES and "strip" not in mrs.FAMILIES
    assert mrs.ALL_FAMILIES == mrs.FAMILIES + ["mech", "strip"]
    split, root, samples, official = _build(tmp_path, mrs)
    sets, subsets, plans = tmp_path / "sets", tmp_path / "sub", tmp_path / "plans"
    plans.mkdir()
    for p in OTHERS:
        (plans / f"{p}.plan").write_bytes(b"sentinel\n")
    assert _run(mrs, split, root, sets, subsets, plans) == 0
    printed = capsys.readouterr().out
    assert "population: 8 " in printed and "P6 population: 10 " in printed
    assert all((plans / f"{p}.plan").read_bytes() == b"sentinel\n" for p in OTHERS)
    names = list(mrs.all_set_names(["mech", "strip"]))
    assert len(names) == 26 + 72
    assert sorted(p.name[:-6] for p in sets.glob("*.jsonl")) == sorted(names)
    assert not list(subsets.glob("*.jsonl"))
    P = mrs.load_preds(root, MODEL)
    items, _, _ = mrs.population(str(split), P, MODEL)
    top = _rows(mrs.fam_frame(items, 0), "only_gall_top")
    rndgw = _rows(mrs.fam_dissect_frame(items, 0), "only_gall_rndgw")
    single = {it.bid for it in items}
    divgw = _load(sets, "only_gall_divgw")[1]
    for n in mrs.MECH:
        meta, rows = _load(sets, n)
        assert meta["family"] == "mech" and meta["policy_hint"] == "gather" and meta["seed"] == 0
        assert set(rows) == single
        for b, r in rows.items():
            if n in ("e1_rndgwrev", "e2_img_rndgw", "e2_txt_rndgw"):
                assert r["keep"] == rndgw[b]["keep"]
            elif n.startswith(("e1_top", "e2_", "e3_")):
                assert r["keep"] == top[b]["keep"]
            if n.endswith("_rndgw"):              # rndgw's extras = RNDGWKEEP minus divgw's G U fill
                X = sorted(set(r["keep"]) - set(divgw[b]["keep"]))
                assert r["block"][0]["keys"] == X and len(X) == rndgw[b]["n_added"]
                assert set(divgw[b]["keep"]) <= set(r["keep"])
            if n == "only_gall_divfill":          # sized as rndgw: |keep| + n - add_short = |RNDGWKEEP|
                assert len(r["keep"]) + r["add"]["n"] - r["add_short"] == len(rndgw[b]["keep"])
            if n == "e3_noop":
                assert r["block"] == [{"keys": [], "queries": "all", "layers": [0, 28]}]
        assert ("add_short" in meta) == (n == "only_gall_divfill") and ("n_layers" in meta) == n.startswith(("e2_", "e3_"))
    assert "given-e3_noop:--ratios 0.1111111111 --kpid on" in (sets / "PLAN_LINES.txt").read_text(encoding="utf-8")
    assert "given-e2_img_rnd:" not in (sets / "PLAN_LINES.txt").read_text(encoding="utf-8")
    for m in mrs.P6_METHODS:
        for rl, r in mrs.P6_R.items():
            for a in mrs.STRIP:
                meta, rows = _load(sets, f"strip_{a}_{m}_{rl}")
                assert meta["population"] == "p6_single_image" and set(rows) == {s.bench_id for s in samples}
                for b, x in rows.items():
                    K = set(official[(m, round(r, 4), b)][0])
                    assert len(set(x["keep"]) ^ K) == x["n_removed"] + x["n_added"]
    # plans: LF, 4 lanes each on the single-box split; roles_p10 holds the 1/9 strip cells of every method
    lines = (sets / "PLAN_LINES.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(names)
    monkeypatch.setenv("GRIP_SETS", str(sets))
    for plan, n_cells in (("roles_p9", 26), ("roles_p10", 36)):
        text, lanes = _lanes(plans / f"{plan}.plan")
        assert text[0].startswith(f"# P{plan[7:]} ") and f"; {n_cells} cells, 4 lanes" in text[0]
        assert len(lanes) == 4
        seen = []
        for i, w in enumerate(lanes):
            assert w[0] == "GRIP_SETS=$E/sets" and w[1] == "scripts/chain_slurm3.sh" and w[2] == MODEL
            assert w[4] == "$E/data/v2_dev_singlebox.jsonl" and w[5] == "$E/preds/v2_roles"
            assert w[6] == f"r_rp{plan[7:]}{'abcd'[i]}"
            seen += w[7:]
        assert len(seen) == len(set(seen)) == n_cells and set(seen) <= set(lines)
        for spec in seen:
            method, extra = spec.split(":", 1)
            name = method.split("given-", 1)[1]
            if plan == "roles_p9":
                assert method == f"given-{name}" and name in mrs.MECH and extra == "--ratios 0.1111111111 --kpid on"
            else:
                arm, m, rl = re.fullmatch(r"strip_([a-z]+)_([a-z0-9]+)_(1_9)", name).groups()
                assert arm in mrs.STRIP and method == f"{mrs.PIPE[m]}given-{name}"
                assert extra == "--ratios 0.1111111111 --kpid on"
            c = get_method(method, float(extra.split()[1]))
            assert c.bench_ids is not None and c.always_apply is True
    for spec in ("given-e1_topposmid:--ratios 0.1111111111 --kpid on",
                 "given-e2_txt_rndgw:--ratios 0.1111111111 --kpid on",
                 "given-only_gall_divfilltop:--ratios 0.1111111111 --kpid on",
                 "late16-given-strip_rnd_ivcprune_1_9:--ratios 0.1111111111 --kpid on",
                 "late2-given-strip_bot_fastv_1_9:--ratios 0.1111111111 --kpid on",
                 "given-strip_top_random_1_9:--ratios 0.1111111111 --kpid on"):
        assert spec in lines, spec
    assert "late1-given-strip_rndb_s2prune_1_18:--ratios 0.0555555556 --kpid on" in lines
    # --strip-methods / --strip-ratios restrict roles_p10 only (the sets and PLAN_LINES keep everything)
    p9 = (plans / "roles_p9.plan").read_bytes()
    assert _run(mrs, split, root, sets, subsets, plans, ("strip",),
                ("--strip-methods", "divprune", "fastv", "--strip-ratios", "1_9", "1_18")) == 0
    _, lanes = _lanes(plans / "roles_p10.plan")
    seen = sorted(x for w in lanes for x in w[7:])
    assert seen == sorted(f"{mrs.PIPE[m]}given-strip_{a}_{m}_{rl}:--ratios {mrs.ratio_str(r)} --kpid on"
                          for m in ("divprune", "fastv") for rl, r in mrs.P6_R.items() for a in mrs.STRIP)
    assert (plans / "roles_p9.plan").read_bytes() == p9
    assert len((sets / "PLAN_LINES.txt").read_text(encoding="utf-8").splitlines()) == len(names)

