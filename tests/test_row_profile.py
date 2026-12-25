"""analysis/row_profile.py (E5 / E5b / E0-CPU / E6-CPU) on hand-built masks and a synthetic official tree
(6 x 9 token grid, 20-px cells, 24 single-box samples plus one no-target sample outside the population).

Hand-checked: side / decile features of a 4 x 5 mask; the Mantel-Haenszel difference and the within-stratum slope
of strat_effect (constant strata add nothing, the cluster bootstrap CI brackets the estimate); the median split with
ties; the IVC scores against a per-token loop, the bf16 rounding against torch, and (tiny Qwen2.5-VL config) against
transformers' get_rope_index and rotary embedding; the uniform grid always holding row 0; and end to end: row-0
enrichment of a cell that keeps row 0, the E5b difference of a random cell whose outcome follows its row-0 coverage,
the IVC subset checks, and resize − grid ΔAcc.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import row_profile as rp
from analysis.token_roles import ROLES, role_map
from eval.methods.baselines import uniform_grid_indices
from eval.schema import Sample

MODEL = "qwen2.5-vl-7b"
GH, GW, CELL = 6, 9, 20
N = GH * GW
NS = 24
R9, R3 = 1 / 9, 1 / 3


# ----------------------------------------------------------------------------- unit tests

def test_side_features_hand():
    K = np.zeros((4, 5), dtype=bool)
    K[0, :] = True                      # row 0 complete
    K[3, 4] = True                      # one bottom-right token
    K[2, 0] = True
    G = np.zeros_like(K)
    G[0, 1:3] = True                    # GT covers row-0 columns 1, 2
    G[1, 1:3] = True
    f = rp.side_features(K, G)
    kf = 7 / 20
    assert f["kf"] == pytest.approx(kf) and f["n_kept"] == 7 and f["n_row0"] == 5
    assert f["enr_top"] == pytest.approx(1 / kf)
    assert f["enr_bottom"] == pytest.approx((1 / 5) / kf)
    assert f["enr_left"] == pytest.approx((2 / 4) / kf)          # (0, 0), (2, 0)
    assert f["enr_right"] == pytest.approx((2 / 4) / kf)         # (0, 4), (3, 4)
    assert f["d_tb"] == pytest.approx(f["enr_top"] - f["enr_bottom"])
    bgr = 5 / 16                                                 # kept non-GT: (0,0), (0,3), (0,4), (2,0), (3,4)
    assert f["enr_top_bg"] == pytest.approx(1.0 / bgr)           # row-0 non-GT tokens 0, 3, 4 all kept
    assert f["enr_bottom_bg"] == pytest.approx((1 / 5) / bgr)
    rows = np.array([0, 0, 0, 0, 0, 2, 3])
    cols = np.array([0, 1, 2, 3, 4, 0, 4])
    assert f["mean_y"] == pytest.approx(((rows + 0.5) / 4).mean())
    assert f["mean_x"] == pytest.approx(((cols + 0.5) / 5).mean())
    # 4 rows -> deciles floor(10 (r + .5) / 4) = 1, 3, 6, 8
    assert f["row_kf_d1"] == 1.0 and f["row_kf_d3"] == 0.0 and f["row_kf_d6"] == pytest.approx(0.2)
    assert math.isnan(f["row_kf_d0"]) and math.isnan(f["row_enr_d9"])
    assert f["row_enr_d8"] == pytest.approx(0.2 / kf)
    assert f["col_kf_d1"] == pytest.approx(0.5)                  # column 0: rows 0, 2 kept
    assert f["recall"] == pytest.approx(2 / 4)
    assert f["cov_top"] == 1.0 and f["touch_top"] == 1.0
    assert f["cov_bottom"] == pytest.approx(1 / 5) and f["touch_bottom"] == 0.0
    G[0, :] = True
    assert math.isnan(rp.side_features(K, G)["cov_top"])         # row 0 all GT -> no coverage


def test_deciles():
    assert rp.deciles(10).tolist() == list(range(10))
    assert rp.deciles(20).tolist() == [i // 2 for i in range(20)]
    d = rp.deciles(17)
    assert d[0] == 0 and d[-1] == 9 and (np.diff(d) >= 0).all()


def test_split_high_ties():
    hi, med, rule = rp.split_high(np.array([0.0, 0.0, 0.0, 0.5, 1.0]))
    assert med == 0.0 and rule == ">" and hi.tolist() == [0, 0, 0, 1, 1]
    hi, med, rule = rp.split_high(np.array([0.0, 1.0, 1.0, 1.0, 1.0]))
    assert med == 1.0 and rule == ">=" and hi.tolist() == [0, 1, 1, 1, 1]
    assert rp.split_high(np.array([0.3, 0.3, 0.3])) is None


def test_strat_effect_hand():
    # stratum 0: hi 3 (y 1,1,0), lo 2 (y 0,0): d = 2/3, w = 6/5; stratum 1: hi 1 (y 1), lo 3 (y 1,0,0): d = 2/3,
    # w = 3/4; stratum 2: only hi -> no MH weight; constant x -> no slope weight
    strat = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
    hi = [1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1]
    y = [1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0]
    x = [1.0, 0.8, 0.6, 0.0, 0.2, 0.9, 0.1, 0.1, 0.0, 0.5, 0.5]
    sid = list(range(11))
    r = rp.strat_effect(sid, strat, x, y, hi, n_boot=200, seed=0)
    w0, w1 = 3 * 2 / 5, 1 * 3 / 4
    assert r["mh"][0] == pytest.approx((w0 * 2 / 3 + w1 * 2 / 3) / (w0 + w1))
    assert r["strata_mh"] == 2 and r["strata_slope"] == 2
    num = den = 0.0
    for s in (0, 1):
        idx = [i for i in range(11) if strat[i] == s]
        xs, ys = np.array(x)[idx], np.array(y)[idx]
        num += ((xs - xs.mean()) * (ys - ys.mean())).sum(); den += ((xs - xs.mean()) ** 2).sum()
    assert r["slope"][0] == pytest.approx(num / den)
    assert r["mh"][1] <= r["mh"][0] <= r["mh"][2] and r["slope"][1] <= r["slope"][0] <= r["slope"][2]
    assert r["n_hi"] == 6 and r["n_lo"] == 5 and r["p_hi"] == pytest.approx(4 / 6)
    # clustering: duplicating every row under the same sid leaves the estimate unchanged
    r2 = rp.strat_effect(sid + sid, strat + strat, x + x, y + y, hi + hi, n_boot=200, seed=0)
    assert r2["mh"][0] == pytest.approx(r["mh"][0]) and r2["n_samples"] == 11
    e = rp.strat_effect([], [], [], [], [], n_boot=10)
    assert math.isnan(e["mh"][0]) and e["n"] == 0


def test_coverage_and_recall_bins():
    assert rp.coverage_bins(np.array([0.0, 0.1, 1 / 3, 0.34, 2 / 3, 0.7, 1.0])).tolist() == [0, 1, 1, 2, 2, 3, 3]
    assert rp.recall_bin(np.array([0.0, 0.24, 0.25, 0.5, 0.74, 0.75, 0.99, 1.0])).tolist() == [0, 0, 1, 2, 2, 3, 3, 4]


def test_ivc_scores_loop_and_precisions():
    s, gh, gw = 15, 3, 4
    inv = 1.0 / (1e6 ** (np.arange(0, 128, 2) / 128))
    cs, sn = rp.ivc_scores(s, gh, gw)
    for i in range(gh * gw):
        r, c = divmod(i, gw)
        ang = np.array([s, s + r, s + c], dtype=float)[:, None] * inv[None, :]
        emb = np.concatenate([ang, ang], axis=1)                 # cat(freqs, freqs) over head_dim
        assert cs[i] == pytest.approx(np.cos(emb).mean(), abs=1e-12)
        assert sn[i] == pytest.approx(np.sin(emb).mean(), abs=1e-12)
    hc, hs = rp.ivc_scores(s, gh, gw, precision="harness")
    oc, os_ = rp.ivc_scores(s, gh, gw, precision="official")
    assert np.abs(hc - cs).max() < 5e-3 and np.abs(hs - sn).max() < 5e-3
    assert np.array_equal(oc, rp.to_bf16(hc.astype(np.float32)).astype(np.float64))
    assert rp.rope_image_ids(s, gh, gw)[:, 5].tolist() == [15, 16, 16]
    # (r, c) and (c, r) carry the same ids up to axis order -> equal scores, tie -> lower index
    sq = rp.ivc_scores(s, 4, 4)[0]
    assert sq[1] == pytest.approx(sq[4], abs=1e-15)
    assert rp.top_n(np.array([0.5, 0.9, 0.5, 0.1]), 2).tolist() == [0, 1]
    assert rp.n_ivc(391, 1 / 9) == 9 and rp.n_ivc(54, 1 / 3) == 4
    sets = rp.ivc_sets(s, 17, 23, 1 / 9)
    assert len(sets["cos"]) == len(sets["sin"]) == 9
    assert set(sets["union"]) == set(sets["cos"]) | set(sets["sin"])


def test_bf16_rounding_against_torch():
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(0).normal(size=5000).astype(np.float32)
    x[:4] = [1.00390625, 1.01171875, -0.0, 3.0e-3]               # exact halfway cases (ties to even) and signs
    ref = torch.tensor(x).to(torch.bfloat16).float().numpy()
    assert np.array_equal(rp.to_bf16(x), ref)


def test_bf16_check():
    sc = np.array([0.5, 0.4, 0.4, 0.4, 0.1])
    K = np.array([True, False, True, False, False])
    assert rp.bf16_check(sc, 2, K)                               # 0.5 kept + one of the tied 0.4
    assert not rp.bf16_check(sc, 3, K)                           # needs two of the tied
    assert not rp.bf16_check(sc, 1, ~K)
    assert rp.bf16_check(sc, 0, K)


def test_against_transformers_tiny():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen2_5_VLConfig
    cfg = Qwen2_5_VLConfig(
        text_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=320, max_position_embeddings=4096, rope_theta=10000.0,
                         rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           fullatt_block_indexes=[0]),
        vocab_size=320, image_token_id=310, video_token_id=311, vision_start_token_id=312, vision_end_token_id=313)
    ids = list(range(20, 34)) + [312, 310, 313] + [40, 41, 42]
    grids = [(3, 4), (5, 2), (7, 7)]
    r = rp.check_rope(cfg, ids, 15, grids)
    assert r == {"n_grids": 3, "n_bad": 0}
    assert rp.check_rope(cfg, ids, 15, grids) == r
    d = rp.check_rotary(cfg, 15, grids, 10000.0, 16)
    assert d["f64"] < 1e-5 and d["harness"] < 1e-5 and d["official_eq"] > 0.9


def test_uniform_grid_always_has_row0():
    for h in range(1, 40, 3):
        for w in range(1, 40, 4):
            for r in (1 / 3, 2 / 9, 1 / 9, 1 / 18):
                k = max(1, int(math.ceil(h * w * r)))
                idx = np.asarray(uniform_grid_indices(h, w, k))
                assert len(idx) <= k and 0 in idx               # token 0 = row 0, column 0


# ----------------------------------------------------------------------------- end to end

def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pred(b, tag, r, boxes, kept=None, kpid=False, n_full=N):
    p = {"bench_id": b, "model": MODEL, "method": tag, "retain": r, "keep_position_ids": kpid, "raw_text": "",
         "boxes": boxes, "format_ok": bool(boxes), "n_visual_tokens_full": n_full, "visual_grids": [[1, GH, GW]],
         "error": None, "kept_indices": None if kept is None else sorted(int(k) for k in kept)}
    return p


WRONG = [0.0, 0.0, 6.0, 6.0]


def _tree(tmp_path):
    rng = np.random.default_rng(1)
    samples, gts = [], {}
    for i in range(NS):
        h, w = (int(v) for v in rng.integers(1, 3, 2))
        r1 = 0 if i in (2, 7) else int(rng.integers(1, GH - h))
        c1 = int(rng.integers(0, GW - w + 1))
        gt = [float(c1 * CELL), float(r1 * CELL), float((c1 + w) * CELL), float((r1 + h) * CELL)]
        b = f"s{i:02d}"
        gts[b] = gt
        samples.append(Sample(bench_id=b, dataset="syn", image_paths=[f"img{i}.jpg"], prompt="the thing",
                              answers=[gt], answer_image_idx=[0], widths=[GW * CELL], heights=[GH * CELL],
                              size_bin="small", n_distractor=0, distractor_boxes=[]).to_json())
    samples.append(Sample(bench_id="nt", dataset="syn", image_paths=["x.jpg"], prompt="none", answers=[],
                          answer_image_idx=[], widths=[GW * CELL], heights=[GH * CELL]).to_json())
    split = tmp_path / "split.jsonl"
    _write(split, samples)
    S = {s["bench_id"]: Sample.from_json(s) for s in samples if s["bench_id"] != "nt"}
    G = {b: np.flatnonzero(np.isin(role_map(S[b], GH, GW).reshape(-1), [ROLES["g_edge"], ROLES["g_core"]]))
         for b in S}
    ids = sorted(S)
    idx = {b: int(b[1:]) for b in ids}
    base_right = lambda i: i % 8 != 5
    root = tmp_path / "preds" / MODEL
    _write(root / "none" / "retain1.jsonl",
           [_pred(b, "none", 1.0, [gts[b]] if base_right(idx[b]) else [WRONG]) for b in ids])
    exp = {}
    # fastv_kpid 1/9: row 0 + GT, always right
    rows = []
    ef = []
    for b in ids:
        K = sorted(set(range(GW)) | set(G[b].tolist()))
        ef.append(N / len(K))
        rows.append(_pred(b, "fastv_kpid", R9, [gts[b]], K, True))
    _write(root / "fastv_kpid" / "retain0.111111.jsonl", rows)
    exp["fastv_top"] = float(np.mean(ef))
    # fastv (reindex) 1/9: last row + GT
    _write(root / "fastv" / "retain0.111111.jsonl",
           [_pred(b, "fastv", R9, [gts[b]], sorted(set(range(N - GW, N)) | set(G[b].tolist()))) for b in ids])
    # random_kpid_s0 1/9: GT + (whole row 0 on even samples, one row-0 non-GT token on odd ones); right iff even
    rows = []
    for b in ids:
        i = idx[b]
        g = set(G[b].tolist())
        r0 = [k for k in range(GW) if k not in g]
        K = g | (set(r0) if i % 2 == 0 else {r0[0]}) | {30}
        rows.append(_pred(b, "random_kpid_s0", R9, [gts[b]] if i % 2 == 0 else [WRONG], sorted(K), True))
    _write(root / "random_kpid_s0" / "retain0.111111.jsonl", rows)
    # ivcprune_kpid at 1/3 and 1/9: official IVC union + GT; ivcprune 1/9: one sample loses one IVC token
    for tag, kpid in (("ivcprune_kpid", True), ("ivcprune", False)):
        for r, fn in ((R3, "retain0.333333.jsonl"), (R9, "retain0.111111.jsonl")):
            if tag == "ivcprune" and r == R3:
                continue
            rows = []
            for b in ids:
                U = rp.ivc_sets(15, GH, GW, r)["union"]
                K = set(U.tolist()) | set(G[b].tolist())
                if tag == "ivcprune" and b == "s03":
                    K -= {int(U[0])}
                    K.add(53 if 53 not in U else 52)
                rows.append(_pred(b, tag, r, [gts[b]], sorted(K), kpid))
            _write(root / tag / fn, rows)
    # grid / grid_kpid / resize 1/9
    k = max(1, int(math.ceil(N * R9)))
    gidx = uniform_grid_indices(GH, GW, k)
    for tag, kpid in (("grid", False), ("grid_kpid", True)):
        _write(root / tag / "retain0.111111.jsonl",
               [_pred(b, tag, R9, [gts[b]] if idx[b] % 3 == 0 else [WRONG], gidx, kpid) for b in ids])
    _write(root / "resize" / "retain0.111111.jsonl",
           [_pred(b, "resize", R9, [gts[b]] if idx[b] % 2 == 0 else [WRONG], None, False, n_full=6) for b in ids])
    exp["d_resize_grid"] = np.mean([idx[b] % 2 == 0 for b in ids]) - np.mean([idx[b] % 3 == 0 for b in ids])
    return dict(split=split, preds=tmp_path / "preds", ids=ids, G=G, exp=exp, gidx=gidx)


def _csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _one(rows, **kw):
    hit = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    assert len(hit) == 1, (kw, len(hit))
    return hit[0]


def test_main_synthetic(tmp_path):
    t = _tree(tmp_path)
    out = tmp_path / "out"
    assert rp.main(["--preds", str(t["preds"]), "--split", str(t["split"]), "--model", MODEL, "--out", str(out),
                    "--n-boot", "60"]) == 0
    md = (out / f"row_profile_{MODEL}.md").read_text(encoding="utf-8")
    assert "## Answer summary" in md and "## E5b." in md and "## E0-CPU." in md and "## E6-CPU." in md
    assert "Population: 24 single-image single-box samples" in md
    assert "default, not verified" in md
    rows = _csv(out / f"row_profile_{MODEL}.csv")
    fk = _one(rows, section="E5_cell", tag="fastv_kpid", rl="1/9")
    assert float(fk["enr_top"]) == pytest.approx(t["exp"]["fastv_top"])
    assert float(fk["n_row0"]) == pytest.approx(GW) and int(fk["n"]) == NS
    fr = _one(rows, section="E5_cell", tag="fastv", rl="1/9")
    assert float(fr["enr_bottom"]) > float(fr["enr_top"])
    grp = _one(rows, section="E5_group", policy="gather", group="text-attention", rl="1/9")
    assert int(grp["cells"]) == 1 and float(grp["enr_top"]) == pytest.approx(t["exp"]["fastv_top"])
    # E5b: in the random cell right <=> whole row 0 kept (even samples); GT always kept -> one recall bin
    rc = _one(rows, section="E5b_cell", tag="random_kpid_s0", rl="1/9", side="top", subset="all")
    assert float(rc["mh"]) == pytest.approx(1.0) and float(rc["slope"]) > 0
    n_br = sum(1 for b in t["ids"] if int(b[1:]) % 8 != 5 and set(range(GW)) - set(t["G"][b].tolist()))
    assert int(rc["n"]) == n_br
    nt = _one(rows, section="E5b_cell", tag="random_kpid_s0", rl="1/9", side="top", subset="notouch")
    assert int(nt["n"]) == n_br - sum(1 for b in ("s02", "s07") if int(b[1:]) % 8 != 5)
    pool = _one(rows, section="E5b_pool", side="top", subset="all", policy="gather", pool="random (seeds 0)")
    assert float(pool["mh"]) == pytest.approx(1.0) and int(pool["cells"]) == 1
    fc = _one(rows, section="E5b_cell", tag="fastv_kpid", rl="1/9", side="top", subset="all")
    assert fc["rule"] == "constant" and math.isnan(float(fc["mh"]))
    # E0: shares of an all-row-0 region and the subset checks
    ck = _one(rows, section="E0_check", tag="ivcprune_kpid", rl="1/3")
    assert float(ck["official_subset"]) == 1.0 and float(ck["bf16_cos_ok"]) == 1.0 and int(ck["n"]) == NS
    ck = _one(rows, section="E0_check", tag="ivcprune", rl="1/9")
    assert float(ck["official_subset"]) == pytest.approx((NS - 1) / NS)
    sh = _one(rows, section="E0_share", rl="1/3", precision="official", set="union")
    U = rp.ivc_sets(15, GH, GW, R3)["union"]
    assert float(sh["share_row0"]) == pytest.approx(np.mean(U < GW))
    assert float(sh["uniform_row0"]) == pytest.approx(1 / GH)
    # E6: resize − grid and row 0 in the grid
    e6 = _one(rows, section="E6_acc", rl="1/9", comparison="resize − grid_kpid")
    assert float(e6["d_acc"]) == pytest.approx(t["exp"]["d_resize_grid"]) and int(e6["n"]) == NS
    assert float(e6["tokens_a"]) == 6.0 and float(e6["tokens_b"]) == len(t["gidx"])
    g0 = _one(rows, section="E6_grid_row0", tag="grid_kpid", rl="1/9")
    assert float(g0["has_row0"]) == 1.0 and float(g0["token0"]) == 1.0
    gc = _one(rows, section="E6_grid_code")
    assert int(gc["combos"]) == 4 and gc["row0"] in ("", "0")
    assert "not applicable" in md
