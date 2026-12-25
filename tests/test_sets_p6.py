"""scripts/make_role_sets.py P6 families (GT-free): anchor (anc_top / anc_lr / anc_base) and refill (rf_edge / rf_box).

On a synthetic preds tree with the gather tag of every P6 method at 1/9 and 1/18:
every set exists (anc_base for the late<k> methods and visionzip); equal budget; anc_top holds the row-0 corners,
anc_lr tokens of column 0 and gw - 1; rf_edge swaps in the predicted box's border cells first; boxes that are missing
or empty once clipped are skipped; changing the GT box, the distractors and the NUMBER of GT boxes (no-target and
2-box samples, malformed GT) leaves every set byte-identical; roles_p6.plan has lanes r_rp6a..d with resolvable
method specs and --families anchor refill rewrites no other plan.
Unit tests pin the exact anchor cells, the swap edge cases and hand-computed refill rectangles / skip reasons.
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
FAM7 = ("anchor", "refill", "keepall")
GRIDS = [(12, 16), (14, 20), (10, 10), (16, 12), (11, 17), (18, 24), (9, 13), (13, 13), (10, 14), (15, 11)]


def _samples(shift=0, malformed=False):
    """s8 is a no-target sample at shift 0 and single-target at shift 1; s9 has 2 GT boxes at shift 0, 1 at shift 1;
    malformed=True gives s1 a 3-number GT box and a NaN distractor."""
    out = []
    for i, (gh, gw) in enumerate(GRIDS):
        W, H = gw * 28, gh * 28
        x1, y1 = 28 * (2 + (i + shift) % 3) + 5, 28 * (1 + (i + shift) % 2) + 3
        box = [x1, y1, x1 + 28 * (2 + i % 3) + 10, y1 + 28 * 3 + 7]
        dis = [[W - 90 - 7 * shift, H - 60, W - 10, H - 5]] if (i + shift) % 2 == 0 else []
        ans = [box]
        if i == 8 and shift == 0:
            ans = []
        if i == 9 and shift == 0:
            ans = [box, [5, 5, 60, 60]]
        if malformed and i == 1:
            ans, dis = [[1, 2, 3]], [[float("nan"), 0, 5, 5]]
        out.append(Sample(bench_id=f"s{i}", dataset="d", image_paths=[f"im{i}.png"], prompt="obj", answers=ans,
                          answer_image_idx=[0] * len(ans), widths=[W], heights=[H], distractor_boxes=dis,
                          n_targets=len(ans)))
    return out


def _write_split(path, samples):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for s in samples:
            f.write(json.dumps(s.to_json()) + "\n")


def _pred_box(rng, i, W, H):
    """Varied first boxes: none (s3), off-image (s6, skipped as empty_box), else a random in-image box."""
    if i == 3:
        return []
    if i == 6:
        return [[W + 10, H + 10, W + 50, H + 40]]
    x1, y1 = rng.uniform(0, W * 0.6), rng.uniform(0, H * 0.6)
    return [[x1, y1, x1 + rng.uniform(20, W * 0.35), y1 + rng.uniform(20, H * 0.35)], [0, 0, 10, 10]]


def _build(tmp_path, mrs):
    rng = np.random.default_rng(1)
    samples = _samples()
    split = tmp_path / "split.jsonl"
    _write_split(split, samples)
    root = tmp_path / "preds"

    def write(tag, r, rows):
        d = root / MODEL / tag; d.mkdir(parents=True, exist_ok=True)
        with open(d / f"retain{r:g}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
    write("none", 1.0, [dict(bench_id=s.bench_id, model=MODEL, method="none", retain=1.0, raw_text="",
                             boxes=s.answers, n_visual_tokens_full=gh * gw, visual_grids=[[1, gh, gw]])
                        for s, (gh, gw) in zip(samples, GRIDS)])
    official = {}
    for m in mrs.P6_METHODS:
        tag = mrs.gather_tag(m)
        for r in (1 / 9, 1 / 18):
            rows = []
            for i, (s, (gh, gw)) in enumerate(zip(samples, GRIDS)):
                N = gh * gw
                kept = sorted(rng.choice(N, size=math.ceil(N * r), replace=False).tolist())
                boxes = _pred_box(rng, i, s.widths[0], s.heights[0])
                official[(m, round(r, 4), s.bench_id)] = (kept, boxes)
                rows.append(dict(bench_id=s.bench_id, model=MODEL, method=tag, retain=r, keep_position_ids=True,
                                 raw_text="", boxes=boxes, kept_indices=kept, n_visual_tokens_full=N,
                                 visual_grids=[[1, gh, gw]]))
            write(tag, r, rows)
    return split, root, samples, official


def _load(sets, name):
    lines = [json.loads(l) for l in open(sets / f"{name}.jsonl", encoding="utf-8")]
    assert lines[0]["_meta"]["set"] == name and lines[0]["_meta"]["n"] == len(lines) - 1
    return lines[0]["_meta"], {r["bench_id"]: r for r in lines[1:]}


def _run(mrs, split, root, sets, subsets, plans, families=("anchor", "refill")):
    return mrs.main(["--preds", str(root), "--split", str(split), "--model", MODEL, "--sets-out", str(sets),
                     "--splits-out", str(subsets), "--plans-out", str(plans), "--families", *families])


def test_p6_sets(tmp_path, monkeypatch):
    from scripts import make_role_sets as mrs
    from analysis.token_anatomy import box_cells
    split, root, samples, official = _build(tmp_path, mrs)
    sets, subsets, plans = tmp_path / "sets", tmp_path / "subsets", tmp_path / "plans"
    plans.mkdir()
    others = ("roles_p2", "roles_p3", "roles_p4", "roles_p5", "roles_p7")
    for p in others:
        (plans / f"{p}.plan").write_bytes(b"sentinel\n")
    assert _run(mrs, split, root, sets, subsets, plans) == 0
    assert all((plans / f"{p}.plan").read_bytes() == b"sentinel\n" for p in others)
    late = {m for m in mrs.P6_METHODS if mrs.PIPE[m]}
    assert late == {"s2prune", "dart", "fastv", "ivcprune"}
    base_m = late | {"visionzip"}                       # visionzip: given-K drops its contextual merge
    assert mrs.NEEDS_BASE == base_m
    names = list(mrs.all_set_names(["anchor", "refill"]))
    assert len(names) == 9 * 2 * 3 + 5 * 2 + 9 * 2 * 3          # top lr rnd (+ base) / edge box rnd
    G = {s.bench_id: (s, g) for s, g in zip(samples, GRIDS)}
    assert not samples[8].answers and len(samples[9].answers) == 2      # GT-free population: these are included
    n_top_full = n_edge_border = n_lr_both = n_box_full = 0
    for m in mrs.P6_METHODS:
        for rl, r in mrs.P6_R.items():
            for kind in ("top", "lr", "base", "edge", "box"):
                name = f"{'rf' if kind in ('edge', 'box') else 'anc'}_{kind}_{m}_{rl}"
                if kind == "base" and m not in base_m:
                    assert not (sets / f"{name}.jsonl").exists() and name not in names
                    continue
                assert name in names and (sets / f"{name}.jsonl").exists(), name
                meta, rows = _load(sets, name)
                assert meta["method"] == m and meta["source_tag"] == mrs.gather_tag(m)
                assert meta["nominal_ratio"] == pytest.approx(r)
                assert meta["policy_hint"] == ("gather" if kind in ("edge", "box") else "both")
                assert meta["population"] == "p6_single_image"
                if kind in ("edge", "box"):
                    assert meta["skipped"] == {"no_kept": 0, "no_box": 1, "empty_box": 1}
                    assert set(rows) == set(G) - {"s3", "s6"}                  # no box / off-image box
                else:
                    assert set(rows) == set(G)
                for b, row in rows.items():
                    s, (gh, gw) = G[b]
                    K, boxes = official[(m, round(r, 4), b)]
                    keep = set(row["keep"])
                    assert row["keep"] == sorted(keep) and row["n_full"] == gh * gw
                    assert len(keep) == len(K)                                   # equal budget
                    grid = np.arange(gh * gw).reshape(gh, gw)
                    if kind == "base":
                        assert row["keep"] == K
                    elif kind in ("top", "lr"):
                        added, removed = keep - set(K), set(K) - keep
                        assert len(added) == len(removed) == row["n_swapped"]
                        prot = set(grid[0]) if kind == "top" else set(grid[:, 0]) | set(grid[:, -1])
                        assert added <= prot and not removed & prot
                        if kind == "top":
                            assert row["n_anchor"] == len(set(np.round(np.linspace(0, gw - 1,
                                                                                    math.ceil(gw / 4))).astype(int)))
                            if len(set(K) - prot) >= row["n_anchor_missing"]:
                                assert {grid[0, 0], grid[0, -1]} <= keep            # row-0 corners
                                n_top_full += 1
                        else:
                            assert row["n_anchor"] == math.ceil(gh / 2) or gh < 3
                            if row["n_swapped"] >= min(2, row["n_anchor_missing"]):
                                assert keep & set(grid[:, 0]) and keep & set(grid[:, -1])
                                n_lr_both += 1
                    else:
                        W, H = s.widths[0], s.heights[0]
                        x1, y1, x2, y2 = [min(max(v, 0), lim) for v, lim in zip(boxes[0], (W, H, W, H))]
                        r1, r2, c1, c2 = row["pred_box_cells"]
                        assert (r1, r2, c1, c2) == tuple(min(v, lim) for v, lim in
                                                         zip(box_cells([x1, y1, x2, y2], W, H, gh, gw),
                                                             (gh - 1, gh - 1, gw - 1, gw - 1)))
                        assert row["box_area_frac"] == pytest.approx((x2 - x1) * (y2 - y1) / (W * H), abs=1e-6)
                        rect = set(grid[r1:r2 + 1, c1:c2 + 1].reshape(-1))
                        near = set(grid[max(r1 - 1, 0):r2 + 2, max(c1 - 1, 0):c2 + 2].reshape(-1))
                        border = rect - set(grid[r1 + 1:r2, c1 + 1:c2].reshape(-1))
                        target = border | (near - rect) if kind == "edge" else rect
                        added, removed = keep - set(K), set(K) - keep
                        assert row["n_target"] == len(target) and row["n_target_missing"] == len(target - set(K))
                        assert added <= target and not removed & near
                        pool = len(set(K) - near)
                        assert row["n_swapped"] == len(added) == min(row["n_target_missing"],
                                                                     math.ceil(len(K) / 4), pool)
                        if kind == "edge":
                            miss_b = border - set(K)
                            if row["n_swapped"] >= len(miss_b):
                                assert border <= keep                               # border cells first
                                n_edge_border += bool(miss_b)
                        elif row["n_swapped"] == row["n_target_missing"]:
                            assert rect <= keep                                     # whole box refilled
                            n_box_full += bool(row["n_swapped"])
    assert n_top_full > 0 and n_edge_border > 0 and n_lr_both > 0 and n_box_full > 0
    # run.py names the cells like the official ones
    from eval.run import out_path
    assert out_path(Path("p"), MODEL, "t", float(mrs.ratio_str(1 / 9))).name == "retain0.111111.jsonl"
    assert out_path(Path("p"), MODEL, "t", float(mrs.ratio_str(1 / 18))).name == "retain0.0555556.jsonl"
    # plan: 4 lanes, every P6 spec once, method parts without ':' and resolvable
    monkeypatch.setenv("GRIP_SETS", str(sets))
    raw = (plans / "roles_p6.plan").read_bytes()
    assert b"\r" not in raw and raw.startswith(b"# P6 ")
    lanes = [l for l in raw.decode().splitlines() if l.strip() and not l.startswith("#")]
    assert len(lanes) == 4
    seen = []
    for i, lane in enumerate(lanes):
        w = shlex.split(lane)
        assert w[0] == "GRIP_SETS=$E/sets" and w[1] == "scripts/chain_slurm3.sh" and w[5] == "$E/preds/v2_roles"
        assert w[6] == f"r_rp6{'abcd'[i]}"
        seen += w[7:]
    lines = (sets / "PLAN_LINES.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(seen) == sorted(lines) and len(lines) == len(names)
    for spec in seen:
        method, extra = spec.split(":", 1)
        assert re.fullmatch(r"(late(1|2|16)-)?given-(anc|rf)_[a-z0-9_]+", method), spec
        name = method.split("given-", 1)[1]
        m = name.split("_")[2]
        assert method.startswith(mrs.PIPE[m] + "given-")
        assert ("--kpid on" in extra) == name.startswith("rf_")
        assert get_method(method, 1 / 9).bench_ids is not None
    for spec in ("late16-given-anc_top_ivcprune_1_9:--ratios 0.1111111111",
                 "late1-given-rf_edge_s2prune_1_18:--ratios 0.0555555556 --kpid on",
                 "late2-given-anc_base_dart_1_18:--ratios 0.0555555556",
                 "given-anc_lr_random_1_9:--ratios 0.1111111111"):
        assert spec in seen, spec
    head = raw.decode().splitlines()
    cells = sum(1 if "--kpid on" in x else 2 for x in seen)
    assert f"{cells} cells, 4 lanes" in head[0] and head[1].startswith("# cells per lane: r_rp6a ")


def test_p6_gt_free(tmp_path, capsys):
    """Moving the GT box and the distractors, toggling a no-target and a 2-box sample and making one GT box malformed
    (split only) leaves every anchor / refill / keepall set (placebos included) byte-identical."""
    from scripts import make_role_sets as mrs
    split, root, samples, _ = _build(tmp_path, mrs)
    a = tmp_path / "a"
    assert _run(mrs, split, root, a / "sets", a / "sub", a / "plans", FAM7) == 0
    out = capsys.readouterr().out
    assert "P6 population: 10 " in out and "[sets] population:" not in out     # GT-role population not built
    frames, _ = mrs.p6_population(str(split), mrs.load_preds(root, MODEL), MODEL)
    assert [f.bid for f in frames] == [f"s{i}" for i in range(len(GRIDS))]
    assert not any(hasattr(f, attr) for f in frames for attr in ("s", "R", "idx", "G", "centre"))
    moved = _samples(shift=1, malformed=True)
    assert not samples[8].answers and moved[8].answers and len(samples[9].answers) == 2 != len(moved[9].answers)
    for s, t in zip(samples, moved):
        assert s.bench_id == t.bench_id and s.answers != t.answers
    assert any(s.distractor_boxes != t.distractor_boxes for s, t in zip(samples, moved))
    split2 = tmp_path / "split2.jsonl"
    _write_split(split2, moved)
    b = tmp_path / "b"
    assert _run(mrs, split2, root, b / "sets", b / "sub", b / "plans", FAM7) == 0
    files = sorted(p.name for p in (a / "sets").glob("*.jsonl"))
    assert files == sorted(p.name for p in (b / "sets").glob("*.jsonl"))
    assert len(files) == len(mrs.all_set_names(FAM7)) == 118 + 1
    assert all(f.startswith(("anc_", "rf_", "all_keep")) for f in files)
    for rl in mrs.P6_R:
        for m in mrs.P6_METHODS:
            assert {f"anc_rnd_{m}_{rl}.jsonl", f"rf_rnd_{m}_{rl}.jsonl"} <= set(files)
    assert "all_keep.jsonl" in files
    for f in files:
        assert (a / "sets" / f).read_bytes() == (b / "sets" / f).read_bytes(), f
    for p in ("roles_p6", "roles_p7"):
        assert (a / "plans" / f"{p}.plan").read_bytes() == (b / "plans" / f"{p}.plan").read_bytes()


def test_p6_placebos(tmp_path):
    """anc_rnd: anc_top's quota of random non-row-0 tokens outside K, anc_top's removal rule, |keep| = |K|;
    rf_rnd: rf_edge's per-sample swap count of random tokens outside K and outside B's rectangle + margin (so outside
    rf_edge's targets and rf_box's cells), rf_edge's removal rule and samples (gather only)."""
    from scripts import make_role_sets as mrs
    split, root, samples, official = _build(tmp_path, mrs)
    sets = tmp_path / "sets"
    assert _run(mrs, split, root, sets, tmp_path / "sub", tmp_path / "plans") == 0
    G = {s.bench_id: g for s, g in zip(samples, GRIDS)}
    n_rnd_full = n_rf_any = n_differs = 0
    for m in mrs.P6_METHODS:
        for rl, r in mrs.P6_R.items():
            meta, rows = _load(sets, f"anc_rnd_{m}_{rl}")
            assert meta["family"] == "anchor" and meta["policy_hint"] == "both" and meta["method"] == m
            assert meta["population"] == "p6_single_image" and meta["nominal_ratio"] == pytest.approx(r)
            _, top = _load(sets, f"anc_top_{m}_{rl}")
            assert set(rows) == set(top) == set(G)
            for b, row in rows.items():
                gh, gw = G[b]
                K = set(official[(m, round(r, 4), b)][0])
                keep = set(row["keep"])
                row0 = set(range(gw))
                added, removed = keep - K, K - keep
                assert row["keep"] == sorted(keep) and len(keep) == len(K)            # |keep| = |K|
                assert not added & row0 and not removed & row0                        # no row-0 token in or out
                q = top[b]["n_anchor"]
                assert row["n_anchor"] == q == len(mrs.anchor_tokens(mrs.P6Item(b, gh, gw, 1, 1), "top")[0])
                assert q == max(2, math.ceil(gw / 4))
                cand = set(range(gh * gw)) - K - row0
                assert row["n_swapped"] == len(added) == len(removed) == min(q, len(cand), len(K - row0))
                assert row["n_swapped_top"] == top[b]["n_swapped"]
                n_rnd_full += row["n_swapped"] == q
                n_differs += row["keep"] != top[b]["keep"]
            meta, rows = _load(sets, f"rf_rnd_{m}_{rl}")
            emeta, edge = _load(sets, f"rf_edge_{m}_{rl}")
            assert meta["family"] == "refill" and meta["policy_hint"] == "gather" and meta["method"] == m
            assert meta["skipped"] == emeta["skipped"] and set(rows) == set(edge)       # same skipped samples
            for b, row in rows.items():
                gh, gw = G[b]
                K = set(official[(m, round(r, 4), b)][0])
                keep = set(row["keep"])
                e = edge[b]
                assert row["pred_box_cells"] == e["pred_box_cells"] and row["box_area_frac"] == e["box_area_frac"]
                r1, r2, c1, c2 = e["pred_box_cells"]
                grid = np.arange(gh * gw).reshape(gh, gw)
                rect = set(grid[r1:r2 + 1, c1:c2 + 1].reshape(-1))
                near = set(grid[max(r1 - 1, 0):r2 + 2, max(c1 - 1, 0):c2 + 2].reshape(-1))
                border = rect - set(grid[r1 + 1:r2, c1 + 1:c2].reshape(-1))
                target = border | (near - rect)                                         # rf_edge's targets
                added, removed = keep - K, K - keep
                assert len(keep) == len(K) and len(added) == len(removed) == row["n_swapped"]
                assert row["n_swapped"] == row["n_swapped_edge"] == e["n_swapped"]      # same count as rf_edge
                assert not added & target and not added & rect and not added & near and not removed & near
                assert "n_in_box" not in row
                n_rf_any += bool(row["n_swapped"])
    assert n_rnd_full > 0 and n_rf_any > 0 and n_differs > 0
    # the specs: anc_rnd under both policies, rf_rnd gather only
    lines = (sets / "PLAN_LINES.txt").read_text(encoding="utf-8").splitlines()
    assert "late16-given-anc_rnd_ivcprune_1_9:--ratios 0.1111111111" in lines
    assert "given-anc_rnd_visionzip_1_18:--ratios 0.0555555556" in lines
    assert "late2-given-rf_rnd_fastv_1_18:--ratios 0.0555555556 --kpid on" in lines
    assert "given-rf_rnd_random_1_9:--ratios 0.1111111111 --kpid on" in lines


def test_rf_rnd_fixed_case():
    """10x10, K = rows 0-1, corner box rect (7, 9, 7, 9): rf_edge swaps 3; rf_rnd swaps 3 tokens outside K and outside
    the rectangle + margin (the 15 edge targets and the interior cell (8, 8)), removing K tokens (all outside the
    margin)."""
    from scripts import make_role_sets as mrs
    K = list(range(12))
    P = {"fastv_kpid": {1 / 9: {"a": _p([[200, 200, 280, 280]]), "b": _p([[0, 0, 280, 280]]), "c": _p()}}}
    items = [mrs.P6Item(b, 10, 10, 280, 280) for b in ("a", "b", "c")]
    out = mrs.fam_refill(items, 0, P)
    rows = {r["bench_id"]: r for r in out["rf_rnd_fastv_1_9"]["rows"]}
    assert out["rf_rnd_fastv_1_9"]["skipped"] == out["rf_edge_fastv_1_9"]["skipped"] == \
        {"no_kept": 0, "no_box": 1, "empty_box": 0}
    assert set(rows) == {"a", "b"}
    assert rows["b"]["n_swapped"] == 0 and rows["b"]["keep"] == K                    # nothing removable
    a = rows["a"]
    near = {r * 10 + c for r in range(6, 10) for c in range(6, 10)}                  # 15 edge targets + 88
    added = set(a["keep"]) - set(K)
    assert a["n_swapped"] == a["n_swapped_edge"] == 3 and len(added) == 3 and not added & near and not added & set(K)
    assert len(set(K) - set(a["keep"])) == 3 and len(a["keep"]) == len(K)


def test_keepall(tmp_path, monkeypatch, capsys):
    """all_keep keeps range(N) for every P6 sample (no GT read); roles_p7.plan: 4 lanes r_rp7a..d, 8 cells
    (given- / late2- / late8- / late16-given-all_keep, both policies), specs resolve and keep always_apply."""
    from scripts import make_role_sets as mrs
    split, root, samples, _ = _build(tmp_path, mrs)
    sets, plans = tmp_path / "sets", tmp_path / "plans"
    plans.mkdir()
    others = ("roles_p2", "roles_p3", "roles_p4", "roles_p5", "roles_p6")
    for p in others:
        (plans / f"{p}.plan").write_bytes(b"sentinel\n")
    assert _run(mrs, split, root, sets, tmp_path / "sub", plans, ("keepall",)) == 0
    assert "[sets] population:" not in capsys.readouterr().out
    assert all((plans / f"{p}.plan").read_bytes() == b"sentinel\n" for p in others)
    assert sorted(p.name for p in sets.glob("*.jsonl")) == ["all_keep.jsonl"]
    meta, rows = _load(sets, "all_keep")
    assert meta["family"] == "keepall" and meta["nominal_ratio"] == 1.0 and meta["policy_hint"] == "both"
    assert meta["population"] == "p6_single_image"
    assert set(rows) == {s.bench_id for s in samples}                       # no-target and 2-box samples included
    for s, (gh, gw) in zip(samples, GRIDS):
        assert rows[s.bench_id]["keep"] == list(range(gh * gw)) and rows[s.bench_id]["n_full"] == gh * gw
    raw = (plans / "roles_p7.plan").read_bytes()
    assert b"\r" not in raw and raw.startswith(b"# P7 ")
    head = raw.decode().splitlines()
    assert "8 cells, 4 lanes" in head[0]
    lanes = [l for l in head if l.strip() and not l.startswith("#")]
    assert len(lanes) == 4
    seen = []
    for i, lane in enumerate(lanes):
        w = shlex.split(lane)
        assert w[0] == "GRIP_SETS=$E/sets" and w[1] == "scripts/chain_slurm3.sh" and w[5] == "$E/preds/v2_roles"
        assert w[6] == f"r_rp7{'abcd'[i]}" and len(w[7:]) == 1
        seen += w[7:]
    assert sorted(seen) == sorted(f"{p}given-all_keep:--ratios 1" for p in ("", "late2-", "late8-", "late16-"))
    monkeypatch.setenv("GRIP_SETS", str(sets))
    for spec in seen:
        method = spec.split(":", 1)[0]
        c = get_method(method, 1.0, pos_policy="reindex")
        assert c.always_apply is True and c.bench_ids == set(rows)               # compressed path at ratio 1
        assert c.keep_position_ids is False and c.tag == method                   # reindex cell (no _kpid)
        assert get_method(method, 1.0, pos_policy="gather").tag == method + "_kpid"
        assert c.stage == ("encoder" if method.startswith("given-") else "llm_layer")


def test_keepall_baseline_error():
    """all_keep leaves out samples whose baseline row has an error (no baseline to compare with), counted in
    skipped; samples without a baseline-error keep range(N)."""
    from scripts import make_role_sets as mrs
    items = [mrs.P6Item(b, 10, 10, 280, 280) for b in ("a", "b", "c")]
    P = {"none": {1.0: {"a": _p(), "b": _p(error="CUDA OOM"), "c": _p()}}}
    out = mrs.fam_keepall(items, 0, P)["all_keep"]
    assert [r["bench_id"] for r in out["rows"]] == ["a", "c"] and out["skipped"] == {"baseline_error": 1}
    assert all(r["keep"] == list(range(100)) for r in out["rows"])


def _plan_structure(path):
    """What a plan runs, independent of how its lanes were balanced (estimated or real set sizes): LF only, the
    total cell count of the header, the lane tags in order, the lane-line prefix, and the multiset of specs."""
    raw = path.read_bytes()
    assert b"\r" not in raw
    text = raw.decode("utf-8").splitlines()
    cells = re.search(r"; (\d+) cells, (\d+) lanes", text[0]).groups()
    lanes = [shlex.split(l) for l in text if l.strip() and not l.startswith("#")]
    return cells, [w[6] for w in lanes], {tuple(w[:6]) for w in lanes}, sorted(x for w in lanes for x in w[7:])


# ----------------------------------------------------------------------------- unit tests (exact cells)

@pytest.mark.parametrize("gh,gw,cols", [(12, 16, [0, 5, 10, 15]), (9, 13, [0, 4, 8, 12]), (3, 3, [0, 2])])
def test_anchor_top_cells(gh, gw, cols):
    from scripts import make_role_sets as mrs
    it = mrs.P6Item("x", gh, gw, gw * 28, gh * 28)
    A, prot = mrs.anchor_tokens(it, "top")
    assert sorted(A.tolist()) == cols and A[0] == 0 and A[1] == gw - 1      # corners first
    assert set(np.flatnonzero(prot)) == set(range(gw))


def test_anchor_lr_cells():
    from scripts import make_role_sets as mrs
    it = mrs.P6Item("x", 12, 16, 16 * 28, 12 * 28)
    A, prot = mrs.anchor_tokens(it, "lr")
    cells = sorted(divmod(int(t), 16) for t in A)
    assert cells == [(0, 0), (2, 15), (4, 0), (7, 15), (9, 0), (11, 15)]          # alternating L, R
    g = np.arange(12 * 16).reshape(12, 16)
    assert set(np.flatnonzero(prot)) == set(g[:, 0]) | set(g[:, -1])
    # odd q (10x10: rows 0 2 4 7 9 = L R L R L): the first two picks cover both columns
    it = mrs.P6Item("y", 10, 10, 280, 280)
    A, prot = mrs.anchor_tokens(it, "lr")
    assert [divmod(int(t), 10) for t in A[:3]] == [(0, 0), (7, 9), (9, 0)]
    keep, ns = mrs.equal_swap(it, np.array([44, 55]), A, ~prot, len(A), mrs.rng_for("y", 0))
    assert ns == 2 and sorted(int(k) % 10 for k in keep) == [0, 9]


def _anchor_swap(mrs, it, kind, K):
    A, prot = mrs.anchor_tokens(it, kind)
    K = np.array(sorted(K), dtype=int)
    kept = np.zeros(it.N, dtype=bool); kept[K] = True
    miss = A[~kept[A]]
    keep, ns = mrs.equal_swap(it, K, miss, ~prot, len(miss), mrs.rng_for(it.bid, 0))
    return A, miss, keep, ns


def test_anchor_swap_edge_cases():
    from scripts import make_role_sets as mrs
    it = mrs.P6Item("z", 12, 16, 16 * 28, 12 * 28)
    # (a) K already holds every anchor
    K = [0, 5, 10, 15, 40, 77, 100]
    A, miss, keep, ns = _anchor_swap(mrs, it, "top", K)
    assert len(miss) == 0 and ns == 0 and keep.tolist() == K
    # (b) K = 2 non-anchor row-0 tokens: nothing removable
    A, miss, keep, ns = _anchor_swap(mrs, it, "top", [2, 3])
    assert len(miss) == 4 and ns == 0 and keep.tolist() == [2, 3]
    # (c) |K| = 3 < q = 4 with one removable token: the (0, 0) corner comes in
    A, miss, keep, ns = _anchor_swap(mrs, it, "top", [2, 3, 50])
    assert ns == 1 and keep.tolist() == [0, 2, 3]
    # lr: K holds every anchor already
    A_lr = mrs.anchor_tokens(it, "lr")[0].tolist()
    A, miss, keep, ns = _anchor_swap(mrs, it, "lr", A_lr + [40])
    assert ns == 0 and len(miss) == 0 and keep.tolist() == sorted(A_lr + [40])


def _p(boxes="absent", N=100, kept=tuple(range(12)), error=None):
    p = dict(kept_indices=list(kept), n_visual_tokens_full=N, visual_grids=[[1, 10, 10]])
    if boxes != "absent":
        p["boxes"] = boxes
    if error:
        p["error"] = error
    return p


def test_refill_fixed_cases():
    """10x10 grid, 280x280 image (28 px cells), K = tokens 0-11 (rows 0-1), ceil(12 / 4) = 3 swaps."""
    from scripts import make_role_sets as mrs
    K = list(range(12))
    cases = {   # bench_id -> official fastv_kpid row at 1/9
        "a_corner": _p([[200, 200, 280, 280]]),          # rect (7, 9, 7, 9): ring clipped at the image border
        "b_full": _p([[0, 0, 280, 280]]),                 # whole image: no removable token
        "c_invert": _p([[200, 200, 100, 100]]),           # corners sorted -> rect (3, 7, 3, 7)
        "d_missing": _p(),                                # no boxes key
        "e_none": _p(None),
        "f_three": _p([[1, 2, 3]]),
        "g_nan": _p([[float("nan"), 0, 1, 1]]),
        "h_offimg": _p([[300, 300, 350, 350]]),           # entirely off-image -> empty_box
        "i_degen": _p([[50, 50, 50, 90]]),                # zero width -> empty_box
        "k_error": _p([[0, 0, 100, 100]], error="oom"),   # error row -> no_kept
        "l_badN": _p([[0, 0, 100, 100]], N=99),           # n_visual_tokens_full mismatch -> no_kept
    }
    items = [mrs.P6Item(b, 10, 10, 280, 280) for b in sorted(list(cases) + ["j_absent"])]   # j: no official row
    P = {"fastv_kpid": {1 / 9: cases}}
    out = mrs.fam_refill(items, 0, P)
    g = np.arange(100).reshape(10, 10)
    for kind in ("edge", "box"):
        d = out[f"rf_{kind}_fastv_1_9"]
        assert d["skipped"] == {"no_kept": 3, "no_box": 4, "empty_box": 2}, d["skipped"]
        rows = {r["bench_id"]: r for r in d["rows"]}
        assert set(rows) == {"a_corner", "b_full", "c_invert"}
        assert rows["a_corner"]["pred_box_cells"] == [7, 9, 7, 9]
        assert rows["b_full"]["pred_box_cells"] == [0, 9, 0, 9] and rows["b_full"]["box_area_frac"] == 1.0
        assert rows["b_full"]["n_swapped"] == 0 and rows["b_full"]["keep"] == K
        assert rows["c_invert"]["pred_box_cells"] == [3, 7, 3, 7]
        assert rows["c_invert"]["box_area_frac"] == pytest.approx(100 * 100 / 280 ** 2)
        for r in rows.values():
            assert len(r["keep"]) == len(K)
        a = rows["a_corner"]
        assert a["n_swapped"] == 3 and a["n_target_missing"] == a["n_target"] == (15 if kind == "edge" else 9)
        assert set(a["keep"]) - set(K) <= set(g[7:, 7:].reshape(-1))    # edge: border before ring; box: rect
        assert set(K) - set(a["keep"]) <= set(K)
    # the exact rf_edge targets of the corner box: border of rows / cols 7-9 + the ring at row / col 6 only
    it = mrs.P6Item("t", 10, 10, 280, 280)
    T, near = mrs.refill_targets(it, (7, 9, 7, 9), "edge", mrs.rng_for("t", 0))
    exp = {(r, c) for r in range(6, 10) for c in range(6, 10)} - {(8, 8)}
    assert {divmod(int(t), 10) for t in T} == exp and len(T) == 15
    ring = {(6, c) for c in range(6, 10)} | {(r, 6) for r in range(6, 10)}
    assert {divmod(int(t), 10) for t in T[:8]} == exp - ring                     # border first
    assert {divmod(int(t), 10) for t in np.flatnonzero(near)} == {(r, c) for r in range(6, 10) for c in range(6, 10)}
    # anchor sets leave out the samples without a usable official set and keep the box-less ones
    anc = mrs.fam_anchor(items, 0, P)
    for kind in ("top", "lr", "base"):
        ids = {r["bench_id"] for r in anc[f"anc_{kind}_fastv_1_9"]["rows"]}
        assert ids == set(cases) - {"k_error", "l_badN"}
    assert not anc["anc_top_divprune_1_9"]["rows"]           # no official divprune rows at all
