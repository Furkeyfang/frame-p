"""analysis/mech_summary.py on a synthetic official + intervention tree: 40 single-box samples on a 6-column token grid
with 8 rows (even samples, gh % 4 == 0) or 7 rows (odd), 20-px cells, GT box one cell high in columns 2-3 with its
first row 0 / 1 / 4 / 6 by i % 4 (one per row stratum), plus one no-target sample outside the population.

Hand-checked: E0 top − rndgw (Δ, fixed / broken / net, kept tokens, the row-0 and rows >= 1 strata), the 2 x 2
interaction and the decision-rule verdict, a missing cell -> "not available"; E1 share of the row-0 gain kept (ratio
of paired means on the samples of X, top and rndgw), the reading codes and the factor verdicts, the reversal
interaction; E2 geometry vs the baseline prediction (dy, |dy|, log h/h0), failure-type shares, logged ops and set
bookkeeping, the count-matched placebo e2_img_rndgw: per-sample corrected effect (e2_img_all − top) − (e2_img_rndgw −
rndgw) (all and count-matched; no version with e3_noop for top), exposure of both arms from the set lines (raster
order) with the placebo-exposure terciles and the per-sample exposure csv, every TOPKEEP cell vs e3_noop, the path
verdict; E3
absorption depth and vs e3_noop; the kernel no-op's mismatch rate (box / text differs) and Δ Acc vs top; E7 on two
other models (cells, dy in image units, V − control / V − placebo on all and on the within-budget samples from the set
lines or the pred rows, the per-variant readings); E8 strip_top − strip_rnd and − strip_bot with an official base, k0
terciles and k0 > 0 from the set lines, the anc_base base of a late<k> method, the kept_indices fallback for k0; X top
− bottom by gh % 4 and the between-strata difference.  An empty tree (baseline only) runs and reports every section as
not available.  Variants: E8 with the last row as harmful as row 0 (not row-0 specific) and without strip_bot (not
resolved); rndgw missing (X − top alone on X ∩ top, E0 still read); an image placebo that hurts as much as R0' where
it is most exposed (path named but flagged) with a text placebo short on most lines (not resolved); a kernel no-op
that differs from top (flag on the E2 / E3 readings); a hooked-path kernel noise on every hooked cell (the corrected
effect cancels it and is the only corrected row; the flag is limited to the gain readings); an E0 divfill short of
candidates on part of the samples (verdict on the count-matched samples, add_short reported).
"""
import csv
import json
import math
import shutil

import numpy as np

from analysis.mech_summary import boot_ratio, boot_two, exposure, main
from eval.schema import Sample

MODEL = "qwen2.5-vl-7b"
Q3, IVL = "qwen3-vl-8b", "internvl3.5-8b"
DD = "(strip_top − strip_rnd) − (strip_bot − strip_rndb)"
CORR = "(e2_img_all − top) − (e2_img_rndgw − rndgw)"
NS, GW, CELL = 40, 6, 20
IDS = [f"s{i:02d}" for i in range(NS)]
R9 = 1 / 9
FR = [0, 1, 4, 6]                                          # first GT row by i % 4


def GH(i):
    return 8 if i % 2 == 0 else 7


def gt(i):
    f = FR[i % 4]
    return [40.0, f * CELL, 80.0, f * CELL + CELL]


def wrong(i):
    f = FR[i % 4] + 2
    return [40.0, f * CELL, 80.0, f * CELL + CELL]


def geo(i):                                                # one row down, twice as high: dy = +1.5, log h/h0 = log 2
    f = FR[i % 4] + 1
    return [40.0, f * CELL, 80.0, f * CELL + 2 * CELL]


def shifted(b):                                            # 1 px to the right: still right (IoU 39 / 41)
    return [b[0] + 1, b[1], b[2] + 1, b[3]]


NONE = lambda i: i % 10 != 9
TOP = lambda i: i % 2 == 0 or i % 3 == 0                   # 27 / 40
RNDGW = lambda i: i % 3 == 0                               # 14 / 40
GAIN = lambda i: TOP(i) and not RNDGW(i)                   # 13 / 40: i even, not a multiple of 3
DFT = lambda i: TOP(i) or i % 5 == 1                       # only_gall_divfilltop
POSMID = lambda i: i % 3 == 0 or i % 4 == 0                # e1_topposmid
TOPREV = lambda i: TOP(i) and i != 4
BOT5 = lambda i: i % 3 == 0 or i % 4 == 1                  # only_gall_bottom
OG = lambda i: i % 5 == 0                                  # only_gall
STOP = lambda i: i % 4 == 0                                # strip_top divprune 1/9
SRND = lambda i: i % 4 != 3                                # strip_rnd divprune 1/9
SBOT = lambda i: i % 2 == 0                                # strip_bot divprune 1/9
OFF = lambda i: i % 4 != 1                                 # divprune_kpid 1/9 (official base)
FBASE = lambda i: i % 2 == 1                               # late2-given-anc_base_fastv_1_9_kpid
FTOP = lambda i: i % 3 == 1                                # late2-given-strip_top_fastv_1_9_kpid
ALL = lambda i: True
EXP = lambda i: 8 if GAIN(i) else i % 8                    # e2_img_rndgw exposure (placebo keys from 8 - EXP)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pred(bid, i, tag, r, boxes, kept=None, extra=None, model=MODEL):
    gh = GH(i)
    p = {"bench_id": bid, "model": model, "method": tag, "retain": r, "raw_text": json.dumps(boxes), "boxes": boxes,
         "format_ok": bool(boxes), "n_visual_tokens_full": gh * GW, "visual_grids": [[1, gh, GW]], "error": None,
         "kept_indices": list(range(8)) if kept is None else kept}
    p.update(extra or {})
    return p


def _cell(root, tag, r, right, members=ALL, bad=wrong, extra=None, kept=None, good=None, model=MODEL):
    rows = [_pred(b, i, tag, r, ([good(i)] if good else [gt(i)]) if right(i) else ([] if bad is None else [bad(i)]),
                  kept(i) if kept else None, extra(i) if extra else None, model)
            for i, b in enumerate(IDS) if members(i)]
    rows.append(_pred("nt", 0, tag, r, [gt(0)], model=model))
    _write(root / model / tag / f"retain{r:g}.jsonl", rows)


def _set(sets, name, fields, members=ALL):
    _write(sets / f"{name}.jsonl", [{"_meta": {"set": name, "n": NS}}] +
           [dict({"bench_id": b, "keep": [0], "n_full": GH(i) * GW}, **fields(i))
            for i, b in enumerate(IDS) if members(i)])


def _blk(keys):
    return [{"keys": list(keys), "queries": "image", "layers": [0, 28]}]


def _samples(tmp_path):
    samples = [Sample(bench_id=b, dataset="syn", image_paths=[f"{b}.jpg"], prompt="x", answers=[gt(i)],
                      answer_image_idx=[0], widths=[GW * CELL], heights=[GH(i) * CELL]) for i, b in enumerate(IDS)]
    samples.append(Sample(bench_id="nt", dataset="syn", image_paths=["nt.jpg"], prompt="x", answers=[],
                          widths=[GW * CELL], heights=[8 * CELL]))
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json() for s in samples])
    off = tmp_path / "preds"
    _cell(off, "none", 1.0, NONE, bad=lambda i: [0.0, 0.0, 10.0, 10.0])
    return split, off


def _build(tmp_path):
    split, off = _samples(tmp_path)
    roles, sets = tmp_path / "roles", tmp_path / "sets"
    g = lambda n: f"given-{n}_kpid"
    # E0 (ivcgw missing)
    _cell(roles, g("only_gall_top"), R9, TOP)
    _cell(roles, g("only_gall_rndgw"), R9, RNDGW)
    _cell(roles, g("only_gall_divgw"), R9, RNDGW, extra=lambda i: {"given_added": list(range(6))})
    _cell(roles, g("only_gall_divfill"), R9, RNDGW)
    _cell(roles, g("only_gall_divfilltop"), R9, DFT)
    # E1 (topposlast, topcopymid, bottom, bottomfirst missing)
    _cell(roles, g("e1_toplast"), R9, RNDGW, members=lambda i: i != 5)
    _cell(roles, g("e1_topposmid"), R9, POSMID,
          extra=lambda i: {"given_ops": {"n_pos_src": 6, "n_copy_src": 0, "order": False, "block": []}})
    _cell(roles, g("e1_topcopylast"), R9, TOP)
    _cell(roles, g("e1_toprev"), R9, TOPREV)
    _cell(roles, g("e1_rndgwrev"), R9, RNDGW)
    # E2: the image arm loses the gain, its placebo nothing; the text arm keeps it (no e2_txt_rndgw set lines)
    _cell(roles, g("e2_img_all"), R9, RNDGW, extra=lambda i: {"given_ops": {
        "n_pos_src": 0, "n_copy_src": 0, "order": False, "block": [["image", 0, 28, 6]]}})
    _cell(roles, g("e2_img_rndgw"), R9, RNDGW)
    _cell(roles, g("e2_txt_all"), R9, TOP)
    _cell(roles, g("e2_txt_rndgw"), R9, RNDGW)
    _cell(roles, g("e2_img_hi"), R9, RNDGW, bad=None)                       # wrong = no box (collapse)
    _cell(roles, g("e2_txt_hi"), R9, lambda i: False, members=NONE, bad=geo)
    # set lines: keep 0..11 in raster order; R0' = 0..3 (exposure 8), the placebo's X = 4 tokens from 8 - EXP(i)
    _set(sets, "e2_img_all", lambda i: {"keep": list(range(12)), "block": _blk(range(4)), "k": 4})
    _set(sets, "e2_img_rndgw", lambda i: {"keep": list(range(12)), "block": _blk(range(8 - EXP(i), 12 - EXP(i))),
                                          "k": 4 if FR[i % 4] == 0 else 6, "n_short": 0})
    # E3; kernel no-op = top's outcomes, its box 1 px off (still right / still wrong) on i % 5 == 2
    _cell(roles, g("e3_k0"), R9, RNDGW)
    _cell(roles, g("e3_k2"), R9, POSMID)
    _cell(roles, g("e3_k8"), R9, TOP)
    _cell(roles, g("e3_k16"), R9, TOP)
    _cell(roles, g("e3_noop"), R9, TOP, good=lambda i: shifted(gt(i)) if i % 5 == 2 else gt(i),
          bad=lambda i: shifted(wrong(i)) if i % 5 == 2 else wrong(i))
    # X
    _cell(roles, g("only_gall_bottom"), R9, BOT5)
    _cell(roles, g("only_gall"), R9, OG)
    # E7: Qwen3-VL control / top / rndgw with set lines (top over budget on i % 4 == 0); InternVL control (every box
    # geo: dy in image units), imgtop = its placebo, tiletop without placebo, thumbtop missing, no set lines
    for m in (Q3, IVL):
        _cell(off, "none", 1.0, ALL, model=m)
    _cell(roles, g("only_gall_q3"), R9, RNDGW, model=Q3)
    _cell(roles, g("only_gall_q3_top"), R9, TOP, model=Q3)
    _cell(roles, g("only_gall_q3_rndgw"), R9, RNDGW, model=Q3)
    size = lambda i: 10 if i % 4 == 0 else 8
    _set(sets, "only_gall_q3", lambda i: {"keep": list(range(8)), "budget": 8, "over_budget": 0, "n_added": 0})
    for nm in ("only_gall_q3_top", "only_gall_q3_rndgw"):
        _set(sets, nm, lambda i: {"keep": list(range(size(i))), "budget": 8, "over_budget": int(size(i) > 8),
                                  "n_added": 4})
    _cell(roles, g("only_gall_ivl"), R9, lambda i: False, bad=geo, model=IVL)
    _cell(roles, g("only_gall_ivl_imgtop"), R9, TOP, model=IVL)
    _cell(roles, g("only_gall_ivl_imgtop_rnd"), R9, TOP, model=IVL)
    _cell(roles, g("only_gall_ivl_tiletop"), R9, TOP, model=IVL)
    # E8: divprune 1/9 (official base, strip_rndb missing), fastv 1/9 (anc_base), vispruner 1/9 (official only)
    _cell(off, "divprune_kpid", R9, OFF)
    _cell(roles, g("strip_top_divprune_1_9"), R9, STOP)
    _cell(roles, g("strip_rnd_divprune_1_9"), R9, SRND)
    _cell(roles, g("strip_bot_divprune_1_9"), R9, SBOT)
    _set(sets, "strip_top_divprune_1_9", lambda i: {"k0": i % 5, "kL": 2, "n_removed": i % 5, "n_added": i % 5})
    _cell(roles, "late2-given-anc_base_fastv_1_9_kpid", R9, FBASE)
    _cell(roles, "late2-given-strip_top_fastv_1_9_kpid", R9, FTOP)
    _cell(off, "vispruner_kpid", R9, ALL, kept=lambda i: [0, 1, 2, GH(i) * GW - 1])
    return dict(split=split, preds=off, roles=roles, sets=sets)


def _run(t, tmp_path, name="out"):
    out = tmp_path / name
    assert main(["--preds", str(t["preds"]), "--roles-preds", str(t["roles"]), "--split", str(t["split"]),
                 "--sets", str(t["sets"]), "--model", MODEL, "--out", str(out)]) == 0
    md = (out / f"mech_{MODEL}.md").read_text(encoding="utf-8")
    with open(out / f"mech_cells_{MODEL}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return md, rows


def _pick(rows, **kw):
    got = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(got) == 1, (kw, len(got))
    return got[0]


def _v(f, ids=range(NS)):
    return np.array([float(f(i)) for i in ids])


def test_boot_helpers():
    assert boot_ratio([1, 1, 1], [2, 2, 2]) == (0.5, 0.5, 0.5)
    assert all(math.isnan(x) for x in boot_ratio([1, 0], [0, 0]))
    r, lo, hi = boot_ratio([1, 0, 1, 1, 0], [1, 1, 1, 0, 1])
    assert abs(r - 0.75) < 1e-12 and lo <= r <= hi
    assert boot_two([1, 1], [0, 0, 0]) == (1.0, 1.0, 1.0)
    assert all(math.isnan(x) for x in boot_two([], [1]))


def test_exposure_helper():
    """Kept tokens outside the keys after the first key: raster order of the keep, or the line's order."""
    line = {"keep": [5, 1, 3, 9], "block": [{"keys": [3]}, {"keys": [9]}]}
    assert exposure(line) == (2, 1, 0.5)                                   # 1 3 5 9: after 3 -> 5, after 9 none
    assert exposure(dict(line, order=[9, 5, 3, 1])) == (2, 2, 1.5)         # 9 first -> 5, 1; after 3 -> 1
    for ln in ({"keep": [1, 2], "block": [{"keys": []}]}, {"keep": [1, 2]}):
        n, e, pk = exposure(ln)
        assert (n, e) == (0, 0) and math.isnan(pk)


def test_mech_summary(tmp_path):
    md, rows = _run(_build(tmp_path), tmp_path)
    for h in ("## Answer summary", "## E0.", "### E0a.", "### E0b.", "### E0c.", "### E0d.", "### E0e.", "## E1.",
              "## E2.", "### E2e.", "## E3.", "### E3c.", "### E3e.", "## E7.", "### E7a.", "### E7b.", "## E8.",
              "### E8a.", "### E8c.", "### E8e.", "## X."):
        assert h in md, h
    assert md.index("## E3.") < md.index("## E7.") < md.index("## E8.")
    assert "Population: 40 single-image single-box samples" in md
    summ = md.split("## Answer summary")[1].split("## E0.")[0]
    assert summ.count("\n- ") == 9 and "sections with data: E0, E1, E2, E3, E7, E8, X" in summ
    # E0: top − rndgw, all samples and two row strata
    p = _pick(rows, section="E0", table="E0b", label="top − rndgw", stratum="all")
    assert int(p["n"]) == NS and abs(float(p["d_acc"]) - 13 / 40) < 1e-12
    assert (int(p["fixed"]), int(p["broken"]), int(p["net"])) == (13, 0, 13)
    assert float(p["d_acc_lo"]) <= float(p["d_acc"]) <= float(p["d_acc_hi"])
    assert float(p["n_kept_a"]) == float(p["n_kept_b"]) == 8.0 and p["subset"] == "all"
    m = _pick(rows, section="E0", table="E0b", label="top − rndgw (count-matched)", stratum="all")
    assert int(m["n"]) == NS and m["d_acc"] == p["d_acc"] and m["subset"] == "count-matched"
    assert "40 of 40 samples keep the same number of tokens in every E0 cell present" in md
    assert "only_gall_divfill add_short unknown (no set lines with add_short)" in md
    d = _pick(rows, section="E0", table="E0b", label="divfill − rndgw", stratum="all")       # D1 pairing
    assert int(d["n"]) == NS and float(d["d_acc"]) == 0.0
    r0 = [i for i in range(NS) if i % 4 == 0]
    s = _pick(rows, section="E0", table="E0b-strata", label="top − rndgw", stratum="row 0")
    assert int(s["n"]) == len(r0) == 10 and abs(float(s["d_acc"]) - (_v(TOP, r0) - _v(RNDGW, r0)).mean()) < 1e-12
    rest = [i for i in range(NS) if i % 4 != 0]
    s = _pick(rows, section="E0", table="E0b-strata", label="top − rndgw", stratum="rows >= 1")
    assert int(s["n"]) == 30 and abs(float(s["d_acc"]) - (_v(TOP, rest) - _v(RNDGW, rest)).mean()) < 1e-12
    assert int(_pick(rows, section="E0", table="E0b-strata", label="top − rndgw", stratum="rows >= 6")["n"]) == 10
    # E0 2 x 2 interaction = mean(divfilltop − top) per sample; verdict
    it = _pick(rows, section="E0", table="E0d", label="(divfilltop − divfill) − (top − rndgw)")
    assert int(it["n"]) == NS and abs(float(it["d_acc"]) - (_v(DFT) - _v(TOP)).mean()) < 1e-12
    assert "E0 (coverage vs location): position-specific: row 0 beats as many diverse tokens" in md
    assert _pick(rows, section="E0", table="E0b", label="ivcgw − rndgw", stratum="all")["available"] == "0"
    assert "not available (missing: given-only_gall_ivcgw_kpid)" in md
    # E1: share of the row-0 gain kept
    tl = _pick(rows, section="E1", table="E1b", label="e1_toplast − top", stratum="all")
    assert int(tl["n"]) == NS - 1 and float(tl["share"]) == 0.0 and tl["reading"] == "rnd"
    pm = _pick(rows, section="E1", table="E1b", label="e1_topposmid − rndgw", stratum="all")
    share = (_v(POSMID) - _v(RNDGW)).mean() / (_v(TOP) - _v(RNDGW)).mean()
    assert abs(float(pm["share"]) - share) < 1e-12 and float(pm["share_lo"]) <= share <= float(pm["share_hi"])
    assert _pick(rows, section="E1", table="E1b", label="e1_topcopylast − top", stratum="all")["reading"] == "top"
    assert "sequence order: needed" in md and "content: not needed" in md
    assert _pick(rows, section="E1", table="E1b", label="e1_topposlast − top", stratum="all")["available"] == "0"
    rv = _pick(rows, section="E1", table="E1c", kind="interaction")
    assert abs(float(rv["d_acc"]) - ((_v(TOPREV) - _v(RNDGW)) - (_v(TOP) - _v(RNDGW))).mean()) < 1e-12
    # E1 strata of a gain row are restricted to the samples of X, top and rndgw
    s = _pick(rows, section="E1", table="E1b-strata", label="e1_toplast − top", stratum="rows 1-2")
    assert int(s["n"]) == 9                                    # i % 4 == 1 without i = 5
    # E2: geometry vs the baseline prediction, failure shares, logged ops, bookkeeping
    c = _pick(rows, section="E2", table="E2a", label="e2_txt_hi")
    assert int(c["cell_n"]) == sum(NONE(i) for i in range(NS)) == 36
    assert abs(float(c["cell_dy"]) - 1.5) < 1e-12 and abs(float(c["cell_ady"]) - 1.5) < 1e-12
    assert abs(float(c["cell_dx"])) < 1e-12 and abs(float(c["cell_dlh"]) - math.log(2)) < 1e-12
    assert abs(float(c["cell_dlw"])) < 1e-12
    assert float(c["cell_acc"]) == 0.0 and float(c["cell_fail_wrong_location"]) == 1.0
    c = _pick(rows, section="E2", table="E2a", label="e2_img_hi")
    assert float(c["cell_fail_collapse"]) == 1.0 and int(c["cell_n_wrong"]) == NS - 14
    c = _pick(rows, section="E2", table="E2a", label="e2_img_all")
    assert c["logged_ops"] == "40/40 rows; block image [0, 28) keys 6.0"
    c = _pick(rows, section="E2", table="E2a", label="e2_img_rndgw")
    assert float(c["set_n_short"]) == 0.0 and abs(float(c["set_k"]) - (4 * 10 + 6 * 30) / 40) < 1e-12
    assert _pick(rows, section="E2", table="E2a", label="e3_noop")["available"] == "1"
    assert not [r for r in rows if "e2_img_rnd_" in r.get("a_tag", "") or "e2_txt_rnd_" in r.get("a_tag", "")]
    # E2 placebo-corrected effect per sample (D2): image arm = (RNDGW − TOP) − 0, text arm = 0
    for lb, n in ((CORR, NS), (f"{CORR} (matched placebo)", NS)):
        r = _pick(rows, section="E2", table="E2c", kind="interaction", label=lb)
        assert int(r["n"]) == n and abs(float(r["d_acc"]) + 13 / 40) < 1e-12 and float(r["d_acc_hi"]) < 0, lb
        assert float(r["d_cd"]) == 0.0
    assert not [r for r in rows if r["kind"] == "interaction" and "e3_noop" in r["label"]]   # not noise-matched
    assert "− e3_noop) − (" not in md and "; noop in place of top" not in md
    r = _pick(rows, section="E2", table="E2c", kind="interaction", label="(e2_txt_all − top) − (e2_txt_rndgw − rndgw)")
    assert float(r["d_acc"]) == 0.0
    assert _pick(rows, section="E2", table="E2c", kind="interaction",
                 label="(e2_txt_all − top) − (e2_txt_rndgw − rndgw) (matched placebo)")["available"] == "0"
    gm = _pick(rows, section="E2", table="E2b", label="e2_img_all − top (matched placebo)", stratum="all")
    assert int(gm["n"]) == NS and gm["reading"] == "rnd" and gm["subset"] == "X ∩ top ∩ rndgw, matched placebo"
    assert "img: 40 of 40 e2_img_rndgw lines count-matched (n_short = 0)" in md
    # every TOPKEEP cell vs the hooked no-op (= top's outcomes here)
    vn = _pick(rows, section="E2", table="E2c", label="e2_img_all − e3_noop", stratum="all")
    assert int(vn["n"]) == NS and abs(float(vn["d_acc"]) + 13 / 40) < 1e-12
    assert _pick(rows, section="E2", table="E2c", label="e2_img_lo − e3_noop", stratum="all")["available"] == "0"
    assert _pick(rows, section="E2", table="E2c", label="e2_img_rndgw − rndgw", stratum="all")["d_acc"] == "0.0"
    # exposure: R0' 8 on every line, X 8 on the 13 gain samples (T3), i % 8 elsewhere; edges 4 / 7
    assert "X is less exposed than R0' on 27 of 40 lines" in md
    t3 = _pick(rows, section="E2", table="E2e", stratum="T3")
    assert int(t3["n_lines"]) == int(t3["n"]) == 13 and float(t3["d_acc"]) == -1.0 and float(t3["d_acc_hi"]) < 0
    assert float(t3["mean_exp_plc"]) == float(t3["mean_exp_all"]) == 8.0 and t3["exp_edges"] == "4 / 7"
    assert [int(_pick(rows, section="E2", table="E2e", stratum=k)["n_lines"]) for k in ("T1", "T2")] == [15, 12]
    with open(tmp_path / "out" / f"mech_e2_exposure_{MODEL}.csv", encoding="utf-8") as fh:
        ex = {r["bench_id"]: r for r in csv.DictReader(fh)}
    assert len(ex) == NS and "nt" not in ex
    assert (ex["s02"]["exposure_all"], ex["s02"]["exposure_rndgw"], ex["s02"]["exposure_tercile"]) == ("8", "8", "T3")
    assert ex["s02"]["corrected_img"] == "-1.0" and ex["s02"]["corrected_txt"] == "0.0" and ex["s02"]["matched"] == "1"
    assert (ex["s09"]["exposure_rndgw"], ex["s09"]["exposure_tercile"], ex["s09"]["n_keys_rndgw"]) == ("1", "T1", "4")
    kx = (ex["s09"]["key_exposure_rndgw"], ex["s02"]["key_exposure_rndgw"], ex["s09"]["key_exposure_all"])
    assert kx == ("1.0", "8.0", "8.0")
    assert ("Per-key exposure (image queries after each key, mean over the keys; reported, not stratified): R0' mean "
            "8.0, median 8.0, range 8-8; X mean 5.2") in md
    assert "E2 (attention path): row 0 acts through the image path (count-matched placebo); not resolved for text: " \
           "no e2_txt_rndgw set lines with k and n_short." in md
    # E3: absorbed at the first depth whose deletion reads ≈ top; vs the hooked no-op
    assert "absorbed by layer 8" in md and "k = 8: 100.0% [100.0%, 100.0%] (≈ top)" in md
    assert "k = 2: " in md and "(between)" in md
    k0 = _pick(rows, section="E3", table="E3c", label="e3_k0 − e3_noop", stratum="all")
    assert abs(float(k0["d_acc"]) + 13 / 40) < 1e-12
    # kernel no-op: box differs on i % 5 == 2 (8 samples), same Acc -> no flag
    nz = _pick(rows, section="E3", table="E3e", label="e3_noop − top", stratum="all")
    assert int(nz["n"]) == NS and int(nz["n_box_diff"]) == 8 and abs(float(nz["box_diff"]) - 0.2) < 1e-12
    assert abs(float(nz["text_diff"]) - 0.2) < 1e-12 and float(nz["d_acc"]) == 0.0
    assert float(nz["box_diff_lo"]) <= 0.2 <= float(nz["box_diff_hi"])
    assert "Kernel no-op (e3_noop vs top): the hooked path alone changes the predicted box on 20.0% [" in md
    assert "flag: the kernel no-op" not in md
    # E7: Qwen3-VL top − rndgw (row-0 specific), within budget on i % 4 != 0
    q = _pick(rows, section="E7", table="E7b", label=f"q3_top − q3_rndgw {Q3}", subset="all")
    assert int(q["n"]) == NS and abs(float(q["d_acc"]) - 13 / 40) < 1e-12
    w = _pick(rows, section="E7", table="E7b", label=f"q3_top − q3 {Q3}", subset="within budget")
    wi = [i for i in range(NS) if i % 4 != 0]
    assert int(w["n"]) == 30 and abs(float(w["d_acc"]) - (_v(TOP, wi) - _v(RNDGW, wi)).mean()) < 1e-12
    assert int(_pick(rows, section="E7", table="E7b", label=f"q3_top − q3_rndgw {Q3}", subset="within budget")["n"]) \
        == 30
    c = _pick(rows, section="E7", table="E7a", label=f"q3_top {Q3}")
    assert float(c["set_budget"]) == 8.0 and abs(float(c["set_over_budget"]) - 0.25) < 1e-12
    # InternVL control: every box one row down and twice as high -> dy in image heights, log h/h0 = log 2
    c = _pick(rows, section="E7", table="E7a", label=f"ivl {IVL}")
    want = np.mean([30.0 / (GH(i) * CELL) for i in range(NS)])
    assert abs(float(c["cell_dy"]) - want) < 1e-12 and abs(float(c["cell_dlh"]) - math.log(2)) < 1e-12
    assert float(c["cell_dx"]) == 0.0 and float(c["cell_acc"]) == 0.0
    v = _pick(rows, section="E7", table="E7b", label=f"ivl_imgtop − ivl {IVL}", subset="all")
    assert abs(float(v["dy_b"]) - want) < 1e-12
    assert abs(float(v["dy_a"]) - np.mean([0.0 if TOP(i) else 40.0 / (GH(i) * CELL) for i in range(NS)])) < 1e-12
    # no InternVL set lines: pred rows keep 8 tokens > B = ceil(N / 9) -> no within-budget sample
    assert _pick(rows, section="E7", table="E7b", label=f"ivl_imgtop − ivl {IVL}",
                 subset="within budget")["available"] == "0"
    assert "0 of 40 common samples keep exactly B tokens in both cells" in md
    assert _pick(rows, section="E7", table="E7a", label=f"ivl_thumbtop {IVL}")["available"] == "0"
    for s_ in ("qwen3-vl-8b top: row-0 specific", "internvl3.5-8b imgtop: more tokens help, but not measurably more",
               "internvl3.5-8b thumbtop: not available", "internvl3.5-8b tiletop: not resolved: placebo missing",
               "E7 (other models): qwen3-vl-8b top: row-0 specific", "internvl3.5-8b thumbtop: not available; "):
        assert s_ in md, s_
    assert "Qwen2.5-VL-7B under the same rule (--model cells): top − only_gall = +0.475" in md
    # E8 divprune 1/9: official base, key contrast, k0 strata from the set lines
    k = _pick(rows, section="E8", table="E8c", label="strip_top − strip_rnd divprune 1_9", stratum="all")
    assert int(k["n"]) == NS and abs(float(k["d_acc"]) - (_v(STOP) - _v(SRND)).mean()) < 1e-12
    assert abs(float(k["d_acc"]) + 0.5) < 1e-12 and k["base_kind"] == "official"
    b = _pick(rows, section="E8", table="E8c", label="strip_top − base divprune 1_9", stratum="all")
    assert b["b_tag"] == "divprune_kpid" and abs(float(b["d_acc"]) - (_v(STOP) - _v(OFF)).mean()) < 1e-12
    t1 = [i for i in range(NS) if i % 5 <= 1]
    s = _pick(rows, section="E8", table="E8e", label="strip_top − strip_rnd divprune 1_9", stratum="T1")
    assert int(s["n"]) == len(t1) == 16 and abs(float(s["d_acc"]) - (_v(STOP, t1) - _v(SRND, t1)).mean()) < 1e-12
    assert s["k0_edges"] == "1 / 3"
    assert int(_pick(rows, section="E8", table="E8e", label="strip_top − strip_rnd divprune 1_9",
                     stratum="T3")["n"]) == 8
    assert int(_pick(rows, section="E8", table="E8e", label="strip_top − strip_rnd divprune 1_9",
                     stratum="k0 > 0")["n"]) == 32
    bk = _pick(rows, section="E8", table="E8a", label="bookkeeping divprune 1_9")
    assert abs(float(bk["mean_k0"]) - 2.0) < 1e-12 and bk["k_source"] == "strip_top_divprune_1_9 lines"
    assert _pick(rows, section="E8", table="E8c", label="strip_rndb − base divprune 1_9",
                 stratum="all")["available"] == "0"
    # E8 fastv 1/9: anc_base base; vispruner 1/9: k0 / kL from the official kept_indices
    f = _pick(rows, section="E8", table="E8c", label="strip_top − base fastv 1_9", stratum="all")
    assert f["base_kind"] == "anc_base" and f["b_tag"] == "late2-given-anc_base_fastv_1_9_kpid"
    assert abs(float(f["d_acc"]) - (_v(FTOP) - _v(FBASE)).mean()) < 1e-12
    v = _pick(rows, section="E8", table="E8a", label="bookkeeping vispruner 1_9")
    assert float(v["mean_k0"]) == 3.0 and float(v["mean_kL"]) == 1.0 and v["k_source"] == "vispruner_kpid kept_indices"
    tb = _pick(rows, section="E8", table="E8c", label="strip_top − strip_bot divprune 1_9", stratum="all")
    assert abs(float(tb["d_acc"]) - (_v(STOP) - _v(SBOT)).mean()) < 1e-12 and float(tb["d_acc_hi"]) < 0
    assert "rely on row 0 (top − rnd and top − bot CIs below 0): 1 (divprune 1/9 top − rnd" in md
    assert ("E8 (official methods and row 0): some official methods rely on the row-0 tokens they keep (removing "
            "them hurts more than removing as many random kept tokens and more than removing the last row); top − "
            "rnd CI < 0 in 1/1, of which top − bot CI < 0 too in 1.") in md
    assert _pick(rows, section="E8", table="E8c-inter", label=f"{DD} divprune 1_9")["available"] == "0"  # no rndb
    # X: top − bottom by gh % 4 and the between-strata difference
    ev, od = [i for i in range(NS) if i % 2 == 0], [i for i in range(NS) if i % 2 == 1]
    x0 = _pick(rows, section="X", table="X", label="top − bottom", stratum="gh % 4 == 0")
    assert int(x0["n"]) == 20 and abs(float(x0["d_acc"]) - (_v(TOP, ev) - _v(BOT5, ev)).mean()) < 1e-12
    dd = _pick(rows, section="X", table="X", label="top − bottom", stratum="gh%4 difference")
    want = (_v(TOP, ev) - _v(BOT5, ev)).mean() - (_v(TOP, od) - _v(BOT5, od)).mean()
    assert abs(float(dd["d_acc"]) - want) < 1e-12 and float(dd["d_acc_lo"]) <= want <= float(dd["d_acc_hi"])
    assert want > 0 and float(dd["d_acc_lo"]) > 0 and "opposite to the window confound" in md
    assert _pick(rows, section="X", table="X", label="top − e1_bottom", stratum="all")["available"] == "0"
    assert "Population: 20 samples with gh % 4 == 0, 20 with gh % 4 != 0." in md


def test_mech_empty(tmp_path):
    """Baseline only, no intervention root, no set files: every section is reported as not available."""
    split, off = _samples(tmp_path)
    out = tmp_path / "out"
    assert main(["--preds", str(off), "--roles-preds", str(tmp_path / "absent"), "--split", str(split),
                 "--model", MODEL, "--out", str(out)]) == 0
    md = (out / f"mech_{MODEL}.md").read_text(encoding="utf-8")
    assert "sections with data: none" in md
    e8 = md.split("## E8.")[1].split("## X.")[0]
    assert e8.count("No strip cell is available yet.") == 4
    for s in ("E0 (coverage vs location): Not available yet", "E1 (ids / order / content): Not available yet",
              "E2 (attention path): Not available yet", "E3 (absorption depth): Not available yet",
              "Kernel no-op (e3_noop vs top): not available (missing: given-e3_noop_kpid, given-only_gall_top_kpid)",
              "E7 (other models): Not available yet", "E8 (official methods and row 0): Not available yet",
              "X (ViT window confound): Not available yet",
              "only_gall_divfill add_short unknown", "not available (no e2 set lines of both arms"):
        assert s in md, s
    assert ("| qwen3-vl-8b | none (baseline) | uncompressed | not available (missing: qwen3-vl-8b/none under "
            "--preds) |") in md
    with open(out / f"mech_cells_{MODEL}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and not any(r["available"] == "1" for r in rows if r["kind"] != "cell")
    with open(out / f"mech_e2_exposure_{MODEL}.csv", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 0


def test_mech_e8_last_row_control(tmp_path):
    """E8 rule: reliance on row 0 needs strip_top below strip_rnd AND below strip_bot."""
    t = _build(tmp_path)
    _cell(t["roles"], "given-strip_bot_divprune_1_9_kpid", R9, STOP)        # the last row hurts exactly as much
    _cell(t["roles"], "given-strip_rndb_divprune_1_9_kpid", R9, SRND)
    md, rows = _run(t, tmp_path, "out_border")
    k = _pick(rows, section="E8", table="E8c", label="strip_top − strip_rnd divprune 1_9", stratum="all")
    assert float(k["d_acc_hi"]) < 0
    tb = _pick(rows, section="E8", table="E8c", label="strip_top − strip_bot divprune 1_9", stratum="all")
    assert float(tb["d_acc"]) == 0.0
    dd = _pick(rows, section="E8", table="E8c-inter", label=f"{DD} divprune 1_9")
    assert int(dd["n"]) == NS and float(dd["d_acc"]) == 0.0
    assert "rely on the row-0 tokens they keep" not in md
    assert ("E8 (official methods and row 0): not row-0 specific: removing row 0 hurts more than removing as many "
            "random kept tokens, but not measurably more than removing the last row; top − rnd CI < 0 in 1/1, of "
            "which top − bot CI < 0 too in 0.") in md
    shutil.rmtree(t["roles"] / MODEL / "given-strip_bot_divprune_1_9_kpid")
    md, _ = _run(t, tmp_path, "out_nolast")
    assert ("E8 (official methods and row 0): not resolved: removing row 0 hurts more than removing as many random "
            "kept tokens, but the last-row control strip_bot is missing") in md


def test_mech_without_rndgw(tmp_path):
    """rndgw missing: X − top alone on X ∩ top (rows and strata), no share; E0 still read from top − divgw and
    divfilltop − divfill; no placebo-corrected E2 effect (it needs rndgw)."""
    t = _build(tmp_path)
    shutil.rmtree(t["roles"] / MODEL / "given-only_gall_rndgw_kpid")
    md, rows = _run(t, tmp_path)
    ids = [i for i in range(NS) if i != 5]
    tl = _pick(rows, section="E1", table="E1b", label="e1_toplast − top", stratum="all")
    assert tl["available"] == "1" and int(tl["n"]) == NS - 1 and tl["subset"] == "X ∩ top"
    assert tl.get("share", "") == "" and tl["reading"] == "na"
    assert abs(float(tl["d_acc"]) - (_v(RNDGW, ids) - _v(TOP, ids)).mean()) < 1e-12
    assert _pick(rows, section="E1", table="E1b", label="e1_toplast − rndgw", stratum="all")["available"] == "0"
    s = _pick(rows, section="E1", table="E1b-strata", label="e1_toplast − top", stratum="rows 1-2")
    assert int(s["n"]) == 9 and s["subset"] == "X ∩ top"
    assert ("E1 (ids / order / content): Not resolved yet: the share of the row-0 gain needs top and rndgw "
            "(missing: given-only_gall_rndgw_kpid); so far e1_toplast − top") in md
    assert "E3 (absorption depth): Not resolved yet" in md and "E2 (attention path): Not resolved yet" in md
    assert _pick(rows, section="E2", table="E2c", kind="interaction", label=CORR)["available"] == "0"
    assert _pick(rows, section="E2", table="E2e", stratum="T3")["available"] == "0"
    assert _pick(rows, section="E0", table="E0b", label="top − rndgw", stratum="all")["available"] == "0"
    assert "E0 (coverage vs location): position-specific" in md


def test_mech_e2_exposure_flag(tmp_path):
    """Image placebo that hurts as much as blocking R0' where it is most exposed (T3): the corrected effect is < 0
    overall but 0 in T3, so the named image path is flagged; a text placebo short on 30 of 40 lines leaves 10
    count-matched samples (not resolved)."""
    t = _build(tmp_path)
    g1 = lambda i: i % 2 == 0                                              # top = rndgw = right; elsewhere a gain
    hi = lambda i: i % 4 == 0                                              # the most exposed placebo lines (inside g1)
    _cell(t["roles"], "given-only_gall_top_kpid", R9, ALL)
    _cell(t["roles"], "given-e3_noop_kpid", R9, ALL)                     # no kernel-noise flag
    _cell(t["roles"], "given-only_gall_rndgw_kpid", R9, g1)
    _cell(t["roles"], "given-e2_img_all_kpid", R9, lambda i: False)
    _cell(t["roles"], "given-e2_img_rndgw_kpid", R9, lambda i: g1(i) and not hi(i))
    ex = lambda i: 8 if hi(i) else i % 8
    _set(t["sets"], "e2_img_rndgw", lambda i: {"keep": list(range(12)), "block": _blk(range(8 - ex(i), 12 - ex(i))),
                                               "k": 4, "n_short": 0})
    _set(t["sets"], "e2_txt_rndgw", lambda i: {"k": 6, "n_short": 0 if i < 10 else 3})
    md, rows = _run(t, tmp_path)
    r = _pick(rows, section="E2", table="E2c", kind="interaction", label=f"{CORR} (matched placebo)")
    assert int(r["n"]) == NS and abs(float(r["d_acc"]) + 30 / 40) < 1e-12 and float(r["d_acc_hi"]) < 0
    t3 = _pick(rows, section="E2", table="E2e", stratum="T3")
    assert int(t3["n"]) == 10 and float(t3["d_acc"]) == 0.0 and float(t3["d_ab"]) == float(t3["d_cd"]) == -1.0
    assert t3["exp_edges"] == "3 / 7"
    t1 = _pick(rows, section="E2", table="E2e", stratum="T1")
    assert int(t1["n"]) == 15 and float(t1["d_acc"]) == -1.0
    assert "img: 40 of 40 e2_img_rndgw lines count-matched" in md and "txt: 10 of 40 e2_txt_rndgw lines" in md
    assert ("E2 (attention path): row 0 acts through the image path (count-matched placebo) (image flagged: the "
            "correction has no CI below 0 in the highest placebo-exposure tercile T3 (+0.000 [+0.000, +0.000]), so "
            "the image reading may reflect the placebo's lower exposure); not resolved for text: 10 count-matched "
            "placebo samples, fewer than 30.") in md


def test_mech_noop_flag(tmp_path):
    """A kernel no-op that loses accuracy against top: Δ Acc and mismatch reported, E2 / E3 readings flagged."""
    t = _build(tmp_path)
    _cell(t["roles"], "given-e3_noop_kpid", R9, RNDGW)
    md, rows = _run(t, tmp_path)
    nz = _pick(rows, section="E3", table="E3e", label="e3_noop − top", stratum="all")
    assert abs(float(nz["d_acc"]) + 13 / 40) < 1e-12 and int(nz["n_box_diff"]) == 13 and int(nz["broken"]) == 13
    flag = "[flag: the kernel no-op itself differs from top (e3_noop − top = -0.325 ["
    gain = ("so the gain readings (X − top, X − rndgw, share of the gain: a hooked cell vs unhooked ones) include the "
            "hooked path's kernel noise; X − e3_noop (same keep, same hooked path) is free of it")
    corr = ("; the placebo-corrected effect (e2_<q>_all − top) − (e2_<q>_rndgw − rndgw) is hooked − unhooked in both "
            "terms and cancels its keep-independent part, so it is the noise-matched reading]")
    e2 = [ln for ln in md.split("\n") if ln.startswith("- E2 (attention path)")][0]
    e3 = [ln for ln in md.split("\n") if ln.startswith("- E3 (absorption depth)")][0]
    assert flag in e2 and flag in e3 and gain in e2 and gain in e3
    assert corr in e2 and "placebo-corrected" not in e3 and e3.endswith(f"{gain}].")
    assert "see the vs e3_noop rows" not in md
    vn = _pick(rows, section="E2", table="E2c", label="e2_img_all − e3_noop", stratum="all")
    assert float(vn["d_acc"]) == 0.0                                       # img_all = RNDGW = noop
    assert not [r for r in rows if r["kind"] == "interaction" and "e3_noop" in r["label"]]


def test_mech_noop_noise_cancels(tmp_path):
    """Hooked-path kernel noise H = (i % 5 == 2) on every hooked cell (wrong there; e3_noop = TOP and not H, the image
    arm and its placebo RNDGW and not H; true corrected effect = mean(RNDGW − TOP) = -13 / 40).  The corrected effect
    (e2_img_all − top) − (e2_img_rndgw − rndgw) is hooked − unhooked in both terms and recovers it exactly; the
    e3_noop-for-top version (= corrected − (e3_noop − top), biased by +5 / 40 here) is not reported, and the no-op
    flag points to the corrected effect as the noise-matched reading, not away from it."""
    t = _build(tmp_path)
    H = lambda i: i % 5 == 2
    _cell(t["roles"], "given-e3_noop_kpid", R9, lambda i: TOP(i) and not H(i))
    _cell(t["roles"], "given-e2_img_rndgw_kpid", R9, lambda i: RNDGW(i) and not H(i))
    _cell(t["roles"], "given-e2_img_all_kpid", R9, lambda i: RNDGW(i) and not H(i))
    md, rows = _run(t, tmp_path)
    true = (_v(RNDGW) - _v(TOP)).mean()
    assert abs(true + 13 / 40) < 1e-12
    for lb in (CORR, f"{CORR} (matched placebo)"):
        r = _pick(rows, section="E2", table="E2c", kind="interaction", label=lb)
        assert int(r["n"]) == NS and abs(float(r["d_acc"]) - true) < 1e-12 and float(r["d_acc_hi"]) < 0, lb
    nz = _pick(rows, section="E3", table="E3e", label="e3_noop − top", stratum="all")
    assert abs(float(nz["d_acc"]) + 5 / 40) < 1e-12 and float(nz["d_acc_hi"]) < 0     # TOP on H: 2, 12, 22, 27, 32
    assert not [r for r in rows if r["kind"] == "interaction" and "e3_noop" in r["label"]]
    assert "− e3_noop) − (" not in md
    with open(tmp_path / "out" / f"mech_e2_exposure_{MODEL}.csv", encoding="utf-8") as fh:
        ex = {r["bench_id"]: r for r in csv.DictReader(fh)}
    assert all(float(ex[b]["corrected_img"]) == float(RNDGW(i)) - float(TOP(i)) for i, b in enumerate(IDS))
    vn = _pick(rows, section="E2", table="E2c", label="e2_img_all − e3_noop", stratum="all")
    want = (_v(lambda i: RNDGW(i) and not H(i)) - _v(lambda i: TOP(i) and not H(i))).mean()
    assert abs(float(vn["d_acc"]) - want) < 1e-12 and abs(want + 10 / 40) < 1e-12        # hooked − hooked
    e2 = [ln for ln in md.split("\n") if ln.startswith("- E2 (attention path)")][0]
    assert e2.startswith("- E2 (attention path): row 0 acts through the image path (count-matched placebo)")
    assert "[flag: the kernel no-op itself differs from top (e3_noop − top = -0.125 [" in e2
    assert "the placebo-corrected effect (e2_<q>_all − top) − (e2_<q>_rndgw − rndgw) is hooked − unhooked" in e2
    assert "see the vs e3_noop rows" not in md


def test_mech_e0_count_matched(tmp_path):
    """divfill short of add candidates on part of the samples (add_short > 0): the row-0 effect on a diverse fill
    exists only there, so the count-matched reading is not position-specific; add_short is reported."""
    t = _build(tmp_path)
    u = lambda i: i % 4 == 0
    _cell(t["roles"], "given-only_gall_divfill_kpid", R9, RNDGW, kept=lambda i: list(range(6 if u(i) else 8)))
    _cell(t["roles"], "given-only_gall_divfilltop_kpid", R9, lambda i: RNDGW(i) or u(i))
    _set(t["sets"], "only_gall_divfill", lambda i: {"add_short": 2 if u(i) else 0})
    md, rows = _run(t, tmp_path)
    a = _pick(rows, section="E0", table="E0b", label="divfilltop − divfill", stratum="all")
    assert int(a["n"]) == NS and float(a["d_acc_lo"]) > 0 and float(a["n_kept_b"]) == (10 * 6 + 30 * 8) / 40
    m = _pick(rows, section="E0", table="E0b", label="divfilltop − divfill (count-matched)", stratum="all")
    assert int(m["n"]) == 30 and float(m["d_acc"]) == 0.0 and float(m["n_kept_b"]) == 8.0
    it = _pick(rows, section="E0", table="E0d", label="(divfilltop − divfill) − (top − rndgw) (count-matched)")
    mi = [i for i in range(NS) if not u(i)]
    assert int(it["n"]) == 30 and abs(float(it["d_acc"]) + (_v(TOP, mi) - _v(RNDGW, mi)).mean()) < 1e-12
    s = _pick(rows, section="E0", table="E0b-strata", label="divfilltop − divfill (count-matched)", stratum="row 0")
    assert s["available"] == "0"                                           # the row-0 stratum is i % 4 == 0 = u
    assert "30 of 40 samples keep the same number of tokens in every E0 cell present" in md
    assert "only_gall_divfill add short on 10 of 40 lines (mean add_short 0.50)" in md
    assert abs(float(_pick(rows, section="E0", table="E0a", label="divfill")["set_add_short"]) - 0.5) < 1e-12
    assert "position-specific" not in md
    assert "E0 (coverage vs location): mixed / not resolved by the available cells" in md
