"""analysis/p8_summary.py on a synthetic official + intervention tree (6x6 token grid, 20-px cells, 30 single-box
samples plus one no-target sample outside the population).

One set per question, hand-checked: Q1 only_gall_top − only_gall (gather) Δ / fixed / broken / CI ordering and
top − rndgw on the 'rndgw not short' subset from the set file; Q2 keep0 − loro_before and near − far on the clean
subset (n_row0_deleted); Q3 rep_addedge − rep_rndswap on the broken samples, rep_addedge_all vs the
"rep_base + official" base (fixed / broken counts) and vs anc_base for fastv; missing cells -> "not available".
"""
import csv
import json

import numpy as np

from analysis.p8_summary import main
from eval.schema import Sample

MODEL = "qwen2.5-vl-7b"
NS, GH, GW, CELL = 30, 6, 6, 20
IDS = [f"s{i:02d}" for i in range(NS)]
GT = [40.0, 40.0, 80.0, 80.0]
WRONG = [40.0, 80.0, 80.0, 120.0]                 # 2 rows below the GT, IoU 0
R9 = 1 / 9

NONE = lambda i: i % 10 != 9
OG = lambda i: i % 3 == 0                                          # given-only_gall_kpid
TOP = lambda i: (i % 3 == 0 or i % 2 == 0) and i not in (3, 9)    # given-only_gall_top_kpid
RNDGW = lambda i: i % 3 == 0 and i % 4 != 1                        # given-only_gall_rndgw_kpid
SHORT = lambda i: i % 5 == 0                                       # rndgw line with n_added < n_match
BEF = lambda i: i % 2 == 0                                         # given-loro_before_kpid
K0 = lambda i: i % 2 == 0 or i % 3 == 0                            # given-loro_before_keep0_kpid
NEAR = lambda i: i % 10 != 9
FAR = lambda i: i % 4 == 0
NEAR_ROW0 = {1: 2, 2: 2}                                           # near deletes row-0 tokens here
FAR_ROW0 = {3: 3}                                                  # far deletes only part of row 0 here
OFF = lambda i: i % 2 == 0                                         # divprune_kpid @1/9 (official)
BROKEN = lambda i: NONE(i) and not OFF(i)                          # official-broken samples
REPB = lambda i: i % 3 == 0                                        # rep_base divprune 1/9
ADDE = lambda i: i % 3 == 0 or i % 5 == 0                          # rep_addedge divprune 1/9
RNDS = lambda i: i % 3 == 0 and i != 3                             # rep_rndswap divprune 1/9
ALLE = lambda i: i % 4 != 2                                        # rep_addedge_all divprune 1/9
FBASE = lambda i: i % 2 == 1                                       # late2-given-anc_base_fastv_1_9_kpid
FADDG = lambda i: i % 3 != 0                                       # late2-given-rep_addg_all_fastv_1_9_kpid
# coverage of the tag / file-name variants and of the extra bookkeeping
OG_R = lambda i: i % 2 == 0                                        # given-only_gall (reindex)
TOP_R = lambda i: i % 2 == 0 or i % 5 == 0                         # given-only_gall_top (reindex)
TOPB = lambda i: TOP(i) and i != 4                                 # given-only_gall_topblank_kpid
BIMGR = lambda i: i % 3 == 0                                       # given-only_gall_bimgrnd_kpid
BIMG_SHORT = lambda i: i % 6 == 1                                  # bimgrnd line with n_added < n_match
BIMG_D = lambda i: i % 7 == 3                                      # bimgrnd line with a border distractor
R0FILL = lambda i: i % 7 == 0                                      # only_gall line whose fill took a row-0 token
SWAP_RND = {1: 1}                                                  # rndswap n_added (else 2 = n_added_edge)
DOFF2 = lambda i: i % 2 == 1                                       # divprune_kpid @2/9 (official)
DALL2 = lambda i: i % 3 != 2                                       # rep_addedge_all divprune 2/9 (no rep_base)
IOFF2 = lambda i: i % 3 != 0                                       # ivcprune_kpid @2/9 (official)
IBROKEN2 = lambda i: NONE(i) and not IOFF2(i)
IREPB2 = lambda i: i % 2 == 0                                      # late16-given-rep_base_ivcprune_2_9_kpid
IADDG2 = lambda i: i % 4 != 0                                      # late16-given-rep_addg_all_ivcprune_2_9_kpid
FOFF = lambda i: i % 3 == 0                                        # fastv_kpid @1/9 (official)
R29 = 2 / 9


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pred(bid, tag, r, boxes):
    return {"bench_id": bid, "model": MODEL, "method": tag, "retain": r, "raw_text": "", "boxes": boxes,
            "format_ok": bool(boxes), "n_visual_tokens_full": GH * GW, "visual_grids": [[1, GH, GW]], "error": None,
            "kept_indices": list(range(8))}


def _cell(root, tag, r, right, members=lambda i: True, base=False):
    rows = [_pred(b, tag, r, [GT] if right(int(b[1:])) else ([[0.0, 0.0, 10.0, 10.0]] if base else [WRONG]))
            for b in IDS if members(int(b[1:]))]
    rows.append(_pred("nt", tag, r, [GT]))
    _write(root / MODEL / tag / f"retain{r:g}.jsonl", rows)


def _set(sets, name, fields, keep=lambda i: [0], members=lambda i: True):
    _write(sets / f"{name}.jsonl", [{"_meta": {"set": name, "n": NS, "row0_mixed": 2,
                                               "skipped": {"before_lt_gw": 0}}}] +
           [dict({"bench_id": b, "keep": keep(int(b[1:])), "n_full": GH * GW}, **fields(int(b[1:])))
            for b in IDS if members(int(b[1:]))])


def _gt_idx(sample):
    from scripts.make_role_sets import Item
    return [int(x) for x in Item(sample, GH, GW).G]


def _build(tmp_path):
    samples = [Sample(bench_id=b, dataset="syn", image_paths=[f"{b}.jpg"], prompt="x", answers=[GT],
                      answer_image_idx=[0], widths=[GW * CELL], heights=[GH * CELL]) for b in IDS]
    samples.append(Sample(bench_id="nt", dataset="syn", image_paths=["nt.jpg"], prompt="x", answers=[],
                          widths=[GW * CELL], heights=[GH * CELL]))
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json() for s in samples])
    off, roles, sets = tmp_path / "preds", tmp_path / "roles", tmp_path / "sets"
    _cell(off, "none", 1.0, NONE, base=True)
    _cell(off, "divprune_kpid", R9, OFF)
    # Q1 (gather only: every reindex cell and only_gall_tok0 are missing)
    _cell(roles, "given-only_gall_kpid", R9, OG)
    _cell(roles, "given-only_gall_top_kpid", R9, TOP)
    _cell(roles, "given-only_gall_rndgw_kpid", R9, RNDGW)
    _set(sets, "only_gall_rndgw", lambda i: {"n_added": 3 if SHORT(i) else 6, "n_match": 6})
    # Q2
    _cell(roles, "given-loro_before_kpid", 1.0, BEF)
    _cell(roles, "given-loro_before_keep0_kpid", 1.0, K0)
    _cell(roles, "given-loro_before_near_kpid", 1.0, NEAR)
    _cell(roles, "given-loro_before_far_kpid", 1.0, FAR)
    _set(sets, "loro_before_near", lambda i: {"n_deleted": 6, "n_row0_deleted": NEAR_ROW0.get(i, 0)})
    _set(sets, "loro_before_far", lambda i: {"n_deleted": 6, "n_row0_deleted": FAR_ROW0.get(i, GW)})
    # Q3 (divprune 1/9: encoder stage; fastv 1/9: late2- with an anc_base cell)
    _cell(roles, "given-rep_base_divprune_1_9_kpid", R9, REPB, BROKEN)
    _cell(roles, "given-rep_addedge_divprune_1_9_kpid", R9, ADDE, BROKEN)
    _cell(roles, "given-rep_rndswap_divprune_1_9_kpid", R9, RNDS, BROKEN)
    _cell(roles, "given-rep_addedge_all_divprune_1_9_kpid", R9, ALLE)
    _cell(roles, "late2-given-anc_base_fastv_1_9_kpid", R9, FBASE)
    _cell(roles, "late2-given-rep_addg_all_fastv_1_9_kpid", R9, FADDG)
    # variants: reindex tags, topblank, bimgrnd with its clean-subset fields, row-0 fill bookkeeping, rndswap swaps,
    # 2/9 files (retain0.222222), the late16- prefix with a pipeline-mix base, the Q3c pipeline gap
    G = _gt_idx(samples[0])
    row0_out = [t for t in range(GW) if t not in G]
    other = [t for t in range(GW, GH * GW) if t not in G][:2]
    _cell(roles, "given-only_gall", R9, OG_R)
    _cell(roles, "given-only_gall_top", R9, TOP_R)
    _cell(roles, "given-only_gall_topblank_kpid", R9, TOPB)
    _cell(roles, "given-only_gall_bimgrnd_kpid", R9, BIMGR)
    _set(sets, "only_gall_bimgrnd", lambda i: {"n_added": 4 if BIMG_SHORT(i) else 6, "n_match": 6,
                                               "n_border_d": int(BIMG_D(i)), "n_bimg": 3},
         keep=lambda i: G + other)
    _set(sets, "only_gall", lambda i: {"fill_short": int(R0FILL(i))},
         keep=lambda i: sorted(G + ([row0_out[1]] if R0FILL(i) else other)))
    _set(sets, "only_gall_top", lambda i: {"fill_short": 0}, keep=lambda i: sorted(set(G) | set(range(GW))))
    _set(sets, "rep_rndswap_divprune_1_9", lambda i: {"n_added": SWAP_RND.get(i, 2), "n_added_edge": 2},
         members=BROKEN)
    _cell(off, "divprune_kpid", R29, DOFF2)
    _cell(roles, "given-rep_addedge_all_divprune_2_9_kpid", R29, DALL2)
    _cell(off, "ivcprune_kpid", R29, IOFF2)
    _cell(roles, "late16-given-rep_base_ivcprune_2_9_kpid", R29, IREPB2, IBROKEN2)
    _cell(roles, "late16-given-rep_addg_all_ivcprune_2_9_kpid", R29, IADDG2)
    _cell(off, "fastv_kpid", R9, FOFF)
    return dict(split=split, preds=off, roles=roles, sets=sets, G=G)


def _run(tmp_path):
    t = _build(tmp_path)
    out = tmp_path / "out"
    assert main(["--preds", str(t["preds"]), "--roles-preds", str(t["roles"]), "--split", str(t["split"]),
                 "--sets", str(t["sets"]), "--model", MODEL, "--out", str(out)]) == 0
    md = (out / f"p8_{MODEL}.md").read_text(encoding="utf-8")
    with open(out / f"p8_cells_{MODEL}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return md, rows


def _pick(rows, **kw):
    got = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(got) == 1, (kw, len(got))
    return got[0]


def _v(f, ids=range(NS)):
    return np.array([float(f(i)) for i in ids])


def test_p8_summary(tmp_path):
    md, rows = _run(tmp_path)
    for h in ("## Answer summary", "## Q1. How many top tokens are needed, and is it their position or their content?",
              "### Q1a.", "### Q1b.", "## Q2. Is the cost of deleting the preceding tokens about the image start or "
              "about nearby context?", "### Q2a.", "### Q2b.", "## Q3. Do repairs beat a placebo, and what do they "
              "break?", "### Q3a.", "### Q3b."):
        assert h in md, h
    assert md.count("\n- Q") == 3                     # one summary bullet per question
    assert "Population: 30 single-image single-box samples" in md
    assert "not available" in md
    # Q1: top − only_gall (gather), hand-computed
    top = _pick(rows, section="Q1", table="Q1a", label="only_gall_top − only_gall", policy="gather")
    d = (_v(TOP) - _v(OG)).mean()
    assert int(top["n"]) == NS and abs(float(top["d_acc"]) - d) < 1e-12 and abs(d - 8 / 30) < 1e-12
    assert float(top["d_acc_lo"]) <= float(top["d_acc"]) <= float(top["d_acc_hi"])
    assert (int(top["fixed"]), int(top["broken"])) == (10, 2)
    # missing cells: tok0 (gather) and every reindex cell
    t0 = _pick(rows, section="Q1", table="Q1a", label="only_gall_tok0 − only_gall", policy="gather")
    assert t0["available"] == "0" and t0["n"] == ""
    assert _pick(rows, section="Q1", table="Q1a", label="only_gall_tok0 − only_gall", policy="reindex")["available"] == "0"
    assert "not available (missing: given-only_gall_tok0_kpid)" in md
    # top − rndgw: all samples and the 'rndgw not short' subset of the set file
    ids = [i for i in range(NS) if not SHORT(i)]
    m = _pick(rows, section="Q1", table="Q1b", label="top − rndgw", policy="gather", subset="matched")
    assert int(m["n"]) == len(ids) == 24
    assert abs(float(m["d_acc"]) - (_v(TOP, ids) - _v(RNDGW, ids)).mean()) < 1e-12
    assert int(_pick(rows, section="Q1", table="Q1b", label="top − rndgw", policy="gather", subset="all")["n"]) == NS
    assert _pick(rows, section="Q1", table="Q1b", label="top − bimgrnd", policy="reindex",
                 subset="clean")["available"] == "0"
    # Q2: keep0 − loro_before and near − far (clean = near no row-0 token, far the whole row 0)
    k0 = _pick(rows, section="Q2", table="Q2b", label="before_keep0 − before", subset="all")
    assert abs(float(k0["d_acc"]) - (_v(K0) - _v(BEF)).mean()) < 1e-12
    assert int(k0["fixed"]) == 5 and int(k0["broken"]) == 0
    clean = [i for i in range(NS) if i not in NEAR_ROW0 and i not in FAR_ROW0]
    nf = _pick(rows, section="Q2", table="Q2b", label="before_near − before_far", subset="clean")
    assert int(nf["n"]) == len(clean) == 27
    assert abs(float(nf["d_acc"]) - (_v(NEAR, clean) - _v(FAR, clean)).mean()) < 1e-12
    assert float(nf["d_acc_lo"]) <= float(nf["d_acc"]) <= float(nf["d_acc_hi"])
    assert "the whole row 0 in 29/30" in md
    b = _pick(rows, section="Q2", table="Q2a", label="loro_before − none")
    assert abs(float(b["d_acc"]) - (_v(BEF) - _v(NONE)).mean()) < 1e-12
    assert _pick(rows, section="Q2", table="Q2a", label="blank_before − none")["available"] == "0"
    # Q3a: addedge − rndswap on the broken samples, with rep_base on the same samples
    br = [i for i in range(NS) if BROKEN(i)]
    q = _pick(rows, section="Q3", table="Q3a", label="rep_addedge − rep_rndswap divprune 1_9")
    assert int(q["n"]) == len(br) == 12
    assert abs(float(q["d_acc"]) - (_v(ADDE, br) - _v(RNDS, br)).mean()) < 1e-12
    assert abs(float(q["acc_rep_base"]) - _v(REPB, br).mean()) < 1e-12
    assert _pick(rows, section="Q3", table="Q3a", label="rep_addedge − rep_rndswap fastv 2_9")["available"] == "0"
    # Q3b: addedge_all vs rep_base (broken samples) + official (elsewhere)
    a = _pick(rows, section="Q3", table="Q3b", label="rep_addedge_all − base divprune 1_9")
    assert a["base_kind"] == "rep_base + official"
    base = np.array([float(REPB(i) if BROKEN(i) else OFF(i)) for i in range(NS)])
    x = _v(ALLE)
    fixed, broken = int(((base == 0) & (x == 1)).sum()), int(((base == 1) & (x == 0)).sum())
    assert (int(a["fixed"]), int(a["broken"])) == (fixed, broken) == (11, 7)
    assert int(a["n_b_right"]) == int(base.sum()) and abs(float(a["d_acc"]) - (x - base).mean()) < 1e-12
    assert abs(float(a["broken_rate"]) - broken / base.sum()) < 1e-12
    # fastv 1/9: the anc_base cell is the base
    f = _pick(rows, section="Q3", table="Q3b", label="rep_addg_all − base fastv 1_9")
    assert f["base_kind"] == "anc_base" and f["b_tag"] == "late2-given-anc_base_fastv_1_9_kpid"
    assert (int(f["fixed"]), int(f["broken"])) == (int(((_v(FBASE) == 0) & (_v(FADDG) == 1)).sum()),
                                                   int(((_v(FBASE) == 1) & (_v(FADDG) == 0)).sum()))
    assert _pick(rows, section="Q3", table="Q3b", label="rep_addedge_all − base ivcprune 2_9")["available"] == "0"


def test_p8_variants(tmp_path):
    """Tag / file-name variants (reindex, 2/9, late16-), the bimgrnd clean subset, the rndswap swap counts, the row-0
    fill bookkeeping, the gated position / content verdict, the pipeline-mix base with its pure same-pipeline row and
    the Q3c pipeline gap."""
    md, rows = _run(tmp_path)
    # reindex cells (no _kpid suffix) are found
    r = _pick(rows, section="Q1", table="Q1a", label="only_gall_top − only_gall", policy="reindex")
    assert r["available"] == "1" and int(r["n"]) == NS
    assert abs(float(r["d_acc"]) - (_v(TOP_R) - _v(OG_R)).mean()) < 1e-12 and abs(float(r["d_acc"]) - 3 / 30) < 1e-12
    # added for only_gall_top (frame family, no n_added field) = |row 0 minus GT| = 6; row-0 fill lines
    top = _pick(rows, section="Q1", table="Q1a", label="only_gall_top − only_gall", policy="gather")
    assert abs(float(top["added"]) - 6) < 1e-12
    assert int(top["row0_fill_b"]) == sum(R0FILL(i) for i in range(NS)) == 5 and int(top["row0_fill_a"]) == 0
    assert int(top["row0_lines_a"]) == int(top["row0_lines_b"]) == NS
    assert "| 5/30 / 0/30 |" in md
    # bimgrnd clean subset = n_added >= n_match and n_border_d == 0
    clean = [i for i in range(NS) if not BIMG_SHORT(i) and not BIMG_D(i)]
    c = _pick(rows, section="Q1", table="Q1b", label="top − bimgrnd", policy="gather", subset="clean")
    assert int(c["n"]) == len(clean) == 21
    assert abs(float(c["d_acc"]) - (_v(TOP, clean) - _v(BIMGR, clean)).mean()) < 1e-12
    assert "top − bimgrnd = " in md and "(clean rows)" in md and "(rndgw-not-short rows)" in md
    # position / content verdict only once top − only_gall has a CI above 0
    tb = _pick(rows, section="Q1", table="Q1b", label="top − topblank", policy="gather", subset="all")
    assert abs(float(tb["d_acc"]) - 1 / 30) < 1e-12 and float(tb["d_acc_lo"]) <= 0 <= float(tb["d_acc_hi"])
    if float(top["d_acc_lo"]) > 0:
        assert "no evidence that the row-0 content matters beyond its positions" in md
        assert "→ position (no evidence for content)" in md
    else:
        assert "→ not resolved" in md
    # Q2 recovered share is stated with its own sample set
    assert "of the cost on the n = " in md
    # Q3a swap counts from the rndswap set file
    q = _pick(rows, section="Q3", table="Q3a", label="rep_addedge − rep_rndswap divprune 1_9")
    assert abs(float(q["swaps_edge"]) - 2) < 1e-12 and abs(float(q["swaps_rnd"]) - 23 / 12) < 1e-12
    # 2/9 file (retain0.222222), official-only base (no rep_base), encoder stage -> exact
    d2 = _pick(rows, section="Q3", table="Q3b", label="rep_addedge_all − base divprune 2_9")
    assert d2["available"] == "1" and d2["base_kind"] == "official only (rep_base missing)" and d2["base_exact"] == "1"
    assert abs(float(d2["d_acc"]) - (_v(DALL2) - _v(DOFF2)).mean()) < 1e-12
    # late16- ivcprune 2/9: pipeline-mix base (*) plus the pure same-pipeline row on the official-broken samples
    iv = _pick(rows, section="Q3", table="Q3b", label="rep_addg_all − base ivcprune 2_9")
    assert iv["available"] == "1" and iv["base_kind"] == "rep_base + official" and iv["base_exact"] == "0"
    base = np.array([float(IREPB2(i) if IBROKEN2(i) else IOFF2(i)) for i in range(NS)])
    assert abs(float(iv["d_acc"]) - (_v(IADDG2) - base).mean()) < 1e-12
    br = [i for i in range(NS) if IBROKEN2(i)]
    pu = _pick(rows, section="Q3", table="Q3b", label="rep_addg_all − rep_base ivcprune 2_9")
    a, b = _v(IADDG2, br), _v(IREPB2, br)
    assert int(pu["n"]) == len(br) == 9
    assert (int(pu["fixed"]), int(pu["broken"])) == (int(((b == 0) & (a == 1)).sum()), int(((b == 1) & (a == 0)).sum()))
    assert "rep_base + official*" in md and "* pure: rep_base" in md
    assert "pipeline-mix base*" in md.split("## Answer summary")[1].split("## Q1")[0]
    # Q3c: anc_base − official for fastv 1/9 (no rep_base -> all samples)
    g = _pick(rows, section="Q3", table="Q3c", label="anc_base − official fastv 1_9")
    assert int(g["n"]) == NS and abs(float(g["d_acc"]) - (_v(FBASE) - _v(FOFF)).mean()) < 1e-12
    assert _pick(rows, section="Q3", table="Q3c", label="anc_base − official ivcprune 2_9")["available"] == "0"
    assert "### Q3c." in md
