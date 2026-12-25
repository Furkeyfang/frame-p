"""analysis/p6_summary.py on a synthetic official + intervention tree.

10x10 token grid, 40 single-box samples (+ one no-target and one 2-box sample, outside the accuracy population);
methods divprune (encoder stage, base = official cell), fastv (NEEDS_BASE, late2-, base = anc_base) and random
(official tags random_kpid_s0 / random_s0); both ratios, both policies; keep-all at layers 0 and 2 only.
Hand-checked: Δ, ΔmIoU, fixed / broken and the placebo-corrected Δ of anc_top divprune 1/9 gather, the mean
n_swapped per arm, the anc_base reference of fastv (both policies), the refill sample restriction to the set file and
the per-base-fate fixed / broken counts, the reindex keep-all floor, "not available" for missing cells, a partially
written add-on cell + an error row shrinking the whole row, an error row in a base cell, the official-accuracy n, the
reindex K check (official reindex kept_indices != gather kept_indices -> dropped), and the pooled mean.
"""
import csv
import json
import zlib

import numpy as np

from analysis.p6_summary import main
from eval.schema import Sample
from scripts.make_role_sets import PIPE

MODEL = "qwen2.5-vl-7b"
NS = 40
GT = [40.0, 40.0, 100.0, 100.0]
DIS = [0.0, 150.0, 40.0, 190.0]
WRONG = {"loc": [[150.0, 150.0, 190.0, 190.0]], "imp": [[70.0, 40.0, 130.0, 100.0]], "col": [], "dis": [DIS]}
WRONG_IOU = {"loc": 0.0, "imp": 1 / 3, "col": 0.0, "dis": 0.0}
MODES = ["loc", "imp", "col", "dis"]               # wrong-box mode of a base cell by i % 4
R = {"1_9": 1 / 9, "1_18": 1 / 18}
METHODS = ["divprune", "fastv", "random"]
IDS = [f"s{i:02d}" for i in range(NS)]
KEPT = list(range(11))

# hand-checked cells (i = sample index)
NONE = lambda i: i % 10 != 9
DIV_OFF19 = lambda i: i % 3 != 0                                  # divprune_kpid @1/9 (base of divprune)
TOP19 = lambda i: (i % 3 != 0 or i % 2 == 0) and i % 7 != 1       # anc_top divprune 1/9 gather
RND19 = lambda i: i % 3 != 0 and i != 1                           # anc_rnd divprune 1/9 gather
EDGE19 = lambda i: (i % 3 != 0 or i % 4 == 1) and i != 2          # rf_edge divprune 1/9: fixes the imprecise ones
FAST_BASE19 = lambda i: i % 5 != 0                                # late2-given-anc_base_fastv_1_9_kpid
FAST_OFF19 = lambda i: i % 2 == 0                                 # fastv_kpid @1/9 (official, not the base)
KA0_RE = lambda i: NONE(i) and i % 2 == 0                         # given-all_keep (reindex) @ layer 0
DIV_RE_KDIFF = {3, 4}             # official reindex divprune @1/9 kept other tokens than the gather row here
LR18_MISSING = {10, 11, 12}       # anc_lr divprune 1/18 gather: still being written
TOP18_ERR = {13}                  # anc_top divprune 1/18 gather: error row
FAST18_OFF_ERR = {7}              # fastv_kpid @1/18: error row (official accuracy over 39)
RAND19_BASE_ERR = {20}            # random_kpid_s0 @1/9 (base of random gather): error row


def _default(tag, i):
    return zlib.crc32(f"{tag}|{i}".encode()) % 100 < 70


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _pred(bid, tag, r, boxes, error=None, kept=None):
    return {"bench_id": bid, "model": MODEL, "method": tag, "retain": r, "raw_text": "", "boxes": boxes,
            "format_ok": bool(boxes), "n_visual_tokens_full": 100, "visual_grids": [[1, 10, 10]], "error": error,
            "kept_indices": kept if kept is not None else KEPT}


def _cell(root, tag, r, right, base_modes=False, errors=(), missing=(), kdiff=()):
    rows = []
    for b in IDS:
        i = int(b[1:])
        if i in missing:
            continue
        boxes = [GT] if right(i) else WRONG[MODES[i % 4] if base_modes else "loc"]
        rows.append(_pred(b, tag, r, boxes, error="boom" if i in errors else None,
                          kept=list(range(1, 12)) if i in kdiff else None))
    rows += [_pred("nt", tag, r, [GT]), _pred("mb", tag, r, [GT])]
    _write(root / MODEL / tag / f"retain{r:g}.jsonl", rows)


def _set(sets, name, ids, swaps=None):
    _write(sets / f"{name}.jsonl", [{"_meta": {"set": name, "n": len(ids)}}] +
           [dict({"bench_id": b, "keep": [0], "n_full": 100},
                 **({"n_swapped": swaps(b)} if swaps else {})) for b in ids])


def _build(tmp_path):
    samples = [Sample(bench_id=b, dataset="syn", image_paths=[f"{b}.jpg"], prompt="x", answers=[GT],
                      answer_image_idx=[0], widths=[200], heights=[200], distractor_boxes=[DIS]) for b in IDS]
    samples += [Sample(bench_id="nt", dataset="syn", image_paths=["nt.jpg"], prompt="x", answers=[], widths=[200],
                       heights=[200]),
                Sample(bench_id="mb", dataset="syn", image_paths=["mb.jpg"], prompt="x", answers=[GT, DIS],
                       answer_image_idx=[0, 0], widths=[200], heights=[200])]
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json() for s in samples])
    off, roles, sets = tmp_path / "preds", tmp_path / "roles", tmp_path / "sets"
    _cell(off, "none", 1.0, NONE, base_modes=True)
    for m in METHODS:
        for rl, r in R.items():
            for pol, kp in (("gather", "_kpid"), ("reindex", "")):
                otag = ("random_kpid_s0" if pol == "gather" else "random_s0") if m == "random" else m + kp
                rule = (DIV_OFF19 if (m, rl, pol) == ("divprune", "1_9", "gather") else
                        FAST_OFF19 if (m, rl, pol) == ("fastv", "1_9", "gather") else (lambda i, t=otag + rl: _default(t, i)))
                errs = (FAST18_OFF_ERR if (m, rl, pol) == ("fastv", "1_18", "gather") else
                        RAND19_BASE_ERR if (m, rl, pol) == ("random", "1_9", "gather") else ())
                kdiff = DIV_RE_KDIFF if (m, rl, pol) == ("divprune", "1_9", "reindex") else ()
                _cell(off, otag, r, rule, base_modes=True, errors=errs, kdiff=kdiff)
                if m == "fastv":
                    t = f"{PIPE[m]}given-anc_base_{m}_{rl}{kp}"
                    _cell(roles, t, r, FAST_BASE19 if (rl, pol) == ("1_9", "gather") else (lambda i, t=t: _default(t, i)),
                          base_modes=True)
                for a in ("top", "lr", "rnd"):
                    if (m, rl, pol, a) == ("divprune", "1_18", "reindex", "lr"):
                        continue                                          # missing cell
                    t = f"{PIPE[m]}given-anc_{a}_{m}_{rl}{kp}"
                    hand = {("divprune", "1_9", "gather", "top"): TOP19, ("divprune", "1_9", "gather", "rnd"): RND19}
                    part = dict(missing=LR18_MISSING) if (m, rl, pol, a) == ("divprune", "1_18", "gather", "lr") else \
                        dict(errors=TOP18_ERR) if (m, rl, pol, a) == ("divprune", "1_18", "gather", "top") else {}
                    _cell(roles, t, r, hand.get((m, rl, pol, a), lambda i, t=t: _default(t, i)), **part)
                if pol == "gather":
                    for a in ("edge", "box", "rnd"):
                        t = f"{PIPE[m]}given-rf_{a}_{m}_{rl}_kpid"
                        hand = EDGE19 if (m, rl, a) == ("divprune", "1_9", "edge") else None
                        _cell(roles, t, r, hand or (lambda i, t=t: _default(t, i)))
    for layer in (0, 2):
        pre = "" if layer == 0 else f"late{layer}-"
        _cell(roles, f"{pre}given-all_keep_kpid", 1.0, NONE)
        _cell(roles, f"{pre}given-all_keep", 1.0, KA0_RE if layer == 0 else (lambda i: _default("ka2", i)))
    sw = {"top": lambda b: int(b[1:]) % 3 if b.startswith("s") else 0, "lr": lambda b: 2, "rnd": lambda b: 3}
    for a in ("top", "lr", "rnd"):
        _set(sets, f"anc_{a}_divprune_1_9", IDS + ["nt", "mb"], swaps=sw[a])
    _set(sets, "anc_top_divprune_1_18", IDS)              # lr / rnd set files of 1/18 not there
    for a in ("edge", "box", "rnd"):                     # s05: no usable predicted box -> not in the refill sets
        _set(sets, f"rf_{a}_divprune_1_9", [b for b in IDS if b != "s05"] + ["nt"])
    return dict(split=split, preds=off, roles=roles, sets=sets)


def _run(tmp_path):
    t = _build(tmp_path)
    out = tmp_path / "out"
    assert main(["--preds", str(t["preds"]), "--roles-preds", str(t["roles"]), "--split", str(t["split"]),
                 "--sets", str(t["sets"]), "--model", MODEL, "--out", str(out)]) == 0
    md = (out / f"p6_{MODEL}.md").read_text(encoding="utf-8")
    with open(out / f"p6_cells_{MODEL}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return md, rows


def _pick(rows, **kw):
    got = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(got) == 1, (kw, len(got))
    return got[0]


def _iou(right, i, base_modes):
    return 1.0 if right(i) else (WRONG_IOU[MODES[i % 4]] if base_modes else 0.0)


def test_p6_summary(tmp_path):
    md, rows = _run(tmp_path)
    for h in ("## 1. Anchor add-on", "### 1b. Anchor add-on: mIoU", "## 2. Pooled over methods",
              "## 3. Refill add-on", "### 3b.", "### 3c. Refill add-on: mIoU", "## 4. Keep-all controls",
              "## 5. Summary", "2× the compressed prefill", "quota-matched", "not count-matched", "cluster 95% CI"):
        assert h in md, h
    assert "not available" in md
    assert "Population: 40 single-image single-box samples" in md
    r19, r18 = repr(1 / 9), repr(1 / 18)
    # anc_top divprune 1/9 gather vs the official divprune_kpid cell
    top = _pick(rows, section="anchor", method="divprune", ratio=r19, policy="gather", addon="top")
    assert top["base_tag"] == "divprune_kpid" and top["base_src"] == "official" and int(top["n"]) == NS
    b = np.array([DIV_OFF19(i) for i in range(NS)], float)
    x = np.array([TOP19(i) for i in range(NS)], float)
    z = np.array([RND19(i) for i in range(NS)], float)
    assert abs(float(top["d_acc"]) - (x - b).mean()) < 1e-12 and abs(float(top["d_acc"]) - 0.05) < 1e-12
    assert int(top["fixed"]) == 6 and int(top["broken"]) == 4
    assert float(top["d_acc_lo"]) <= float(top["d_acc"]) <= float(top["d_acc_hi"])
    assert abs(float(top["plc_d"]) - ((x - b).mean() - (z - b).mean())) < 1e-12
    assert abs(float(top["plc_d"]) - 0.075) < 1e-12
    assert top["placebo_tag"] == "given-anc_rnd_divprune_1_9_kpid" and top["placebo_match"] == "quota-matched"
    assert _pick(rows, section="anchor", method="divprune", ratio=r19, policy="gather",
                 addon="lr")["placebo_match"] == "not count-matched"
    assert int(top["set_n"]) == NS                    # nt / mb in the set file, not in the accuracy population
    # mIoU: base = official cell with mode-dependent wrong boxes, add-on wrong boxes = wrong location (IoU 0)
    dm = np.mean([_iou(TOP19, i, False) - _iou(DIV_OFF19, i, True) for i in range(NS)])
    assert abs(float(top["d_miou"]) - dm) < 1e-12
    assert float(top["d_miou_lo"]) <= float(top["d_miou"]) <= float(top["d_miou_hi"])
    # mean n_swapped per arm, from the set files
    assert abs(float(top["swaps"]) - np.mean([i % 3 for i in range(NS)])) < 1e-12
    assert float(_pick(rows, section="anchor", method="divprune", ratio=r19, policy="gather", addon="rnd")["swaps"]) == 3
    assert "| divprune | 1/9 | gather | official | 40 | 40/40/40 | 1.0/2.0/3.0 |" in md
    # NEEDS_BASE: fastv's reference is the same-pipeline anc_base cell, not the official cell
    fb = _pick(rows, section="anchor", method="fastv", ratio=r19, policy="gather", addon="base")
    assert fb["tag"] == "late2-given-anc_base_fastv_1_9_kpid" and fb["base_src"] == "anc_base"
    assert abs(float(fb["acc_base"]) - 0.8) < 1e-12 and abs(float(fb["acc_official"]) - 0.5) < 1e-12
    assert int(fb["acc_official_n"]) == NS and fb["base_k_mismatch"] == ""
    assert _pick(rows, section="anchor", method="fastv", ratio=r19, policy="gather",
                 addon="top")["tag"] == "late2-given-anc_top_fastv_1_9_kpid"
    fr = _pick(rows, section="anchor", method="fastv", ratio=r19, policy="reindex", addon="base")
    assert fr["tag"] == "late2-given-anc_base_fastv_1_9" and fr["base_k_mismatch"] == "" and int(fr["n"]) == NS
    # official accuracy over the row's samples the official cell has (one error row)
    f18 = _pick(rows, section="anchor", method="fastv", ratio=r18, policy="gather", addon="base")
    assert int(f18["n"]) == NS and int(f18["acc_official_n"]) == NS - 1 and f18["acc_official"] != ""
    assert "(n=39)" in md
    # missing cells: no stats, n blank
    lr = _pick(rows, section="anchor", method="divprune", ratio=r18, policy="reindex", addon="lr")
    assert lr["available"] == "0" and lr["cell_exists"] == "0" and lr["n"] == ""
    assert lr["tag"] == "given-anc_lr_divprune_1_18"
    vz = _pick(rows, section="anchor", method="visionzip", ratio=r19, policy="gather", addon="base")
    assert vz["available"] == "0" and vz["tag"] == "given-anc_base_visionzip_1_9_kpid"
    assert "not available (base given-anc_base_visionzip_1_9_kpid)" in md
    # partially written add-on cell (lr: 3 rows missing) + an error row (top) shrink every arm of the row
    keep18 = [i for i in range(NS) if i not in LR18_MISSING | TOP18_ERR]
    for a in ("top", "lr", "rnd"):
        assert int(_pick(rows, section="anchor", method="divprune", ratio=r18, policy="gather", addon=a)["n"]) == 36
    t18 = _pick(rows, section="anchor", method="divprune", ratio=r18, policy="gather", addon="top")
    hand = np.mean([float(_default("given-anc_top_divprune_1_18_kpid", i)) - float(_default("divprune_kpid1_18", i))
                    for i in keep18])
    assert abs(float(t18["d_acc"]) - hand) < 1e-12 and int(t18["set_n"]) == NS
    assert "| divprune | 1/18 | gather | official | 36 | 40/—/— |" in md
    # error row in the base cell (random 1/9 gather)
    assert int(_pick(rows, section="anchor", method="random", ratio=r19, policy="gather", addon="top")["n"]) == NS - 1
    # reindex K check: official divprune (reindex) kept other tokens than divprune_kpid on 2 samples -> dropped
    rk = _pick(rows, section="anchor", method="divprune", ratio=r19, policy="reindex", addon="base")
    assert int(rk["base_k_mismatch"]) == 2 and int(rk["base_k_unchecked"]) == 0 and int(rk["n"]) == NS - 2
    assert "2 dropped" in md
    # refill: restricted to the set file (s05 out), fixed / broken by the base prediction's fate; no duplicate base
    assert not [r for r in rows if r["section"] == "refill" and r["addon"] == "base"]
    ed = _pick(rows, section="refill", method="divprune", ratio=r19, policy="gather", addon="edge")
    assert int(ed["n"]) == NS - 1 and ed["placebo_match"] == "count-matched"
    assert (int(ed["fixed_imprecise"]), int(ed["broken_imprecise"])) == (3, 0)        # s09, s21, s33
    assert (int(ed["fixed_right"]), int(ed["broken_right"])) == (0, 1)                # s02
    assert int(ed["fixed_wrong_location"]) == int(ed["fixed_collapse"]) == int(ed["fixed_distractor"]) == 0
    ids = [i for i in range(NS) if i != 5]
    hand = np.mean([float(EDGE19(i)) - float(DIV_OFF19(i)) for i in ids])
    assert abs(float(ed["d_acc"]) - hand) < 1e-12
    assert int(ed["n_imprecise"]) == sum(1 for i in ids if not DIV_OFF19(i) and i % 4 == 1)
    # pooled: three methods at 1/9 gather; the divprune 1/18 reindex anc_lr cell is missing
    p = _pick(rows, section="pooled", family="anchor", ratio=r19, policy="gather", addon="top − rnd")
    assert int(p["n_methods"]) == 3 and p["placebo_match"] == "quota-matched"
    p = _pick(rows, section="pooled", family="anchor", ratio=r18, policy="reindex", addon="lr − rnd")
    assert int(p["n_methods"]) == 2
    p = _pick(rows, section="pooled", family="anchor", ratio=r19, policy="gather", addon="Δ top")
    per = [float(_pick(rows, section="anchor", method=m, ratio=r19, policy="gather", addon="top")["d_acc"])
           for m in METHODS]
    assert abs(float(p["d_acc"]) - np.mean(per)) < 1e-12
    assert float(p["cl_lo"]) <= float(p["d_acc"]) <= float(p["cl_hi"])
    assert float(p["d_acc_lo"]) <= float(p["d_acc"]) <= float(p["d_acc_hi"])
    # keep-all: gather at layer 0 = baseline; reindex floor; layers 8 / 16 missing
    k0g = _pick(rows, section="keepall", layer="0", policy="gather")
    assert abs(float(k0g["d_acc"])) < 1e-12
    k0r = _pick(rows, section="keepall", layer="0", policy="reindex")
    assert k0r["tag"] == "given-all_keep" and abs(float(k0r["d_acc"]) + 16 / NS) < 1e-12
    assert int(k0r["broken"]) == 16 and int(k0r["fixed"]) == 0
    assert _pick(rows, section="keepall", layer="8", policy="gather")["available"] == "0"
    assert _pick(rows, section="keepall", layer="2", policy="reindex")["tag"] == "late2-given-all_keep"
