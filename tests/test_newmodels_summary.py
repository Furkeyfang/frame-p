"""analysis/newmodels_summary.py on a synthetic GLM tree (20 single-box samples + one no-target sample, 6x6 tokens).

Hand-checked numbers: N1; the N2 table and its paired differences against the matched placebo (only_gall_rndgw, 11-12)
for both id policies (a missing cell shows '--', and has no difference row);
the N3 rows in method order with budget use (resize over budget, VisionZip partial); FRAME-P / FRAME r0 against the
best in-budget complete baseline at 1/9 and 1/18 (resize and the partial VisionZip cell are never picked); a model
without predictions.  Ratios come from file names (retain0.111111), the case that exact float lookup missed (11-11).
"""
import json

from analysis.newmodels_summary import main
from eval.schema import Sample

MODEL = "glm-4.6v-flash"
NS, N_TOK = 20, 36
IDS = [f"s{i:02d}" for i in range(NS)]
GT = [40.0, 40.0, 80.0, 80.0]
WRONG = [40.0, 80.0, 80.0, 120.0]


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _cell(root, tag, r, right, kept=None, members=lambda i: True, n_full=N_TOK):
    rows = []
    for b in IDS + ["nt"]:
        i = int(b[1:]) if b != "nt" else -1
        if b != "nt" and not members(i):
            continue
        rows.append({"bench_id": b, "model": MODEL, "method": tag, "retain": r, "raw_text": "",
                     "boxes": [GT] if b == "nt" or right(i) else [WRONG], "format_ok": True,
                     "n_visual_tokens_full": n_full, "n_visual_tokens_kept": kept or n_full, "error": None})
    _write(root / MODEL / tag / f"retain{r:g}.jsonl", rows)


def _build(tmp_path):
    samples = [Sample(bench_id=b, dataset="syn", image_paths=[f"{b}.jpg"], prompt="x", answers=[GT],
                      answer_image_idx=[0], widths=[120], heights=[120]) for b in IDS]
    samples.append(Sample(bench_id="nt", dataset="syn", image_paths=["nt.jpg"], prompt="x", answers=[],
                          widths=[120], heights=[120]))
    split = tmp_path / "split.jsonl"
    _write(split, [s.to_json() for s in samples])
    p = tmp_path / "preds"
    R9, R18 = 1 / 9, 1 / 18
    _cell(p, "none", 1, lambda i: i % 10 != 9)
    _cell(p, "given-only_gall_kpid", R9, lambda i: i % 2 == 0, kept=4)
    _cell(p, "given-only_gall_rndgw_kpid", R9, lambda i: i % 2 == 0 and i != 4, kept=4)
    _cell(p, "given-only_gall_top_kpid", R9, lambda i: i % 2 == 0 or i % 5 == 1, kept=4)
    _cell(p, "given-only_gall_bottom_kpid", R9, lambda i: i % 4 == 0, kept=4)
    _cell(p, "given-only_gall", R9, lambda i: i % 2 == 0, kept=4)
    _cell(p, "given-only_gall_rndgw", R9, lambda i: i % 2 == 0, kept=4)
    _cell(p, "given-only_gall_top", R9, lambda i: i % 2 == 0, kept=4)
    _cell(p, "frame-r30-qd75_kpid", R9, lambda i: i % 10 not in (8, 9), kept=4)
    _cell(p, "frame-r0_kpid", R9, lambda i: i % 10 < 7, kept=4)
    _cell(p, "divprune_kpid", R9, lambda i: i % 10 < 7, kept=4)
    _cell(p, "fastv_rows_kpid", R9, lambda i: i % 2 == 0 or i % 3 == 0, kept=4)
    _cell(p, "resize", R9, lambda i: True, kept=8, n_full=8)           # over budget: never the best baseline
    _cell(p, "visionzip_kpid", R9, lambda i: True, kept=4, members=lambda i: i < 10)   # partial: never the best
    _cell(p, "frame-r30-qd75_kpid", R18, lambda i: i % 10 < 6, kept=2)
    _cell(p, "divprune_kpid", R18, lambda i: i % 10 < 5, kept=2)
    out, js = tmp_path / "out.md", tmp_path / "out.json"
    main(["--preds", str(p), "--split", str(split), "--out", str(out), "--json", str(js)])
    return out.read_text(encoding="utf-8")


def test_newmodels_summary_json(tmp_path):
    _build(tmp_path)
    res = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert res["n_target"] == 20 and list(res["models"]) == [MODEL]
    J = res["models"][MODEL]
    assert J["n1"] == {"acc": 0.9, "n": 20}
    n2 = {(x["policy"], x["name"]): x for x in J["n2"]}
    assert n2[("kept ids", "target + row 0")]["acc"] == 0.6
    assert n2[("kept ids", "target + matched random")]["acc"] == 0.45
    d = n2[("kept ids", "target + row 0 minus matched random")]
    assert abs(d["d"] - 0.15) < 1e-12 and d["fixed"] == 3 and d["broken"] == 0
    d = n2[("kept ids", "target + last row minus matched random")]
    assert abs(d["d"] + 0.20) < 1e-12 and d["fixed"] == 1 and d["broken"] == 5
    assert not any(k[1].endswith("minus random fill") for k in n2)
    assert ("re-indexed ids", "target + last row") not in n2
    n3 = {(x["tag"], round(x["ratio"], 4)): x for x in J["n3"]}
    assert n3[("resize", 0.1111)]["use"] == 2.0 and n3[("visionzip_kpid", 0.1111)]["n"] == 10
    assert n3[("frame-r30-qd75_kpid", 0.0556)] == {"tag": "frame-r30-qd75_kpid", "name": "FRAME-P (ours)",
                                                   "ratio": 1 / 18, "acc": 0.6, "n": 20, "use": 1.0}
    assert [(round(c["ratio"], 4), c["ours"], c["best"]) for c in J["comps"]] == [
        (0.1111, "frame-r30-qd75_kpid", "divprune_kpid"), (0.1111, "frame-r0_kpid", "divprune_kpid"),
        (0.0556, "frame-r30-qd75_kpid", "divprune_kpid")]


def test_newmodels_summary(tmp_path):
    text = _build(tmp_path)
    L = text.splitlines()
    assert L[0] == "# New models on GRIP-v2 dev (20 samples with a target, Acc@0.5)"
    assert "N1 uncompressed: **90.0** (n=20)" in L
    # N2
    assert "| | target + random fill | target + matched random | target + row 0 | target + last row |" in L
    assert "|---|---|---|---|---|" in L
    assert "| kept ids | 50.0 (n=20) | 45.0 (n=20) | 60.0 (n=20) | 25.0 (n=20) |" in L
    assert any(x.startswith("| kept ids: target + row 0 minus matched random | +15.0 [") and x.endswith("| | | |")
               for x in L)
    assert any(x.startswith("| kept ids: target + last row minus matched random | -20.0 [") for x in L)
    assert "| re-indexed ids | 50.0 (n=20) | 50.0 (n=20) | 50.0 (n=20) | -- |" in L
    assert any(x.startswith("| re-indexed ids: target + row 0 minus matched random | +0.0 [+0.0, +0.0]") for x in L)
    assert not any(x.startswith("| re-indexed ids: target + last row") for x in L)
    # N3 rows, in method order, with budget use
    rows = [x for x in L if x.startswith("| ") and "use " in x]
    assert rows == ["| Resize | 100.0 (n=20, use 2.00) | -- |",
                    "| VisionZip | 100.0 (n=10, use 1.00) | -- |",
                    "| DivPrune | 70.0 (n=20, use 1.00) | 50.0 (n=20, use 1.00) |",
                    "| FastV (row recomputed) | 65.0 (n=20, use 1.00) | -- |",
                    "| FRAME r0 | 70.0 (n=20, use 1.00) | -- |",
                    "| FRAME-P (ours) | 80.0 (n=20, use 1.00) | 60.0 (n=20, use 1.00) |"]
    # against the best in-budget, complete baseline
    cmp = [x for x in L if x.startswith("- ")]
    assert len(cmp) == 3
    assert cmp[0].startswith("- 1/9: FRAME-P (ours) 80.0 vs best baseline DivPrune 70.0: +10.0 [")
    assert cmp[0].endswith("(fixed 2, broken 0)")
    assert cmp[1].startswith("- 1/9: FRAME r0 70.0 vs best baseline DivPrune 70.0: +0.0 [+0.0, +0.0]")
    assert cmp[2].startswith("- 1/18: FRAME-P (ours) 60.0 vs best baseline DivPrune 50.0: +10.0 [")
    assert cmp[2].endswith("(fixed 2, broken 0)")
    assert "## mimo-vl-7b: no predictions yet" in L
