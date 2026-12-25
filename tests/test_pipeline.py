"""End-to-end: fixtures -> run.py (dummy model) -> aggregate -> sample.py."""
import csv
import json
from pathlib import Path

from eval.schema import Sample, write_jsonl, read_jsonl
from eval import run as run_mod
from analysis.aggregate import aggregate
from data import sample as sample_mod


def _fixtures(tmp: Path, n=24) -> Path:
    rows = []
    axes_cycle = [["S1"], ["S2", "P1"], ["L2"], ["G1"]]
    for i in range(n):
        ax = axes_cycle[i % 4]
        if "L2" in ax:
            answers = []
        elif "G1" in ax:
            answers = [[10, 10, 60, 60], [100, 100, 150, 160]]
        else:
            answers = [[20 + i, 30, 120 + i, 130]]
        rows.append(Sample(bench_id=f"x{i}", dataset="fx" if i % 2 else "fy", image_paths=[f"img{i // 3}.jpg"],
                           prompt="the red cup on the table", answers=answers, answer_image_idx=[0] * len(answers),
                           widths=[320], heights=[240], axes=ax, bbox_ratio=0.13, n_distractor=i % 4, expr_len=6,
                           n_targets=len(answers)).to_json())
    p = tmp / "mini.jsonl"
    write_jsonl(p, rows)
    return p


def test_run_aggregate_sample(tmp_path: Path):
    split = _fixtures(tmp_path)
    out = tmp_path / "preds"
    run_mod.main(["--model", "dummy", "--method", "none", "--split", str(split), "--out", str(out)])
    run_mod.main(["--model", "dummy", "--method", "random", "--ratios", "0.125", "0.25", "0.5", "0.75",
                  "--kpid", "both", "--split", str(split), "--out", str(out)])
    assert (out / "dummy" / "none" / "retain1.jsonl").exists()
    assert (out / "dummy" / "random_s0" / "retain0.25.jsonl").exists()
    assert (out / "dummy" / "random_kpid_s0" / "retain0.25.jsonl").exists()
    # resume: re-running adds nothing
    before = len(list(read_jsonl(out / "dummy" / "random_s0" / "retain0.25.jsonl")))
    run_mod.main(["--model", "dummy", "--method", "random", "--ratios", "0.25", "--split", str(split), "--out", str(out)])
    assert len(list(read_jsonl(out / "dummy" / "random_s0" / "retain0.25.jsonl"))) == before == 24

    rep = tmp_path / "rep"
    aggregate(out, split, "dummy", rep)
    main = list(csv.DictReader(open(rep / "main.csv", encoding="utf-8")))
    tags = {r["method"] for r in main}
    assert {"none", "random_s0", "random_kpid_s0"} <= tags
    auc = [r for r in main if r["retain"] == "AUC" and r["method"] == "random_s0"]
    assert auc and 0.0 <= float(auc[0]["auc_abs"]) <= 1.0
    assert (rep / "multibox.csv").read_text(encoding="utf-8").strip()      # no-target + multi samples present
    assert (rep / "per_sample.csv").exists() and (rep / "main.md").exists()

    # sampler
    sample_mod.main(["--pool", str(split), "--per-axis", "4", "--axes", "S1", "S2", "G1", "L2",
                     "--out", str(tmp_path / "v2")])
    dev = list(read_jsonl(tmp_path / "v2_dev.jsonl")); test = list(read_jsonl(tmp_path / "v2_test.jsonl"))
    assert 0 < len(dev) < len(test) and len(dev) + len(test) <= 16
    stats = json.loads((tmp_path / "v2_stats.json").read_text(encoding="utf-8"))
    assert "G1" in stats


def test_resume_drops_torn_last_line(tmp_path):
    p = tmp_path / "retain0.333.jsonl"
    p.write_text(json.dumps({"bench_id": "a"}) + "\n" + json.dumps({"bench_id": "b", "error": "OOM"}) + "\n"
                 + '{"bench_id": "c", "pred', encoding="utf-8")
    assert run_mod.existing_ids(p) == {"a", "b"}
    assert [r["bench_id"] for r in read_jsonl(p)] == ["a", "b"]          # torn line removed from the file
    assert run_mod.existing_ids(p, retry_errors=True) == {"a"}
