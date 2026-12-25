"""analysis/intervention_summary.py on a tiny synthetic official + intervention tree (tests/_role_synth.py)."""
import csv

import numpy as np

from _role_synth import ADDG, CTRL_G, LORO_G, MODEL, REPB, base_right, build
from analysis.intervention_summary import main, ss_decomp

N_ROWS = (11 + 7) * 2 + 2 * 2 + 3 * 2 * 5 + 3 * 4 * 2 + 6 * 2 + 12 + 3     # A + B + C + D + E (only, prog, realloc)


def _run(tmp_path):
    t = build(tmp_path)
    out = tmp_path / "out"
    assert main(["--preds", str(t["preds"]), "--roles-preds", str(t["roles"]), "--split", str(t["split"]),
                 "--model", MODEL, "--sets", str(t["sets"]), "--out", str(out)]) == 0
    md = (out / f"intervention_{MODEL}.md").read_text(encoding="utf-8")
    with open(out / f"intervention_cells_{MODEL}.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return md, rows


def test_intervention_summary(tmp_path):
    md, rows = _run(tmp_path)
    for h in ("## A.", "### A3.", "### A4.", "## B.", "## C.", "## D.", "### D2.", "### D3.", "## E.", "### E2.",
              "### E3."):
        assert h in md, h
    assert "not available" in md
    assert len(rows) == N_ROWS
    pick = {(r["set"], r["policy"], r["tag"]): r for r in rows}
    # LORO gall under gather vs its control: the control lacks s29, so the comparison is over s00..s28
    r = pick[("loro_gall", "gather", "given-loro_gall_kpid")]
    assert r["available"] == "1" and r["partner"] == "ctrl" and int(r["n"]) == 29
    hand = np.mean([float(LORO_G(i)) - float(CTRL_G(i)) for i in range(29)])
    assert abs(float(r["d_acc"]) - hand) < 1e-9
    assert abs(float(r["acc"]) - np.mean([LORO_G(i) for i in range(29)])) < 1e-9
    assert float(r["d_acc_lo"]) <= float(r["d_acc"]) <= float(r["d_acc_hi"])
    assert pick[("loro_gcore", "gather", "given-loro_gcore_kpid")]["available"] == "0"
    # repair: P(fixed) of rep_addg among rep_base-wrong broken samples
    r = pick[("rep_addg_divprune_1_9", "gather", "given-rep_addg_divprune_1_9_kpid")]
    pool = [i for i in range(30) if base_right(i) and i % 2 == 0 and not REPB(i)]
    assert int(r["n_ref_wrong"]) == len(pool) == 10
    assert abs(float(r["p_fixed"]) - np.mean([ADDG(i) for i in pool])) < 1e-9
    assert abs(float(r["p_fixed"]) - 0.5) < 1e-9
    rb = pick[("rep_base_divprune_1_9", "gather", "given-rep_base_divprune_1_9_kpid")]
    assert int(rb["n_broken_official"]) == 15
    assert abs(float(rb["agree"]) - np.mean([not REPB(i) for i in range(0, 30, 2)])) < 1e-9
    # transplant: layer-0 gather cell is the official divprune pipeline
    t0 = pick[("set_divprune9", "gather", "given-set_divprune9_kpid")]
    assert t0["official_pipeline"] == "1" and abs(float(t0["d_acc"])) < 1e-12
    assert pick[("set_divprune9", "gather", "late2-given-set_divprune9_kpid")]["available"] == "1"
    assert pick[("set_ivc9", "gather", "late16-given-set_ivc9_kpid")]["available"] == "0"


def test_ss_decomp():
    rng = np.random.default_rng(1)
    Y = rng.random((3, 4, 2))
    ss, tot = ss_decomp(Y)
    assert abs(sum(ss.values()) - tot) < 1e-12
    Y = np.zeros((3, 4, 2)) + np.arange(3)[:, None, None]       # selection only
    ss, tot = ss_decomp(Y)
    assert abs(ss["selection"] - tot) < 1e-12 and abs(ss["residual (3-way)"]) < 1e-12
