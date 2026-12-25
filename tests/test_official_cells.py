"""analysis/official.py: which of a method's two position cells is the official configuration."""
from analysis.official import (BASELINE, DIAGNOSTIC, NO_OFFICIAL, OFFICIAL, OTHER, VARIANT, admissible, cell_label,
                               split_tag)

Q25, Q3, IVL = "qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b"


def test_split_tag():
    assert split_tag("fastv_kpid") == ("fastv", "kpid")
    assert split_tag("pdrop") == ("pdrop", "reindex")
    assert split_tag("random_kpid_s0") == ("random", "kpid")
    assert split_tag("random_s2") == ("random", "reindex")
    assert split_tag("fastv_rows_kpid") == ("fastv_rows", "kpid")


def test_kept_ids_methods():
    for m in ("fastv", "fastv_rows", "dart", "ivcprune", "s2prune"):
        for model in (Q25, Q3, IVL):
            assert cell_label(f"{m}_kpid", model) == OFFICIAL
            assert cell_label(m, model) == VARIANT


def test_reindexed_methods():
    # the 10-29 oracle summary took pdrop_kpid as "official PyramidDrop": it is the variant
    for m in ("pdrop", "sparsevlm"):
        for model in (Q25, IVL):
            assert cell_label(m, model) == OFFICIAL
            assert cell_label(f"{m}_kpid", model) == VARIANT
    assert not admissible("pdrop_kpid", IVL) and admissible("pdrop", IVL)


def test_qwen_only_and_no_setting():
    for m in ("visionzip", "cdpruner"):
        assert cell_label(f"{m}_kpid", Q25) == OFFICIAL and cell_label(m, Q3) == VARIANT
        assert cell_label(m, IVL) == cell_label(f"{m}_kpid", IVL) == NO_OFFICIAL
    for m in ("vispruner", "divprune"):
        for model in (Q25, IVL):
            assert cell_label(m, model) == cell_label(f"{m}_kpid", model) == NO_OFFICIAL
            assert admissible(m, model) and admissible(f"{m}_kpid", model)


def test_baselines_and_diagnostics():
    for t in ("none", "resize", "grid", "grid_kpid", "random_kpid_s0", "random_s1"):
        assert cell_label(t, Q25) == BASELINE and admissible(t, Q25)
    for t in ("late16-vispruner_kpid", "given-only_gall_top_kpid", "late16-given-orc_q25_RhT_1_9_kpid"):
        assert cell_label(t, Q25) == DIAGNOSTIC and not admissible(t, Q25)
    assert cell_label("s2prune_lite", Q25) == OTHER
