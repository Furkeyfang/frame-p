"""Which of a method's two position cells is its official configuration.

Every pruning method runs as two cells: <m> (positions re-indexed) and <m>_kpid (original position ids kept).  Only
one of them is the official configuration; the other is a variant.  Evidence per method (official code):
  kept ids   FastV (modeling_llama.py:756, fastv_kvcache.py:131), DART (modeling_qwen2_5_vl_self.py:1508-1509),
             IVC-Prune (modeling_qwen2_5_vl.py:1555-1561; InternVL2.5 version via prepare_inputs_for_generation),
             S2Prune (qwen.py:405), VisionZip on Qwen (qwen2_5vl_visionzip.py:1964), CDPruner on Qwen (author's
             code in issue #10), Nüwa (qwen2_5vl_nuwa.py:2270-2273 stage 1, 1373-1386 stage 2; Qwen2.5-VL only;
             the official-configuration anchor cells nuwa_cfg* sit off the budget grid and stay "other")
  re-indexed PyramidDrop (modeling_llama_pdrop.py:1446), SparseVLM v1 (modelling_sparse_llama.py:302, 314)
  none       VisPruner, DivPrune (LLaVA code only); VisionZip / CDPruner on non-Qwen models (their only other official
             code is LLaVA's, where an encoder-stage method re-indexes by construction)
Tags: <m>, <m>_kpid, seed suffixes _s<k> (random); late<k>- / given- / other prefixes are our diagnostics.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

KEPT, REINDEX = "kpid", "reindex"
OFFICIAL_POSITION = {"fastv": KEPT, "fastv_rows": KEPT, "dart": KEPT, "ivcprune": KEPT, "s2prune": KEPT,
                     "pdrop": REINDEX, "sparsevlm": REINDEX, "nuwa": KEPT}
QWEN_KEPT = {"visionzip", "cdpruner"}           # official Qwen ports keep ids; no official port for other families
NO_SETTING = {"vispruner", "divprune"}
BASELINES = {"none", "resize", "random", "grid"}

OFFICIAL, VARIANT, NO_OFFICIAL, BASELINE, DIAGNOSTIC, OTHER = (
    "official", "variant", "no official position setting", "baseline", "diagnostic", "other")


def split_tag(tag: str) -> Tuple[str, str]:
    """'fastv_kpid' -> ('fastv', 'kpid'); 'random_kpid_s0' -> ('random', 'kpid'); 'pdrop' -> ('pdrop', 'reindex')."""
    base = re.sub(r"_s\d+$", "", tag)
    if base.endswith("_kpid"):
        return base[:-5], KEPT
    return base, REINDEX


def official_position(method: str, model: str) -> Optional[str]:
    """'kpid' / 'reindex' for the official configuration of `method` on `model`; None if there is none."""
    if method in OFFICIAL_POSITION:
        return OFFICIAL_POSITION[method]
    if method in QWEN_KEPT and model.startswith("qwen"):
        return KEPT
    return None


def cell_label(tag: str, model: str) -> str:
    """official / variant / no official position setting / baseline / diagnostic / other, for a main-table tag."""
    if "-" in tag:                                  # late16-..., given-..., late16-given-...
        return DIAGNOSTIC
    method, pos = split_tag(tag)
    if method in BASELINES:
        return BASELINE
    if method in OFFICIAL_POSITION or method in QWEN_KEPT or method in NO_SETTING:
        off = official_position(method, model)
        if off is None:
            return NO_OFFICIAL
        return OFFICIAL if pos == off else VARIANT
    return OTHER


def admissible(tag: str, model: str) -> bool:
    """May this cell stand for "the method" in a comparison?  Official cells, both cells of a method without an official
    position setting, and the baselines; never a variant or one of our diagnostics."""
    return cell_label(tag, model) in (OFFICIAL, NO_OFFICIAL, BASELINE)
