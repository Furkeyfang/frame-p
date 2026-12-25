"""Method registry.

Names on the CLI:  none random grid resize
                   fastv fastv_rows pdrop sparsevlm dart ivcprune s2prune visionzip vispruner divprune cdpruner
Two-stage:         nuwa nuwa_cfg  (eval/methods/nuwa.py; Qwen2.5-VL only; kept out of REGISTRY, see TWO_STAGE)
Ours:              frame[-k<K>][-r<ref %>][-q<query>][-f<frame>][-c<row cap %>]...   e.g. frame-r30-qd75
                   (eval/methods/frame.py; options in the name, so every variant has its own prediction directory)
Given sets:        given-<set>  (keep-set per sample from <sets_dir>/<set>.jsonl, eval/methods/given.py)
Prefixes:          hyb-<spec>     resize to sqrt(r) of the tokens, then keep sqrt(r) of them with <spec>
                   late<k>-<spec> apply the keep set of <spec> at LLM layer k instead of the method's own stage
                   up<f>-<spec>   upscale the input by f before selecting (Qwen adapters)
Composable:        <method>+ivc<quota>  <method>+gtbox<quota>  <method>+gtring<quota>
                   e.g. "fastv+ivc10", "divprune+gtring20"  (a quota of the budget for IVC-Prune's coordinate tokens or
                   for the ground-truth box; the gt variants are oracles)
"""
from __future__ import annotations

import re
from typing import Dict, Type

from .base import Compressor, CompressionContext, InputStageCompressor
from .baselines import NoCompression, RandomPrune, GridPool, ResizeDown
from .attention import FastV, FastVRows, PyramidDrop as PyramidDropSingleStage
from .pdrop import PyramidDrop
from .diversity import DivPrune, DivPruneRandomStart, DARTLite
from .dart import DART
from .visual_cue import VisionZip as VisionZipDominantOnly, VisPruner as VisPrunerNormProxy
from .vispruner import VisPruner
from .visionzip import VisionZip
from .position import AnchorQuota, ivc_anchor, gt_region_anchor
from .cdpruner import CDPruner, CDPrunerLite
from .s2prune import S2Prune, S2PruneLite
from .ivcprune import IVCPrune, IVCPruneLite
from .sparsevlm import SparseVLM, SparseVLMLite
from .frame import FRAME
from .nuwa import Nuwa, NuwaOfficialConfig

REGISTRY: Dict[str, Type[Compressor]] = {
    "none": NoCompression,
    "random": RandomPrune,
    "grid": GridPool,
    "resize": ResizeDown,
    "fastv": FastV,
    "fastv_rows": FastVRows,                    # same criterion, query row recomputed (no eager maps; 2026-10-24)
    "pdrop": PyramidDrop,                       # official multi-stage port (eval/methods/pdrop.py)
    "pdrop1": PyramidDropSingleStage,           # legacy single-stage variant (not used in the paper)
    "sparsevlm": SparseVLM,                     # official v1 port, 3 stages + recycling (eval/methods/sparsevlm.py)
    "sparsevlm_lite": SparseVLMLite,            # legacy single layer, no recycling (not used in the paper)
    "divprune": DivPrune,                       # official port, deterministic first token (eval/methods/diversity.py)
    "divprune_rand": DivPruneRandomStart,       # legacy random first token (not used in the paper)
    "dart": DART,                               # official Qwen2.5-VL port (eval/methods/dart.py)
    "dart_lite": DARTLite,                      # legacy encoder-stage simplification (not used in the paper)
    "cdpruner": CDPruner,                       # official port, paper Qwen protocol (eval/methods/cdpruner.py)
    "cdpruner_lite": CDPrunerLite,              # legacy (not used in the paper)
    "visionzip": VisionZip,                     # official Qwen2.5-VL port (eval/methods/visionzip.py)
    "visionzip_dom": VisionZipDominantOnly,     # legacy dominant-only, feature-norm proxy (not used in the paper)
    "vispruner": VisPruner,                     # official port, ViT attention received (eval/methods/vispruner.py)
    "vispruner_norm": VisPrunerNormProxy,       # legacy feature-norm proxy (not used in the paper)
    "ivcprune": IVCPrune,                       # official Qwen2.5-VL port (eval/methods/ivcprune.py)
    "ivcprune_lite": IVCPruneLite,              # legacy hidden-state simplification (not used in the paper)
    "s2prune": S2Prune,                         # official port (eval/methods/s2prune.py)
    "s2prune_lite": S2PruneLite,                # legacy re-implementation (not used in the paper)
}

# Methods that prune at the encoder stage AND inside the LLM (stage "encoder+llm_layer", adapter
# Qwen25VL._generate_two_stage_pruned).  Not in REGISTRY: tests/test_methods.py runs every REGISTRY entry as a one-call
# selector on a synthetic context, which a two-stage method cannot be.  get_method() resolves these names as well.
TWO_STAGE: Dict[str, Type[Compressor]] = {
    "nuwa": Nuwa,                               # official Qwen2.5-VL port, our budget grid (eval/methods/nuwa.py)
    "nuwa_cfg": NuwaOfficialConfig,             # the official RefCOCO configurations, ratio = keep_ratio 0.25/0.5/0.75
}

_ANCHORS = {
    "ivc": lambda: ivc_anchor(0.10),
    "gtbox": lambda: gt_region_anchor(ring=0),
    "gtring": lambda: gt_region_anchor(ring=1),
}
_COMPOSED = re.compile(r"^(?P<base>[a-z0-9_]+)\+(?P<anchor>ivc|gtbox|gtring)(?P<quota>\d+)?$")


_HYBRID = re.compile(r"^hyb-(?P<base>.+)$")
_UPSCALE = re.compile(r"^up(?P<f>\d+)-(?P<base>.+)$")
_LATE = re.compile(r"^late(?P<layer>\d+)-(?P<base>.+)$")
_GIVEN = re.compile(r"^given-(?P<set>[A-Za-z0-9_]+)$")


def get_method(spec: str, ratio: float, keep_position_ids: bool = False, seed: int = 0, **kw) -> Compressor:
    """kw may include pos_policy="reindex"|"gather"|"coarsen" (overrides keep_position_ids).

    "hyb-<spec>": two-step compression to overall keep ratio r -- resize the input so the image yields
    sqrt(r) of its tokens, then apply <spec> with keep ratio sqrt(r) on the resized image
    (adapters read `pre_resize`).  Keeps both steps in their well-behaved regime.

    "up<f>-<spec>" (2026-11-02, resolution probe; Qwen adapters only): UPSCALE the input to f x the pixels the image
    gets at the default setting (min = max pixels, so images below the pixel cap are enlarged too), then apply <spec>
    with keep ratio r / f, so the kept tokens match <spec> at ratio r on the default input (r up to f; r = f keeps
    every token = the unpruned model at f x pixels).  Asks whether the unpruned model is resolution-limited and
    whether pruning a higher-resolution input to the same token count beats it."""
    u = _UPSCALE.match(spec)
    if u:
        f = int(u["f"])
        if f < 2:
            raise ValueError("up<f>- needs f >= 2")
        inner = get_method(u["base"], ratio / f, keep_position_ids=keep_position_ids, seed=seed, **kw)
        if inner.stage == "input":
            raise ValueError("up<f>- needs a token-selection method, not resize")
        inner.pre_resize = float(f)
        inner.always_apply = True          # BaseVLM.predict: retain >= 1 (r = 1, r = f) must still take the upscaled path
        inner.name = f"up{f}-{inner.name}"
        return inner
    h = _HYBRID.match(spec)
    if h:
        import math
        r1 = math.sqrt(ratio)
        inner = get_method(h["base"], r1, keep_position_ids=keep_position_ids, seed=seed, **kw)
        if inner.stage == "input":
            raise ValueError("hyb- needs a token-selection method, not resize")
        inner.pre_resize = r1
        inner.name = f"hyb-{inner.name}"
        return inner
    lt = _LATE.match(spec)
    if lt:
        from .late import LateDrop
        inner = get_method(lt["base"], ratio, keep_position_ids=keep_position_ids, seed=seed, **kw)
        if int(lt["layer"]) == 0:          # M9 baseline: the encoder-stage method itself, run with the current code
            inner.name = f"late0-{inner.name}"
            return inner
        return LateDrop(ratio, inner, int(lt["layer"]))
    g = _GIVEN.match(spec)
    if g:
        from .given import GivenSet
        return GivenSet(ratio, g["set"], keep_position_ids=keep_position_ids, seed=seed, **kw)
    if spec == "frame" or spec.startswith("frame-"):
        return FRAME.from_spec(spec, ratio, keep_position_ids=keep_position_ids, seed=seed, **kw)
    m = _COMPOSED.match(spec)
    if m:
        base = REGISTRY[m["base"]](ratio=ratio, keep_position_ids=keep_position_ids, seed=seed, **kw)
        quota = int(m["quota"] or 20) / 100.0
        return AnchorQuota(ratio, base, _ANCHORS[m["anchor"]](), quota=quota, anchor_name=m["anchor"])
    if spec in TWO_STAGE:
        return TWO_STAGE[spec](ratio=ratio, keep_position_ids=keep_position_ids, seed=seed, **kw)
    if spec.startswith("nuwa-x"):         # 11-08: E8 on official Nüwa (eval/methods/nuwa_strip.py), an intervention
        from .nuwa_strip import NUWA_STRIP
        if spec not in NUWA_STRIP:
            raise KeyError(f"unknown Nüwa strip arm '{spec}'. known: {sorted(NUWA_STRIP)}")
        return NUWA_STRIP[spec](ratio=ratio, keep_position_ids=keep_position_ids, seed=seed, **kw)
    if spec not in REGISTRY:
        raise KeyError(f"unknown method '{spec}'. known: {sorted(REGISTRY)} (+ivc/+gtbox/+gtring composition)")
    return REGISTRY[spec](ratio=ratio, keep_position_ids=keep_position_ids, seed=seed, **kw)


__all__ = ["Compressor", "CompressionContext", "InputStageCompressor", "REGISTRY", "TWO_STAGE", "get_method",
           "AnchorQuota"]
