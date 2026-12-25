"""MiMo-VL-7B-RL-2508 adapter, 11-11.

XiaomiMiMo/MiMo-VL-7B-RL-2508 (MIT) IS a Qwen2_5_VLForConditionalGeneration: Qwen2.5-VL's vision tower and M-RoPE with
the MiMo-7B language model and Xiaomi's own training (RL includes grounding).  Every Qwen2.5-VL path and official
port applies unchanged; the model reads its own processor, chat template and generation config from the repo.
Differences from the Qwen2.5-VL adapter:
  * non-thinking mode, the model's own switch: '/no_think' as the very end of the user message (model card: "must be the
    very last part of user message");
  * prompt: Qwen2.5-VL's official grounding prompt (the model card gives no grounding prompt; it inherits Qwen2.5-VL's
    vision side); coordinate space and answer prefix are checked on the uncompressed dev answers (N1) before any
    FRAME-P cell runs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..schema import Sample
from .qwen25vl import ANSWER_PREFIXES, GROUNDING_MULTI, GROUNDING_SINGLE, Qwen25VL

NO_THINK = " /no_think"
# FRAME's pointer probe (-qd, dropped at the pruning layer; the answer is never forced).  CPU smoke 11-11: MiMo's
# non-thinking answers are its empty think block, then Qwen2.5-VL's JSON in absolute pixels of the processed image
# ('<think>\n</think>\n\n```json\n[\n\t{"bbox_2d": [277, 16, 552, 218]}\n]\n```'), so the fixed start is that block plus
# Qwen's prefix, whose last token is where the model is about to write x1 (re-checked on the N1 answers).
ANSWER_PREFIX: Optional[str] = "<think>\n</think>\n\n" + ANSWER_PREFIXES["qwen-json"]


class MiMoVL(Qwen25VL):
    name = "mimo-vl"

    def build_messages(self, sample: Sample, multi_box: bool) -> List[Dict[str, Any]]:
        tmpl = GROUNDING_MULTI if multi_box else GROUNDING_SINGLE
        content = [{"type": "image", "image": p} for p in sample.image_paths]
        content.append({"type": "text", "text": tmpl.format(expr=sample.prompt) + NO_THINK})
        return [{"role": "user", "content": content}]

    def _answer_prefix_text(self, sample: Sample, multi_box: bool) -> str:
        if ANSWER_PREFIX is None:
            raise NotImplementedError("mimo-vl: answer prefix not set yet (eval/models/mimovl.py ANSWER_PREFIX, from N1)")
        return ANSWER_PREFIX

    def _generate_two_stage_pruned(self, *a, **k):
        raise NotImplementedError("mimo-vl: Nuwa not run on MiMo-VL")
