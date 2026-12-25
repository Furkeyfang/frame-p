"""Model registry.  Keys are the names used on the CLI / in configs."""
from __future__ import annotations

from typing import Dict, Type

from .base import BaseVLM, GenOutput
from .coords import CoordSpace, ImageMeta, parse_boxes, to_original, from_original, box_to_token_mask

_REGISTRY: Dict[str, str] = {
    "qwen2.5-vl": "eval.models.qwen25vl:Qwen25VL",
    "qwen3-vl": "eval.models.qwen3vl:Qwen3VL",
    "internvl": "eval.models.internvl:InternVL",
    "glm4v": "eval.models.glm4v:Glm4V",                 # 11-11 new models
    "mimo-vl": "eval.models.mimovl:MiMoVL",
}

# default checkpoints (override with --model-path)
DEFAULT_PATHS = {
    "qwen2.5-vl-3b": ("qwen2.5-vl", "Qwen/Qwen2.5-VL-3B-Instruct"),
    "qwen2.5-vl-7b": ("qwen2.5-vl", "Qwen/Qwen2.5-VL-7B-Instruct"),
    "qwen3-vl-4b": ("qwen3-vl", "Qwen/Qwen3-VL-4B-Instruct"),
    "qwen3-vl-8b": ("qwen3-vl", "Qwen/Qwen3-VL-8B-Instruct"),
    "internvl3.5-4b": ("internvl", "OpenGVLab/InternVL3_5-4B"),
    "internvl3.5-8b": ("internvl", "OpenGVLab/InternVL3_5-8B"),
    "internvl3-8b": ("internvl", "OpenGVLab/InternVL3-8B"),
    # 11-11: GLM-4.6V-Flash needs the transformers-4.57.1 view of the repo (scripts/glm46v_tf457.py): pass it
    # with --model-path
    "glm-4.6v-flash": ("glm4v", "zai-org/GLM-4.6V-Flash"),
    "mimo-vl-7b": ("mimo-vl", "XiaomiMiMo/MiMo-VL-7B-RL-2508"),
}


def resolve(name: str):
    """'qwen2.5-vl-7b' -> (family, default_path); 'qwen2.5-vl' -> (family, None)."""
    if name in DEFAULT_PATHS:
        return DEFAULT_PATHS[name]
    if name in _REGISTRY:
        return name, None
    raise KeyError(f"unknown model '{name}'. known: {sorted(DEFAULT_PATHS) + sorted(_REGISTRY)}")


def get_model(name: str, model_path: str | None = None, **kw) -> BaseVLM:
    import importlib
    family, default_path = resolve(name)
    mod, cls = _REGISTRY[family].split(":")
    klass: Type[BaseVLM] = getattr(importlib.import_module(mod), cls)
    m = klass(model_path or default_path, **kw)
    m.name = name
    return m


__all__ = ["BaseVLM", "GenOutput", "CoordSpace", "ImageMeta", "parse_boxes", "to_original", "from_original",
           "box_to_token_mask", "get_model", "resolve", "DEFAULT_PATHS"]
