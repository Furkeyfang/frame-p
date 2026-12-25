"""Efficiency accounting.

Measured per prediction by the adapter: latency_s, ttft_s (when available), peak_mem_gb.
Theoretical prefill FLOPs are computed here from token counts so methods are comparable
at equal *token budgets* regardless of implementation quality.

prefill_flops(L, cfg) ~ sum over layers of
    attention: 4*L*d^2 (qkv+o projections, with GQA correction) + 2*L^2*d (scores+values)
    mlp      : 3 * 2 * L * d * d_ff   (gate/up/down)
Vision-tower FLOPs are added separately when the method prunes after the tower (always,
for encoder/llm_layer stages); resize-down also shrinks the tower cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMCfg:
    n_layers: int
    d_model: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    name: str = ""                                   # model family (method settings that depend on it: IVC-Prune layer)


QWEN25_VL_7B = LLMCfg(28, 3584, 18944, 28, 4, "qwen2.5-vl")
QWEN25_VL_3B = LLMCfg(36, 2048, 11008, 16, 2, "qwen2.5-vl")
QWEN3_VL_8B = LLMCfg(36, 4096, 12288, 32, 8, "qwen3-vl")
INTERNVL35_8B = LLMCfg(36, 4096, 12288, 32, 8, "internvl")   # Qwen3-8B decoder


def prefill_flops(n_tokens: int, cfg: LLMCfg, prune_layer: Optional[int] = None, n_tokens_after: Optional[int] = None) -> float:
    """FLOPs (multiply-adds x2) of the prefill.  If prune_layer is given, layers < prune_layer see
    n_tokens and layers >= prune_layer see n_tokens_after."""
    def per_layer(L: int) -> float:
        d, dff = cfg.d_model, cfg.d_ff
        kv_scale = cfg.n_kv_heads / cfg.n_heads
        proj = 2 * L * d * d * (2 + 2 * kv_scale)           # q, o full; k, v at GQA width
        attn = 2 * 2 * L * L * d                            # QK^T and AV
        mlp = 2 * 3 * L * d * dff
        return proj + attn + mlp
    if prune_layer is None or n_tokens_after is None:
        return cfg.n_layers * per_layer(n_tokens)
    return prune_layer * per_layer(n_tokens) + (cfg.n_layers - prune_layer) * per_layer(n_tokens_after)


@dataclass
class VisionCfg:
    n_layers: int
    d_model: int
    d_ff: int
    mlp_mats: int                 # 3 = SwiGLU (gate/up/down), 2 = GELU (fc1/fc2)
    merge: int                    # patches merged into one LLM token (2x2 = 4)
    out_dim: int                  # LLM hidden size the merger projects to
    window: Optional[int] = None  # patches per attention window (windowed layers); None = full attention
    full_layers: int = 0          # layers with full attention when window is set
    tile: Optional[int] = None    # attention restricted to tiles of this many patches (InternViT)
    n_mergers: int = 1            # Qwen3-VL DeepStack adds 3 extra mergers


QWEN25_VL_7B_VIT = VisionCfg(32, 1280, 3420, 3, 4, 3584, window=64, full_layers=4)
QWEN25_VL_3B_VIT = VisionCfg(32, 1280, 3420, 3, 4, 2048, window=64, full_layers=4)   # same tower, 2048-d merger output
QWEN3_VL_8B_VIT = VisionCfg(27, 1152, 4304, 2, 4, 4096, n_mergers=4)
INTERNVL35_8B_VIT = VisionCfg(24, 1024, 4096, 2, 4, 4096, tile=1025)


def vit_flops(n_llm_tokens: float, cfg: VisionCfg) -> float:
    """FLOPs of the vision tower + merger producing n_llm_tokens visual tokens (n_llm_tokens * merge patches)."""
    P = n_llm_tokens * cfg.merge
    d = cfg.d_model
    proj = 2 * P * 4 * d * d
    mlp = 2 * cfg.mlp_mats * P * d * cfg.d_ff
    def attn(span):                                     # QK^T and AV with each patch attending to `span` patches
        return 2 * 2 * P * span * d
    if cfg.tile is not None:
        a = cfg.n_layers * attn(min(P, cfg.tile))
    elif cfg.window is not None:
        a = (cfg.n_layers - cfg.full_layers) * attn(min(P, cfg.window)) + cfg.full_layers * attn(P)
    else:
        a = cfg.n_layers * attn(P)
    dm = d * cfg.merge
    merger = cfg.n_mergers * 2 * n_llm_tokens * (dm * dm + dm * cfg.out_dim)
    return cfg.n_layers * (proj + mlp) + a + merger


def kv_cache_bytes(n_tokens: int, cfg: LLMCfg, bytes_per_elem: int = 2) -> int:
    head_dim = cfg.d_model // cfg.n_heads
    return 2 * cfg.n_layers * n_tokens * cfg.n_kv_heads * head_dim * bytes_per_elem
