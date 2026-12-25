"""Torch helpers shared by adapters: apply a keep-set to a prefilled sequence and
decide what happens to position ids.  All functions are pure tensor ops.

Sequence layout assumed:  [text_pre ... | image_1 tokens | text ... | image_2 tokens | ... | text_post]
`visual_seq_idx` gives, for each of the N visual tokens (in CompressionContext
order), its index in the full sequence.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


def sequence_keep_index(seq_len: int, visual_seq_idx: Sequence[int], keep_visual: Sequence[int]):
    """Indices into the full sequence that survive: all non-visual tokens + kept visual tokens."""
    import torch
    vis = torch.as_tensor(list(visual_seq_idx), dtype=torch.long)
    keep_vis = vis[torch.as_tensor(list(keep_visual), dtype=torch.long)]
    mask = torch.ones(seq_len, dtype=torch.bool)
    mask[vis] = False
    mask[keep_vis] = True
    return torch.nonzero(mask, as_tuple=False).squeeze(-1)


def gather_positions(position_ids, keep_seq_idx, keep_position_ids: bool):
    """position_ids: (3, B, L) for M-RoPE (Qwen2.5/3-VL) or (B, L) for 1-D RoPE.

    keep_position_ids=True : survivors keep their original ids (GAP / IVC-Prune).
    keep_position_ids=False: survivors are renumbered contiguously 0..L'-1 on every axis
                             (what most released pruning code implicitly does when it rebuilds
                             the sequence before the LLM).  For M-RoPE this collapses the 2-D
                             grid to a 1-D line, which is exactly the misalignment GAP describes.
    """
    import torch
    if position_ids.dim() == 3:
        g = position_ids[:, :, keep_seq_idx]
        if keep_position_ids:
            return g
        L = g.shape[-1]
        ar = torch.arange(L, device=g.device).view(1, 1, L).expand_as(g)
        return ar
    g = position_ids[:, keep_seq_idx]
    if keep_position_ids:
        return g
    return torch.arange(g.shape[-1], device=g.device).view(1, -1).expand_as(g)


def coarsen_position_list(keep_seq: Sequence[int], visual_seq_idx: Sequence[int], spans: Sequence[Tuple[int, int]],
                          grids: Sequence[Tuple[int, int, int]], factor):
    """Position policy "coarsen" for M-RoPE models (pure python, testable without torch).

    Rebuilds (t, h, w) ids for the pruned sequence following get_rope_index's rules, except that
    each image's kept tokens are placed on a coarse grid:  (base + t, base + floor(r / s), base + floor(c / s))
    with s = `factor`.  Text tokens are numbered contiguously; text after an image starts at
    max(image ids) + 1.  Several kept tokens may share a coarse cell (allowed by RoPE).
    The model then "sees" an image of size ceil(h/s) x ceil(w/s) cells, so its absolute pixel
    coordinates refer to that size -- callers must rescale outputs (see coarse_grids).

    keep_seq      : surviving ORIGINAL sequence indices (sorted)
    visual_seq_idx: original sequence index of every visual token (in visual order)
    spans / grids : per image, its [start, end) in visual order and its (t, h, w) token grid
    `factor` may be a float (both axes) or a (row_div, col_div) pair; a divisor < 1 EXPANDS that axis
    (used by the M8 position-axis intervention, e.g. (0.5, 1) doubles the row spacing).
    Returns (positions: list of (t, h, w) per surviving token, coarse_grids: list of (h', w')).
    """
    fh, fw = (factor, factor) if not isinstance(factor, (tuple, list)) else (float(factor[0]), float(factor[1]))
    vis_map = {int(p): v for v, p in enumerate(visual_seq_idx)}
    img_of = []
    for i, (s0, e0) in enumerate(spans):
        img_of += [i] * (e0 - s0)
    pos: List[Tuple[int, int, int]] = []
    cur = 0
    current_img, base, img_max = None, 0, 0
    for p in keep_seq:
        p = int(p)
        v = vis_map.get(p)
        if v is not None:
            img = img_of[v]
            if img != current_img:
                current_img, base, img_max = img, cur, cur
            t_, h, w = grids[img]
            local = v - spans[img][0]
            tt, rem = divmod(local, h * w)
            r, c = divmod(rem, w)
            ph, pw = base + int(r // fh), base + int(c // fw)
            pt = base + tt
            pos.append((pt, ph, pw))
            img_max = max(img_max, pt, ph, pw)
        else:
            if current_img is not None:
                cur, current_img = img_max + 1, None
            pos.append((cur, cur, cur))
            cur += 1
    coarse = [(int((h - 1) // fh) + 1, int((w - 1) // fw) + 1) for (_, h, w) in grids]
    return pos, coarse


def coarsen_factor(ratio: float) -> float:
    """Grid shrink factor matching the token density: s = 1/sqrt(ratio) (1/9 -> 3)."""
    import math
    return 1.0 / math.sqrt(max(ratio, 1e-6))


def rope_deltas_from_positions(position_ids, seq_len: int):
    """Qwen2.5/3-VL continue decoding at (max position + 1); `rope_deltas` is the offset
    the model adds to `cache_position`.  Recompute after pruning so text generated after
    the image continues from the right place under both position policies."""
    mx = position_ids.max()
    return (mx + 1 - seq_len).view(1, 1)


def gather_cos_sin(position_embeddings: Tuple, keep_seq_idx):
    """For llm_layer-stage pruning: the model computed (cos, sin) once for the full
    sequence; survivors from layer k onwards need the gathered rows."""
    cos, sin = position_embeddings
    return cos[:, keep_seq_idx], sin[:, keep_seq_idx]


def last_text_to_visual_attention(attn, visual_seq_idx: Sequence[int], query_pos: int = -1):
    """attn: (B, H, L, L) eager attention weights of one layer.  Returns (N,) mean over heads
    of attention from the query position (default: last token) to each visual token (FastV criterion)."""
    import torch
    vis = torch.as_tensor(list(visual_seq_idx), dtype=torch.long, device=attn.device)
    return attn[0, :, query_pos, vis].mean(0)
