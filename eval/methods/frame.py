"""FRAME-P: keep the frame of reference and the pointed evidence (our method).

One pruning step inside the language model, no weight update.  Per image, at LLM layer K (the tokens entering layer K
are scored with the attention of layer K-1):

  1. Score.  s(i) = w * a_ptr(i) + (1 - w) * a_ins(i), both maps normalized over the image's visual tokens:
       a_ptr  attention of the pointer token -- the last token of the model's fixed answer prefix, right before the
              first coordinate -- appended to the prompt as a probe;
       a_ins  attention of the instruction tokens between the image and the probe, summed.
     With -qd<w> the probe is dropped from the sequence at layer K, so the answer itself is not forced.
  2. Frame F.  The reference tokens the model reads its coordinates against, in a spread order:
       'row0'  single-grid models (Qwen2.5-VL, Qwen3-VL): row 0 of the token grid, the two ends first, then the
               midpoints coarse to fine; at most ceil(cap * w) tokens (cap 0.5 = half the row);
       'lat'   tiled models with a global thumbnail (InternVL): the thumbnail's lattice, coarse to fine;
       'auto'  'lat' when the adapter reports tile layouts, else 'row0';  'none': no frame.
     |F| = min(round(ref * B), carrier cap, B - 1), with B = n_keep(N), the budget every method gets.
  3. Evidence E.  The B - |F| highest-scored tokens outside F.
  4. Keep F u E with their original position ids; the KV caches of layers < K are pruned to the same tokens
     (prune_earlier_kv), so every layer sees only B visual tokens after K, in prefill and in decoding.

Paper configuration (w = 0.75; K = the layer at which IVC-Prune prunes: 16 / 22 / 18 for Qwen2.5-VL / Qwen3-VL /
InternVL3.5; original position ids, i.e. run with --kpid on):
    frame-r30-qd75        Qwen2.5-VL, Qwen3-VL          (frame share 0.30)
    frame-r0-qd75         InternVL3.5, GLM-4.6V, MiMo-VL (no explicit frame)
    hyb-frame-r30-qd75    FRAME-P + resize (eval/methods/__init__.py: resize to sqrt(r) of the tokens, keep sqrt(r))

Spec (parsed by FRAME.from_spec; every option is part of the name, so every variant has its own prediction directory):
    frame[-k<K>][-r<ref %>][-q<query>][-f<frame>][-c<row cap %>][-s<smooth x10>][-e<a|v|h|m>][-h<heads>][-x<expand x10>]
  -k<K>     pruning layer (default: IVC-Prune's layer for the model depth)
  -r<p>     frame share ref = p % of the budget (default 50; 0 = no frame)
  -c<p>     cap of the row-0 frame, p % of the row (default 50)
  -q...     query rows of the score:
              text (default)  every instruction token after the image;   last  the last prompt token (FastV's row)
              ptr     the pointer token only, with the answer prefix forced
              pre     the instruction rows, with the answer prefix forced (control for the forcing alone)
              m<w>    w % pointer + (100 - w) % instruction rows, prefix forced
              d<w>    as m<w>, with the prefix as a dropped probe (the paper setting, w = 75)
              x<w>    as m<w>, with a second pointer ('0, 0,' after the prefix, about to write x2)
  -ph<n>    pointer part of the score from the n best pointer heads of layer K-1 only
            (eval/methods/frame_heads/ptr_<model>.json, written from scripts/dump_ptr_heads.py)
  -f...     frame carrier: auto | row0 | lat | none, and the shape controls used in the ablations (single grids only),
            all with the count of the row-0 frame:
              r0l  row 0 left to right        r0m  row 0 centre-out       r0e  row 0 from both ends inwards
              r0r  row 0 in a random order    lrow the last row           c0   column 0
              ivc  IVC-Prune's implicit-coordinate tokens (cos and sin rankings taken alternately)
              g<s> a stride-s lattice over the whole grid      rg<s> row 0 first, then the stride-s lattice
  -e...     evidence score: a (default) attention; v IVC-Prune's value-similarity foreground score; m the mean rank
            percentile of the two; h attention of the -h<n> localization heads (frame_heads/<model>.json, written by
            scripts/locate_heads.py on the tune split)
  -s<x10>   3 x 3 smoothing of the score on each view's grid;  -x<x10>  spread the evidence over the top m * k tokens
  -mg<t>    merge each dropped token into its closest kept evidence token (cosine > t / 100) instead of dropping it
  -kv       keep the full KV of layers < K (the decode-time KV budget is then not matched; a probe)
Diagnostic options that read the ground-truth box (probes of what the selection loses, never a method):
  -oe  complete the edges of the GT box;  -ol  GT box first, as a lattice;  -og  GT box first, by score;
  -os / -or  move the kept target tokens to other places of the GT box at the same count.
Two-pass options that read the model's own first answer ($GRIP_FRAME_PRIOR/retain<r>.jsonl) as an extent prior:
  -b<m>  fill the first-pass box widened by m tokens;  -be<m>  complete its edges;  -bq<p>  p % of the evidence on it.
Tiled images (InternVL): -og and -bq take the box's tokens in every tile and in the thumbnail; the other box options
need a single grid.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import List, Optional, Sequence

from .base import Compressor, CompressionContext
from .ivcprune import OFFICIAL_LAYER

SPEC = re.compile(r"^frame(?:-k(?P<k>\d+))?(?:-r(?P<r>\d+))?(?:-q(?P<q>text|last|ptr|pre|[mdx]\d+))?(?:-ph(?P<ph>\d+))?(?:-s(?P<s>\d+))?"
                  r"(?:-f(?P<f>auto|row0|lat|none|r?g[1-9]\d*|r0[lmer]|lrow|c0|ivc))?(?:-c(?P<c>\d+))?(?:-e(?P<e>a|v|h|m))?(?:-h(?P<h>\d+))?"
                  r"(?:-x(?P<x>\d+))?(?:-o(?P<o>e|l|g|s|r))?(?:-b(?P<be>e)?(?P<b>\d+))?(?:-bq(?P<bq>\d+))?(?:-mg(?P<mg>\d+))?(?P<kv>-kv)?$")
HEADS_DIR = Path(__file__).resolve().parent / "frame_heads"


def load_heads(model: str, k: int, n: int, heads_dir: Path = HEADS_DIR) -> List[tuple]:
    """The n best-ranked (layer, head) pairs with layer < k from heads_dir/<model>.json (scripts/locate_heads.py)."""
    path = heads_dir / f"{model}.json"
    if not path.exists():
        raise FileNotFoundError(f"frame -eh: no localization heads for {model} ({path}; scripts/locate_heads.py)")
    ranked = [(int(l), int(h)) for (l, h, *_) in json.loads(path.read_text(encoding="utf-8"))["ranked"] if int(l) < k]
    if len(ranked) < n:
        raise ValueError(f"frame -eh: {path} ranks {len(ranked)} heads below layer {k}, {n} asked")
    return ranked[:n]


def _tz(i: int, cap: int) -> int:
    """trailing zeros of i (0 counts as cap): the coarse-to-fine level of a lattice index (scripts/make_oracle_sets.tz)."""
    if i == 0:
        return cap
    n = 0
    while i % 2 == 0 and n < cap:
        i //= 2
        n += 1
    return n


def spread_1d(n: int) -> List[int]:
    """0, n-1, then the midpoints coarse to fine (scripts/make_oracle_sets.spread_1d)."""
    cap = max(1, int(math.ceil(math.log2(max(n, 2)))))
    rest = sorted(range(1, n - 1), key=lambda c: (-_tz(c, cap), c))
    return ([0] + ([n - 1] if n > 1 else []) + rest)[:n]


def spread_2d(side: int) -> List[int]:
    """flat indices of a side x side grid, coarse lattice first (scripts/make_oracle_sets.spread_2d)."""
    cap = max(1, int(math.ceil(math.log2(max(side, 2)))))
    cells = [(r, c) for r in range(side) for c in range(side)]
    cells.sort(key=lambda rc: (-min(_tz(rc[0], cap), _tz(rc[1], cap)), rc[0], rc[1]))
    return [r * side + c for r, c in cells]


def views_of(n: int, grid) -> List[tuple]:
    """The 2-D views of one image span of n tokens as (offset, h, w): Qwen one (h, w) grid per temporal slice;
    InternVL one side x side view per tile and one for the thumbnail (last)."""
    t, h, w = (int(x) for x in grid)
    assert t * h * w == n, (grid, n)
    return [(i * h * w, h, w) for i in range(t)]


def rank_pct(x):
    """Rank of every entry of the 1-D tensor x in [0, 1] (0 = lowest; ties broken by position)."""
    import torch
    r = torch.empty_like(x, dtype=torch.float32)
    r[torch.argsort(x, stable=True)] = torch.arange(len(x), dtype=torch.float32, device=x.device)
    return r / max(1, len(x) - 1)


def head_attention(a, vis_pos):
    """(H, n) float32: one layer's query rows a (B, H, R, L) restricted to the image tokens vis_pos, each (head, row)
    normalized to sum 1 over them, rows averaged."""
    x = a[0].float()[:, :, vis_pos]
    return (x / x.sum(-1, keepdim=True).clamp_min(1e-12)).mean(1)


def head_scores(rows_fn, heads, rows, vis_pos):
    """(n,) mean of head_attention over the (layer, head) pairs heads; rows_fn(layer, rows) -> (B, H, R, L)."""
    by_layer = {}
    for (l, h) in heads:
        by_layer.setdefault(l, []).append(h)
    acc = None
    for l, hs in sorted(by_layer.items()):
        x = head_attention(rows_fn(l, rows), vis_pos)[hs].sum(0)
        acc = x if acc is None else acc + x
    return acc / len(heads)


def box_lattice(r1: int, r2: int, c1: int, c2: int, w: int) -> List[int]:
    """Flat indices (row-major, width w) of the token box rows r1..r2 x columns c1..c2, coarse to fine: each axis in
    spread_1d order (both ends, then midpoints), a cell ranked by the coarser of its two axis ranks -- the four corners
    first, then the edges' midpoints and the centre lines, then finer."""
    rr, cc = spread_1d(r2 - r1 + 1), spread_1d(c2 - c1 + 1)
    pr, pc = {v: i for i, v in enumerate(rr)}, {v: i for i, v in enumerate(cc)}
    cells = [(r, c) for r in range(r2 - r1 + 1) for c in range(c2 - c1 + 1)]
    cells.sort(key=lambda x: (max(pr[x[0]], pc[x[1]]), pr[x[0]] + pc[x[1]], x))
    return [(r1 + r) * w + (c1 + c) for r, c in cells]


def gt_boxes(ctx: CompressionContext, img: int) -> list:
    """The answer boxes of image img (pixels), [] without a sample or an answer there (diagnostic -o options)."""
    s = ctx.sample
    if s is None or not s.answers:
        return []
    idx = s.answer_image_idx or [0] * len(s.answers)
    return [b for b, i in zip(s.answers, idx) if i == img]


def gt_box_cells(ctx: CompressionContext, img: int, h: int, w: int) -> Optional[tuple]:
    """(r1, r2, c1, c2) token rows / columns of the union box of image img's answers on its h x w grid (the cell
    rule of analysis.token_anatomy.box_cells), or None without an answer on that image (diagnostic -o options)."""
    boxes = gt_boxes(ctx, img)
    return box_cells_of(boxes, ctx.sample.widths[img], ctx.sample.heights[img], h, w) if boxes else None


def box_cells_of(boxes, W: float, H: float, h: int, w: int, margin: int = 0) -> Optional[tuple]:
    """(r1, r2, c1, c2) token cells of the union of boxes (pixels of a W x H image) on an h x w grid, widened by margin
    cells on every side (analysis.token_anatomy.box_cells' rule), or None without boxes."""
    if not boxes:
        return None
    cw, ch = W / w, H / h
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    c1, c2 = int(max(0, x1) // cw), min(int(max(0, x2 - 1e-6) // cw), w - 1)
    r1, r2 = int(max(0, y1) // ch), min(int(max(0, y2 - 1e-6) // ch), h - 1)
    r2, c2 = max(r1, r2), max(c1, c2)
    return max(0, r1 - margin), min(h - 1, r2 + margin), max(0, c1 - margin), min(w - 1, c2 + margin)


def tiled_box_offsets(boxes, W: float, H: float, tiles, side: int, margin: int = 0) -> List[int]:
    """Offsets (into an InternVL image span: tiles row-major, then the thumbnail) of the tokens the boxes (pixels of a
    W x H image) overlap, each box widened by margin cells: on the (tr * side) x (tc * side) mosaic the image is
    stretched onto, and on the side x side thumbnail when there is one (scripts/locate_heads.gt_offsets' rule)."""
    tc, tr, th = (int(x) for x in tiles)
    out = set()
    for b in boxes:
        r1, r2, c1, c2 = box_cells_of([b], W, H, tr * side, tc * side, margin)
        out |= {((r // side) * tc + c // side) * side * side + (r % side) * side + c % side
                for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
        if th:
            r1, r2, c1, c2 = box_cells_of([b], W, H, side, side, margin)
            out |= {tc * tr * side * side + r * side + c for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)}
    return sorted(out)


def frame_order(grid, kind: str, cap: float, tiles=None) -> List[int]:
    """Frame carrier of one image span (offsets into the span) in its spread order ('row0' cut to ceil(cap * w));
    tiles = the InternVL tile layout (tc, tr, thumbnail), used by the -fg<s> lattice on tiled spans."""
    t, h, w = (int(x) for x in grid)
    if kind == "none":
        return []
    if kind == "row0":
        return spread_1d(w)[:max(1, int(math.ceil(cap * w)))]
    if kind in SHAPE_KINDS:                            # X2 shape controls, cut to the row-0 frame's cap
        if t != 1:
            raise ValueError(f"frame -f{kind} needs a single token grid (Qwen), not tiles")
        n_cap = max(1, int(math.ceil(cap * w)))
        if kind == "r0l":
            order = list(range(w))
        elif kind == "r0m":
            order = sorted(range(w), key=lambda c: (abs(2 * c - (w - 1)), c))
        elif kind == "r0e":
            order = [c for k in range((w + 1) // 2) for c in ((k, w - 1 - k) if k != w - 1 - k else (k,))]
        elif kind == "r0r":
            import numpy as np
            order = [int(c) for c in np.random.default_rng(1000 * h + w).permutation(w)]
        elif kind == "lrow":
            order = [(h - 1) * w + c for c in spread_1d(w)]
        else:                                           # c0
            order = [r * w for r in spread_1d(h)]
        return order[:n_cap]
    if kind.startswith("rg"):                          # -frg<s>: row 0 (as "row0"), then the stride-s lattice
        if t != 1:
            raise ValueError("frame -frg<s> needs a single token grid (Qwen), not tiles")
        first = frame_order(grid, "row0", cap)
        seen = set(first)
        return first + [i for i in frame_order(grid, kind[1:], cap) if i not in seen]
    if kind.startswith("g"):                           # -fg<s>: stride-s lattice over one grid, coarse to fine
        s = int(kind[1:])
        if t != 1:                                     # tiles: the lattice over the mosaic, thumbnail excluded
            if tiles is None:
                raise ValueError("frame -fg<s> on a tiled span needs its tile layout")
            tc, tr = int(tiles[0]), int(tiles[1])
            rows, cols = list(range(0, tr * h, s)), list(range(0, tc * w, s))
            lcap = max(1, int(math.ceil(math.log2(max(len(rows), len(cols), 2)))))
            cells = sorted(((i, j) for i in range(len(rows)) for j in range(len(cols))),
                           key=lambda x: (-min(_tz(x[0], lcap), _tz(x[1], lcap)), x))
            return [((rows[i] // h) * tc + cols[j] // w) * h * w + (rows[i] % h) * w + cols[j] % w for i, j in cells]
        rows, cols = list(range(0, h, s)), list(range(0, w, s))
        lcap = max(1, int(math.ceil(math.log2(max(len(rows), len(cols), 2)))))
        cells = sorted(((i, j) for i in range(len(rows)) for j in range(len(cols))),
                       key=lambda x: (-min(_tz(x[0], lcap), _tz(x[1], lcap)), x))
        return [rows[i] * w + cols[j] for i, j in cells]
    if kind == "lat":
        off = (t - 1) * h * w if t > 1 else 0          # thumbnail = the last view; a single tile is its own global view
        return [off + i for i in spread_2d(h)] if h == w else [off + i for i in range(h * w)]
    raise ValueError(kind)


SHAPE_KINDS = ("r0l", "r0m", "r0e", "r0r", "lrow", "c0")


def ivc_order(cos, sin, n_take: int) -> List[int]:
    """IVC-Prune's implicit-coordinate tokens of one span in order: the best not-yet-taken token of the bf16 cos
    ranking, then of the sin ranking, alternately (cos first), until n_take (given.ivc_alternating's picks)."""
    from .given import ivc_rank
    n = len(cos)
    rank = [ivc_rank(a, range(n)) for a in (cos, sin)]
    out, taken, ptr, turn = [], set(), [0, 0], 0
    while len(out) < min(n_take, n):
        r = rank[turn]
        while r[ptr[turn]] in taken:
            ptr[turn] += 1
        taken.add(r[ptr[turn]])
        out.append(r[ptr[turn]])
        turn = 1 - turn
    return out


class FRAME(Compressor):
    name = "frame"
    stage = "llm_layer"
    needs_attention = False
    needs_prev_layer_query_rows = True           # adapter: layer K-1's input captured; its query rows recomputed
    prune_earlier_kv = True

    def __init__(self, ratio: float, layer: Optional[int] = None, ref: float = 0.5, query: str = "text",
                 smooth: float = 0.0, frame: str = "auto", cap: float = 0.5, evidence: str = "att", spec: str = "frame",
                 seed_frac: float = 0.01, n_heads: int = 16, heads_dir: Optional[Path] = None, expand: float = 1.0,
                 oracle: Optional[str] = None, full_kv: bool = False, prior_margin: Optional[int] = None,
                 prior_mode: str = "l", prior_quota: float = 0.0, ptr_heads: Optional[int] = None,
                 merge: Optional[float] = None, **kw):
        super().__init__(ratio, **kw)
        mix = query[:1] in ("m", "d", "x") and query[1:].isdigit() and int(query[1:]) <= 100
        grid_frame = bool(re.fullmatch(r"r?g[1-9]\d*", frame))
        assert (query in ("text", "last", "ptr", "pre") or mix) and (frame in ("auto", "row0", "lat", "none", "ivc")
                                                                 or frame in SHAPE_KINDS or grid_frame) \
            and 0 <= ref <= 1
        self.ptr_weight = int(query[1:]) / 100 if mix else None
        assert ptr_heads is None or (mix and ptr_heads >= 1), "-ph<n> needs a pointer mix (-qm / -qd / -qx)"
        self.ptr_heads, self._ptr_heads = ptr_heads, None             # -ph: [head], set by query_row_layers
        self.merge, self._last_frame = merge, set()                   # -mg: similarity threshold
        # forced answer prefix (the adapter appends its own) and dropped probe (adapter PROBE_TEXTS)
        self.answer_prefix = "answer" if query in ("ptr", "pre") or query[:1] in ("m", "x") and mix else None
        self.probe = "answer" if mix and query[0] == "d" else ("x2" if mix and query[0] == "x" else None)
        assert evidence in ("att", "val", "head", "mix") and n_heads >= 1 and expand >= 1.0
        assert oracle in (None, "e", "l", "g", "s", "r") and not (oracle and prior_margin is not None)
        assert prior_mode in ("l", "e", "q") and 0.0 <= prior_quota <= 1.0
        self.prior_quota = prior_quota
        self.oracle, self.prior_margin, self.prior_mode, self._prior = oracle, prior_margin, prior_mode, None
        if full_kv:
            self.prune_earlier_kv = False                  # -kv probe: layers < K keep every visual token's KV
        self.layer, self.ref, self.query, self.smooth, self.frame, self.cap = layer, ref, query, smooth, frame, cap
        self.evidence, self.seed_frac, self.n_heads, self.expand = evidence, seed_frac, n_heads, expand
        self.heads_dir = Path(heads_dir) if heads_dir is not None else HEADS_DIR
        self.needs_prev_layer_values = evidence in ("val", "mix")   # adapter: layer K-1's values (IVC-Prune's input)
        self._seeds = {}
        self._heads = None                                    # -eh: [(layer, head)], set by query_row_layers
        self.name = spec

    @classmethod
    def from_spec(cls, spec: str, ratio: float, **kw) -> "FRAME":
        m = SPEC.match(spec)
        if m and m["bq"] and m["b"]:
            raise KeyError(f"bad FRAME spec '{spec}': -b<m> / -be<m> and -bq<p> are exclusive")
        if not m:
            raise KeyError(f"bad FRAME spec '{spec}': frame[-k<K>][-r<ref %>][-q<text|last>][-s<smooth x10>]"
                           f"[-f<auto|row0|lat|none>][-c<row cap %>][-e<a|v|h|m>][-h<heads>][-x<expand x10>]")
        g = m.groupdict()
        if g["h"] and g["e"] != "h":
            raise KeyError(f"bad FRAME spec '{spec}': -h<heads> needs -eh")
        return cls(ratio, layer=int(g["k"]) if g["k"] else None, ref=int(g["r"]) / 100 if g["r"] else 0.5,
                   query=g["q"] or "text", smooth=int(g["s"]) / 10 if g["s"] else 0.0, frame=g["f"] or "auto",
                   cap=int(g["c"]) / 100 if g["c"] else 0.5, evidence={"v": "val", "h": "head", "m": "mix"}.get(g["e"], "att"),
                   n_heads=int(g["h"]) if g["h"] else 16, expand=int(g["x"]) / 10 if g["x"] else 1.0, spec=spec,
                   oracle=g["o"], full_kv=bool(g["kv"]), prior_margin=int(g["b"]) if g["b"] else (1 if g["bq"] else None),
                   prior_mode="q" if g["bq"] else ("e" if g["be"] else "l"),
                   prior_quota=int(g["bq"]) / 100 if g["bq"] else 0.0,
                   ptr_heads=int(g["ph"]) if g["ph"] else None, merge=int(g["mg"]) / 100 if g["mg"] else None, **kw)

    def layer_for(self, n_layers: int, family: str = "") -> int:
        """Default: IVC-Prune's pruning layer for the model (same depth = same prefill cost as the strongest
        in-LLM baseline)."""
        if self.layer is not None:
            return self.layer
        if family.startswith("internvl"):
            return n_layers // 2
        return OFFICIAL_LAYER.get(n_layers, round(n_layers * 16 / 28))

    def query_row_layers(self, n_layers: int, model: str = "") -> List[int]:
        """Layers whose inputs the adapter captures for ctx.extra["layer_query_rows"] (-eh: the heads' layers).
        Also loads the -ph pointer heads (layer K-1, read from the captured layer K-1 rows as usual)."""
        if self.ptr_heads:
            path = self.heads_dir / f"ptr_{model}.json"
            if not path.exists():
                raise FileNotFoundError(f"frame -ph: no pointer heads for {model} ({path}; scripts/dump_ptr_heads.py)")
            d = json.loads(path.read_text(encoding="utf-8"))
            if int(d["layer"]) != self.layer_for(n_layers, model) - 1:
                raise ValueError(f"frame -ph: {path} ranks layer {d['layer']}, the score layer is "
                                 f"{self.layer_for(n_layers, model) - 1}")
            self._ptr_heads = [int(h) for h, *_ in d["ranked"][:self.ptr_heads]]
        if self.evidence != "head":
            return []
        self._heads = load_heads(model, self.layer_for(n_layers, model), self.n_heads, self.heads_dir)
        return sorted({l for (l, _) in self._heads})

    def check_requirements(self, ctx: CompressionContext) -> None:
        if ctx.extra.get("prev_layer_query_rows") is None or ctx.extra.get("seq_vis_pos") is None:
            raise RuntimeError("frame needs layer K-1's query rows (adapter: needs_prev_layer_query_rows)")
        if self.evidence in ("val", "mix") and ctx.extra.get("prev_layer_values") is None:
            raise RuntimeError("frame -e val needs layer K-1's value states (adapter: needs_prev_layer_values)")
        if self.ptr_heads and not self._ptr_heads:
            raise RuntimeError("frame -ph needs the pointer heads (adapter: query_row_layers)")
        if self.evidence == "head" and (ctx.extra.get("layer_query_rows") is None or not self._heads):
            raise RuntimeError("frame -eh needs the heads' query rows (adapter: query_row_layers / layer_query_rows)")

    # ------------------------------------------------------------------------------------------------ scoring
    def _value_scores(self, ctx: CompressionContext):
        """IVC-Prune's foreground score per image (ivcprune.ivcp_select, without its IVC tokens) -> (N_cur,) float32;
        the seeds of every image are kept in self._seeds[img] (offsets into the image span)."""
        import math
        import torch
        from torch import nn
        vis = ctx.extra["seq_vis_pos"]
        q = int(ctx.extra["seq_query_pos"])
        v = ctx.extra["prev_layer_values"][:, :, :q + 1]
        is_vis = torch.zeros(q + 1, dtype=torch.bool, device=vis.device)
        is_vis[vis[vis <= q]] = True
        out = torch.zeros(len(vis), dtype=torch.float32, device=vis.device)
        self._seeds = {}
        for img, (s, e) in enumerate(ctx.image_spans or [(0, len(vis))]):
            start, n = int(vis[s]), e - s
            assert int(vis[e - 1]) == start + n - 1, "frame -e val expects a contiguous image span"
            if self.query == "last":
                queries = torch.as_tensor([q], device=vis.device)
            else:
                after = torch.arange(start + n + 2, q + 1, device=vis.device)
                queries = after[~is_vis[after]]
                if queries.numel() == 0:
                    queries = torch.as_tensor([q], device=vis.device)

            def avg_sim(idx):                       # ivcp_select's calculate_avg_similarity_for_subset_einsum
                t = v[:, :, start:start + n, :].transpose(2, 3)
                sim = torch.einsum("bhqd,bhdk->bhqk", v[:, :, idx, :], t) / math.sqrt(v.shape[-1])
                w = nn.functional.softmax(sim, dim=-1, dtype=torch.float32).to(v.dtype)
                return torch.mean(w, dim=(0, 1))
            t2i = avg_sim(queries)
            seeds = torch.mean(t2i, dim=0).topk(max(1, round(n * self.seed_frac))).indices
            score = torch.mean(torch.cat((t2i, avg_sim(seeds + start)), dim=0), dim=0)
            out[s:e] = score.float()
            self._seeds[img] = seeds.tolist()
        return out

    def query_rows(self, ctx: CompressionContext, s: int, e: int) -> List[int]:
        """Sequence positions of the query rows for the image span [s, e) of the current visual tokens."""
        import torch
        vis = ctx.extra["seq_vis_pos"]
        q = int(ctx.extra["seq_query_pos"])
        if self.query in ("last", "ptr"):
            return [q]
        if self.query == "pre" or self.ptr_weight is not None:     # instruction rows, without the forced prefix
            q -= int(ctx.extra.get("answer_prefix_len", 0))
        is_vis = torch.zeros(q + 1, dtype=torch.bool, device=vis.device)
        is_vis[vis[vis <= q]] = True
        after = torch.arange(int(vis[e - 1]) + 2, q + 1, device=vis.device)   # instruction after this image
        return after[~is_vis[after]].tolist() or [q]

    def _scores(self, ctx: CompressionContext):
        """(N_cur,) float32 query -> visual attention of layer K-1, heads (and query rows) averaged, per image with
        that image's own query rows ('val': IVC-Prune's foreground score, _value_scores; 'head': head_scores; 'mix':
        the mean of the attention's and the foreground score's rank percentiles within each image, no seeds first)."""
        import torch
        if self.evidence == "val":
            return self._value_scores(ctx)
        if self.evidence == "mix":
            val = self._value_scores(ctx)
            self._seeds = {}
            att = self._attention_scores(ctx)
            out = torch.zeros_like(att)
            for (s, e) in ctx.image_spans or [(0, len(att))]:
                out[s:e] = (rank_pct(att[s:e]) + rank_pct(val[s:e])) / 2
            return out
        return self._attention_scores(ctx)

    def _attention_scores(self, ctx: CompressionContext):
        import torch
        vis = ctx.extra["seq_vis_pos"]
        rows_fn = ctx.extra["prev_layer_query_rows"]
        out = torch.zeros(len(vis), dtype=torch.float32, device=vis.device)
        for (s, e) in ctx.image_spans or [(0, len(vis))]:
            rows = self.query_rows(ctx, s, e)
            if self.evidence == "head":
                out[s:e] = head_scores(ctx.extra["layer_query_rows"], self._heads, rows, vis[s:e])
            elif self.ptr_weight is not None:                   # -qm / -qd / -qx<w>: pointer row(s) + instruction rows
                q = int(ctx.extra["seq_query_pos"])
                a = rows_fn(rows)[0].float().mean(0).mean(0)[vis[s:e]]
                ptrs = [q - int(ctx.extra.get("probe_len", 0)), q] if self.query[0] == "x" else [q]
                if self._ptr_heads:                             # -ph: the best pointer heads only
                    one = lambda r: head_attention(rows_fn([r]), vis[s:e])[self._ptr_heads].mean(0)   # noqa: E731
                else:
                    one = lambda r: rows_fn([r])[0].float().mean(0).mean(0)[vis[s:e]]               # noqa: E731
                b = sum(x / x.sum().clamp_min(1e-12) for x in (one(r) for r in ptrs)) / len(ptrs)
                out[s:e] = (self.ptr_weight * b / b.sum().clamp_min(1e-12)
                            + (1 - self.ptr_weight) * a / a.sum().clamp_min(1e-12))
            else:
                a = rows_fn(rows)                               # (B, H, R, L)
                out[s:e] = a[0].float().mean(0).mean(0)[vis[s:e]]
        return out

    def _smoothed(self, sc, views):
        import torch
        import torch.nn.functional as F
        if self.smooth <= 0:
            return sc
        out = sc.clone()
        for (off, h, w) in views:
            x = sc[off:off + h * w].view(1, 1, h, w)
            pooled = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False).view(-1)
            out[off:off + h * w] = sc[off:off + h * w] + self.smooth * pooled
        return out

    # ------------------------------------------------------------------------------------------------ selection
    def select_one(self, sc, grid, tiles, seeds=(), gt=None, ivc=None) -> List[int]:
        """Offsets (into one image span) to keep, given that span's scores sc (n,); seeds (offsets) are taken first
        among the evidence ('val', IVC-Prune's priority); gt = the GT token box (r1, r2, c1, c2) for the -o probes."""
        import torch
        n = int(sc.numel())
        B = self.n_keep(n)
        kind = self.frame if self.frame != "auto" else ("lat" if tiles is not None else "row0")
        if kind == "ivc":                              # -fivc: IVC-Prune's coordinate tokens, the row-0 cap
            if tiles is not None or int(grid[0]) != 1 or ivc is None:
                raise ValueError("frame -fivc needs a single token grid and ctx.extra ivc_cos / ivc_sin")
            order = ivc_order(ivc[0], ivc[1], max(1, int(math.ceil(self.cap * int(grid[2])))))
        else:
            order = frame_order(grid, kind, self.cap, tiles)
        n_f = min(int(round(self.ref * B)), len(order), max(0, B - 1)) if order else 0
        frame = order[:n_f]
        views = views_of(n, grid)
        s = self._smoothed(sc, views)
        if frame:
            s = s.clone()
            s[torch.as_tensor(frame, device=s.device)] = -float("inf")
        fset = set(frame)
        self._last_frame = fset
        first = [int(i) for i in seeds if int(i) not in fset][:max(0, B - n_f)]
        if first:
            s = s.clone()
            s[torch.as_tensor(first, device=s.device)] = -float("inf")
        k = B - n_f - len(first)
        pick = []
        box_mode = self.oracle or (self.prior_mode if self.prior_margin is not None else None)
        if box_mode in ("l", "g", "q") and gt is not None and k > 0:
            box = box_lattice(*gt, int(grid[2])) if isinstance(gt, tuple) else list(gt)   # tiled: offsets
            box = [i for i in box if torch.isfinite(s[i])]
            if box_mode in ("g", "q"):
                box = sorted(box, key=lambda i: -float(s[i]))
            pick = box[:k] if box_mode != "q" else box[:int(round(self.prior_quota * k))]
            if pick:
                s = s.clone()
                s[torch.as_tensor(pick, device=s.device)] = -float("inf")
            k -= len(pick)
        evid = (self._spread_top(s, views, k) if self.expand > 1 else s.topk(k).indices.tolist()) if k > 0 else []
        keep = sorted(fset | set(first) | set(pick) | set(int(i) for i in evid))
        if box_mode in ("e", "q") and isinstance(gt, tuple):
            keep = self._complete_edges(keep, gt, int(grid[2]), self._smoothed(sc, views), fset)
        if box_mode in ("s", "r") and isinstance(gt, tuple):
            keep = self._move_into_box(keep, gt, int(grid[2]), fset, box_mode)
        assert len(keep) == B, (len(keep), B)
        return keep

    @staticmethod
    def _complete_edges(keep, gt, w, s, protected) -> List[int]:
        """-oe: one token on every GT-box edge the kept GT tokens do not reach (at their centroid's row / column),
        each swapped for the lowest-scored kept token outside the protected set (frame) and the GT box, then for the
        lowest-scored kept GT token that is not on one of the box's edge lines."""
        r1, r2, c1, c2 = gt
        kept = set(keep)
        inside = lambda i: r1 <= i // w <= r2 and c1 <= i % w <= c2          # noqa: E731
        kg = [(i // w, i % w) for i in keep if inside(i)]
        cr = int(round(sum(r for r, _ in kg) / len(kg))) if kg else (r1 + r2) // 2
        cc = int(round(sum(c for _, c in kg) / len(kg))) if kg else (c1 + c2) // 2
        add = []
        for hit, tok in ((any(r == r1 for r, _ in kg), r1 * w + cc), (any(r == r2 for r, _ in kg), r2 * w + cc),
                         (any(c == c1 for _, c in kg), cr * w + c1), (any(c == c2 for _, c in kg), cr * w + c2)):
            if not hit and tok not in kept and tok not in add:
                add.append(tok)
        edge_line = lambda i: i // w in (r1, r2) or i % w in (c1, c2)          # noqa: E731
        out_box = sorted((i for i in keep if i not in protected and not inside(i)), key=lambda i: float(s[i]))
        interior = sorted((i for i in keep if i not in protected and inside(i) and not edge_line(i)),
                          key=lambda i: float(s[i]))
        drop = (out_box + interior)[:len(add)]
        add = add[:len(drop)]                             # no swap without a kept token to give up
        return sorted((kept - set(drop)) | set(add))

    @staticmethod
    def _move_into_box(keep, gt, w, protected, mode) -> List[int]:
        """-os / -or: the m kept non-frame tokens inside the GT box are replaced by the box's first m lattice tokens
        (-os) or m random box tokens (-or, seeded by the box), never a protected (frame) token; the rest stays."""
        import random
        r1, r2, c1, c2 = gt
        inside = lambda i: r1 <= i // w <= r2 and c1 <= i % w <= c2          # noqa: E731
        mine = [i for i in keep if inside(i) and i not in protected]
        if not mine:
            return keep
        box = [i for i in box_lattice(r1, r2, c1, c2, w) if i not in protected]
        if mode == "r":
            random.Random(((r1 * 1009 + r2) * 1009 + c1) * 1009 + c2).shuffle(box)
        return sorted((set(keep) - set(mine)) | set(box[:len(mine)]))

    def _spread_top(self, s, views, k: int) -> List[int]:
        """-x: k tokens spread over the evidence REGION instead of its k highest scores.  Region = the top
        ceil(expand * k) tokens by s (-inf = frame / seeds excluded); inside it, tokens on a coarser lattice of their
        view's grid first (level = min(tz(row), tz(col)), the spread_2d levels), each level by score -- a uniform
        skeleton over the region, then the densest scores.  Keeps the target's extent when the target is larger than
        the budget (analysis/frame_extent.py: accuracy rises with the kept GT tokens' extent)."""
        import torch
        n_ok = int(torch.isfinite(s).sum())
        m = min(n_ok, max(k, int(math.ceil(self.expand * k))))
        cand = s.topk(m).indices.tolist()
        level = {}
        for (off, h, w) in views:
            cap = max(1, int(math.ceil(math.log2(max(h, w, 2)))))
            for i in cand:
                if off <= i < off + h * w:
                    r, c = divmod(i - off, w)
                    level[i] = min(_tz(r, cap), _tz(c, cap))
        rank = {i: j for j, i in enumerate(cand)}                     # cand is in score order
        return sorted(cand, key=lambda i: (-level[i], rank[i]))[:k]

    def select_stage(self, ctx: CompressionContext, stage_idx: int) -> List[int]:
        sc = self._scores(ctx)
        tiles = ctx.extra.get("tile_layouts")
        keep: List[int] = []
        frames: List[int] = []
        for img, (s, e) in enumerate(ctx.image_spans or [(0, ctx.n_visual)]):
            gt = None
            if self.oracle is not None or self.prior_margin is not None:
                t, h, w = (int(x) for x in ctx.grids[img])
                if t != 1 or (tiles is not None and tiles[img] is not None):
                    if (self.oracle or self.prior_mode) not in ("g", "q"):         # -os / -or: grids only
                        raise RuntimeError("frame: only -og / -bq<p> take tiled images (the other box options need a grid)")
                    s_ = ctx.sample
                    boxes = gt_boxes(ctx, img) if self.oracle is not None else self._prior_boxes(ctx, img)
                    gt = (tiled_box_offsets(boxes, s_.widths[img], s_.heights[img], tiles[img], h,
                                            0 if self.oracle is not None else self.prior_margin) or None) if boxes else None
                else:
                    gt = gt_box_cells(ctx, img, h, w) if self.oracle is not None else self._prior_cells(ctx, img, h, w)
            ivc = None
            if self.frame == "ivc":
                import numpy as np
                cos, sin = ctx.extra.get("ivc_cos"), ctx.extra.get("ivc_sin")
                ivc = None if cos is None or sin is None else (np.asarray(cos)[s:e], np.asarray(sin)[s:e])
            k = self.select_one(sc[s:e], ctx.grids[img], tiles[img] if tiles is not None else None,
                                self._seeds.get(img, ()) if self.evidence == "val" else (), gt=gt, ivc=ivc)
            keep += [s + i for i in k]
            frames += [s + i for i in self._last_frame]
        if self.merge is not None:
            self._merge_update(ctx, sorted(keep), set(frames))
        return sorted(keep)

    def _merge_update(self, ctx: CompressionContext, keep: List[int], frames: set) -> None:
        """-mg: ctx.extra["visual_update"] = ([kept visual index], (m, D) merged layer-K inputs) for the kept
        non-frame tokens that received >= 1 dropped token of their image (cosine > self.merge, argmax receiver)."""
        import torch
        import torch.nn.functional as F
        if not ctx.extra.get("visual_update_supported"):
            raise RuntimeError("frame -mg needs an adapter that applies ctx.extra['visual_update'] (Qwen layer pruning)")
        V = ctx.visual.float()
        kept = set(keep)
        idx, vecs = [], []
        for (s, e) in ctx.image_spans or [(0, ctx.n_visual)]:
            R = [i for i in keep if s <= i < e and i not in frames]
            Dn = [i for i in range(s, e) if i not in kept]
            if not R or not Dn:
                continue
            vr = V[torch.as_tensor(R, device=V.device)]
            vd = V[torch.as_tensor(Dn, device=V.device)]
            best, arg = (F.normalize(vd, dim=-1) @ F.normalize(vr, dim=-1).T).max(1)
            ok = best > self.merge
            if not bool(ok.any()):
                continue
            acc, cnt = vr.clone(), torch.ones(len(R), device=V.device)
            acc.index_add_(0, arg[ok], vd[ok])
            cnt.index_add_(0, arg[ok], torch.ones(int(ok.sum()), device=V.device))
            m = acc / cnt[:, None]
            m = m * (vr.norm(dim=-1, keepdim=True) / m.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            ch = torch.nonzero(cnt > 1).squeeze(-1)
            idx += [R[j] for j in ch.tolist()]
            vecs.append(m[ch])
        if idx:
            ctx.extra["visual_update"] = (idx, torch.cat(vecs).to(ctx.visual.dtype))

    def _prior_cells(self, ctx: CompressionContext, img: int, h: int, w: int) -> Optional[tuple]:
        """-b: token cells of the first pass's predicted boxes on image img, widened by prior_margin."""
        s = ctx.sample
        mine = self._prior_boxes(ctx, img)
        return box_cells_of(mine, s.widths[img], s.heights[img], h, w, self.prior_margin) if s is not None else None

    def _prior_boxes(self, ctx: CompressionContext, img: int) -> list:
        """-b: the first pass's predicted boxes on image img (pixels; $GRIP_FRAME_PRIOR/retain<r>.jsonl)."""
        import os
        if self._prior is None:
            root = os.environ.get("GRIP_FRAME_PRIOR")
            if not root:
                raise RuntimeError("frame -b needs GRIP_FRAME_PRIOR=<preds root>/<model>/<first-pass tag>")
            path = Path(root) / f"retain{self.ratio:g}.jsonl"
            self._prior = {}
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                                  # a torn last line of a running first pass
                self._prior[r["bench_id"]] = (r.get("boxes") or [], r.get("box_image_idx") or [])
        boxes, idx = self._prior.get(getattr(ctx.sample, "bench_id", None), ([], []))
        return [b for j, b in enumerate(boxes) if (idx[j] if j < len(idx) else 0) == img]

    def select(self, ctx: CompressionContext) -> List[int]:
        return self.select_stage(ctx, 0)

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        raise RuntimeError("FRAME selects in select_stage()")
