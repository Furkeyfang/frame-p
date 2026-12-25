"""Given keep-sets: every sample's surviving visual tokens are read from a file (intervention experiments P2-P4).

Spec "given-<setname>" (set names use underscores only, no ':' -- chain_slurm3 splits plan specs at the first ':').
The set file is <sets_dir>/<setname>.jsonl, sets_dir = $GRIP_SETS, else $GRIP_ROOT/sets, else $E/sets, else ./sets.  Lines:

    {"_meta": {...}}                                                   (optional header, ignored here)
    {"bench_id": ..., "keep": [sorted flat indices into the N visual tokens], "n_full": N,
     "blank": [optional indices whose LLM-input embeddings are replaced by the image's mean visual embedding]}

Files are written by scripts/make_role_sets.py.  The ratio run.py passes only names the output file (retain<r>):
n_keep never truncates the given set, and the set is applied even at ratio 1 (`always_apply`).  run.py restricts a
given-* run to the samples the set covers (`bench_ids`); a sample that is missing anyway raises.

Optional mechanism fields (P9 / E0-E3; single-image samples only; every index is a flat visual-token index 0..N-1 of
that image in raster order, like "keep"; a line without them behaves exactly as before):
    "add": {"rule": "div" | "ivc", "n": n >= 0, "exclude": [...]}  after "keep", n more tokens are chosen among
        C = {0..N-1} - keep - exclude.  div: vispruner_select(vit_attn_received[C], vit_features[C], n,
        important_ratio=0) (VisPruner's diverse tokens; the set then requests the ViT attention and the projector
        input).  ivc: C ranked at IVC-Prune's own score precision by the mean cos and by the mean sin of the M-RoPE
        rotation: score = the bf16-rounded per-token mean (ctx.extra ivc_cos / ivc_sin, the float32 mean of the
        adapter's bf16 cos / sin, cast torch.tensor(mean, float32).to(torch.bfloat16), round to nearest even, as
        ivcp_select's bf16 mean; many ties), descending, ties by the lower index (stable) -- the rankings of
        analysis/row_profile.ivc_sets(..., precision='official'); the best not-yet-taken candidate of the cos ranking,
        then of the sin ranking, alternately, until n are taken (see ivc_alternating: a count-controlled stand-in for
        IVC-Prune's union of two top-n sets).  n >= |C| takes all of C.  Final keep = sorted(keep U added).
    "pos_src": [[i, j], ...]   kept token i takes the ORIGINAL M-RoPE (t, h, w) ids of token j (gather only).
    "pos_off": [[i, dt, dh, dw], ...]  (11-07, anchor-shift experiment M1) kept token i keeps its own ids plus the
        offset (dt, dh, dw) on the three M-RoPE axes, applied after pos_src; any integers (off the grid and negative
        allowed), gather only.  Unlike pos_src it moves a token to positions no image token has.
    "copy_src": [[i, j], ...]  kept token i's LLM-input embedding := the original one of token j (before blank /
        override); i not blanked.
    "order": [...]  a permutation of keep (not with "add"): the kept tokens appear inside the image span in this order,
        each with its own embedding and its own original ids (M8b on a pruned set; gather only).
    "block": [{"keys": [...], "queries": "image" | "text" | "all", "layers": [lo, hi]}, ...]  in decoder layers
        lo <= l < hi the attention of the query class to the keys (a subset of the final keep) is masked at prefill
        and at every decode step; "image" = kept visual tokens not in keys, "text" = every non-visual position
        including the generated tokens, "all" = both.  Position ids are unchanged.
    "seq_off": [[rel, dt, dh, dw], ...]  (11-14, origin attribution probe E2) the NON-visual token at sequence offset rel
        from the image's first token (rel < 0; -1 = the token right before the image, i.e. <|vision_start|> /
        <|begin_of_image|>) keeps its own M-RoPE ids plus (dt, dh, dw); the adapter checks that the token is not a
        visual token and reports its token id (given_ops "seq_off_token_ids").  Gather only.
    "feat_src": {"pad": [top, bottom], "pairs": [[i, j], ...]}  (11-14, E2 feature shift) the image is encoded a
        second time with `top` / `bottom` blank merge-rows added (blank = the image processor's mean colour, i.e. a zero
        input after normalisation; the resized image itself is unchanged); kept token i's LLM-input embedding (and its
        DeepStack features on Qwen3-VL) := token j of that second encoding, j a flat raster index into its
        (gh + top + bottom) x gw grid.  Position ids are unchanged.  Pad [0, 0] with j = i reproduces the original
        embeddings (the identity check of tests / smoke).
In pos_src / copy_src / pos_off / feat_src each i is kept and appears at most once; j is any token.  The adapter applies pos_src,
pos_off, copy_src, order and block and declares that in ctx.extra["given_ops_supported"]; a line using an op the adapter (or the call
path) does not declare is refused.  It also checks hi <= n_layers and the attention implementation.

"late<k>-given-<set>" (eval/methods/late.py) drops the same tokens at LLM layer k instead of before the LLM.
Blanking and the mechanism fields are encoder-stage only: the LLM input is fixed before layer k's selection runs, so
LateDrop refuses sets with a non-empty "blank" and sets whose lines carry any mechanism field.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .base import Compressor, CompressionContext

_CACHE: Dict[Tuple[str, float], Dict[str, dict]] = {}

EXT_FIELDS = ("add", "pos_src", "copy_src", "order", "block", "pos_off", "seq_off", "feat_src")   # P9, M1, E2
ADAPTER_OPS = ("pos_src", "copy_src", "order", "block", "pos_off", "seq_off", "feat_src")   # applied by the adapter
QUERY_CLASSES = ("image", "text", "all")
ADD_RULES = ("div", "ivc")


def sets_dir() -> Path:
    if os.environ.get("GRIP_SETS"):
        return Path(os.environ["GRIP_SETS"])
    for var in ("GRIP_ROOT", "E"):
        if os.environ.get(var):
            return Path(os.environ[var]) / "sets"
    return Path("sets")


def load_set(path: Path) -> Dict[str, dict]:
    key = (str(path), path.stat().st_mtime)
    if key not in _CACHE:
        rows: Dict[str, dict] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if "_meta" in d:
                    continue
                rows[d["bench_id"]] = d
        _CACHE[key] = rows
    return _CACHE[key]


def ivc_score(mean) -> np.ndarray:
    """IVC-Prune's score precision: the per-token mean cos (or sin) as float32, rounded to bfloat16 --
    torch.tensor(mean, float32).to(torch.bfloat16), round to nearest even (the official ivcp_select takes the mean of
    the bf16 rotary output as a bf16 tensor) -- returned as float64 (exact).  (N,) -> (N,); many tokens tie."""
    import torch
    t = torch.tensor(np.asarray(mean, dtype=np.float32), dtype=torch.float32).reshape(-1)
    return t.to(torch.bfloat16).to(torch.float64).numpy()


def ivc_rank(mean, candidates: Sequence[int]) -> List[int]:
    """The candidates ranked by ivc_score(mean), descending, ties by the lower index (stable sort over the sorted
    candidates): with all N tokens as candidates, rank[:n] is analysis/row_profile.top_n(ivc_scores(...,
    precision='official'), n) = the official top-n set.  mean: (N,) over every visual token."""
    c = np.asarray(sorted(int(i) for i in candidates), dtype=np.int64)
    if not c.size:
        return []
    return c[np.argsort(-ivc_score(mean)[c], kind="stable")].tolist()


def ivc_alternating(cos, sin, candidates: Sequence[int], n: int) -> List[int]:
    """The "ivc" add rule: the candidates ranked by ivc_rank(cos) and by ivc_rank(sin) (bf16 scores, descending, ties
    by the lower index); take the best not-yet-taken candidate of the cos ranking, then of the sin ranking,
    alternately (cos first), until n are taken (all candidates if n >= len).  After n picks the set holds the top
    ceil(n / 2) of the cos ranking and the top floor(n / 2) of the sin ranking (a ranking's pointer only passes taken
    candidates), plus, when those overlap, the next ones of the rankings.  Count-controlled stand-in for IVC-Prune's
    union of the top-m cos and top-m sin sets (m = round(0.2 * ratio * N), the union of size m..2m): always exactly n
    tokens; for n = 2m it equals the union of the two rankings' top m (over the same candidates) whenever those are
    disjoint.  cos / sin: (N,) per-token means over every visual token (ctx.extra ivc_cos / ivc_sin).  Returns sorted
    indices."""
    c = np.asarray(sorted(int(i) for i in candidates), dtype=np.int64)
    if n <= 0 or not c.size:
        return []
    if n >= c.size:
        return c.tolist()
    rank = [ivc_rank(a, c) for a in (cos, sin)]
    taken, ptr, turn = set(), [0, 0], 0
    while len(taken) < n:
        r = rank[turn]
        while r[ptr[turn]] in taken:
            ptr[turn] += 1
        taken.add(r[ptr[turn]])
        turn = 1 - turn
    return sorted(taken)


def div_add(attn, feats, candidates: Sequence[int], n: int) -> List[int]:
    """The "div" add rule: VisPruner's diverse tokens among the candidates, vispruner_select(attn[C], feats[C], n,
    important_ratio=0.0) mapped back to the indices of attn / feats (all candidates if n >= len).  Sorted."""
    import torch
    from .vispruner import vispruner_select
    c = sorted(int(i) for i in candidates)
    if n <= 0 or not c:
        return []
    if n >= len(c):
        return c
    ct = torch.as_tensor(c, dtype=torch.long, device=attn.device)
    sel = vispruner_select(attn[ct], feats[ct.to(feats.device)], n, important_ratio=0.0)
    return sorted(c[i] for i in sel)


class GivenSet(Compressor):
    stage = "encoder"
    per_image_quota = False          # the stored indices already cover every image of the sample
    always_apply = True              # apply the set even when run.py passes ratio 1 (loro / ctrl / blank sets)

    def __init__(self, ratio: float, setname: str, sets_root=None, **kw):
        super().__init__(ratio, **kw)
        if not setname or ":" in setname or "-" in setname:
            raise ValueError(f"bad set name {setname!r} (underscores only, no ':' or '-')")
        self.setname = setname
        self.name = f"given-{setname}"
        self.path = Path(sets_root) if sets_root else sets_dir()
        self.path = self.path / f"{setname}.jsonl"
        if not self.path.exists():
            raise FileNotFoundError(f"given set file not found: {self.path} (set GRIP_SETS or GRIP_ROOT)")
        self.rows = load_set(self.path)
        self.ext_fields = {k for r in self.rows.values() for k in EXT_FIELDS if k in r}   # LateDrop refuses these
        if any((r.get("add") or {}).get("rule") == "div" for r in self.rows.values()):
            self.needs_vit_attention = True          # the adapter captures the last ViT block / projector input
            self.needs_vit_features = True

    @property
    def bench_ids(self):
        return set(self.rows)

    def row(self, bench_id: str) -> dict:
        r = self.rows.get(bench_id)
        if r is None:
            raise KeyError(f"sample {bench_id!r} is not in given set {self.setname} ({self.path})")
        return r

    def _select_single(self, ctx: CompressionContext, start: int, end: int) -> Sequence[int]:
        r = self.row(ctx.sample.bench_id)
        n = end - start
        if int(r["n_full"]) != n:
            raise ValueError(f"given set {self.setname}, sample {ctx.sample.bench_id}: n_full={r['n_full']} but the "
                             f"adapter has {n} visual tokens")
        keep = sorted(int(i) for i in r["keep"])
        if not keep or keep[0] < 0 or keep[-1] >= n or len(set(keep)) != len(keep):
            raise ValueError(f"given set {self.setname}, sample {ctx.sample.bench_id}: invalid keep indices")
        if r.get("blank"):
            ctx.extra["embed_blank"] = sorted(int(i) + start for i in r["blank"])
        if any(k in r for k in EXT_FIELDS):
            keep = self._apply_ext(ctx, r, keep, start, n)
        return [start + i for i in keep]

    # -- mechanism fields ---------------------------------------------------
    def _err(self, ctx, msg):
        return ValueError(f"given set {self.setname}, sample {ctx.sample.bench_id}: {msg}")

    def _apply_ext(self, ctx: CompressionContext, r: dict, keep: List[int], start: int, n: int) -> List[int]:
        """Validate the mechanism fields of line r, run "add", and hand the adapter ops to ctx.extra as absolute
        visual indices: given_pos_src / given_copy_src [(i, j)], given_order [...] or None, given_block
        [{"keys", "queries", "layers": (lo, hi)}], plus given_added (sorted or None) and given_ops (summary or None)."""
        used = [k for k in ADAPTER_OPS if k in r]
        if len(ctx.image_spans) > 1:
            raise self._err(ctx, f"fields {[k for k in EXT_FIELDS if k in r]} need a single-image sample")
        supported = set(ctx.extra.get("given_ops_supported") or ())
        missing = [k for k in used if k not in supported]
        if missing:
            raise NotImplementedError(f"given set {self.setname}: this adapter / call path does not apply {missing} "
                                      f"(encoder-stage Qwen2.5-VL generation only; 'block' needs generate)")
        if self.pos_policy != "gather":
            bad = [k for k in ("pos_src", "order", "pos_off", "seq_off") if k in r]
            if bad:
                raise self._err(ctx, f"{bad} keep the original position ids: gather only (--kpid on), got "
                                     f"pos_policy={self.pos_policy}")

        def idx(v, what):
            v = int(v)
            if not 0 <= v < n:
                raise self._err(ctx, f"{what} index {v} outside 0..{n - 1}")
            return v

        added = None
        if "add" in r:
            if "order" in r:
                raise self._err(ctx, "'order' cannot be combined with 'add'")
            a = r["add"] or {}
            rule, k_add = a.get("rule"), a.get("n")
            if rule not in ADD_RULES:
                raise self._err(ctx, f"add rule {rule!r} not in {ADD_RULES}")
            if not isinstance(k_add, int) or isinstance(k_add, bool) or k_add < 0:
                raise self._err(ctx, f"add n must be an int >= 0, got {k_add!r}")
            excl = {idx(i, "add exclude") for i in a.get("exclude") or []}
            kset = set(keep)
            cand = [i for i in range(n) if i not in kset and i not in excl]
            if rule == "ivc":
                cos, sin = ctx.extra.get("ivc_cos"), ctx.extra.get("ivc_sin")
                if cos is None or sin is None:
                    raise RuntimeError(f"given set {self.setname}: add rule ivc needs ctx.extra ivc_cos / ivc_sin")
                added = ivc_alternating(np.asarray(cos)[start:start + n], np.asarray(sin)[start:start + n], cand, k_add)
            else:
                at, ft = ctx.extra.get("vit_attn_received"), ctx.extra.get("vit_features")
                if k_add > 0 and cand and (at is None or ft is None):
                    raise RuntimeError(f"given set {self.setname}: add rule div needs the ViT attention received and the "
                                       f"projector input (adapter extras vit_attn_received / vit_features)")
                added = div_add(at[start:start + n], ft[start:start + n], cand, k_add) if k_add > 0 and cand else []
            keep = sorted(kset | set(added))
        kset = set(keep)
        blank = {int(i) for i in r.get("blank") or []}

        def pairs(name):
            out, seen = [], set()
            for p in r.get(name) or []:
                if len(p) != 2:
                    raise self._err(ctx, f"{name} entries are [i, j] pairs, got {p!r}")
                i, j = idx(p[0], name), idx(p[1], name)
                if i not in kset:
                    raise self._err(ctx, f"{name}: token {i} is not kept")
                if i in seen:
                    raise self._err(ctx, f"{name}: token {i} appears more than once")
                if name == "copy_src" and i in blank:
                    raise self._err(ctx, f"copy_src: token {i} is also blanked")
                seen.add(i)
                out.append((start + i, start + j))
            return out

        pos_src, copy_src = pairs("pos_src"), pairs("copy_src")
        pos_off, seen_off = [], set()
        for p in r.get("pos_off") or []:
            if len(p) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in p):
                raise self._err(ctx, f"pos_off entries are [i, dt, dh, dw] integers, got {p!r}")
            i = idx(p[0], "pos_off")
            if i not in kset:
                raise self._err(ctx, f"pos_off: token {i} is not kept")
            if i in seen_off:
                raise self._err(ctx, f"pos_off: token {i} appears more than once")
            seen_off.add(i)
            pos_off.append((start + i, int(p[1]), int(p[2]), int(p[3])))
        seq_off, seen_rel = [], set()
        for p in r.get("seq_off") or []:
            if len(p) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in p):
                raise self._err(ctx, f"seq_off entries are [rel, dt, dh, dw] integers, got {p!r}")
            if p[0] >= 0:
                raise self._err(ctx, f"seq_off: rel must be < 0 (a token before the image), got {p[0]}")
            if p[0] in seen_rel:
                raise self._err(ctx, f"seq_off: rel {p[0]} appears more than once")
            seen_rel.add(p[0])
            seq_off.append((int(p[0]), int(p[1]), int(p[2]), int(p[3])))
        feat = None
        if "feat_src" in r:
            fs = r["feat_src"] or {}
            pad = fs.get("pad")
            if (not isinstance(pad, (list, tuple)) or len(pad) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in pad)):
                raise self._err(ctx, f"feat_src pad must be [top, bottom] integers >= 0, got {pad!r}")
            fpairs, seen_f = [], set()
            for p in fs.get("pairs") or []:
                if len(p) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in p):
                    raise self._err(ctx, f"feat_src pairs are [i, j] integers, got {p!r}")
                i = idx(p[0], "feat_src")
                if i not in kset:
                    raise self._err(ctx, f"feat_src: token {i} is not kept")
                if i in seen_f:
                    raise self._err(ctx, f"feat_src: token {i} appears more than once")
                if p[1] < 0:
                    raise self._err(ctx, f"feat_src: source index {p[1]} < 0")
                seen_f.add(i)
                fpairs.append((start + i, int(p[1])))
            feat = {"pad": (int(pad[0]), int(pad[1])), "pairs": fpairs}
        order = None
        if "order" in r:
            order = [idx(i, "order") for i in r["order"] or []]
            if sorted(order) != keep:
                raise self._err(ctx, "order is not a permutation of keep")
            order = [start + i for i in order]
        blocks = []
        for b in r.get("block") or []:
            q, lay = b.get("queries"), b.get("layers")
            if q not in QUERY_CLASSES:
                raise self._err(ctx, f"block queries {q!r} not in {QUERY_CLASSES}")
            if not isinstance(lay, (list, tuple)) or len(lay) != 2:
                raise self._err(ctx, f"block layers must be [lo, hi], got {lay!r}")
            lo, hi = int(lay[0]), int(lay[1])
            if not 0 <= lo < hi:
                raise self._err(ctx, f"block layers [{lo}, {hi}] need 0 <= lo < hi")
            keys = [idx(i, "block keys") for i in b.get("keys") or []]
            if len(set(keys)) != len(keys):
                raise self._err(ctx, "block keys contain duplicates")
            if not set(keys) <= kset:
                raise self._err(ctx, f"block keys {sorted(set(keys) - kset)} are not kept")
            blocks.append({"keys": sorted(start + i for i in keys), "queries": q, "layers": (lo, hi)})
        ctx.extra.update(given_pos_src=pos_src, given_pos_off=pos_off, given_copy_src=copy_src, given_order=order,
                         given_block=blocks, given_seq_off=seq_off, given_feat_src=feat,
                         given_added=None if added is None else [start + i for i in added])
        ctx.extra["given_ops"] = None if not used else {
            "n_pos_src": len(pos_src), "n_copy_src": len(copy_src), "order": order is not None,
            **({"n_pos_off": len(pos_off)} if pos_off else {}),
            **({"seq_off": [list(s) for s in seq_off]} if seq_off else {}),
            **({"feat_pad": list(feat["pad"]), "n_feat_src": len(feat["pairs"])} if feat else {}),
            "block": [[b["queries"], b["layers"][0], b["layers"][1], len(b["keys"])] for b in blocks]}
        return keep
