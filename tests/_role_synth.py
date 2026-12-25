"""Synthetic official + role-intervention prediction trees for tests/test_intervention_summary.py and
tests/test_failure_attribution.py (6x6 token grid, 20-px cells, 30 single-box samples)."""
import json

import numpy as np

from analysis.token_roles import ROLES, role_map
from eval.schema import Sample

GH = GW = 6
CELL = 20
N = GH * GW
MODEL = "qwen2.5-vl-7b"
NS = 30
R29, R19 = 2 / 9, 1 / 9
DIS = [80.0, 80.0, 120.0, 120.0]


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def shift(box, dy_cells):
    return [box[0], box[1] + dy_cells * CELL, box[2], box[3] + dy_cells * CELL]


def pred(bid, tag, r, boxes, kept=None, kpid=False, blank=None):
    p = {"bench_id": bid, "model": MODEL, "method": tag, "retain": r, "keep_position_ids": kpid, "raw_text": "",
         "boxes": boxes, "format_ok": bool(boxes), "n_visual_tokens_full": N, "visual_grids": [[1, GH, GW]],
         "error": None}
    if kept is not None:
        p["kept_indices"] = sorted(int(k) for k in kept)
        p["n_visual_tokens_kept"] = len(kept)
    if blank is not None:
        p["blank_indices"] = sorted(int(k) for k in blank)
    return p


def base_right(i):
    return i % 10 != 9


# official cells: tag -> (keep_position_ids, {ratio: wrong(i)}, shift direction of a wrong box in cells)
OFFICIAL = {
    "divprune_kpid": (True, {R29: lambda i: i % 3 == 0, R19: lambda i: i % 2 == 0}, +2),
    "divprune": (False, {R29: lambda i: i % 4 == 0, R19: lambda i: i % 3 == 0}, -2),
    "fastv_kpid": (True, {R29: lambda i: i % 5 == 0, R19: lambda i: i % 2 == 1}, +2),
}
# role cells: tag -> (ratio, keep_position_ids, right(i), samples(i) -> bool)
LORO_G = lambda i: i % 3 != 0          # given-loro_gall_kpid right
CTRL_G = lambda i: i % 5 != 0          # given-ctrl_gall_kpid right
REPB = lambda i: i % 6 == 0            # given-rep_base_divprune_1_9_kpid right
ADDG = lambda i: i % 4 == 0            # given-rep_addg_divprune_1_9_kpid right


def build(tmp_path):
    rng = np.random.default_rng(0)
    samples, gts, dis = [], {}, {}
    for i in range(NS):
        h, w = (int(v) for v in rng.integers(1, 5, 2))
        r1, c1 = int(rng.integers(0, GH - h + 1)), int(rng.integers(0, GW - w + 1))
        gt = [float(c1 * CELL), float(r1 * CELL), float((c1 + w) * CELL), float((r1 + h) * CELL)]
        if i == 3:
            gt = [20.0, 20.0, 60.0, 60.0]                      # rows 1-2, cols 1-2
        if i == 5:
            gt = [0.0, 0.0, 40.0, 40.0]                        # rows 0-1, cols 0-1 (tokens 0, 1, 6, 7)
        if i == 6:
            gt = [40.0, 60.0, 80.0, 100.0]                     # rows 3-4, cols 2-3
        d = [list(DIS)] if i % 4 == 3 and (gt[2] <= 80 or gt[3] <= 80) else []
        b = f"s{i:02d}"
        gts[b], dis[b] = gt, d
        samples.append(Sample(bench_id=b, dataset="syn", image_paths=[f"img{i}.jpg"], prompt="the thing",
                              answers=[gt], answer_image_idx=[0], widths=[GW * CELL], heights=[GH * CELL],
                              size_bin="small", bbox_ratio=(gt[2] - gt[0]) * (gt[3] - gt[1]) / (N * CELL ** 2),
                              n_distractor=len(d), distractor_boxes=d).to_json())
    split = tmp_path / "split.jsonl"
    _write(split, samples)
    S = {s["bench_id"]: Sample.from_json(s) for s in samples}
    G = {b: np.flatnonzero(np.isin(role_map(S[b], GH, GW).reshape(-1), [ROLES["g_edge"], ROLES["g_core"]]))
         for b in S}
    ids = sorted(S)
    root = tmp_path / "preds"
    _write(root / MODEL / "none" / "retain1.jsonl",
           [pred(b, "none", 1.0, [gts[b]] if base_right(int(b[1:])) else [[0.0, 0.0, 5.0, 5.0]]) for b in ids])
    kept_off = {}
    for tag, (kpid, rules, dy) in OFFICIAL.items():
        for r, wrong in rules.items():
            rows = []
            for b in ids:
                i = int(b[1:])
                kept = rng.choice(N, max(1, round(N * r)), replace=False)
                box = [shift(gts[b], dy)] if wrong(i) else [gts[b]]
                if tag == "divprune_kpid" and abs(r - R29) < 1e-9 and i == 3:       # distractor capture
                    kept = sorted(set(G[b].tolist()) | {0, 5, 30, 35})
                    box = [list(DIS)]
                if tag == "divprune" and abs(r - R19) < 1e-9 and i == 6:            # reindex shift: rows 0-2 dead
                    kept = [20, 21, 26, 27]
                if tag == "fastv_kpid" and abs(r - R19) < 1e-9 and i == 5:          # evidence lost: no GT token
                    kept = [24, 33, 34, 35]                    # kept_frac 4/36; box row 4, cols 0-4 holds token 24
                    box = [[0.0, 80.0, 100.0, 100.0]]          # on_kept 1/5 = 0.2
                kept_off[(tag, r, b)] = [int(k) for k in kept]
                rows.append(pred(b, tag, r, box, kept, kpid))
            _write(root / MODEL / tag / f"retain{r:g}.jsonl", rows)

    roles = tmp_path / "preds_roles"
    sets = tmp_path / "sets"
    set_rows = {}

    def emit(tag, r, kpid, right, members, kept_fn, blank_fn=None, dy=+2):
        rows = []
        for b in ids:
            i = int(b[1:])
            if not members(i):
                continue
            box = [gts[b]] if right(i) else [shift(gts[b], dy)]
            rows.append(pred(b, tag, r, box, kept_fn(b), kpid, blank_fn(b) if blank_fn else None))
        _write(roles / MODEL / tag / f"retain{r:g}.jsonl", rows)

    allb = lambda i: True
    not_g = lambda b: sorted(set(range(N)) - set(G[b].tolist()))

    def ctrl_keep(b):
        g = set(G[b].tolist())
        pool = np.array([k for k in range(N) if k not in g])
        drop = set(int(k) for k in np.random.default_rng(int(b[1:])).choice(pool, len(g), replace=False))
        return sorted(set(range(N)) - drop)

    broken19 = lambda i: base_right(i) and OFFICIAL["divprune_kpid"][1][R19](i)
    off19 = lambda b: kept_off[("divprune_kpid", R19, b)]
    addg_keep = lambda b: sorted(set(off19(b)) | set(G[b].tolist()))
    emit("given-loro_gall_kpid", 1.0, True, LORO_G, allb, not_g)
    emit("given-loro_gall", 1.0, False, lambda i: i % 2 != 0, allb, not_g)
    emit("given-ctrl_gall_kpid", 1.0, True, CTRL_G, lambda i: i != 29, ctrl_keep)
    emit("given-ctrl_gall", 1.0, False, lambda i: i % 7 != 0, allb, ctrl_keep)
    emit("given-blank_gall_kpid", 1.0, True, lambda i: i % 9 != 0, allb, lambda b: list(range(N)),
         blank_fn=lambda b: G[b].tolist())
    emit("given-rep_base_divprune_1_9_kpid", R19, True, REPB, broken19, off19)
    emit("given-rep_addg_divprune_1_9_kpid", R19, True, ADDG, broken19, addg_keep)
    emit("given-set_divprune9_kpid", R19, True, lambda i: i % 2 != 0, allb, off19)
    emit("late2-given-set_divprune9_kpid", R19, True, lambda i: i % 2 != 0 or i % 8 == 0, allb, off19)

    def write_set(name, family, ratio, policy, members, keep_fn, **extra_fn):
        rows = []
        for b in ids:
            if members(int(b[1:])):
                d = {"bench_id": b, "keep": [int(k) for k in keep_fn(b)], "n_full": N, "nominal_ratio": ratio}
                d.update({k: f(b) for k, f in extra_fn.items()})
                rows.append(d)
        meta = {"set": name, "family": family, "nominal_ratio": ratio, "policy_hint": policy, "n": len(rows), "seed": 0}
        _write(sets / f"{name}.jsonl", [{"_meta": meta}] + rows)

    write_set("loro_gall", "loro", 1.0, "both", allb, not_g, n_deleted=lambda b: len(G[b]))
    write_set("ctrl_gall", "ctrl", 1.0, "both", allb, ctrl_keep, ctrl_short=lambda b: 0)
    write_set("blank_gall", "blank", 1.0, "both", allb, lambda b: list(range(N)), blank=lambda b: G[b].tolist())
    write_set("rep_base_divprune_1_9", "repair", R19, "gather", broken19, off19)
    write_set("rep_addg_divprune_1_9", "repair", R19, "gather", broken19, addg_keep,
              n_added=lambda b: len(set(G[b].tolist()) - set(off19(b))), n_removed=lambda b: 0)
    write_set("set_divprune9", "transplant", R19, "both", allb, off19)
    return dict(split=split, preds=root, roles=roles, sets=sets, ids=ids)
