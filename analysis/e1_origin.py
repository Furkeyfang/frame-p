"""E1 'origin' check: does the extra upward shift of e1_topposmid / e1_topposlast track the row offset of the ids?

Per sample: s = dy_c(variant) - dy_c(top) (token cells, < 0 = up), offset = mid_r = gh // 2 (posmid) or gh - 1 (poslast).
Origin hypothesis (the earliest tokens' row id is read as the top of the image): s ~ -offset, unless the box hits
the top edge.  'room' = GT box top row (token rows): when room >= offset the box can move up by offset without
clipping.  python -m analysis.e1_origin <experiment root>
"""
import sys

import numpy as np

from analysis.intervention_summary import Ctx
from analysis.token_roles import gt_cells

E = sys.argv[1]
cx = Ctx(f"{E}/preds/v2", f"{E}/preds/v2_roles", f"{E}/data/v2_dev.jsonl", "qwen2.5-vl-7b", sets=f"{E}/sets")
R = 1 / 9
top = cx.outcome("given-only_gall_top_kpid", R)
for name in ("e1_topposmid", "e1_topposlast"):
    O = cx.outcome(f"given-{name}_kpid", R)
    rows = []
    for b, o in O.items():
        if b not in top:
            continue
        gh, gw = cx.grid[b]
        off = gh // 2 if name.endswith("mid") else gh - 1
        room = gt_cells(cx.S[b], gh, gw)[0]
        s = o["dy_c"] - top[b]["dy_c"]
        if np.isfinite(s):
            rows.append((off, room, s, gh))
    a = np.array(rows, dtype=float)
    off, room, s, gh = a.T
    slope, icpt = np.polyfit(off, s, 1)
    r = np.corrcoef(off, s)[0, 1]
    print(f"\n== {name}: n = {len(a)}, mean offset {off.mean():.2f}, mean s {s.mean():+.2f}, "
          f"slope s~offset {slope:+.2f} (icpt {icpt:+.2f}), r = {r:+.2f}")
    nc = room >= off
    print(f"  no-clip (GT top row >= offset): n = {nc.sum()}, mean s {s[nc].mean():+.2f} vs -offset {-off[nc].mean():+.2f}, "
          f"ratio s/(-offset) median {np.median(s[nc] / -off[nc]):.2f}")
    cl = ~nc
    print(f"  clip possible: n = {cl.sum()}, mean s {s[cl].mean():+.2f}, mean -room {-room[cl].mean():+.2f}, "
          f"mean -offset {-off[cl].mean():+.2f}")
    for lo, hi in ((0, 6), (6, 9), (9, 12), (12, 99)):
        m = nc & (off >= lo) & (off < hi)
        if m.sum():
            print(f"  no-clip offset in [{lo},{hi}): n = {m.sum()}, mean s {s[m].mean():+.2f}, mean -offset {-off[m].mean():+.2f}")
