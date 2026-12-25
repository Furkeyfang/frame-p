"""E0 follow-up sets: only_gall_{ivcgw,divgw}_nor0 = the same lines with the add op's exclude = the whole row 0.

Same keep (GT box + rndgw's fill), same n = k; the k extras are chosen online as before but never in row 0, so the
cells separate "IVC / diverse tokens" from "the row-0 tokens they happen to contain".  python3 mk_nor0.py <sets dir>
"""
import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
for src in ("only_gall_ivcgw", "only_gall_divgw"):
    dst = f"{src}_nor0"
    out, n = [], 0
    for line in (S / f"{src}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "_meta" in d:
            d["_meta"].update(set=dst, derived_from=src,
                              note="add.exclude = row 0 (0..gw-1); otherwise identical to the source line")
        else:
            d["add"] = dict(d["add"], exclude=list(range(int(d["gw"]))))
            n += 1
        out.append(json.dumps(d))
    p = S / f"{dst}.jsonl"
    if p.exists():
        raise SystemExit(f"{p} exists")
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{dst}: {n} lines")
