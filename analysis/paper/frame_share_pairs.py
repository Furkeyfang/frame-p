"""Read-only: paired difference of tune rho cells to rho = 0 (bootstrap CI from analysis.frame_summary.paired)."""
import os
import sys
from pathlib import Path
from analysis.frame_summary import correct_by_cell, paired
from eval.schema import load_samples
E = Path(os.environ.get("GRIP_ROOT", "."))
s = {x.bench_id: x for x in load_samples(str(E / "data/v2_tune.jsonl"))}
for M in sys.argv[1:]:
    c = correct_by_cell(E / "preds/frame_tune", M, s, lambda t: t.startswith("frame-r") and t.endswith("-qd75_kpid"))
    def cell(tag, r):
        ks = [k for k in c if k[0] == tag and abs(float(k[1]) - r) < 1e-3]
        return c[ks[0]]
    for tag in ("frame-r10-qd75_kpid", "frame-r15-qd75_kpid", "frame-r20-qd75_kpid", "frame-r25-qd75_kpid", "frame-r30-qd75_kpid"):
        out = []
        for name, r in (("1/9", 1 / 9), ("1/18", 1 / 18)):
            p = paired(cell(tag, r), cell("frame-r0-qd75_kpid", r))
            out.append("%s %+.2f [%+.2f, %+.2f] n=%d" % (name, 100 * p["d"], 100 * p["lo"], 100 * p["hi"], p["n"]))
        a = cell(tag, 1 / 9); b = cell(tag, 1 / 18); a0 = cell("frame-r0-qd75_kpid", 1 / 9); b0 = cell("frame-r0-qd75_kpid", 1 / 18)
        ids = sorted(set(a) & set(b) & set(a0) & set(b0))
        pm = paired({i: (a[i] + b[i]) / 2 for i in ids}, {i: (a0[i] + b0[i]) / 2 for i in ids})
        out.append("mean %+.2f [%+.2f, %+.2f]" % (100 * pm["d"], 100 * pm["lo"], 100 * pm["hi"]))
        print(M, tag, " | ".join(out))
