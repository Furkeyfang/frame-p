"""InternVL: share of the kept tokens in the thumbnail (last 16x16 view) and of the thumbnail kept, frame vs frame-r0."""
import os
import json, sys
from pathlib import Path
import numpy as np
E = Path(os.environ.get("GRIP_ROOT", "."))
root = Path(sys.argv[1])
for cell in sys.argv[2:]:
    for f in sorted((root / "internvl3.5-8b" / cell).glob("retain*.jsonl")):
        sh, kt, n1 = [], [], 0
        for line in open(f):
            p = json.loads(line)
            g = p.get("visual_grids"); K = p.get("kept_indices")
            if not g or len(g) != 1 or K is None:
                continue
            t, h, w = g[0]
            if t == 1:
                n1 += 1
                continue
            off = (t - 1) * h * w
            K = np.asarray(K)
            th = (K >= off).sum()
            sh.append(th / len(K)); kt.append(th / (h * w))
        print(f"{cell:16s} {f.stem:18s} multi-tile n={len(sh)} single={n1}  kept in thumb {np.mean(sh):.3f}  thumb kept {np.mean(kt):.3f}")
