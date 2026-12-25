"""Rank the pointer heads of layer K-1 on the whole calibration split (v2_tune) from scripts/dump_ptr_heads.py and write
eval/methods/frame_heads/ptr_<model>.json for FRAME -ph<n>.  Score of a head = target share of the top-B of its pointer
map (per-head normalized), averaged over r = 1/9 and 1/18 and the samples."""
import json, sys
import numpy as np
from analysis.frame_ptr_heads import load, prec
dump, model, layer, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
S, layers, H = load(dump)
li = layers.index(layer)
score = np.zeros(H)
for s in S:
    p = s["ptr"][li]
    for h in range(H):
        score[h] += np.mean([prec(p[h], s, r)[0] for r in (1 / 9, 1 / 18)])
score /= len(S)
order = np.argsort(-score)
json.dump({"model": model, "layer": layer, "split": "v2_tune", "n_samples": len(S), "source": dump,
           "ranked": [[int(h), round(float(score[h]), 4)] for h in order]}, open(out, "w"), indent=1)
print(model, layer, "top8", [(int(h), round(float(score[h]), 3)) for h in order[:8]])
