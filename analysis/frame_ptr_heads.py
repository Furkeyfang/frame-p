"""Do some heads point better?  Offline, on scripts/dump_ptr_heads.py's per-head maps (v2_tune).

python -m analysis.frame_ptr_heads --dump $E/heads/ptrheads_qwen3-vl-8b.npz [--out report.md]

FRAME-P scores the evidence with 0.75 x the pointer row + 0.25 x the instruction rows (heads averaged).  Here every map
is per head and normalized over the image.  Samples are split in two halves (sorted bench ids, alternating): heads
are ranked on half A by the target share of their pointer map's top-B (B = ceil(n r), r = 1/9 and 1/18 averaged) and
the head subsets are scored on half B only, so the selection is not judged on the samples it was chosen on.
Rules (each at every dumped layer, and the mean over the dumped layers):
  all        0.75 x mean over all heads of the pointer maps + 0.25 x mean over all heads of the instruction maps (FRAME-P)
  top<k>     the pointer mean over the k best heads of half A (+ 0.25 x all-head instruction mean)
  top<k>-p   the k best heads' pointer mean alone
Per rule and ratio on half B: precision = target share of the top-B, #G = target tokens in it.
"""
from __future__ import annotations

import argparse
import math

import numpy as np


def load(path):
    d = np.load(path, allow_pickle=False)
    Lr, H = len(d["layers"]), int(d["H"])
    S = []
    for i in range(len(d["bid"])):
        n = int(d["n"][i])
        a, b = d["offs"][i], d["offs"][i + 1]
        S.append(dict(bid=str(d["bid"][i]), n=n, ptr=d["ptr"][a:b].reshape(Lr, H, n).astype(np.float32),
                      pre=d["pre"][a:b].reshape(Lr, H, n).astype(np.float32),
                      gt=d["gt"][d["gt_offs"][i]:d["gt_offs"][i + 1]]))
    return [s for s in S if len(s["gt"])], [int(x) for x in d["layers"]], H


def prec(sc, s, ratio):
    B = max(1, int(math.ceil(s["n"] * ratio - 1e-6)))
    top = np.argpartition(-sc, B - 1)[:B]
    g = np.zeros(s["n"], bool)
    g[s["gt"]] = True
    k = int(g[top].sum())
    return k / B, k


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    S, layers, H = load(a.dump)
    S.sort(key=lambda s: s["bid"])
    A, Bh = S[0::2], S[1::2]
    ratios = (1 / 9, 1 / 18)
    L = [f"# Pointer heads -- {a.dump}", "", f"{len(S)} samples (half A {len(A)} ranks heads, half B {len(Bh)} scores "
         f"them); layers {layers}, {H} heads.  Cells: precision / #G kept on half B, r = 1/9 and 1/18.", ""]
    for li in list(range(len(layers))) + ["mean"]:
        name = f"layer {layers[li]}" if li != "mean" else f"mean of layers {layers}"
        P = (lambda s: s["ptr"][li]) if li != "mean" else (lambda s: s["ptr"].mean(0))
        Q = (lambda s: s["pre"][li]) if li != "mean" else (lambda s: s["pre"].mean(0))
        # rank heads on half A by pointer precision
        score = np.zeros(H)
        for s in A:
            p = P(s)
            for h in range(H):
                score[h] += np.mean([prec(p[h], s, r)[0] for r in ratios])
        order = np.argsort(-score)
        L += [f"## {name}", "", f"best heads on half A: {order[:8].tolist()} (precision {np.round(score[order[:8]] / len(A), 3).tolist()})",
              "", "| rule | 1/9 precision | 1/9 #G | 1/18 precision | 1/18 #G |", "|---|---|---|---|---|"]
        rules = [("all (FRAME-P)", None, False)] + [(f"top{k}", k, False) for k in (1, 2, 4, 8, 16) if k < H] + \
                [(f"top{k}-p", k, True) for k in (2, 4, 8)]
        for rname, k, alone in rules:
            cells = []
            for r in ratios:
                v = []
                for s in Bh:
                    p, q = P(s), Q(s)
                    pm = p.mean(0) if k is None else p[order[:k]].mean(0)
                    sc = pm if alone else 0.75 * pm + 0.25 * q.mean(0)
                    v.append(prec(sc, s, r))
                v = np.array(v, float)
                cells += [f"{v[:, 0].mean():.3f}", f"{v[:, 1].mean():.2f}"]
            L.append(f"| {rname} | " + " | ".join(cells) + " |")
        L.append("")
    txt = "\n".join(L)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
