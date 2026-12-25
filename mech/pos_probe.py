"""Root-cause experiment R2 (11-15): is absolute position linearly decodable from the visual features the language
model receives?  If it is, on every model, the feature channel F is AVAILABLE to all of them, and the models differ in
whether the language model USES it (sec:inv-paths).

For one model: the LLM-input visual embeddings (adapter._prefill_embeds; no position ids involved) of --n single-image
samples, up to --per-image tokens per image.  Ridge regression (closed form, float64, lambda chosen on a validation
part of the training images) from the standardized embedding to
    row       distance from the top edge, in token rows          (top-anchored absolute position)
    row_bot   distance from the bottom edge, in token rows
    col       distance from the left edge, in token columns
    col_right distance from the right edge
    row_rel   row / grid height                                  (relative position)
Images are split into train / test by image (70 / 30), so a token never has a neighbour from its own image in training.
Reported on the test images: R^2 and the mean absolute error in tokens, plus the same for a control with the features of
each image permuted among its tokens (position destroyed, content statistics kept).

python -m mech.pos_probe --model qwen2.5-vl-7b --model-path ... --split data/v2_dev_singlebox_s300.jsonl --out out.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from eval.models import get_model
from eval.schema import load_samples

TARGETS = ("row", "row_bot", "col", "col_right", "row_rel")


def ridge_fit(X, Y, lam):
    """Closed-form ridge with an intercept; X (n, d) standardized, Y (n, k).  Returns (W (d, k), b (k,))."""
    mu = Y.mean(0, keepdim=True)
    A = X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    W = torch.linalg.solve(A, X.T @ (Y - mu))
    return W, mu


def scores(P, Y):
    ss_res = ((Y - P) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0, keepdim=True)) ** 2).sum(0)
    return (1 - ss_res / ss_tot).tolist(), (Y - P).abs().mean(0).tolist()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--per-image", type=int, default=160)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    m = get_model(a.model, a.model_path, device=a.device, dtype=a.dtype, max_new_tokens=8, attn_impl=None)
    m.load()
    rng = np.random.default_rng(a.seed)
    S = [s for s in load_samples(a.split) if len(s.image_paths) == 1][:a.n]
    feats, tgts, img_id = [], [], []
    for k, s in enumerate(S):
        with torch.inference_mode():
            inputs, metas, grids = m._prepare(s, False)
            _, img, _, _ = m._prefill_embeds(inputs)
        t, gh, gw = grids[0]
        if t != 1 or img.shape[0] != gh * gw:
            continue
        idx = np.sort(rng.choice(gh * gw, size=min(a.per_image, gh * gw), replace=False))
        r, c = idx // gw, idx % gw
        feats.append(img[torch.as_tensor(idx, device=img.device)].float().cpu())
        tgts.append(np.stack([r, gh - 1 - r, c, gw - 1 - c, r / gh], 1))
        img_id.append(np.full(len(idx), k))
    X = torch.cat(feats).double()
    Y = torch.as_tensor(np.concatenate(tgts)).double()
    G = np.concatenate(img_id)
    ids = np.unique(G)
    rng.shuffle(ids)
    n_te, n_va = int(0.3 * len(ids)), int(0.15 * len(ids))
    te, va, tr = ids[:n_te], ids[n_te:n_te + n_va], ids[n_te + n_va:]
    mask = lambda g: torch.as_tensor(np.isin(G, g))                                    # noqa: E731

    def run(Xall):
        mu, sd = Xall[mask(tr)].mean(0, keepdim=True), Xall[mask(tr)].std(0, keepdim=True) + 1e-6
        Z = (Xall - mu) / sd
        best = None
        for lam in (1.0, 10.0, 100.0, 1000.0, 10000.0):
            W, b = ridge_fit(Z[mask(tr)], Y[mask(tr)], lam)
            r2, _ = scores(Z[mask(va)] @ W + b, Y[mask(va)])
            if best is None or np.mean(r2) > best[0]:
                best = (float(np.mean(r2)), lam)
        trva = mask(np.concatenate([tr, va]))
        W, b = ridge_fit(Z[trva], Y[trva], best[1])
        r2, mae = scores(Z[mask(te)] @ W + b, Y[mask(te)])
        return {"lambda": best[1], "r2": dict(zip(TARGETS, r2)), "mae": dict(zip(TARGETS, mae))}

    res = {"model": a.model, "n_images": int(len(ids)), "n_tokens": int(X.shape[0]), "dim": int(X.shape[1]),
           "n_test_images": int(n_te), "features": run(X)}
    Xp = X.clone()                               # control: permute the features among the tokens of each image
    for g in ids:
        j = np.nonzero(G == g)[0]
        Xp[torch.as_tensor(j)] = X[torch.as_tensor(rng.permutation(j))]
    res["permuted_control"] = run(Xp)
    json.dump(res, open(a.out, "w"), indent=1)
    f = res["features"]
    print(f"[pos_probe] {a.model}: {res['n_images']} images, {res['n_tokens']} tokens, dim {res['dim']}; "
          + "; ".join(f"{k} R2 {f['r2'][k]:.3f} MAE {f['mae'][k]:.2f}" for k in TARGETS)
          + f" | control row R2 {res['permuted_control']['r2']['row']:.3f}")


if __name__ == "__main__":
    main()
