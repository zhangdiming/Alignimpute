from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from . import linsync
from .metrics import clustering_metrics, kmeans_np
from .synth import D, DEF, GRID, K, NC, V, d
from .sync import edge_estimates, spectral_sync


def one(a, seed):
    import torch; torch.set_num_threads(1)
    rng = np.random.default_rng(1000 * seed + 17); n = NC * (V - 1); coh = np.repeat(np.arange(V - 1), NC); y = np.empty(n, int)
    for c in range(V - 1): y[coh == c] = rng.choice(K, NC, p=np.ones(K) / K)
    sd = np.geomspace(1, 1 / DEF["flat"], d); sd = sd / np.sqrt((sd ** 2).mean()); mu = rng.normal(size=(K, d)) * sd * .8; C = mu[y] + rng.normal(size=(n, d)) * sd * .6
    orth = lambda p, b: np.linalg.qr(rng.normal(size=(b, p)))[0].T; X = []
    for v in range(V):
        rng.normal(size=d); X.append(C @ orth(d, D) + a * rng.normal(size=(n, 16)) @ orth(16, D) + DEF["noise"] * rng.normal(size=(n, D)))
    mask = np.zeros((n, V), bool)
    for c in range(V - 1): mask[np.ix_(coh == c, [c, c + 1])] = True
    linsync.PRE.update(std=False, whiten=False); out = dict(a=a, seed=seed)
    for de in (16, 32):
        Z = [linsync.whitened_pca(x, mask[:, v], 50)[:, :de] for v, x in enumerate(X)]; r = []
        for v in range(V):
            o = mask[:, v]; A = Z[v][o]; T = C[o] - C[o].mean(0); r.append(1 - ((T - A @ np.linalg.lstsq(A, T, rcond=None)[0]) ** 2).sum() / (T ** 2).sum())
        Q, _ = spectral_sync(edge_estimates(Z, mask, min_pairs=de, thin=True), V, de); E = sum((Z[v] @ Q[v]) * mask[:, [v]] for v in range(V)) / mask.sum(1, keepdims=True)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12); out[f"kept{de}"] = float(np.mean(r)); out[f"nmi{de}"] = 100 * clustering_metrics(y, kmeans_np(E, K, seed=seed)[0])["nmi"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--jobs", type=int, default=12); a = ap.parse_args()
    R = Parallel(a.jobs)(delayed(one)(v, s) for v in GRID["private"] for s in range(a.seeds)); a.out.write_text("\n".join(json.dumps(r) for r in R) + "\n")
    for v in GRID["private"]: print(v, {k: round(float(np.mean([r[k] for r in R if r["a"] == v])), 3) for k in ("kept16", "kept32", "nmi16", "nmi32")})
