from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from . import linsync
from .bridge import bridge_impute
from .lowrank import lowrank_impute
from .metrics import clustering_metrics, kmeans_np
from .sync import edge_estimates, procrustes, spectral_sync

GRID = {"private": [0, .25, .5, 1, 1.5, 2], "noise": [0, .1, .2, .4, .8], "shift": [0, .25, .5, .75, 1], "flat": [1, 1.5, 2, 4, 8],
        "linear": [0, .25, .5, 1, 1.5], "pairs": [0, 2, 4, 8, 16, 32, 64, 300], "mispair": [0, .1, .2, .4, .6, .8]}
DEF = {"private": .5, "noise": .1, "shift": 0, "flat": 4, "linear": 0, "pairs": 300, "mispair": 0}
V, K, d, D, NC = 5, 6, 16, 40, 300


def one(factor, val, seed):
    import torch; torch.set_num_threads(1)
    P = {**DEF, factor: val}; rng = np.random.default_rng(1000 * seed + 17); n = NC * (V - 1)
    coh = np.repeat(np.arange(V - 1), NC); y = np.empty(n, int)
    for c in range(V - 1):
        p = np.ones(K) / K; e = np.zeros(K); e[[(2 * c) % K, (2 * c + 1) % K]] = .5; y[coh == c] = rng.choice(K, NC, p=(1 - P["shift"]) * p + P["shift"] * e)
    sd = np.geomspace(1, 1 / P["flat"], d); sd = sd / np.sqrt((sd ** 2).mean())
    mu = rng.normal(size=(K, d)) * sd * .8; C = mu[y] + rng.normal(size=(n, d)) * sd * .6
    orth = lambda a, b: np.linalg.qr(rng.normal(size=(b, a)))[0].T
    X = []
    for v in range(V):
        S = np.exp(rng.normal(size=d) * P["linear"]); S = S / np.sqrt((S ** 2).mean())
        X.append((C * S) @ orth(d, D) + P["private"] * rng.normal(size=(n, 16)) @ orth(16, D) + P["noise"] * rng.normal(size=(n, D)))
    mask = np.zeros((n, V), bool)
    for c in range(V - 1): mask[np.ix_(coh == c, [c, c + 1])] = True
    r = np.where(coh == 1)[0]; drop = rng.permutation(r)[int(P["pairs"]):]
    for k, i in enumerate(drop): mask[i, 1 + k % 2] = False
    clean = np.ones(n, bool); obsX = [x.copy() for x in X]
    if P["mispair"] > 0:
        for c in range(V - 1):
            s = rng.choice(np.where(coh == c)[0], int(P["mispair"] * NC), replace=False); obsX[c + 1][s] = obsX[c + 1][np.roll(s, 1)]; clean[s] = False
    linsync.PRE.update(std=False, whiten=False)
    Z = [linsync.whitened_pca(x, mask[:, v], 50)[:, :d] for v, x in enumerate(obsX)]
    edges = edge_estimates(Z, mask, min_pairs=d, thin=True); Q, comps = spectral_sync(edges, V, d)
    def project(v):
        o = mask[:, v]; xo = obsX[v][o]; m = xo.mean(0); sc = np.sqrt((xo.std(0) ** 2).sum()); _, S, Vt = np.linalg.svd((xo - m) / sc, full_matrices=False)
        kk = min(50, int((S > 1e-8 * S[0]).sum())); t = np.sqrt((S[:kk] ** 2).sum() / o.sum()); Zo = Z[v][o]; F = ((X[v] - m) / sc) @ Vt[:d].T / t
        sg = np.sign((F[o] * Zo).sum(0)) if not (P["mispair"] and v > 0) else np.ones(d); return F * np.where(sg == 0, 1, sg)
    T0, T4 = project(0), project(V - 1); R = Q[0] @ Q[V - 1].T; Rs, _ = procrustes(T0, T4)
    rows = mask[:, 0] & clean; tot = ((T4[rows] - T4[rows].mean(0)) ** 2).sum(); r2 = lambda A: float(1 - ((T4 - A)[rows] ** 2).sum() / tot)
    sc = [((x - x[mask[:, v]].mean(0)) / np.sqrt((x[mask[:, v]].std(0) ** 2).sum())) * mask[:, [v]] for v, x in enumerate(obsX)]
    imp = bridge_impute(sc, mask, k=10)
    X4 = (X[V - 1] - obsX[V - 1][mask[:, V - 1]].mean(0)) / np.sqrt((obsX[V - 1][mask[:, V - 1]].std(0) ** 2).sum())
    rk = float(1 - ((X4[rows] - imp[V - 1][rows]) ** 2).sum() / ((X4[rows] - X4[rows].mean(0)) ** 2).sum())
    cons = sum((Z[v] @ Q[v]) * mask[:, [v]] for v in range(V)) / mask.sum(1, keepdims=True)
    un = lambda E: E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12); nmi = lambda E: 100 * clustering_metrics(y[clean], kmeans_np(E, K, seed=seed)[0][clean])["nmi"]
    red = lambda M: un(np.hstack([linsync.whitened_pca(b, np.ones(n, bool), 50) for b in np.split(M, V, axis=1)]))
    L, _, _ = lowrank_impute(np.hstack(sc), mask, [D] * V, seed=seed, device="cpu", fast=True)
    return dict(factor=factor, value=val, seed=seed, n_components=len(comps), frame_err=float(np.linalg.norm(R - Rs) / np.sqrt(2 * d)), r2_sync=r2(T0 @ R), r2_oracle=r2(T0 @ Rs), r2_knn=rk,
                nmi_L1=nmi(un(cons)), nmi_Kimp=nmi(np.hstack(imp)), nmi_LRimp=nmi(L), nmi_Kimpn=nmi(red(np.hstack(imp))), nmi_LRimpn=nmi(red(L)), nmi_complete=nmi(un(sum(project(v) @ procrustes(project(v), T0)[0] for v in range(V)))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--jobs", type=int, default=24); a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    R = Parallel(a.jobs)(delayed(one)(f, v, s) for f, vs in GRID.items() for v in vs for s in range(a.seeds))
    a.out.write_text("\n".join(json.dumps(r) for r in R) + "\n"); m = lambda f, v, k: np.mean([r[k] for r in R if r["factor"] == f and r["value"] == v])
    ks = ("frame_err", "r2_sync", "r2_oracle", "r2_knn", "nmi_L1", "nmi_Kimp", "nmi_LRimp", "nmi_Kimpn", "nmi_LRimpn", "nmi_complete"); print(" " * 14 + "".join(f"{k:>13s}" for k in ks))
    for f, vs in GRID.items():
        for v in vs: print(f"{f:8s}{v:6}" + "".join(f"{m(f, v, k):13.2f}" for k in ks))
