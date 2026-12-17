from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.neighbors import KNeighborsRegressor
from . import linsync
from .hub_pred import cv_predict, r2, shift_weights
from .topology import make_mask


def three(H, W, o, t, seed, cap=3000):
    rng = np.random.default_rng(seed); o = o if len(o) <= cap else rng.choice(o, cap, replace=False); t = t if len(t) <= cap else rng.choice(t, cap, replace=False)
    P = cv_predict(H[o], W[o], seed); w = shift_weights(H[o], H[t]); T = KNeighborsRegressor(n_neighbors=10).fit(H[o], W[o]).predict(H[t])
    ref = float(1 - ((W[t] - T) ** 2).sum() / ((W[t] - W[o].mean(0)) ** 2).sum())
    return dict(overlap=r2(W[o], P), weighted=r2(W[o], P, w), target=r2(W[t], T), target_vs_mean_imputation=ref, ess=float(w.sum() ** 2 / (w ** 2).sum() / len(w)), n_overlap=len(o), n_target=len(t))


def bench(src, ds, hub, alpha, seed):
    d = np.load(src / f"{ds}.npz"); y = d["y"]; V = len([k for k in d.files if k.startswith("X")]); n = len(y); others = [v for v in range(V) if v != hub]
    _, coh = make_mask("star", n, V, seed, y=y, class_alpha=alpha); linsync.PRE.update(std=True, whiten=False); out = []
    H = linsync.whitened_pca(np.asarray(d[f"X{hub}"], float), np.ones(n, bool), 50)[:, :32]
    for k, w in enumerate(others):
        W = linsync.whitened_pca(np.asarray(d[f"X{w}"], float), np.ones(n, bool), 50)[:, :32]; o = np.where(coh == k)[0]; t = np.where(coh != k)[0]
        if len(o) < 50: continue
        out.append(dict(kind="bench", data=ds, alpha=alpha, seed=seed, hub=hub, view=w, **three(H, W, o, t, seed)))
    return out


def real(src, ds, hub, group, seed):
    d = np.load(src / f"{ds}.npz", allow_pickle=True); M = d["mask"].astype(bool); g = d[group]; linsync.PRE.update(std=False, whiten=False); out = []
    H = linsync.whitened_pca(np.asarray(d[f"X{hub}"], float), M[:, hub], 50)[:, :32]
    for w in range(M.shape[1]):
        if w == hub: continue
        W = linsync.whitened_pca(np.asarray(d[f"X{w}"], float), M[:, w], 50)[:, :32]; b = M[:, hub] & M[:, w]
        for s in np.unique(g[b]):
            o, t = np.where(b & (g != s))[0], np.where(b & (g == s))[0]
            if len(o) >= 100 and len(t) >= 50: out.append(dict(kind="real", data=ds, seed=seed, hub=hub, view=w, left_out=int(s), **three(H, W, o, t, seed)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--jobs", type=int, default=12); a = ap.parse_args()
    hubs = dict(handwritten=4, caltech101_7=5, caltech101_20=5, outdoorscene=0, aloi=3)
    J = [delayed(bench)(a.bench, ds, h, al, s) for ds, h in hubs.items() for al in (0.0, 1.0, 0.3, 0.1) for s in range(5)] + [delayed(real)(a.bench, "tcga_legacy9", 7, "y", 0), delayed(real)(a.bench, "pbmc_mimitou", 1, "source", 0)]
    R = [r for x in Parallel(a.jobs)(J) for r in x]; a.out.write_text("\n".join(json.dumps(r) for r in R) + "\n")
    f = lambda S: (len(S), *[round(float(np.mean([r[k] for r in S])), 3) for k in ("overlap", "weighted", "target", "target_vs_mean_imputation", "ess")], "median target", round(float(np.median([r["target"] for r in S])), 3), "|error| overlap", round(float(np.mean([abs(r["overlap"] - r["target"]) for r in S])), 3), "weighted", round(float(np.mean([abs(r["weighted"] - r["target"]) for r in S])), 3))
    for al in (0.0, 1.0, 0.3, 0.1): print("bench alpha", al, f([r for r in R if r.get("alpha") == al]))
    for ds in ("tcga_legacy9", "pbmc_mimitou"): print(ds, f([r for r in R if r["data"] == ds]))
