import argparse, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from . import linsync
from .hub_choice import pca
from .metrics import clustering_metrics, kmeans_np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--datasets", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    linsync.PRE.update(std=True, whiten=False); out = json.load(open(a.out)) if a.out.exists() else {}
    for d in a.datasets:
        z = np.load(a.data / f"{d}.npz"); V = len([k for k in z.files if k.startswith("X")]); y = z["y"]; K = len(np.unique(y)); X = [z[f"X{v}"].astype(float) for v in range(V)]; M = np.ones((len(y), V), bool)
        E = np.hstack([linsync.whitened_pca(x, M[:, v], 50) for v, x in enumerate(X)]); E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12); L = [kmeans_np(E, K, seed=s)[0] for s in range(5)]; rng = np.random.default_rng(0)
        nmi = float(np.mean([clustering_metrics(y, l)["nmi"] for l in L])); ch = float(np.mean([clustering_metrics(y, rng.permutation(L[i % 5]))["nmi"] for i in range(200)]))
        P = [pca(x) for x in X]; idx = rng.choice(len(y), min(1500, len(y)), replace=False); R = np.full((V, V), np.nan)
        for u in range(V):
            for w in range(V):
                if u != w: p = cross_val_predict(KNeighborsRegressor(10), P[u][idx], P[w][idx], cv=5); R[u, w] = 1 - ((P[w][idx] - p) ** 2).sum() / ((P[w][idx] - P[w][idx].mean(0)) ** 2).sum()
        r = np.nanmean(R, 1); out[d] = dict(n=len(y), dims=[x.shape[1] for x in X], K=K, nmi_complete=nmi, nmi_random=ch, eligible=bool(nmi - ch >= .10), predicts_others_r2=r.tolist(), best=int(r.argmax()), worst=int(r.argmin()))
        print(d, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[d].items() if k != "predicts_others_r2"}, r.round(2), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
