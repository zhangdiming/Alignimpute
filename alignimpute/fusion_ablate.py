from __future__ import annotations
import argparse, json, os
from pathlib import Path
import numpy as np
from . import linsync
from .bridge import bridge_impute
from .lowrank import lowrank_impute
from .metrics import clustering_metrics, kmeans_np
from .run_settings import scaled, unit
from .settings import build


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--spec", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10))); ap.add_argument("--no-std", action="store_true"); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True); linsync.PRE.update(std=not a.no_std, whiten=False)
    for s in a.seeds:
        views, y, mask, clean = build(a.data, a.spec, s); K = int(len(np.unique(y))); dims = [v.shape[1] for v in views]; vs = scaled(views, a.no_std); coh = np.unique(mask, axis=0, return_inverse=True)[1].ravel()
        X0 = np.hstack([np.where(mask[:, [j]], v, 0.0) / np.sqrt(v.shape[1]) for j, v in enumerate(vs)])
        Z = {"Kimp": np.hstack([v / np.sqrt(v.shape[1]) for v in bridge_impute(vs, mask, k=10)]), "LRimp": lowrank_impute(X0, mask, dims, seed=s, fast=True, device=os.environ.get("LR_DEVICE", "cpu"))[0]}
        for m, X in Z.items():
            R = np.hstack([linsync.whitened_pca(b, np.ones(len(X), bool), 50) for b in np.split(X, np.cumsum(dims)[:-1], axis=1)])
            for v, F in (("none", X), ("unit", unit(X)), ("reduce", R), ("both", unit(R))):
                lab = kmeans_np(F, K, seed=s)[0]; n = np.linalg.norm(F, axis=1); g = np.array([n[coh == c].mean() for c in range(coh.max() + 1)]); eta = float(((g[coh] - n.mean()) ** 2).sum() / max(((n - n.mean()) ** 2).sum(), 1e-12)) if v in ("none", "reduce") else 0.0
                r = {"data": a.data.stem, "spec": a.spec, "seed": s, "method": m, "version": v, **clustering_metrics(y[clean], lab[clean]), "nmi_cohort": clustering_metrics(coh, lab)["nmi"], "eta2": eta}
                with a.out.open("a") as f: f.write(json.dumps(r) + "\n")
            print(a.data.stem, a.spec, s, m, flush=True)


if __name__ == "__main__":
    main()
