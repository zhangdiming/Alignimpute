from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np
from .p0_handwritten import make_mask, obs_standardise
from .metrics import kmeans_np, clustering_metrics
from .bridge import bridge_impute


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10))); ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--configs", nargs="+", default=["chain", "chain-sweep-0.05"])
    ap.add_argument("--class-alpha", type=float, default=0.0); ap.add_argument("--size-sigma", type=float, default=0.0)
    ap.add_argument("--batch-scale", type=float, default=0.0); ap.add_argument("--tag", default="")
    ap.add_argument("--obs-stats", action="store_true", help="preprocessing statistics on the observed rows of each view only")
    ap.add_argument("--no-std", action="store_true", help="real assemblies: centre and scale each view globally, as p0_handwritten --no-std")
    ap.add_argument("--method", choices=["knn", "lowrank"], default="knn")
    ap.add_argument("--all-fits", action="store_true", help="lowrank: also score the fit at every value of the regularisation path")
    ap.add_argument("--save-pred", type=Path, default=None, help="directory for the cluster labels of every run")
    ap.add_argument("--normalised", action="store_true", help="also cluster the filled-in views after the reduction that linear sync. uses (fields nmi_n, acc_n, ari_n)")
    a = ap.parse_args()
    claim = a.out.with_name(a.out.name + ".claim")
    if claim.exists():
        print("claimed", a.out, flush=True); return
    claim.parent.mkdir(parents=True, exist_ok=True); claim.write_text(os.environ.get("CUDA_VISIBLE_DEVICES", "default"))
    d = np.load(a.data); y = d["y"]; views = [d[f"X{i}"] for i in range(len([k for k in d.files if k.startswith("X")]))]
    raw_views = views
    if a.no_std:
        views = [(v - v.mean(0)) / (np.sqrt((v.std(0) ** 2).sum()) + 1e-8) * np.sqrt(v.shape[1]) for v in views]
    else:
        views = [(v - v.mean(0)) / (v.std(0) + 1e-8) for v in views]
    n, V = len(y), len(views); K = int(len(np.unique(y)))
    with open(a.out, "a") as fo:
        for cfg in a.configs:
            topo, w = ("chain", None) if cfg == "chain" else ("chain", None)
            if cfg in ("star", "ring", "two-comp", "complete"):
                topo = cfg
            if cfg.startswith("chain-sweep-"):
                p = float(cfg.split("-")[-1]); w = [1.0] * (V - 1); w[2] = p
            for seed in a.seeds:
                if cfg == "natural":
                    mask, cohort = d["mask"].astype(bool), np.full(n, -1)
                else:
                    mask, cohort = make_mask(topo, n, V, seed, cohort_weights=w, y=y, class_alpha=a.class_alpha, size_sigma=a.size_sigma)
                if a.obs_stats:
                    views = obs_standardise(raw_views, mask, a.no_std)
                vr = views
                if a.batch_scale > 0:
                    br = np.random.default_rng(seed + 15485863); vr = [v.copy() for v in views]
                    for c in np.unique(cohort[cohort >= 0]):
                        rows = cohort == c
                        for j in range(V):
                            if mask[rows, j].any():
                                g = br.normal(size=views[j].shape[1]); b = br.normal(size=views[j].shape[1])
                                vr[j][rows] = views[j][rows] * (1 + a.batch_scale * g) + a.batch_scale * b
                t0 = time.time(); extra = {}
                if a.method == "knn":
                    imp = bridge_impute(vr, mask, k=a.k)
                    Xc = np.hstack([v / np.sqrt(v.shape[1]) for v in imp])
                else:
                    from .lowrank import lowrank_impute
                    dims = [v.shape[1] for v in vr]
                    X0 = np.hstack([np.where(mask[:, [j]], v, 0.0) / np.sqrt(v.shape[1]) for j, v in enumerate(vr)])
                    fast = os.environ.get("LR_SOLVER") == "warm"
                    Xc, info, fits = lowrank_impute(X0, mask, dims, seed=seed, all_fits=a.all_fits, **(dict(fast=True, device=os.environ.get("LR_DEVICE", "cpu")) if fast else {}))
                    extra.update(info)
                    if fits:
                        by = {r: clustering_metrics(y, kmeans_np(F, K, seed=seed)[0]) for r, F in fits.items()}
                        extra.update(nmi_by_lam={r: v.get("nmi") for r, v in by.items()}, acc_by_lam={r: v["acc"] for r, v in by.items()})
                lab, _ = kmeans_np(Xc, K, seed=seed)
                m = clustering_metrics(y, lab)
                rec = {"variant": "Kimp" if a.method == "knn" else "LRimp", "tag": a.tag, "topology": cfg, "seed": seed, "acc": m["acc"], "nmi": m.get("nmi"), "ari": m.get("ari"),
                       "k": a.k if a.method == "knn" else None, "obs_stats": a.obs_stats, "seconds": round(time.time() - t0, 2), **extra}
                if a.normalised:
                    from . import linsync
                    from .run_settings import reduced_kmeans
                    linsync.PRE.update(std=not a.no_std, whiten=False); labn = reduced_kmeans(Xc, [v.shape[1] for v in vr], K, seed); r = clustering_metrics(y, labn); rec.update({k + "_n": r[k] for k in ("nmi", "acc", "ari")})
                if a.method == "lowrank":
                    import torch
                    rec["device"] = "cuda" if torch.cuda.is_available() else "cpu"
                if a.save_pred is not None:
                    a.save_pred.mkdir(parents=True, exist_ok=True)
                    np.save(a.save_pred / f"{rec['variant']}_{a.data.stem}_{cfg}_s{seed}.npy", lab.astype(np.int16))
                    if a.normalised: np.save(a.save_pred / f"{rec['variant']}n_{a.data.stem}_{cfg}_s{seed}.npy", labn.astype(np.int16))
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                print(cfg, seed, round(m["acc"], 4), flush=True)


if __name__ == "__main__":
    main()
