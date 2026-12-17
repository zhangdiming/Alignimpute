from __future__ import annotations
import argparse, importlib, json, os, sys, time, traceback, warnings
from itertools import product
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE)); warnings.filterwarnings("ignore")
import alignimpute.run_settings as R
from alignimpute import linsync
from alignimpute.bridge import bridge_impute
from alignimpute.lowrank import lowrank_impute
from alignimpute.metrics import clustering_metrics, kmeans_np
import common

cross = lambda **k: [dict(zip(k, c)) for c in product(*k.values())]
GRID = {
    "L1": [dict(p=p, d=d) for p, d in ((50, 32), (50, 16), (50, 8), (50, 48), (100, 32), (100, 16), (100, 64), (25, 16))],
    "S": cross(tau=(0.1, 0.5), lam_proto=(2, 1), nbr_gamma=(50, 0)),
    "ALw": cross(tau=(0.1, 0.5), lam_proto=(2, 1), nbr_gamma=(50, 0)),
    "Kimp": [dict(k=k) for k in (10, 3, 5, 15, 20, 30, 50, 100)],
    "LRimp": [dict(lam=x) for x in ("auto", "0.3290", "0.2164", "0.1424", "0.0937", "0.0616", "0.0406", "0.0267")],
    "RecFormer": cross(lr=(1e-3, 3e-4), beta=(1.0, 0.1), gamma=(15, 5)),
    "FreeCSL": cross(tau=(0.2, 0.1), collapse_regularization=(0.2, 0.05), lr_train=(5e-4, 1e-3)),
    "DVIMC": cross(alpha=(5, 10), z_dim=(10, 20), learning_rate=(5e-4, 1e-3)),
    "DIMVC-HIA": cross(lr=(1e-4, 5e-4), beta=(0.01, 0.1), alpha=(0.1, 1.0)),
    "ATTMVC": cross(m=(2, 4), lam=(1.0, 0.1), mu0=(100.0, 10.0)),
}
GRID.update(Kimpn=GRID["Kimp"], LRimpn=GRID["LRimp"])
MOD = {"RecFormer": "recformer_adapter", "FreeCSL": "freecsl_adapter", "DVIMC": "dvimc_adapter", "DIMVC-HIA": "dimvchia_adapter"}
_cache = {}


def setting(ds, topo, seed):
    if (ds, topo, seed) not in _cache:
        _cache.clear(); views, y, nat = common.load(ds); _cache[ds, topo, seed] = (views, y, common.get_mask(ds, topo, len(y), len(views), seed, nat))
    return _cache[ds, topo, seed]


def lowrank(ds, views, mask, seed, all_fits):
    vs = R.scaled(views, ds in common.REAL); X0 = np.hstack([np.where(mask[:, [j]], v, 0.0) / np.sqrt(v.shape[1]) for j, v in enumerate(vs)]); return lowrank_impute(X0, mask, [v.shape[1] for v in vs], seed=seed, all_fits=all_fits, fast=True, device=os.environ.get("LR_DEVICE", "cuda"))


def predict(method, cfg, ds, topo, seed):
    views, y, mask = setting(ds, topo, seed); K = len(np.unique(y)); real = ds in common.REAL; key = ("lr", ds, topo, seed)
    if method == "L1":
        linsync.PRE.update(std=not real, whiten=False); return kmeans_np(R.unit(linsync.l1(views, mask, cfg["d"], cfg["p"])[0]), K, seed=seed)[0]
    if method in ("S", "ALw"):
        N = mask.T.astype(int) @ mask.astype(int); var = method if method == "ALw" else ("Cthin" if not real and N[N > 0].min() < 32 else "C")
        R.HOST[:] = ["--tau", str(cfg["tau"]), "--lam-proto", str(cfg["lam_proto"]), "--lam-rec", "0", "--nbr-gamma", str(cfg["nbr_gamma"])]; return R.host(views, y, mask, None, var, seed, real)
    def cluster(X):
        if not method.endswith("n"): return kmeans_np(X, K, seed=seed)[0]
        linsync.PRE.update(std=not real, whiten=False); return R.reduced_kmeans(X, [v.shape[1] for v in views], K, seed)
    if method in ("Kimp", "Kimpn"):
        return cluster(np.hstack([v / np.sqrt(v.shape[1]) for v in bridge_impute(R.scaled(views, real), mask, k=cfg["k"])]))
    if method in ("LRimp", "LRimpn", "ATTMVC"):
        if key not in _cache: X, i, f = lowrank(ds, views, mask, seed, method != "ATTMVC"); _cache[key] = (X, f)
        X, f = _cache[key]
        if method != "ATTMVC": return cluster(X if cfg["lam"] == "auto" else min(f.items(), key=lambda t: abs(float(t[0]) - float(cfg["lam"])))[1])
        import attmvc_port as P; off = np.cumsum([0] + [v.shape[1] for v in views]); p = np.random.default_rng(seed + 7).permutation(len(y)); Y, _ = P.attmvc([X[p][:, off[v]:off[v + 1]] for v in range(len(views))], cfg["m"] * K, cfg["lam"], cfg["mu0"], 0.3)
        lab = np.empty(len(y), int); lab[p] = kmeans_np(P.spectral_rows(Y, K), K, seed=seed)[0]; return lab
    A = importlib.import_module(MOD[method]); C = A.DEFAULTS if method == "FreeCSL" else A.CFG; C.update(cfg)
    p = np.random.default_rng(seed + 7).permutation(len(y)); pred, emb, _ = A.run_one([x[p] for x in common.zero_fill(views, mask)], mask[p], K, seed)
    lab = np.empty(len(y), int); lab[p] = np.asarray(pred).astype(int) if pred is not None else kmeans_np(np.asarray(emb, float), K, seed=seed)[0]; return lab


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--method", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--topology", required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--test", type=int, nargs="+", default=[1, 2, 3, 4, 5]); ap.add_argument("--unit", type=int, nargs=2, metavar=("CFG", "SEED"), help="one run only"); a = ap.parse_args()
    out = a.out / f"{a.method}_{a.dataset}_{a.topology}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True); D = {}
    if out.exists(): D = {(r["cfg_id"], r["seed"]): r for r in map(json.loads, open(out))}

    def run(c, seed):
        if (c, seed) in D: return D[c, seed]
        t = time.time(); r = dict(method=a.method, dataset=a.dataset, topology=a.topology, cfg_id=c, cfg=GRID[a.method][c], seed=seed)
        try:
            lab = predict(a.method, GRID[a.method][c], a.dataset, a.topology, seed); r.update(status="ok", **clustering_metrics(setting(a.dataset, a.topology, seed)[1], lab), n_clusters=int(len(np.unique(lab))))
        except Exception as e:
            traceback.print_exc(); r.update(status="failed", nmi=-1.0, error=f"{type(e).__name__}: {e}"[:300]); import torch; torch.cuda.empty_cache()
        r["seconds"] = round(time.time() - t, 1); D[c, seed] = r
        with out.open("a") as f: f.write(json.dumps(r) + "\n")
        print(a.method, a.dataset, a.topology, c, seed, round(r["nmi"], 4), r["seconds"], flush=True); return r
    if a.unit: return run(*a.unit)
    best = max(range(len(GRID[a.method])), key=lambda c: run(c, 0)["nmi"])
    for s in a.test: run(best, s)


if __name__ == "__main__":
    main()
