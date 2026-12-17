from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, quadratic_assignment
from . import linsync
from .bridge import bridge_impute
from .graph_diag import graph_stats, imputability
from .hub_pred import hub_scores
from .lowrank import holdout_blocks, lowrank_impute
from .metrics import clustering_metrics, kmeans_np
from .settings import build
from .topology import components, coobservation

HOST = ["--tau", "0.1", "--lam-proto", "2", "--lam-rec", "0", "--nbr-gamma", "50"]


def unit(E): return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def scaled(views, no_std):
    if no_std: views = [(v - v.mean(0)) / (np.sqrt((v.std(0) ** 2).sum()) + 1e-8) * np.sqrt(v.shape[1]) for v in views]
    else: views = [(v - v.mean(0)) / (v.std(0) + 1e-8) for v in views]
    return views


def knn_holdout(vs, mask, seed, k=10):
    m2, held = holdout_blocks(mask, seed); num = den = 0.0
    if not held: return float("nan")
    imp = bridge_impute(vs, m2, k=k)
    for v in range(len(vs)):
        rows = [i for i, w in held if w == v]
        if not rows: continue
        mu = vs[v][m2[:, v]].mean(0) if m2[:, v].any() else 0.0; s = vs[v].shape[1]
        num += ((imp[v][rows] - vs[v][rows]) ** 2).sum() / s; den += ((vs[v][rows] - mu) ** 2).sum() / s
    return float(num / max(den, 1e-12))


def match_prototypes(E, mask, comps, K, seed, starts=20):
    E = unit(E); rows = [np.where(mask[:, c].any(1))[0] for c in comps]; ref = int(np.argmax([len(r) for r in rows])); out = E.copy()
    cen = [kmeans_np(E[r], K, seed=seed)[1] for r in rows]; G0 = cen[ref] @ cen[ref].T; fit = []
    for c in range(len(comps)):
        if c == ref: continue
        G = cen[c] @ cen[c].T; best = None; rng = np.random.default_rng(seed)
        for t in range(starts):
            opt = {"maximize": True, "P0": "randomized" if t else "barycenter", "rng": rng} if t else {"maximize": True}
            try: r = quadratic_assignment(G0, G, options=opt)
            except TypeError: r = quadratic_assignment(G0, G, options={"maximize": True, "P0": "randomized" if t else "barycenter", "random_state": int(rng.integers(1 << 31))})
            if best is None or r.fun > best.fun: best = r
        U, _, Vt = np.linalg.svd(cen[c][best.col_ind].T @ cen[ref]); out[rows[c]] = E[rows[c]] @ U @ Vt
        fit.append(float(np.linalg.norm(G0 - G[np.ix_(best.col_ind, best.col_ind)]) / np.linalg.norm(G0)))
    return out, {"gram_resid": fit}


def reduced_kmeans(X, dims, K, seed):
    B = np.split(X, np.cumsum(dims)[:-1], axis=1); return kmeans_np(unit(np.hstack([linsync.whitened_pca(b, np.ones(len(X), bool), 50) for b in B])), K, seed=seed)[0]


def host(views, y, mask, clean, variant, seed, no_std, extra=()):
    with tempfile.TemporaryDirectory(dir=os.environ.get("R1_TMP")) as t:
        t = Path(t); np.savez(t / "s.npz", y=y, mask=mask, **{f"X{i}": v.astype(np.float32) for i, v in enumerate(views)})
        cmd = [sys.executable, "-m", "alignimpute.p0_handwritten", "--data", str(t / "s.npz"), "--topologies", "natural", "--seeds", str(seed), "--variants", variant,
               *HOST, *(["--no-std"] if no_std else []), *extra, "--save-pred", str(t), "--out", str(t / "o.jsonl")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-1500:])
        lab = np.load(t / f"{variant}_s_natural_s{seed}.npy").astype(int)
    return lab


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--spec", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(5))); ap.add_argument("--methods", nargs="+", default=["L1", "Kimp", "LRimp"])
    ap.add_argument("--no-std", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--no-diag", action="store_true"); ap.add_argument("--normalised", action="store_true", help="cluster the imputed views a second time after the reduction that linear sync. uses (methods Kimpn, LRimpn)")
    ap.add_argument("--save-pred", type=Path, default=None); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True); linsync.PRE.update(std=not a.no_std, whiten=False)
    done = set()
    if a.out.exists(): done = {(r["spec"], r["seed"], r["method"]) for r in map(json.loads, open(a.out))}
    if a.normalised: a.methods = a.methods + [m + "n" for m in a.methods if m in ("Kimp", "LRimp")]
    for s in a.seeds:
        todo = [m for m in a.methods if (a.spec, s, m) not in done]
        if not todo: continue
        views, y, mask, clean = build(a.data, a.spec, s); K = int(len(np.unique(y))); comps = components(coobservation(mask))
        base = {"data": a.data.stem, "spec": a.spec, "seed": s, "tag": a.tag, "n": len(y), "n_scored": int(clean.sum()), "n_components": len(comps), **graph_stats(mask)}
        if not a.no_diag:
            Z = [linsync.whitened_pca(X, mask[:, v], 50)[:, :32] for v, X in enumerate(views)]
            h = hub_scores(Z, mask, s); base.update(hub=h["hub"], hub_r2=h["hub_r2"], hub_r2_weighted=h["hub_r2_weighted"], imputability=imputability(Z, mask, s))
        E = None; filled = {}
        for m in todo:
            t0 = time.time(); info = {}
            if m in ("L1", "PM"):
                E, i = linsync.l1(views, mask, 32, 50); info.update(i); F = unit(E)
                if m == "PM":
                    if len(comps) == 1: continue
                    F, i = match_prototypes(E, mask, comps, K, s); info.update(i); F = unit(F)
                lab = kmeans_np(F, K, seed=s)[0]
            elif m == "PCAcat": lab = kmeans_np(unit(linsync.pcacat(views, mask, 32, 50)[0]), K, seed=s)[0]
            elif m in filled: lab = reduced_kmeans(filled[m], [v.shape[1] for v in views], K, s)
            elif m in ("Kimp", "LRimp", "Kimpn", "LRimpn"):
                vs = scaled(views, a.no_std)
                if m[:4] == "Kimp":
                    X = np.hstack([v / np.sqrt(v.shape[1]) for v in bridge_impute(vs, mask, k=10)]); info["heldout"] = knn_holdout(vs, mask, s)
                else:
                    X0 = np.hstack([np.where(mask[:, [j]], v, 0.0) / np.sqrt(v.shape[1]) for j, v in enumerate(vs)])
                    fast = os.environ.get("LR_SOLVER") == "warm"
                    X, i, _ = lowrank_impute(X0, mask, [v.shape[1] for v in vs], seed=s, fast=fast, device=os.environ.get("LR_DEVICE", "cpu") if fast else None); info.update(solver="warm" if fast else "svd_lowrank", lam_frac=i["lam_frac"], rank=i["rank"], heldout=min(i["heldout_err"].values()))
                if a.normalised: filled[m + "n"] = X
                lab = reduced_kmeans(X, [v.shape[1] for v in views], K, s) if m.endswith("n") else kmeans_np(X, K, seed=s)[0]
            else:
                var = {"S": "Cthin" if (not a.no_std and base["min_edge"] < 32) else "C"}.get(m, m); info["variant"] = var
                lab = host(views, y, mask, clean, var, s, a.no_std)
            rec = {**base, "method": m, **clustering_metrics(y[clean], lab[clean]), **info, "seconds": round(time.time() - t0, 2)}
            if len(comps) > 1:
                r0 = mask[:, max(comps, key=lambda c: mask[:, c].any(1).sum())].any(1) & clean; rec["nmi_component"] = clustering_metrics(y[r0], lab[r0])["nmi"]
            if a.save_pred is not None:
                a.save_pred.mkdir(parents=True, exist_ok=True); np.save(a.save_pred / f"{a.out.stem}_{m}_s{s}.npy", lab.astype(np.int16))
            with a.out.open("a") as f: f.write(json.dumps(rec) + "\n")
            print(a.data.stem, a.spec, s, m, round(rec["nmi"], 4), rec["seconds"], flush=True)


if __name__ == "__main__":
    main()
