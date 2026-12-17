from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from . import linsync
from .graph_diag import graph_stats


def cv_predict(X, Y, seed, k=10):
    pred = np.zeros_like(Y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        pred[te] = KNeighborsRegressor(n_neighbors=min(k, len(tr))).fit(X[tr], Y[tr]).predict(X[te])
    return pred


def r2(Y, P, w=None):
    w = np.ones(len(Y)) if w is None else w
    w = w / w.sum(); mu = (w[:, None] * Y).sum(0)
    return float(1 - (w * ((Y - P) ** 2).sum(1)).sum() / max((w * ((Y - mu) ** 2).sum(1)).sum(), 1e-12))


def shift_weights(Xo, Xt, clip=99):
    mu, sd = np.vstack([Xo, Xt]).mean(0), np.vstack([Xo, Xt]).std(0) + 1e-8
    A, B = (Xo - mu) / sd, (Xt - mu) / sd
    lr = LogisticRegression(C=1.0, max_iter=500).fit(np.vstack([A, B]), np.r_[np.zeros(len(A)), np.ones(len(B))])
    p = lr.predict_proba(A)[:, 1]; w = p / np.maximum(1 - p, 1e-6) * len(A) / len(B)
    return np.minimum(w, np.percentile(w, clip))


def hub_view(mask):
    return int(np.argmax(mask.mean(0)))


def hub_scores(Z, mask, seed=0, min_pairs=50, max_pairs=3000, hub=None):
    h = hub_view(mask) if hub is None else hub; V = mask.shape[1]; rng = np.random.default_rng(seed); out = {}
    for w in range(V):
        if w == h: continue
        cc = np.where(mask[:, h] & mask[:, w])[0]; tg = np.where(mask[:, h] & ~mask[:, w])[0]
        if len(cc) < min_pairs: continue
        if len(cc) > max_pairs: cc = rng.choice(cc, max_pairs, replace=False)
        if len(tg) > max_pairs: tg = rng.choice(tg, max_pairs, replace=False)
        P = cv_predict(Z[h][cc], Z[w][cc], seed); Y = Z[w][cc]; e = {"n_pairs": int((mask[:, h] & mask[:, w]).sum()), "n_target": int((mask[:, h] & ~mask[:, w]).sum()), "overlap": r2(Y, P)}
        if len(tg) >= min_pairs:
            wt = shift_weights(Z[h][cc], Z[h][tg]); e["weighted"] = r2(Y, P, wt); e["ess"] = float(wt.sum() ** 2 / (wt ** 2).sum() / len(wt))
        out[w] = e
    m = lambda k: float(np.mean([e.get(k, e["overlap"]) for e in out.values()])) if out else float("nan")
    return {"hub": h, "hub_r2": m("overlap"), "hub_r2_weighted": m("weighted"), "per_view": out}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--topology", default="natural")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--no-std", action="store_true")
    ap.add_argument("--class-alpha", type=float, default=0.0); ap.add_argument("--size-sigma", type=float, default=0.0); ap.add_argument("--batch-scale", type=float, default=0.0)
    ap.add_argument("--tag", default=""); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    linsync.PRE.update(std=not a.no_std, whiten=False); linsync.SHIFT.update(class_alpha=a.class_alpha, size_sigma=a.size_sigma, batch_scale=a.batch_scale)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for s in a.seeds:
        views, y, mask = linsync.load(a.data, a.topology, s)
        Z = [linsync.whitened_pca(X, mask[:, v], 50)[:, :32] for v, X in enumerate(views)]
        rec = {"data": a.data.stem, "topology": a.topology, "seed": s, "tag": a.tag, **graph_stats(mask), **hub_scores(Z, mask, s)}
        with a.out.open("a") as f: f.write(json.dumps(rec) + "\n")
        print(a.data.stem, a.topology, s, round(rec["hub_cov"], 3), round(rec["hub_r2"], 3), round(rec["hub_r2_weighted"], 3), flush=True)


if __name__ == "__main__":
    main()
