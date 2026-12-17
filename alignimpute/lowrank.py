from __future__ import annotations

import numpy as np
import torch

PATH = tuple(float(x) for x in np.geomspace(0.5, 0.005, 12))


def _svt(Z, lam, q):
    U, S, V = torch.svd_lowrank(Z, q=q, niter=2)
    S = torch.clamp(S - lam, min=0.0); k = int((S > 0).sum())
    return (U[:, :k] * S[:k]) @ V[:, :k].T, k


def _orth(Y):
    for _ in range(2):
        G = Y.T @ Y; R, bad = torch.linalg.cholesky_ex(G)
        if int(bad): return torch.linalg.qr(Y)[0]
        Y = torch.linalg.solve_triangular(R, Y.T, upper=False).T
    return Y


def _svt_warm(Z, lam, V, rounds):
    for _ in range(rounds):
        Q = _orth(Z @ V); B = Z.T @ Q; V = _orth(B)
    w, W = torch.linalg.eigh((B.T @ B).cpu()); S = torch.sqrt(torch.clamp(w.flip(0), min=0)); W = W.flip(1).to(Z.device); S = S.to(Z.device)
    k = int((S > lam).sum()); sh = (S[:k] - lam) / S[:k]
    return ((Q @ W[:, :k]) * sh) @ (B @ W[:, :k]).T, k, V


def soft_impute_path(X, M, fracs=PATH, iters=100, tol=1e-4, q_max=100, seed=0, device=None, fast=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float64, device=device); Mt = torch.as_tensor(M, dtype=torch.bool, device=device)
    P = torch.where(Mt, Xt, torch.zeros_like(Xt))
    q = min(q_max, min(P.shape))
    lam0 = float(torch.svd_lowrank(P, q=min(5, q), niter=4)[1][0])
    L = torch.zeros_like(P); out = []; Vw = torch.randn(P.shape[1], q, dtype=P.dtype, device=P.device) if fast else None; first = True
    for fr in fracs:
        lam = fr * lam0
        for it in range(1, iters + 1):
            if fast:
                Lnew, k, Vw = _svt_warm(torch.where(Mt, Xt, L), lam, Vw, 4 if first else 2); first = False
            else:
                Lnew, k = _svt(torch.where(Mt, Xt, L), lam, q)
            delta = torch.linalg.norm(Lnew - L) / (torch.linalg.norm(L) + 1e-12)
            L = Lnew
            if delta < tol:
                break
        out.append((fr, L.cpu().numpy(), k, it))
    return out


def holdout_blocks(mask, seed, frac=0.1):
    rng = np.random.default_rng(seed + 104729)
    elig = np.where(mask.sum(1) >= 2)[0]
    rows = rng.choice(elig, int(round(frac * len(elig))), replace=False) if len(elig) else np.array([], int)
    held = [(int(i), int(rng.choice(np.where(mask[i])[0]))) for i in rows]
    m2 = mask.copy()
    for i, v in held:
        m2[i, v] = False
    return m2, held


def lowrank_impute(Xc, mask, dims, seed=0, all_fits=False, device=None, fast=False):
    off = np.concatenate([[0], np.cumsum(dims)]); E = lambda m: np.repeat(m, dims, axis=1)
    m2, held = holdout_blocks(mask, seed)
    mu = (np.where(E(m2), Xc, 0.0).sum(0) / np.maximum(E(m2).sum(0), 1))
    Xh = np.where(E(m2), Xc - mu, 0.0)
    err = {}
    for fr, L, k, it in soft_impute_path(Xh, E(m2), seed=seed, device=device, fast=fast):
        num = sum(((L[i, off[v]:off[v + 1]] - (Xc[i, off[v]:off[v + 1]] - mu[off[v]:off[v + 1]])) ** 2).sum() for i, v in held)
        den = sum(((Xc[i, off[v]:off[v + 1]] - mu[off[v]:off[v + 1]]) ** 2).sum() for i, v in held)
        err[fr] = float(num / max(den, 1e-12))
    best = min(err, key=err.get)
    Mf = E(mask); mu = np.where(Mf, Xc, 0.0).sum(0) / np.maximum(Mf.sum(0), 1)
    X0 = np.where(Mf, Xc - mu, 0.0)
    path = soft_impute_path(X0, Mf, fracs=PATH if all_fits else tuple(f for f in PATH if f >= best), seed=seed, device=device, fast=fast)
    fits = {fr: (np.where(Mf, Xc, L + mu), k, it) for fr, L, k, it in path}
    info = {"lam_frac": round(best, 5), "rank": int(fits[best][1]), "iters": int(fits[best][2]), "n_heldout": len(held),
            "heldout_err": {f"{k:.4f}": round(v, 5) for k, v in err.items()}}
    return fits[best][0], info, ({f"{fr:.4f}": f[0] for fr, f in fits.items()} if all_fits else None)
