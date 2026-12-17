from __future__ import annotations
import numpy as np
import torch


def _polar(M):
    if float(M.abs().max()) == 0: return torch.eye(*M.shape, dtype=M.dtype, device=M.device)
    U, _, Vh = torch.linalg.svd(M.cpu(), full_matrices=False); return (U @ Vh).to(M.device)


def ttr_step(H, beta, rho, mu0, delta):
    F = torch.fft.rfft(H, dim=0); w, W = torch.linalg.eigh(F.mH @ F); s = torch.sqrt(torch.clamp(w, min=0)); thr = beta / ((rho + 2 * mu0) * delta)
    t = torch.where(s <= thr, torch.zeros_like(s), torch.where(s <= delta + 0.5 * thr, s - thr, s))
    c = torch.where(s > 0, t / torch.clamp(s, min=1e-300), torch.zeros_like(s)).to(F.dtype)
    return torch.fft.irfft((F @ W) * c[:, None, :] @ W.mH, n=H.shape[0], dim=0)


def attmvc(Xs, m, lam=1.0, mu0=100.0, delta=0.3, iters=30, beta=1.0, mu=1e-5, rho=1e-4, device="cuda"):
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device); X = []
    for x in Xs:
        x = T(x); sd = x.std(1, keepdim=True, correction=1); X.append((x - x.mean(1, keepdim=True)) / torch.where(sd > 0, sd, torch.ones_like(sd)))
    n, V = len(X[0]), len(X); A = [torch.zeros(x.shape[1], m, dtype=x.dtype, device=device) for x in X]; E = [torch.zeros_like(x) for x in X]
    P = [torch.eye(m, dtype=torch.float64, device=device) for _ in X]; G = [torch.zeros(n, m, dtype=torch.float64, device=device) for _ in X]
    YM = [torch.zeros_like(x) for x in X]; WM = [torch.zeros_like(g) for g in G]; Y = sum(G) / V; Z = [None] * V
    for it in range(1, iters + 1):
        for v in range(V):
            Z[v] = (mu * ((X[v] - E[v] + YM[v] / mu) @ A[v]) + rho * (G[v] @ P[v].T) + WM[v] @ P[v].T) / (mu + rho)
        for v in range(V):
            U = X[v] - Z[v] @ A[v].T + YM[v] / mu; nr = torch.linalg.norm(U, dim=1, keepdim=True); E[v] = U * torch.clamp(1 - lam / mu / torch.where(nr > 0, nr, torch.ones_like(nr)), min=0)
        for v in range(V): A[v] = _polar((X[v] - E[v] + YM[v] / mu).T @ Z[v])
        H = torch.stack([(rho * (Z[v] @ P[v]) - WM[v] + 2 * mu0 * Y) / (rho + 2 * mu0) for v in range(V)], 2)
        S = ttr_step(H, beta, rho, mu0, delta); G = [S[:, :, v] for v in range(V)]; Y = S.mean(2)
        for v in range(V): P[v] = _polar(Z[v].T @ (rho * G[v] + WM[v]))
        ok = True
        for v in range(V):
            r, c = X[v] - Z[v] @ A[v].T - E[v], G[v] - Z[v] @ P[v]; YM[v] = YM[v] + mu * r; WM[v] = WM[v] + rho * c
            ok &= float(r.abs().sum(1).max()) <= 1e-4 and float(c.abs().sum(1).max()) <= 1e-4
        if ok: break
        mu, rho = min(2 * mu, 1e11), min(2 * rho, 1e11)
    return Y.cpu().numpy(), it


def spectral_rows(Y, K):
    w, W = np.linalg.eigh(Y.T @ Y); w, W = w[::-1][:K], W[:, ::-1][:, :K]; k = int((w > 1e-10 * w[0]).sum()); F = Y @ W[:, :k] / np.sqrt(w[:k])
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-300)


if __name__ == "__main__":
    import sys, scipy.io as sio; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from alignimpute.metrics import clustering_metrics, kmeans_np
    d = sio.loadmat(sys.argv[1]); X = [np.asarray(x.todense() if hasattr(x, "todense") else x, float).T for x in d["X"].ravel()]; y = np.unique(d["gt"].ravel(), return_inverse=True)[1]; K = y.max() + 1
    Y, it = attmvc(X, 2 * K); np.save(sys.argv[2], Y); print([x.shape for x in X], "iterations", it, clustering_metrics(y, kmeans_np(spectral_rows(Y, K), K, seed=0)[0]))
