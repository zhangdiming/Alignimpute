import argparse, io, re, zipfile
from pathlib import Path
import numpy as np


def stats(W):
    n, T, C = W.shape; m, s = W.mean(1), W.std(1); Z = (W - m[:, None]) / (s[:, None] + 1e-8)
    ac = [(Z[:, l:] * Z[:, :T - l]).sum(1) / T for l in (1, 5, 10, 25, 50)]
    F = np.abs(np.fft.rfft(W - m[:, None], axis=1))[:, 1:] / T; o = np.argsort(-F, 1)[:, :5]
    return np.hstack([m, s, W.min(1), W.max(1), (Z ** 3).mean(1), (Z ** 4).mean(1), *ac, np.take_along_axis(F, o, 1).reshape(n, -1), (o + 1.0).reshape(n, -1)])


def dsa(raw):
    z = zipfile.ZipFile(raw / "dsa.zip"); P = sorted(f for f in z.namelist() if re.search(r"a\d+/p\d+/s\d+\.txt$", f))
    W = np.stack([np.loadtxt(io.StringIO(z.read(f).decode()), delimiter=",") for f in P]); y = np.array([int(re.search(r"a(\d+)/p", f).group(1)) for f in P])
    assert W.shape[1:] == (125, 45); return [stats(W[:, :, 9 * u:9 * u + 9]) for u in range(5)], y


def har(raw):
    z = zipfile.ZipFile(raw / "har.zip")
    inner = [f for f in z.namelist() if f.endswith(".zip")]; z = zipfile.ZipFile(io.BytesIO(z.read(inner[0]))) if inner else z
    rd = lambda s: z.read(next(f for f in z.namelist() if f.endswith(s) and "__MACOSX" not in f)).decode()
    names = [l.split(" ", 1)[1].strip() for l in rd("/features.txt").splitlines() if l.strip()]
    X = np.vstack([np.loadtxt(io.StringIO(rd(f"{p}/X_{p}.txt"))) for p in ("train", "test")]); y = np.concatenate([np.loadtxt(io.StringIO(rd(f"{p}/y_{p}.txt")), dtype=int) for p in ("train", "test")])
    g = lambda *pre: X[:, [i for i, n in enumerate(names) if n.startswith(pre)]]
    return [g("tBodyAcc"), g("tGravityAcc"), g("tBodyGyro"), g("fBodyAcc", "fBodyBodyAcc"), g("fBodyGyro", "fBodyBodyGyro")], y


def sample(X, y, n, seed=0):
    i = np.sort(np.random.default_rng(seed).permutation(len(y))[:n]); return X[i], y[i]


def crop(raw):
    z = zipfile.ZipFile(raw / "crop.zip"); n = [f for f in z.namelist() if f.lower().endswith((".txt", ".csv")) and "__MACOSX" not in f]; n = max(n, key=lambda f: z.getinfo(f).file_size)
    with z.open(n) as f: A = np.loadtxt(io.TextIOWrapper(f), delimiter=",", skiprows=1, dtype=np.float32)
    assert A.shape[1] == 175; X, y = sample(A[:, 1:].astype(float), A[:, 0].astype(int), 10000)
    return [X[:, :49], X[:, 49:98], X[:, 98:136], X[:, 136:174]], y


def gas(raw):
    z = zipfile.ZipFile(raw / "gas.zip"); X, y = [], []
    for f in sorted(f for f in z.namelist() if f.endswith(".dat")):
        for l in z.read(f).decode().splitlines():
            t = l.split()
            if t: y.append(int(float(t[0].split(";")[0]))); X.append([float(v.split(":")[1]) for v in t[1:129]])
    X, y = sample(np.array(X), np.array(y), 10000); return [X[:, 32 * v:32 * v + 32] for v in range(4)], y


def fma(raw):
    import pandas as pd
    z = zipfile.ZipFile(raw / "fma.zip"); T = pd.read_csv(z.open("fma_metadata/tracks.csv"), index_col=0, header=[0, 1], low_memory=False); F = pd.read_csv(z.open("fma_metadata/features.csv"), index_col=0, header=[0, 1, 2], low_memory=False)
    k = T.index[T["set", "subset"] == "small"]; y = np.unique(T.loc[k, ("track", "genre_top")].astype(str), return_inverse=True)[1]; F = F.loc[k]; top = F.columns.get_level_values(0)
    return [F.loc[:, [t.startswith(p) for t in top]].to_numpy(float) for p in (("chroma",), ("mfcc",), ("spectral",), ("tonnetz",), ("rmse", "zcr"))], y


def bbc(raw):
    from scipy.io import mmread
    z = zipfile.ZipFile(raw / "bbcseg.zip"); D, M = [], []
    for s in range(1, 5):
        D.append(z.read(f"segment/bbc/bbc_seg{s}of4.docs").decode().split()); M.append(mmread(io.BytesIO(z.read(f"segment/bbc/bbc_seg{s}of4.mtx"))).tocsr().T.tocsr())
        assert M[-1].shape[0] == len(D[-1])
    k = sorted(set.intersection(*map(set, D))); lab = {}
    for l in z.read("segment/bbc/bbc.clist").decode().splitlines():
        if ":" in l:
            t, d = l.split(":"); lab.update({x.strip(): t.strip() for x in d.split(",")})
    cl = {re.sub(r"\D*$", "", a): b for a, b in lab.items()}; out = []
    for d, m in zip(D, M):
        i = {a: j for j, a in enumerate(d)}; A = np.asarray(m[[i[a] for a in k]].todense(), float); A = A[:, A.any(0)]
        A = np.log1p(A) * np.log(len(A) / (A > 0).sum(0)); out.append(A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12))
    return out, np.unique([lab[a] if a in lab else cl[a] for a in k], return_inverse=True)[1]


def cora(raw):
    import scipy.io as sio
    m = sio.loadmat(raw / "Cora.mat"); return [np.asarray(c, float) for c in m["X"].ravel()], m["y"].ravel().astype(int)


def mat(raw, name, lab):
    import scipy.io as sio
    m = sio.loadmat(raw / name); y = m[lab].ravel().astype(int); return [np.asarray(c, float) if len(c) == len(y) else np.asarray(c, float).T for c in m["X"].ravel()], y


def leaves(raw): return mat(raw, "100Leaves.mat", "y")
def prok(raw): return mat(raw, "Prokaryotic.mat", "y")
def scene15(raw): return mat(raw, "Scene-15.mat", "Y")
def landuse(raw): return mat(raw, "LandUse-21.mat", "Y")


def ads(raw):
    z = zipfile.ZipFile(raw / "ads.zip"); R = [l.split(",") for l in z.read("ad.data").decode().splitlines() if l.strip()]; y = np.array([r[-1].strip().startswith("ad") for r in R]).astype(int)
    A = np.array([[float(v) for v in r[4:-1]] for r in R]); b = np.cumsum([0, 457, 495, 472, 111, 19]); assert A.shape[1] == b[-1], A.shape
    return [A[:, b[i]:b[i + 1]] for i in range(5)], y


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--datasets", nargs="+", default=["dsa", "har", "crop", "gas", "fma", "bbc", "cora", "leaves", "prok", "scene15", "landuse", "ads"]); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for d in a.datasets:
        X, y = globals()[d](a.raw); assert all(len(x) == len(y) and np.isfinite(x).all() for x in X), d
        np.savez_compressed(a.out / f"{d}.npz", y=y, **{f"X{i}": x for i, x in enumerate(X)}); print(d, [x.shape for x in X], "classes", np.unique(y, return_counts=True)[1].tolist(), flush=True)
