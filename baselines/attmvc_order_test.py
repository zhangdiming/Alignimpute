from pathlib import Path
import sys, subprocess, json, os
import numpy as np, scipy.io as sio
sys.path.insert(0, "."); sys.path.insert(0, "baselines")
import attmvc_port as P
from alignimpute.metrics import clustering_metrics, kmeans_np
REPO = str(Path(os.environ.get("ALIGNIMPUTE_EXTERNAL", Path(__file__).resolve().parents[1] / "external")) / "ATTMVC"); OCT = os.environ.get("OCTAVE", "octave"); W = os.path.abspath("results/att_order"); os.makedirs(W, exist_ok=True)
import shutil; OC = W + "/code"; shutil.copytree(REPO + "/func", OC + "/func", dirs_exist_ok=True)
open(OC + "/ATTMVC.m", "w").write(open(REPO + "/ATTMVC.m", encoding="utf8").read().replace("zeros(V, 0)", "zeros(V, 1)"))
DRV = """addpath('%s'); addpath('%s/func'); load('%s'); p.mu0=mu0; p.lambda=lam; p.beta=1; p.delta=0.3; p.maxIter=30; p.tol=1e-4; p.k=K; p.mu=1e-5; p.rho=1e-4; p.m=m; p.max_mu=10e10; p.max_rho=10e10; p.cont_factor=2; p.hard_permutation=false; p.bTTR=true;
[Y,it]=ATTMVC(X,m,p); save('-v7','%s','Y','it');"""
ms = lambda x: (lambda s: (x - x.mean(1, keepdims=True)) / np.where(s > 0, s, 1))(x.std(1, ddof=1, keepdims=True))
def octave(X, m, lam, mu0, K, tag):
    C = np.empty((1, len(X)), object)
    for v, x in enumerate(X): C[0, v] = ms(x)
    sio.savemat(f"{W}/{tag}.mat", dict(X=C, m=float(m), lam=float(lam), mu0=float(mu0), K=float(K))); open(f"{W}/{tag}.m", "w").write(DRV % (OC, OC, f"{W}/{tag}.mat", f"{W}/{tag}_out.mat"))
    r = subprocess.run([os.path.expanduser("~/miniconda3/bin/conda"), "run", "-n", "octave", "octave", "--no-gui", "--quiet", f"{W}/{tag}.m"], capture_output=True, text=True, cwd=W)
    if r.returncode: print(r.stderr[-800:]); return None
    return sio.loadmat(f"{W}/{tag}_out.mat")["Y"]
def score(Y, y, K): return clustering_metrics(y, kmeans_np(P.spectral_rows(Y, K), K, seed=0)[0])
D = {}
d = sio.loadmat(REPO + "/dataset/NGs.mat"); D["NGs"] = ([np.asarray(x.todense() if hasattr(x, "todense") else x, float).T for x in d["X"].ravel()], np.unique(d["gt"].ravel(), return_inverse=True)[1], 2, 1.0, 100.0)
d = np.load("data/handwritten.npz"); D["handwritten (complete)"] = ([np.asarray(d[f"X{i}"], float) for i in range(6)], d["y"], 4, 0.1, 100.0)
for name, (X, y, mk, lam, mu0) in D.items():
    K = len(np.unique(y)); print(name, "classes stored in order:", bool((np.diff(y) >= 0).all()), flush=True)
    if name.startswith("hand"): X = [(x - x.mean(0)) / (x.std(0) + 1e-8) for x in X]
    for tag, p in (("stored", np.arange(len(y))), ("perm0", np.random.default_rng(0).permutation(len(y))), ("perm1", np.random.default_rng(1).permutation(len(y)))):
        Xp = [x[p] for x in X]; Y = P.attmvc(Xp, mk * K, lam, mu0, .3)[0]; print("  ", tag, "port", {k: round(v, 3) for k, v in score(Y, y[p], K).items()}, flush=True)
        if os.path.exists(OCT) and tag != "perm1":
            O = octave(Xp, mk * K, lam, mu0, K, name[:3] + tag)
            if O is not None: print("  ", tag, "ATTMVC.m in Octave", {k: round(v, 3) for k, v in score(O, y[p], K).items()}, "relative difference of Y", float(np.linalg.norm(O - Y) / np.linalg.norm(O)), flush=True)
