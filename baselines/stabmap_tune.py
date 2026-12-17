import argparse, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alignimpute.metrics import clustering_metrics, kmeans_np
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--topology", required=True); ap.add_argument("--rscript", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--data-dir", type=Path, default=Path("data")); a = ap.parse_args()
real = a.topology == "natural"; GRID = [dict(nc=nc, scale=s) for s in ((False, True) if real else (True, False)) for nc in (50, 30, 20, 10)]
out = a.out / f"StabMap_{a.dataset}_{a.topology}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True); D = {(r["cfg_id"], r["seed"]): r for r in map(json.loads, open(out))} if out.exists() else {}
npz = a.data_dir / f"{a.dataset}.npz"; y = np.load(npz, allow_pickle=True)["y"]; K = len(np.unique(y)); W = Path(tempfile.mkdtemp(prefix="stabmap_", dir=".")); E = {}


def embed(c, ms):
    if (c, ms) not in E:
        d = W / f"m{ms}"
        if not d.exists(): subprocess.run([sys.executable, "-m", "alignimpute.stabmap_eval", "prep", "--data", str(npz), "--far", "0", "1", "--topology", a.topology, "--seed", str(ms), "--out", str(d)], check=True, capture_output=True)
        g = GRID[c]; r = subprocess.run([a.rscript, str(Path(__file__).resolve().parents[1] / "alignimpute/stabmap_run.R"), str(d), "all", "scale" if g["scale"] else "noscale", str(g["nc"])], capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-300:])
        f = d / ("embedding_all" + ("" if g["scale"] else "_noscale") + ("" if g["nc"] == 50 else f"_nc{g['nc']}") + ".csv"); X = np.loadtxt(f, delimiter=",", skiprows=1, dtype=str)
        i = np.array([int(s.strip('"')[1:]) for s in X[:, 0]]); Z = X[:, 1:].astype(float); E[c, ms] = (i, Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12))
    return E[c, ms]


def run(c, s):
    if (c, s) in D: return D[c, s]
    t = time.time(); r = dict(method="StabMap", dataset=a.dataset, topology=a.topology, cfg_id=c, cfg=GRID[c], seed=s)
    try: i, Z = embed(c, 0 if real else s); r.update(status="ok", **clustering_metrics(y[i], kmeans_np(Z, K, seed=s)[0]), n_scored=len(i))
    except Exception as e: r.update(status="failed", nmi=-1.0, error=str(e)[:300])
    r["seconds"] = round(time.time() - t, 1); D[c, s] = r; out.open("a").write(json.dumps(r) + "\n"); print(a.dataset, a.topology, c, s, round(r["nmi"], 4), r["seconds"], flush=True); return r


best = max(range(8), key=lambda c: run(c, 0)["nmi"])
for s in range(1, 6): run(best, s)
shutil.rmtree(W)
