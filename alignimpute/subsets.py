import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np
from .topology import components


def eligible(M, y):
    V = M.shape[1]; out = []
    for s in range(3, V):
        for k in combinations(range(V), s):
            m = M[:, k]; o = m.any(1); m = m[o].astype(int); N = m.T @ m
            if 0 < (N[np.triu_indices(s, 1)] == 0).sum() < s * (s - 1) // 2 and (np.unique(y[o], return_counts=True)[1] >= 50).sum() >= 2:
                A = N > 0; comps = components(N); D = np.where(A, 1, 99); np.fill_diagonal(D, 0)
                for a in range(s): D = np.minimum(D, D[:, [a]] + D[[a], :])
                e = N[np.triu_indices(s, 1)]; out.append(dict(views=list(k), n=int(o.sum()), K=int(len(np.unique(y[o]))), hub_coverage=round(float(m.mean(0).max()), 3), components=len(comps),
                                                           diameter=int(D[D < 99].max()), min_edge=int(e[e > 0].min()), zero_pairs=int((e == 0).sum())))
    return out


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2]); R = []
    for f in ("cortex_stage2", "tcga_legacy9"):
        d = np.load(src / f"{f}.npz", allow_pickle=True); E = eligible(d["mask"].astype(bool), d["y"]); print(f, "eligible", len(E), "disconnected", sum(e["components"] > 1 for e in E))
        if f == "tcga_legacy9":
            rng = np.random.default_rng(0); by = {}; [by.setdefault(len(e["views"]), []).append(e) for e in E]; pick = []; pools = {k: list(rng.permutation(len(v))) for k, v in by.items()}
            while len(pick) < 40:
                for k in sorted(by):
                    if pools[k] and len(pick) < 40: pick.append(by[k][pools[k].pop()])
            E = pick
        R += [dict(data=f, **e) for e in E]
    out.write_text(json.dumps(R, indent=0)); h = np.array([r["hub_coverage"] for r in R])
    print(len(R), "settings; hub coverage", np.percentile(h, [0, 25, 50, 75, 100]), "diameter", np.bincount([r["diameter"] for r in R]), "components", np.bincount([r["components"] for r in R]), "smallest edge < 32:", sum(r["min_edge"] < 32 for r in R))
