from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np
from .rule import ALC, IMC, POL, choose, evaluate, retro, runs

H = (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99); R = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7); CAND = ALC + IMC; NB = 10000


def cand(s): return {k: s["nmi"][k] for k in CAND if k in s["nmi"]}
def gap(s, imc=IMC): c = s["nmi"]; return max(c[k] for k in ALC if k in c) - max(c[k] for k in imc)
def regret(s, m): return max(cand(s).values()) - s["nmi"][m]
def macro(S, x):
    g = [s["group"] for s in S]; return float(np.mean([np.mean([v for v, k in zip(x, g) if k == u]) for u in sorted(set(g))]))


def boot(S, x, seed=0):
    g = np.array([s["group"] for s in S]); u = sorted(set(g)); m = np.array([np.mean(np.asarray(x)[g == k]) for k in u]); rng = np.random.default_rng(seed)
    b = m[rng.integers(len(u), size=(NB, len(u)))].mean(1); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def grid(S, key="r"):
    return {(h, r): [regret(s, choose(s, h, r, key)[1]) for s in S] for h in H for r in R}


def lodo(S, key="r"):
    G = grid(S, key); g = np.array([s["group"] for s in S]); out = np.zeros(len(S)); pick = {}
    for u in sorted(set(g)):
        T = [i for i in range(len(S)) if g[i] != u]; sc = {k: macro([S[i] for i in T], [v[i] for i in T]) for k, v in G.items()}
        b = min(sc, key=lambda k: (round(sc[k], 6), abs(k[0] - .9) + abs(k[1] - .5))); pick[u] = b
        for i in np.where(g == u)[0]: out[i] = G[b][i]
    return out, pick


def refit_boot(S, n=2000, seed=0):
    G = grid(S); g = np.array([s["group"] for s in S]); u = sorted(set(g)); K = list(G); M = np.array([[np.mean(np.array(G[k])[g == q]) for q in u] for k in K]); rng = np.random.default_rng(seed)
    pick = [K[int(np.argmin(M[:, rng.integers(len(u), size=len(u))].mean(1) + 1e-6 * np.array([abs(k[0] - .9) + abs(k[1] - .5) for k in K])))] for _ in range(n)]
    h = np.array([p[0] for p in pick]); r = np.array([p[1] for p in pick]); return dict(h=(float(np.percentile(h, 2.5)), float(np.percentile(h, 97.5))), r=(float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))))


def effects(S, fn=gap):
    g = np.array([s["group"] for s in S]); h = np.array([s["h"] for s in S]); r = np.array([s["r"] for s in S]); y = np.array([fn(s) for s in S]); u = sorted(set(g))
    X = np.c_[h - .9, r - .5, (h - .9) * (r - .5)]
    def fit(idx):
        A, b = [], []
        for k in idx: q = g == k; A.append(X[q] - X[q].mean(0)); b.append(y[q] - y[q].mean())
        return np.linalg.lstsq(np.vstack(A), np.hstack(b), rcond=None)[0]
    rng = np.random.default_rng(0); B = np.array([fit(rng.choice(u, len(u))) for _ in range(2000)]); return fit(u), np.percentile(B, [2.5, 97.5], axis=0)


def loo_sign(S):
    g = np.array([s["group"] for s in S]); y = np.array([gap(s) >= 0 for s in S]); F = {"h": [s["h"] for s in S], "r": [s["r"] for s in S], "h*r": [s["h"] * s["r"] for s in S]}; out = {"majority": 0}
    for u in set(g): t = g == u; out["majority"] += int((y[t] == (y[~t].mean() >= .5)).sum())
    for k, x in F.items():
        x = np.array(x); n = 0
        for u in set(g):
            t = g == u; c = np.unique(x[~t]); c = np.r_[c[0] - 1, (c[1:] + c[:-1]) / 2, c[-1] + 1]; a = [((x[~t] < q) == y[~t]).mean() for q in c]; q = c[int(np.argmax(a))]; n += int(((x[t] < q) == y[t]).sum())
        out[k] = n
    return out, len(S)


def collect(B, metric="nmi"):
    ok = lambda s: all(m in s["nmi"] for m in ("L1", *IMC))
    P = dict(sub=retro(B), e1=runs(B, "e1", "E1", metric=metric), e1real=[s for s in runs(B, "e1real", "E1 real", metric=metric)], e4d=runs(B, "e4d", "E4d", metric=metric), e4e=runs(B, "e4e", "E4e", metric=metric), e4b=runs(B, "e4b", "E4b", metric=metric), e4a=runs(B, "e4a", "E4a", metric=metric))
    for k, v in P.items():
        P[k] = [s for s in v if ok(s)]
        for s in P[k]: s["r_known"] = s["r"] == s["r"]; s["r"], s["rw"] = (s["r"] if s["r_known"] else 0.0), (s["rw"] if s["rw"] == s["rw"] else 0.0)
    P["new"] = P["e1"] + [s for s in P["e1real"] if "|" in s["spec"]] + P["e4a"] + P["e4b"] + P["e4d"] + P["e4e"]; P["newreal"] = [s for s in P["new"] if s["group"] in ("PBMC", "BMMC", "TCGA", "Cortex", "Cell lines")]
    return P


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", type=Path, default=Path("../build")); a = ap.parse_args(); P = collect(a.build)
    for k in ("sub", "e1", "e1real", "e4e", "e4b", "e4a", "e4d", "new", "newreal"):
        S = P[k]
        if not S: continue
        ng = len({s["group"] for s in S}); al = [regret(s, choose(s, h0=9)[1]) for s in S]; print(f"== {k}: {len(S)} settings, {ng} sources, {sum(choose(s)[0] == 'impute' for s in S)} pivots, alignment ahead in {sum(gap(s) >= 0 for s in S)}")
        for p, f in POL.items():
            e = evaluate(S, f); x = [regret(s, f(s)[1]) for s in S]; df = [b - c for b, c in zip(x, al)]; ci = boot(S, df) if ng > 2 else (float("nan"),) * 2
            print(f"   {p:34s} NMI {e['nmi']:5.1f} regret {e['regret']:4.1f} macro {macro(S, x):4.1f} largest {e['worst']:5.1f} family {100 * e['family']:3.0f}% | minus always align {macro(S, df):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        if ng > 2:
            o, pk = lodo(S); df = [b - c for b, c in zip(o, al)]; print("   thresholds refitted leave one source out: macro regret %.2f, minus always align %+.2f [%+.2f, %+.2f]" % (macro(S, o), macro(S, df), *boot(S, df)), pk); print("   bootstrap of the best thresholds", refit_boot(S)); print("   sign", loo_sign(S))
            b, ci = effects(S); print("   gap per 0.1 of coverage, of r, interaction", np.round([b[0] / 10, b[1] / 10, b[2] / 100], 2), np.round(ci / np.array([10, 10, 100]), 2).tolist())
