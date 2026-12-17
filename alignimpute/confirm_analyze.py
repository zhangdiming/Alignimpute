from __future__ import annotations
import argparse, glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

IMP = {"frozen": ("Kimp", "LRimp"), "strict": ("Kimp", "LRimp", "Kimpn", "LRimpn"), "reduced": ("Kimpn", "LRimpn")}
NEED = ("L1", "S", "Kimp", "LRimp", "Kimpn", "LRimpn")


def collect(B, metric="nmi"):
    G = defaultdict(lambda: defaultdict(dict)); D = defaultdict(dict)
    for f in sorted(glob.glob(str(B / "r1/e7/*.jsonl"))):
        for r in map(json.loads, open(f)):
            k = (r["data"], r["spec"], r["tag"]); G[k][r["method"]][r["seed"]] = 100 * r[metric]; D[k][r["seed"]] = r; D[k].setdefault("held", {}).setdefault(r["method"], []).append(r.get("heldout", np.nan))
    out = []
    for k, m in sorted(G.items()):
        one = [v for s, v in D[k].items() if s != "held"]
        out.append(dict(data=k[0], spec=k[1], tag=k[2], h=np.mean([x["hub_cov"] for x in one]), r=np.mean([x["hub_r2"] for x in one]), diam=np.mean([x["diameter"] for x in one]), held={a: float(np.mean(b)) for a, b in D[k]["held"].items()},
                        nseed={a: len(b) for a, b in m.items()}, v={a: float(np.mean(list(b.values()))) for a, b in m.items()}))
    return out


def named(s, rule="R1"):
    if s["r"] >= .5 and s["h"] >= .9: return min(("Kimp", "LRimp"), key=s["held"].get)
    return "S" if rule == "R1" or s["diam"] >= 3 else "L1"


def interval(S, f):
    by = defaultdict(list); [by[s["data"]].append(f(s)) for s in S]; x = np.array([np.mean(v) for v in by.values()]); n = len(x)
    h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan; rng = np.random.default_rng(0); b = x[rng.integers(n, size=(10000, n))].mean(1)
    return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), blo=float(np.percentile(b, 2.5)), bhi=float(np.percentile(b, 97.5)), n=n, pos=int((x > 0).sum()), settings=len(S), spos=int(sum(f(s) > 0 for s in S)), by={k: float(np.mean(v)) for k, v in by.items()})


def endpoints(S):
    out = {}
    for lab, T in (("low", [s for s in S if s["r"] < .5]), ("high", [s for s in S if s["r"] >= .5]), ("all", S)):
        if not T: continue
        for iv, I in IMP.items():
            im = lambda s: max(s["v"][m] for m in I)
            out[lab, iv, "P1"] = interval(T, lambda s: max(s["v"]["L1"], s["v"]["S"]) - im(s)); out[lab, iv, "P2"] = interval(T, lambda s: s["v"][named(s)] - im(s))
            out[lab, iv, "linear"] = interval(T, lambda s: s["v"]["L1"] - im(s)); out[lab, iv, "host"] = interval(T, lambda s: s["v"]["S"] - im(s))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--build", type=Path, default=Path("../build")); a = ap.parse_args()
    for q in ("nmi", "ari", "acc"):
        S = collect(a.build, q); miss = [(s["data"], s["spec"], s["tag"], {m: s["nseed"].get(m, 0) for m in NEED if s["nseed"].get(m, 0) < 5}) for s in S if any(s["nseed"].get(m, 0) < 5 for m in NEED)]
        S = [s for s in S if all(m in s["v"] for m in NEED)]; print(f"== {q}: {len(S)} settings of {len({s['data'] for s in S})} data sets; incomplete {len(miss)} {miss[:6]}")
        if q == "nmi":
            for s in S: print(f"  {s['data']:8s} {s['spec']:14s} {s['tag']:5s} h {s['h']:.2f} r {s['r']:.2f} | " + " ".join(f"{m} {s['v'][m]:5.1f}" for m in NEED))
        for k, e in endpoints(S).items(): print(f"  {' '.join(k):22s} {e['mean']:+6.2f} t [{e['lo']:+.2f}, {e['hi']:+.2f}] boot [{e['blo']:+.2f}, {e['bhi']:+.2f}] data sets + {e['pos']}/{e['n']} settings + {e['spos']}/{e['settings']}", {a: round(b, 1) for a, b in e["by"].items()} if k[2] in ("P1", "P2") else "")


if __name__ == "__main__":
    main()
