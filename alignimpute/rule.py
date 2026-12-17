from __future__ import annotations
import argparse, glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .family_analysis import ALIGN, IMPUTE, bench_settings, best, mean, real_settings, shift_settings
from .results import load, loads

H0, R0 = 0.9, 0.5
DS = ("handwritten", "caltech101_7", "caltech101_20", "outdoorscene", "aloi")
SRC = {"pbmc_mimitou": "PBMC", "bmmc_site1": "BMMC", "bmmc_all": "BMMC", "tcga_legacy9": "TCGA", "tcga_pancan": "TCGA", "cortex_stage2": "Cortex", "cortex_stage2_no3c": "Cortex", "depmap9": "Cell lines"}


def retro(B):
    S = {**real_settings(B), **bench_settings(B), **shift_settings(B)}; out = []
    kn = defaultdict(list); [kn[r["kind"], r["name"]].append(r["knn"]) for r in load(B / "r1/knn_heldout.jsonl")]

    def lr(kind, name):
        if kind == "real": R = loads(B / f"r1/norm/main/lrimp_real_{name}_s[0-9]*.jsonl")
        else:
            ds = next(d for d in DS if name.startswith(d)); t, _, lv = name[len(ds) + 1:].partition("_"); R = [x for x in loads(B / (f"r1/norm/main/lrimp_bench_{ds}_s[0-9]*.jsonl" if kind == "bench" else f"r1/norm/main/lrimp_shift_{ds}_{lv}_s[0-9]*.jsonl")) if x["topology"] == {"chain": "chain", "thin05": "chain-sweep-0.05"}[t]]
        return float(np.mean([min(x["heldout_err"].values()) for x in R]))
    for (kind, name), (r, dg) in S.items():
        R = load(B / f"r1/hub_existing/{kind}_{name}.jsonl"); assert R, (kind, name); m = lambda k: float(np.mean([x[k] for x in R]))
        ds = name if kind == "real" else next(d for d in DS if name.startswith(d))
        out.append(dict(exp="submitted", kind=kind, name=name, group=SRC.get(ds, ds), h=m("hub_cov"), r=m("hub_r2"), rw=m("hub_r2_weighted"), diam=m("diameter"), comps=1, min_edge=m("min_edge"), raw=kind != "real", nmi={k: v for k, v in r.items() if v == v}, heldout=dict(Kimp=float(np.mean(kn[kind, name])), LRimp=lr(kind, name))))
    return out


def control(B, sub, metric="nmi"):
    N = defaultdict(lambda: defaultdict(dict))
    for f in sorted(glob.glob(str(B / f"r1/norm/{sub}/*.jsonl"))):
        for r in load(Path(f)): N[r["data"], r["spec"], "" if r["tag"] == "-" else r["tag"]][r["method"]][r["seed"]] = r[metric]
    return N


def runs(B, sub, exp, spec_ok=lambda s: True, metric="nmi"):
    G = defaultdict(list); out = []; N = control(B, sub, metric)
    for f in glob.glob(str(B / f"r1/{sub}/*.jsonl")):
        for r in load(Path(f)):
            if spec_ok(r["spec"]): G[r["data"], r["spec"], r["tag"]].append(r)
    for (d, s, t), R in sorted(G.items()):
        nm, hd = defaultdict(dict), defaultdict(dict)
        for r in R:
            nm[r["method"]][r["seed"]] = r[metric]
            if "heldout" in r: hd[r["method"]][r["seed"]] = r["heldout"]
        for m_, v in N.get((d, s, t), {}).items():
            assert len(v) >= len({r["seed"] for r in R}), (d, s, t, m_, sorted(v)); nm[m_] = v
        one = {r["seed"]: r for r in R}.values(); m = lambda k: float(np.mean([x[k] for x in one]))
        out.append(dict(exp=exp, kind="run", name=f"{d} {s} {t}".strip(), data=d, spec=s, tag=t, group=SRC.get(d, d), h=m("hub_cov"), r=m("hub_r2"), rw=m("hub_r2_weighted"), diam=m("diameter"), comps=m("n_components"), min_edge=m("min_edge"),
                        raw=d not in SRC, nmi={k: mean(v) for k, v in nm.items()}, nseed=len(one), heldout={k: float(np.mean(list(v.values()))) for k, v in hd.items()}))
    return out


ALC, IMC = ("L1", "S"), ("Kimp", "LRimp", "Kimpn", "LRimpn")


def choose(s, h0=H0, r0=R0, key="r", step=True):
    pivot = s["h"] >= h0 and s[key] >= r0
    if pivot: hd = s["heldout"]; return "impute", ("LRimp" if "LRimp" not in hd or "Kimp" not in hd else min(("Kimp", "LRimp"), key=hd.get)) + ("n" if step else "")
    return "align", ("S" if s["diam"] >= 3 and s["raw"] and "S" in s["nmi"] else "L1")


def evaluate(S, fn, imc=IMC):
    sel, reg, ok, gaps = [], [], [], []
    for s in S:
        fam, m = fn(s); c = {k: s["nmi"][k] for k in (*ALC, *imc, m) if k in s["nmi"]}; al = max(c[k] for k in ALC if k in c); im = max(c[k] for k in imc); sel.append(s["nmi"][m]); reg.append(max(c.values()) - s["nmi"][m]); ok.append((al >= im) == (fam == "align")); gaps.append(al - im)
    return dict(n=len(S), nmi=float(np.mean(sel)), regret=float(np.mean(reg)), worst=float(np.max(reg)), within2=float(np.mean(np.array(reg) <= 2)), family=float(np.mean(ok)))


POL = {"R0": choose, "R0 weighted": lambda s: choose(s, key="rw"), "always L1": lambda s: ("align", "L1"), "always align (S on chains)": lambda s: choose(s, h0=9), "always LRimp": lambda s: ("impute", "LRimpn"), "always Kimp": lambda s: ("impute", "Kimpn"), "always LRimp, no step": lambda s: ("impute", "LRimp"), "always Kimp, no step": lambda s: ("impute", "Kimp"), "R0, no step": lambda s: choose(s, step=False),
       "always impute (held-out choice)": lambda s: choose(s, h0=-1, r0=-9), "coverage only (h >= 0.9)": lambda s: choose(s, r0=-9), "predictability only": lambda s: choose(s, h0=-1),
       "held-out error only": lambda s: choose(s, h0=-1, r0=-9)}


def host_on_raw(s): return "align", ("S" if s["raw"] and "S" in s["nmi"] else "L1")


POL["post hoc: always align, host on raw"] = host_on_raw
POL["post hoc: rule, host on raw"] = lambda s: choose(s) if choose(s)[0] == "impute" else host_on_raw(s)


def show(title, S):
    if not S: return
    print(f"== {title}: {len(S)} settings, pivot in {sum(choose(s)[0] == 'impute' for s in S)}")
    for k, f in POL.items():
        e = evaluate(S, f); print(f"   {k:34s} NMI {e['nmi']:5.1f}  regret mean {e['regret']:4.1f} largest {e['worst']:5.1f}  within 2 points {100 * e['within2']:3.0f}%  better family {100 * e['family']:3.0f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", type=Path, default=Path("../build")); ap.add_argument("-v", action="store_true"); a = ap.parse_args(); B = a.build
    S = retro(B); show("submitted, all", S)
    for k in ("real", "bench", "shift"): show("submitted, " + k, [s for s in S if s["kind"] == k])
    for sub, e in (("e1", "E1 benchmarks"), ("e1real", "E1 real"), ("e4b", "E4b cell lines"), ("e4a", "E4a BMMC all sites"), ("e4e", "E4e sub-assemblies")):
        T = [s for s in runs(B, sub, e) if all(m in s["nmi"] for m in ("L1", "Kimp", "LRimp"))]; show(e, T)
        if a.v:
            for s in T: print("      ", s["name"], f"h {s['h']:.2f} r {s['r']:.2f} rw {s['rw']:.2f} diam {s['diam']:.0f} comps {s['comps']:.0f}", {k: round(v, 1) for k, v in s["nmi"].items()}, choose(s))
