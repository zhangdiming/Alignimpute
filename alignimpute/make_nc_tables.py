from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import family_analysis as FA
from .results import f1, old_baselines

REAL_CANON = [("cortex_stage2", "Cortex 6"), ("cortex_stage2_no3c", "Cortex 5"), ("tcga_legacy9", "TCGA 9"), ("tcga_pancan", "PanCan"),
              ("pbmc_mimitou", "PBMC"), ("bmmc_site1", "BMMC")]
REAL = [("pbmc_mimitou", "PBMC"), ("bmmc_site1", "BMMC"), ("tcga_pancan", "PanCan"), ("cortex_stage2_no3c", "Cortex 5"),
        ("cortex_stage2", "Cortex 6"), ("tcga_legacy9", "TCGA 9")]
ROWS = [("No graph alignment", [("Unaligned consensus", "PCAcat"), ("Contrastive host", "A")]),
        ("Imputation", [("kNN imputation + $k$-means", "Kimp"), ("kNN imputation + fusion step", "Kimpn"), ("Low-rank imputation + $k$-means", "LRimp"), ("Low-rank imputation + fusion step", "LRimpn"), ("Host on imputed views", "Aimp"), ("RecFormer", "RecFormer")]),
        ("Deep IMVC", [("FreeCSL", "FreeCSL"), ("DVIMC", "DVIMC"), ("GHICMC", "GHICMC")]),
        ("Alignment", [("StabMap", "StabMap"), ("Joint WP, in loop", "Cwp"), ("Host, in-loop sync.", "S"), ("Linear graph sync.", "L1"),
                       ("Linear-sync first assignment", "ALw")])]
OOM = {("GHICMC", "bmmc_site1")}


def wrap(L):
    return [r"\resizebox{\textwidth}{!}{" + x if x.startswith(r"\begin{tabular}") else (x + "}" if x == r"\end{tabular}" else x) for x in L]


def table_real(B, key):
    S = FA.real_settings(B, key); diag = {g: S[("real", g)][1] for g, _ in REAL}; V = {g: S[("real", g)][0] for g, _ in REAL}
    RAW = FA.real_settings(B, key, raw=True); SD = {g: {v: 100 * np.std(list(d.values()), ddof=1) if len(d) > 1 else float("nan") for v, d in RAW[("real", g)][0].items()} for g, _ in REAL}
    best = {g: max(v for v in V[g].values() if v == v) for g, _ in REAL}
    L = [r"\begin{table}[!htbp]",
         rf"\caption{{Real co-observation graphs ({key.upper()} $\times100$; ten seeds for the methods of our framework (five for the trained hosts on PanCan) and for kNN and low-rank imputation, five for the published deep IMVC methods; StabMap, linear graph synchronisation and kNN imputation are deterministic up to the $k$-means seed). Fusion step: the filled-in views are reduced and scaled like the views of linear graph synchronisation before $k$-means (Section~{'\\ref*{M-sec:fusion}' if key == 'acc' else '\\ref{sec:fusion}'}). $\pm$: standard deviation over seeds. Bold: best mean per column; --: not run (joint WP is too slow beyond about 5\,000 instances); OOM: out of memory on an 80\,GB GPU. Bottom: label-free descriptors of each graph.}}",
         rf"\label{{tab:real{key}}}", r"\centering\footnotesize\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{l" + "c" * len(REAL) + "}", r"\toprule",
         "Method & " + " & ".join(n for _, n in REAL) + r"\\", r"\midrule"]
    for fam, rows in ROWS:
        L.append(r"\multicolumn{" + str(1 + len(REAL)) + r"}{l}{\textit{" + fam + "}}" + r"\\")
        for i, (name, v) in enumerate(rows):
            cells = []
            for g, _ in REAL:
                x = V[g].get(v, float("nan"))
                if (v, g) in OOM: cells.append("OOM"); continue
                s = "--" if x != x else f1(x)
                if x == x and abs(x - best[g]) < 1e-9: s = r"\textbf{" + s + "}"
                sd = SD[g].get(v, float("nan"))
                if x == x and sd == sd: s += r"{\scriptsize$\pm$" + f"{sd:.1f}" + "}"
                cells.append(s)
            L.append(r"\hspace{0.6em}" + name + " & " + " & ".join(cells) + r"\\")
        L.append(r"\midrule")
    for name, k, fmt in (("hub coverage", "hub_cov", "{:.2f}"), ("diameter", "diameter", "{:.0f}")):
        L.append(r"\textit{" + name + "} & " + " & ".join(fmt.format(diag[g][k]) for g, _ in REAL) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return wrap(L)


UALIGN = ("L1", "ALw", "S")
UIMPUTE = FA.KM4
NOSTEP = ("Kimpn", "LRimpn")


def rows_all(B):
    S = {**FA.real_settings(B), **FA.bench_settings(B), **FA.shift_settings(B)}
    out = []
    for (kind, name), (r, dg) in S.items():
        ba, bi = FA.best(r, FA.ALIGN), FA.best(r, FA.IMPUTE)
        ugap, ugap0 = (max(r[k] for k in UALIGN) - max(r[k] for k in UIMPUTE if k not in no) for no in ((), NOSTEP))
        bi0 = FA.best(r, [k for k in FA.IMPUTE if k not in NOSTEP])
        out.append(dict(kind=kind, name=name, gap=ba[0] - bi[0], gap0=ba[0] - bi0[0], ugap=ugap, ugap0=ugap0, ba=ba, bi=bi, bi0=bi0, r=r, **dg))
    return out


NAMES = {"L1": "linear sync.", "StabMap": "StabMap", "ALw": "lin.-sync. first assignment", "S": "host, in-loop sync.", "Cwp": "joint WP", "A2": "joint WP (post hoc)",
         "Kimp": "kNN", "Kimpn": "kNN, fusion step", "LRimp": "low-rank", "LRimpn": "low-rank, fusion step", "Aimp": "host on imputed views", "RecFormer": "RecFormer"}
DSN = {"handwritten": "HandWritten", "caltech101_7": "Caltech101-7", "caltech101_20": "Caltech101-20"}


def rule_rows(B):
    from .rule import choose, retro
    out = {}
    for s in retro(B):
        if s["kind"] in ("real", "bench"): m = choose(s)[1]; out[s["kind"], s["name"]] = (m, s["nmi"][m], s["h"], s["r"])
    return out


def gap_rows(B):
    order = {g: i for i, (g, _) in enumerate(REAL)}; X = rows_all(B); return sorted([x for x in X if x["kind"] == "real"], key=lambda x: order[x["name"]]) + [x for x in X if x["kind"] == "bench"]


def table_gap(B):
    R = gap_rows(B); U = rule_rows(B); names = dict(REAL)
    L = [r"\begin{table}[!htbp]",
         r"\caption{Left: best alignment method against best imputation method (NMI $\times100$), chosen per setting with labels. The imputation candidates include kNN and low-rank imputation with and without the fusion step (Section~\ref{sec:fusion}). Gap: best alignment minus best imputation, and the same gap when the step is not available to imputation. Middle: three choices that use no labels, linear graph synchronisation, low-rank imputation with the step, and the rule of Section~\ref{sec:rule}. Right: hub coverage $h$, predictability $r$ of the other views from the hub, and diameter.}",
         r"\label{tab:gap}", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}l lc lc rr ccc ccc@{}}", r"\toprule",
         r" & \multicolumn{6}{c}{best method of each family, chosen with labels} & \multicolumn{3}{c}{chosen without labels} & & &\\", r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}",
         r" & \multicolumn{2}{c}{alignment} & \multicolumn{2}{c}{imputation} & \multicolumn{2}{c}{gap} & linear & low-rank & rule & & &\\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Setting & method & NMI & method & NMI & & no step & sync. & with step & & $h$ & $r$ & diam.\\", r"\midrule"]
    for x in R:
        if x["kind"] == "real":
            nm = names[x["name"]]
        else:
            d, t = x["name"].rsplit("_", 1); nm = DSN[d] + (" chain" if t == "chain" else " thin")
        u = U[x["kind"], x["name"]]
        L.append(f"{nm} & {NAMES[x['ba'][1]]} & {x['ba'][0]:.1f} & {NAMES[x['bi'][1]]} & {x['bi'][0]:.1f} & ${x['gap']:+.1f}$ & ${x['gap0']:+.1f}$ & {x['r']['L1']:.1f} & {x['r']['LRimpn']:.1f} & {u[1]:.1f} & {x['hub_cov']:.2f} & {u[3]:.2f} & {x['diameter']:.0f}" + r"\\")
        if x["kind"] == "real" and x["name"] == REAL[-1][0]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return wrap(L)


def stats(B):
    R = rows_all(B); out = []
    def macro(name, val): out.append(rf"\newcommand{{\{name}}}{{{val}}}")
    groups = {"Real": (("real",), "gap"), "RealBench": (("real", "bench"), "gap"), "Uni": (("real", "bench", "shift"), "ugap"), "RealBenchNs": (("real", "bench"), "gap0"), "UniNs": (("real", "bench", "shift"), "ugap0")}
    for gname, (kinds, gk) in groups.items():
        X = [x for x in R if x["kind"] in kinds and x[gk] == x[gk] and "imputability" in x]
        macro(f"n{gname}", len(X))
        for k, kn in (("imputability", "Imp"), ("hub_cov", "Hub"), ("diameter", "Diam"), ("nonedge_frac", "Nonedge"), ("lambda2", "Lam")):
            rho, p = spearmanr([x[k] for x in X], [x[gk] for x in X])
            macro(f"rho{kn}{gname}", f"{rho:+.2f}"); macro(f"p{kn}{gname}", f"={p:.2g}" if p >= 1e-3 else r"<10^{-3}")
        imp = np.array([x["imputability"] for x in X]); win = np.array([x[gk] < 0 for x in X]); c = 0
        for i in range(len(X)):
            m = np.ones(len(X), bool); m[i] = False; cand = np.unique(imp[m])
            t = cand[int(np.argmax([np.mean((imp[m] > tt) == win[m]) for tt in cand]))]; c += (imp[i] > t) == win[i]
        macro(f"loo{gname}", f"{c}/{len(X)}"); macro(f"maj{gname}", f"{max(win.mean(), 1 - win.mean()):.2f}")
    RAW = FA.real_settings(B, "nmi", raw=True); gs = [g for g, _ in REAL_CANON]
    meths = [v for _, rs in ROWS for _, v in rs]
    nb = 2000
    def boot(paired):
        rng = np.random.default_rng(0); mx = {v: [] for v in meths}; first = {v: 0 for v in meths}; boot.fallback = 0; boot.fbres = 0
        for _ in range(nb):
            M = {}; fb = 0
            for g in gs:
                M[g] = {}; common = rng.integers(0, 10, 10)
                for v in meths:
                    d = RAW[("real", g)][0].get(v, {})
                    if not d: continue
                    if paired:
                        pick = [d[k] for k in common if k in d]
                        if not pick:
                            ks = list(d); pick = [d[ks[i]] for i in rng.integers(0, len(ks), len(ks))]; fb += 1
                    else:
                        vals = list(d.values()); pick = [vals[i] for i in rng.integers(0, len(vals), len(vals))]
                    M[g][v] = 100 * float(np.mean(pick))
            boot.fallback += fb; boot.fbres += fb > 0
            bests = {g: max(M[g].values()) for g in gs}
            cur = {v: max(bests[g] - M[g][v] for g in gs if v in M[g]) for v in meths if any(v in M[g] for g in gs)}
            for v, c in cur.items(): mx[v].append(c)
            first[min(cur, key=cur.get)] += 1
        return mx, first
    for tag, paired in (("", True), ("Ind", False)):
        mx, first = boot(paired); print("bootstrap, first by largest shortfall", tag, {v: n for v, n in first.items() if n})
        for v, k in (("L1", "lOne"), ("LRimpn", "lrStep")): lo, hi = np.percentile(mx[v], [2.5, 97.5]); macro(f"{k}MaxLo{tag}", f"{lo:.1f}"); macro(f"{k}MaxHi{tag}", f"{hi:.1f}"); macro(f"{k}MostRobust{tag}", f"{100 * first[v] / nb:.0f}")
        if paired: macro("bootFallbackRes", boot.fbres); macro("bootFallback", boot.fallback); macro("bootN", f"{nb:,}".replace(",", r"\,"))
        lo2 = min(np.percentile(mx[v], 2.5) for v in meths if v not in ("L1", "LRimpn") and mx[v]); macro(f"otherMaxLo{tag}", f"{lo2:.1f}")
    rng = np.random.default_rng(0)
    def src(x):
        n = x["name"]
        if x["kind"] == "real":
            return "cortex" if n.startswith("cortex") else n
        return n.split("_chain")[0].split("_thin")[0]
    def merged(x):
        g = src(x); return "caltech101" if g.startswith("caltech101") else ("tcga" if g.startswith("tcga") else g)
    ci = {}
    for gname, (kinds, gk, sf) in {"RealBench": (("real", "bench"), "gap", src), "Uni": (("real", "bench", "shift"), "ugap", src),
                                   "RealBenchM": (("real", "bench"), "gap", merged), "UniM": (("real", "bench", "shift"), "ugap", merged)}.items():
        X = [x for x in R if x["kind"] in kinds and x[gk] == x[gk] and "hub_cov" in x]
        groups = sorted({sf(x) for x in X}); macro(f"nGroups{gname}", len(groups))
        byg = {gg: [x for x in X if sf(x) == gg] for gg in groups}
        for k, kn in (("hub_cov", "Hub"), ("nonedge_frac", "Nonedge"), ("diameter", "Diam")):
            rs = []
            for _ in range(nb):
                pick = [x for gg in rng.choice(groups, len(groups)) for x in byg[gg]]
                vals = [x[k] for x in pick]
                if len(set(vals)) > 1: rs.append(spearmanr(vals, [x[gk] for x in pick])[0])
            lo, hi = np.nanpercentile(rs, [2.5, 97.5]); macro(f"ci{kn}{gname}", f"$[{lo:+.2f}, {hi:+.2f}]$"); ci[kn + gname] = (lo, hi)
    assert {k for k, (lo, hi) in ci.items() if lo <= 0 <= hi} == {"HubRealBench", "HubRealBenchM", "HubUniM", "NonedgeRealBenchM", "DiamRealBenchM"}, ci
    M = aw_means(B); rg = {d: max(m) - min(m) for d, m in M.items()}
    macro("awRangeTcga", f"{rg['tcga_legacy9']:.2f}"); macro("awRangeHW", f"{rg['handwritten']:.1f}")
    macro("awRangeOther", f"{max(v for d, v in rg.items() if d not in ('tcga_legacy9', 'handwritten')):.1f}")
    X = [x for x in R if x["kind"] in ("real", "bench") and x["gap"] == x["gap"]]
    lo = [x for x in X if x["hub_cov"] < 0.9]; hi = [x for x in X if x["hub_cov"] >= 0.9]
    macro("nLowHub", len(lo)); macro("nHighHub", len(hi)); assert (len(lo), len(hi)) == (8, 4), "the abstract spells these numbers out"
    macro("hubLowMax", f"{np.ceil(1000 * max(x['hub_cov'] for x in lo)) / 1000:.3f}"); macro("hubHighMin", f"{np.floor(1000 * min(x['hub_cov'] for x in hi)) / 1000:.3f}")
    assert max(x["hub_cov"] for x in lo) < 0.8, [x["hub_cov"] for x in lo]
    sg = lambda v: f"${v:+.1f}$"
    for tag, gk in (("", "gap"), ("Ns", "gap0")):
        macro(f"gapLowLo{tag}", sg(min(x[gk] for x in lo))); macro(f"gapLowHi{tag}", sg(max(x[gk] for x in lo))); macro(f"nLowPos{tag}", sum(x[gk] > 0 for x in lo))
        macro(f"gapHighLo{tag}", sg(min(x[gk] for x in hi))); macro(f"gapHighHi{tag}", sg(max(x[gk] for x in hi)))
        rl = [x for x in X if x["kind"] == "real"]; macro(f"gapRealAbs{tag}", f"{max(abs(x[gk]) for x in rl):.1f}"); macro(f"nRealImp{tag}", sum(x[gk] < 0 for x in rl))
        for g, t in (("cortex_stage2", "Six"), ("cortex_stage2_no3c", "Five")): macro(f"gapCortex{t}{tag}", f"{abs(next(x[gk] for x in rl if x['name'] == g)):.1f}"); sgn = next(x[gk] for x in rl if x["name"] == g); assert (sgn > 0) == (tag == "Ns"), "the cortex graphs change sides with the step"
    _, SH, H = star_rows(B)
    drops = [r["gap_drop"] for r in SH]; ps = [r["p"] for r in SH]; gaps = {r["dataset"]: r["star"]["gap"] for r in SH}
    macro("starDropLo", f"{min(drops):.1f}"); macro("starDropHi", f"{max(drops):.1f}"); macro("starPMax", f"{max(ps):.3f}")
    macro("starGapHW", f"${gaps['HandWritten']:+.1f}$"); macro("starGapCalLo", f"{min(gaps['Caltech101-7'], gaps['Caltech101-20']):.1f}")
    macro("starGapCalHi", f"{max(gaps['Caltech101-7'], gaps['Caltech101-20']):.1f}")
    S0 = json.load(open(B / "star/summary_r1.json")); g0 = {r["dataset"]: r["star"]["gap"] for r in S0}
    macro("starWeakCalLo", f"{min(g0['Caltech101-7'], g0['Caltech101-20']):.1f}"); macro("starWeakCalHi", f"{max(g0['Caltech101-7'], g0['Caltech101-20']):.1f}")
    O = obs_sens(B)
    macro("obsMaxChange", f"{O['max_change']:.1f}"); macro("obsGapLo", f"${O['gap_lo']:+.1f}$"); macro("obsGapHi", f"${O['gap_hi']:+.1f}$")
    macro("obsSignKept", f"{O['sign_kept']}"); macro("obsCells", f"{O['cells']}")
    macro("groupList", ", ".join(sorted({src(x) for x in R})).replace("_", r"\_"))
    sh = [x for x in R if x["kind"] == "shift"]; macro("shiftN", len(sh))
    for tag, gk in (("", "gap"), ("Ns", "gap0")): macro(f"shiftAlignWins{tag}", sum(x[gk] > 0 for x in sh)); macro(f"shiftGap{tag}", f"{np.mean([x[gk] for x in sh]):.1f}")
    return out


def regret(B, key="nmi"):
    S = FA.real_settings(B, key); V = {g: S[("real", g)][0] for g, _ in REAL}
    best = {g: max(v for v in V[g].values() if v == v) for g, _ in REAL}
    res = []
    for fam, rows in ROWS:
        for name, v in rows:
            r = [best[g] - V[g][v] for g, _ in REAL if V[g].get(v, float("nan")) == V[g].get(v, float("nan"))]
            res.append((fam, name, v, len(r), float(np.mean(r)) if r else float("nan"), float(np.max(r)) if r else float("nan")))
    return res


def table_regret(B):
    Q = ("nmi", "ari", "acc"); D = {q: {r[2]: r for r in regret(B, q)} for q in Q}
    L = [r"\begin{table}[!htbp]",
         r"\caption{Shortfall to the best method of each real setting (points $\times100$) by NMI, ARI and ACC: mean and largest over the settings on which a method ran (of six). Sorted by the largest shortfall in NMI.}",
         r"\label{tab:regret}", r"\centering\footnotesize", r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}lc rr rr rr@{}}", r"\toprule", r" & & \multicolumn{2}{c}{NMI} & \multicolumn{2}{c}{ARI} & \multicolumn{2}{c}{ACC}\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}", r"Method & settings & mean & largest & mean & largest & mean & largest\\", r"\midrule"]
    for v, r in sorted(D["nmi"].items(), key=lambda t: t[1][5]): L.append(f"{r[1]} & {r[3]} & " + " & ".join(f"{D[q][v][4]:.1f} & {D[q][v][5]:.1f}" for q in Q) + r"\\")
    return L + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]


def table_benchfam(B, key="nmi"):
    S = FA.bench_settings(B, key); O = old_baselines(B, key)
    cols = [(d, t) for d in ("handwritten", "caltech101_7", "caltech101_20") for t in ("chain", "thin05")]
    rows = [("No graph alignment", [("Unaligned consensus", "PCAcat"), ("Contrastive host", "A")]),
            ("Imputation", [("kNN imputation + $k$-means", "Kimp"), ("kNN imputation + fusion step", "Kimpn"), ("Low-rank imputation + $k$-means", "LRimp"), ("Low-rank imputation + fusion step", "LRimpn"), ("Host on imputed views", "Aimp"), ("RecFormer", "RecFormer")]),
            ("Deep IMVC", [("MVP", "MVP"), ("CPSPAN", "CPSPAN"), ("CPM-Nets", "CPM-Nets"), ("DIMVC", "DIMVC"), ("TreeEIC", "TreeEIC"),
                           ("FreeCSL", "FreeCSL"), ("DVIMC", "DVIMC"), ("GHICMC", "GHICMC")]),
            ("Alignment", [("StabMap", "StabMap"), ("Joint WP, in loop", "Cwp"), ("Host, in-loop sync.", "S"), ("Linear graph sync.", "L1"),
                           ("Linear-sync first assignment", "ALw")])]
    def val(v, d, t):
        if v in O[d]:
            x = O[d][v].get("chain" if t == "chain" else "chain-sweep-0.05", {})
            return 100 * np.mean(list(x.values())) if x else float("nan")
        return S[("bench", f"{d}_{t}")][0].get(v, float("nan"))
    best = {c: max(val(v, *c) for _, rs in rows for _, v in rs if val(v, *c) == val(v, *c)) for c in cols}
    L = [r"\begin{table}[!htbp]",
         rf"\caption{{Benchmarks under cohort missingness: chain and chain with a 5\% thin edge ({key.upper()} $\times100$; ten seeds for our framework, StabMap, kNN and low-rank imputation and the host on imputed views; five for the published methods, RecFormer included). Every method withholds the features of unobserved views. Bold: best per column; --: no result.}}",
         rf"\label{{tab:bench{key}}}", r"\centering\small", r"\begin{tabular}{ll cc cc cc}", r"\toprule",
         r" & & \multicolumn{2}{c}{HandWritten} & \multicolumn{2}{c}{Caltech101-7} & \multicolumn{2}{c}{Caltech101-20}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}", r"Family & Method & chain & thin & chain & thin & chain & thin\\", r"\midrule"]
    for fam, rs in rows:
        for i, (name, v) in enumerate(rs):
            cells = []
            for c in cols:
                x = val(v, *c); s = "--" if x != x else f1(x)
                if x == x and abs(x - best[c]) < 1e-9: s = r"\textbf{" + s + "}"
                cells.append(s)
            L.append((fam if i == 0 else "") + " & " + name + " & " + " & ".join(cells) + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    return wrap(L)


SHIFT_M = [("L1", "Linear graph sync."), ("ALw", "Linear-sync first assignment"), ("CLw", "Lin.-sync first assignment, in-loop sync."), ("S", "Host, in-loop sync."),
           ("B", "Host, post-hoc sync."), ("A", "Contrastive host"), ("Apl", "Host, deferred first assignment"), ("Anp", "Host, no prototypes"),
           ("Cwp", "Joint WP, in loop"), ("Cwpnp", "Joint WP, in loop, no proto."), ("A2", "Joint WP, post hoc"), ("A2np", "Joint WP, post hoc, no proto."),
           ("Kimp", "kNN imputation + $k$-means"), ("Kimpn", "kNN imputation + fusion step"), ("LRimp", "Low-rank imputation + $k$-means"), ("LRimpn", "Low-rank imputation + fusion step"), ("PCAcat", "Unaligned consensus")]


def shift_cells(B, key):
    from .results import load as L_, loads as Ls_, seeds as sd_
    cells = []
    for d in ("handwritten", "caltech101_7", "caltech101_20", "outdoorscene", "aloi"):
        for top, topo, tt in (("chain", "chain", "chain"), ("thin", "chain-sweep-0.05", "thin05")):
            for lv in ("a1", "a03", "s05", "s1", "b03"):
                R = L_(B / f"st2/shift_{d}_{lv}_{top}.jsonl"); W = Ls_(B / f"st2/shiftwp_{d}_{lv}_{top}_s*.jsonl")
                A2 = [r for r in L_(B / f"st2/a2_shift_{d}_{lv}.jsonl") if r.get("topology") == topo and r.get("variant") == "alaux_A2"]
                PH = [r for r in L_(B / "st2/posthoc_shift.jsonl") if r["dataset"] == d and r["level"] == lv and r["topology"] == topo]
                N = Ls_(B / f"ifE/shift_{d}_{lv}_{top}_s*.jsonl"); LS = L_(B / f"linshift/{d}_{tt}_{lv}.jsonl")
                c = {"ALw": sd_(N, "ALw", key), "CLw": sd_(N, "CLw", key), "S": sd_(R, "C" if top == "chain" else "Cthin", key),
                     "A": sd_(R, "A", key), "Anp": sd_(R, "Anp", key), "Apl": sd_(R, "Apl", key), "Cwp": sd_(W, "Cwp", key), "Cwpnp": sd_(W, "Cwpnp", key),
                     "A2": {r["seed"]: r[key] for r in A2 if r.get("host") == "A"}, "A2np": {r["seed"]: r[key] for r in A2 if r.get("host") == "Anp"},
                     "B": {r["seed"]: r[key] for r in PH}, **FA.filled(B, f"shift_{d}_{lv}", topo, key),
                     "L1": {r["seed"]: r[key] for r in LS if r["method"] == "L1"}, "PCAcat": {r["seed"]: r[key] for r in LS if r["method"] == "PCAcat"}}
                cells.append(c)
    return [c for c in cells if all(len(c[k]) >= 10 for k, _ in SHIFT_M)]


def table_shift(B):
    from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
    out = {}
    for key in ("nmi", "acc"):
        cells = shift_cells(B, key)
        M = np.array([[100 * np.mean(list(c[k].values())) for k, _ in SHIFT_M] for c in cells])
        rk = np.array([rankdata(-r) for r in M]).mean(0); _, p = friedmanchisquare(*M.T)
        k = len(SHIFT_M); cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * len(cells)))
        best = M.max(1); vs = []
        for i, (v, _) in enumerate(SHIFT_M):
            a = b = 0
            if v != "L1":
                for c in cells:
                    s_ = sorted(set(c["L1"]) & set(c[v])); g = np.array([c["L1"][j] - c[v][j] for j in s_])
                    pp = wilcoxon(g).pvalue if np.any(g) else 1.0; a += g.mean() > 0 and pp < 0.05; b += g.mean() < 0 and pp < 0.05
            vs.append((a, b))
        out[key] = dict(n=len(cells), rk=rk, p=p, cd=cd, mean=M.mean(0), within=[int(np.sum(best - M[:, i] <= 2)) for i in range(k)], worst=[(best - M[:, i]).max() for i in range(k)], vs=vs)
    sn, sa = out["nmi"], out["acc"]
    L = [r"\begin{table}[!htbp]",
         rf"\caption{{Cohort shift: {len(SHIFT_M)} methods over {sn['n']} settings (five datasets; chain and 5\% thin edge; class-composition, cohort-size and batch shifts), ten seeds each. Mean NMI rank (1 = best), mean NMI, settings within two points of the best method ($\le$2), largest gap to the best method (worst), settings in which linear graph synchronisation is significantly better / worse (L$\gtrless$; Wilcoxon, uncorrected), and mean ACC rank. Nemenyi critical difference {sn['cd']:.2f}; Friedman $p<10^{{-10}}$.}}",
         r"\label{tab:shift}", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{l cccccc}", r"\toprule",
         r"Method & rank & mean & $\le$2 & worst & L$\gtrless$ & rank ACC\\", r"\midrule"]
    for i in np.argsort(sn["rk"]):
        v, name = SHIFT_M[i]
        L.append(f"{name} & {sn['rk'][i]:.2f} & {sn['mean'][i]:.1f} & {sn['within'][i]} & {sn['worst'][i]:.1f} & " + ("--" if v == "L1" else f"{sn['vs'][i][0]}/{sn['vs'][i][1]}") + f" & {sa['rk'][i]:.2f}" + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


def table_grid(B, tops, label, part):
    from .results import load as L_, loads as Ls_, seeds as sd_
    from .results import DS8, TOPS
    names = dict(TOPS)
    L = [r"\begin{table}[!htbp]",
         rf"\caption{{Topology grid, part {part} (NMI $\times100$, five seeds). H: contrastive host; H$_s$: host with in-loop synchronisation (thin-edge primitive on the thin edge); L: host with a linear-sync first assignment. PanCanAtlas without per-column standardisation (its views are principal-component scores); the other datasets standardised per column. Bold: best of the three.}}",
         rf"\label{{{label}}}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l " + "ccc " * len(tops) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{names[t]}}}" for t in tops) + r"\\",
         "".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(tops))), "Dataset & " + " & ".join(["H & H$_s$ & L"] * len(tops)) + r"\\", r"\midrule"]
    for d, dn in DS8:
        cells = []
        for t in tops:
            if d == "tcga_pancan" and t == "thin05":
                cells += ["--"] * 3; continue
            new = Ls_(B / f"ifE/grid_{d}_{t}_s*.jsonl"); old = new if d == "tcga_pancan" else L_(B / f"st1/grid_{d}_{t}.jsonl")
            vals = [100 * np.mean(list(sd_(old, "A").values())), 100 * np.mean(list(sd_(old, "Cthin" if t == "thin05" else "C").values())), 100 * np.mean(list(sd_(new, "ALw").values()))]
            bm = max(vals); cells += [(r"\textbf{" + f1(x) + "}") if abs(x - bm) < 1e-9 else f1(x) for x in vals]
        L.append(dn + " & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


def obs_sens(B):
    R = json.load(open(B / "obs_sens/summary.json"))
    ch = [abs(r[m][2]) for r in R for m in ("A", "S", "ALw", "Aimp", "Kimp")]
    gd = [r["gap_obs"] - r["gap_all"] for r in R]
    return {"max_change": max(ch), "gap_lo": min(gd), "gap_hi": max(gd), "cells": len(R),
            "sign_kept": sum((r["gap_obs"] > 0) == (r["gap_all"] > 0) for r in R)}


STARM = {"S": "host, sync.", "ALw": "lin.-sync. host", "L1": "linear sync.", "Kimp": "kNN", "Kimpn": "kNN, fusion step", "LRimp": "low-rank", "LRimpn": "low-rank, fusion step", "Aimp": "host, imputed"}


def star_rows(B):
    S0 = json.load(open(B / "star/summary_r1.json")); SH = json.load(open(B / "star_hub/summary_r1.json")); H = json.load(open(B / "star_hub/hub_choice.json"))
    keys = {"HandWritten": "handwritten", "Caltech101-7": "caltech101_7", "Caltech101-20": "caltech101_20"}
    rows = []
    for r0, rh in zip(S0, SH):
        assert r0["dataset"] == rh["dataset"]
        d = keys[r0["dataset"]]
        rows.append((r0["dataset"], "chain", r0["chain"], None, None))
        rows.append((r0["dataset"], "star, hub 1", r0["star"], r0["gap_drop"], r0["p"]))
        rows.append((r0["dataset"], f"star, hub {H[d]['hub'] + 1}", rh["star"], rh["gap_drop"], rh["p"]))
    return rows, SH, H


def table_star(B):
    rows, _, _ = star_rows(B)
    L = [r"\begin{table}[!htbp]",
         r"\caption{Controlled topology on the same benchmarks (NMI $\times100$, ten seeds, one GPU): every instance observes two views, arranged as a chain or as a star whose hub view is observed on every instance. The hub is view 1 of the files or the view that best predicts the other views (label-free, \ref{app:protocol}). Alignment and imputation: the best method of each family; kNN and low-rank imputation are candidates with and without the common fusion step. Host, sync.: host with in-loop synchronisation; lin.-sync. host: host with a linear-sync first assignment; host, imputed: host on imputed views. Gap: best alignment minus best imputation; change: gap of the chain minus gap of the star, paired over seeds (Wilcoxon $p$).}",
         r"\label{tab:star}", r"\centering\footnotesize\setlength{\tabcolsep}{2pt}", r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}l l l c l c r r@{}}", r"\toprule",
         r"Dataset & Topology & alignment & & imputation & & gap & change ($p$)\\", r"\midrule"]
    last = None
    for ds, top, t, drop, p in rows:
        if last is not None and ds != last: L.append(r"\midrule")
        ch = "" if drop is None else f"${drop:+.1f}$ ({p:.3f})"
        L.append(f"{ds if ds != last else ''} & {top} & {STARM[t['best_align']]} & {t['mean'][t['best_align']]:.1f} & {STARM[t['best_impute']]} & {t['mean'][t['best_impute']]:.1f} & ${t['gap']:+.1f}$ & {ch}" + r"\\")
        last = ds
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return L


AW = (5, 10, 20, 40, 80)
AWDS = [("tcga_legacy9", "TCGA 9 (natural graph)"), ("handwritten", "HandWritten (thin chain)"), ("caltech101_7", "Caltech101-7"), ("caltech101_20", "Caltech101-20"),
        ("proteinfold", "ProteinFold")]


def aw_means(B):
    R = defaultdict(list)
    for f in glob.glob(str(B / "aw/*.jsonl")):
        for r in map(json.loads, open(f)):
            assert not r["whiten"] and r["method"] == "L1"
            R[(r["data"], int(r["tag"][2:]))].append(100 * r["nmi"])
    for k, v in R.items(): assert len(v) == 10, k
    return {d: [float(np.mean(R[(d, w)])) for w in AW] for d, _ in AWDS}


def table_aw(B):
    M = aw_means(B)
    L = [r"\begin{table}[!htbp]",
         r"\caption{Linear graph synchronisation with other anchor weights of the thin-edge primitive (NMI $\times100$, ten seeds): TCGA 9 on its natural graph (two edges with fewer than $d$ co-observed tumours) and the benchmarks whose chain with a 5\% thin edge leaves fewer than $d$ co-observed pairs on that edge (4 to 30). The weight acts only on such edges, so the other five real settings, and OutdoorScene, NUS-WIDE and ALOI, whose thin edge keeps at least $d$ pairs, do not depend on it. 20 is the value used throughout, chosen with labels on the HandWritten chain.}",
         r"\label{tab:aw}", r"\centering\small", r"\begin{tabular}{l ccccc c}", r"\toprule",
         "Anchor weight & " + " & ".join(map(str, AW)) + r" & range\\", r"\midrule"]
    for d, dn in AWDS:
        m = M[d]; L.append(dn + " & " + " & ".join(f"{x:.1f}" for x in m) + f" & {max(m) - min(m):.1f}" + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


KS = (5, 10, 20, 50)


def kimp_by_k(B, kind, name, key="nmi"):
    from .results import load as L_
    out = {}
    if kind == "real":
        for k in KS:
            f = B / ("bench" if k == 10 else "eswa") / (f"kimp_real_{name}.jsonl" if k == 10 else f"kimp_k{k}_real_{name}.jsonl")
            out[k] = 100 * float(np.mean([r[key] for r in L_(f)]))
    else:
        d, t = name.rsplit("_", 1); tk = "chain" if t == "chain" else "chain-sweep-0.05"
        for k in KS:
            f = B / (f"r18_kimp_{d}.jsonl" if k == 10 else f"eswa/kimp_k{k}_bench_{d}.jsonl")
            out[k] = 100 * float(np.mean([r[key] for r in L_(f) if r["topology"] == tk]))
    return out


def lrimp_by_lam(B, kind, name, key="nmi"):
    from .results import loads as Ls_
    if kind == "real":
        R = Ls_(B / f"eswa/lrimp_real_{name}_s*.jsonl")
    else:
        d, t = name.rsplit("_", 1); tk = "chain" if t == "chain" else "chain-sweep-0.05"
        R = [r for r in Ls_(B / f"eswa/lrimp_bench_{d}_s*.jsonl") if r["topology"] == tk]
    fk = "nmi_by_lam" if key == "nmi" else "acc_by_lam"
    lams = sorted(R[0][fk], key=float, reverse=True)
    return {l: 100 * float(np.mean([r[fk][l] for r in R])) for l in lams}, 100 * float(np.mean([r[key] for r in R]))


def tuned_rows(B):
    out = []
    for x in rows_all(B):
        if x["kind"] not in ("real", "bench"):
            continue
        r = x["r"]; kk = kimp_by_k(B, x["kind"], x["name"]); lam, lr = lrimp_by_lam(B, x["kind"], x["name"])
        tuned = max([max(kk.values()), max(lam.values()), x["bi"][0]])
        out.append(dict(x, kk=kk, lam=lam, lr=lr, tuned=tuned, gap_tuned=x["ba"][0] - tuned, fixed=r["L1"] - max(r[k] for k in UIMPUTE)))
    return out


def table_tuned(B):
    order = {g: i for i, (g, _) in enumerate(REAL)}; names = dict(REAL)
    R = tuned_rows(B); R = sorted([x for x in R if x["kind"] == "real"], key=lambda x: order[x["name"]]) + [x for x in R if x["kind"] == "bench"]
    L = [r"\begin{table}[!htbp]",
         r"\caption{kNN and low-rank imputation at other settings (NMI $\times100$, ten seeds). Without the fusion step: kNN imputation with $k$ neighbours ($k=10$ in all other tables), and the best point of the regularisation path of low-rank imputation, chosen with labels (first version of the solver, Section~\ref{supp:methods}). With the step: $k=10$ and the regularisation chosen without labels. Gap: best alignment minus the best of the columns to its left, of the host on imputed views and of RecFormer. Linear: linear graph synchronisation minus the best of kNN and low-rank imputation with and without the step, all label-free.}",
         r"\label{tab:tuned}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l cccc c cc c rr@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{without the step} & \multicolumn{2}{c}{with the step} & & &\\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
         r"Setting & $k=5$ & 10 & 20 & 50 & low-rank, best $\lambda$ & kNN & low-rank & alignment & gap & linear\\", r"\midrule"]
    for x in R:
        if x["kind"] == "real":
            nm = names[x["name"]]
        else:
            d, t = x["name"].rsplit("_", 1); nm = DSN[d] + (" chain" if t == "chain" else " thin")
        L.append(nm + " & " + " & ".join(f"{x['kk'][k]:.1f}" for k in KS) + f" & {max(x['lam'].values()):.1f} & {x['r']['Kimpn']:.1f} & {x['r']['LRimpn']:.1f} & {x['ba'][0]:.1f} & ${x['gap_tuned']:+.1f}$ & ${x['fixed']:+.1f}$" + r"\\")
        if x["kind"] == "real" and x["name"] == REAL[-1][0]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return wrap(L)


def stats_eswa(B):
    out = []
    def macro(name, val): out.append(rf"\newcommand{{\{name}}}{{{val}}}")
    sg = lambda v: f"${v:+.1f}$"; f1_ = lambda v: f"{v:.1f}"
    R = tuned_rows(B); lo = [x for x in R if x["hub_cov"] < 0.9]; X = rows_all(B); real = {x["name"]: x for x in X if x["kind"] == "real"}; RB = [x for x in X if x["kind"] == "bench"]
    macro("kRangeMax", f1_(max(max(x["kk"].values()) - min(x["kk"].values()) for x in R))); macro("fixedLowLo", sg(min(x["fixed"] for x in lo))); macro("fixedLowHi", sg(max(x["fixed"] for x in lo))); macro("nLowFixedPos", sum(x["fixed"] > 0 for x in lo))
    from .results import load as L_
    ER = L_(B / "eswa/edge_resid.jsonl")
    med = {k: [float(np.median([r[k] for r in ER if r["data"] == g and r["topology"] == "natural"])) for g, _ in REAL] for k in ("res", "res_perm", "res_ls")}
    for k, kn in (("res", "Proc"), ("res_perm", "Perm"), ("res_ls", "Lin")):
        macro(f"resid{kn}Lo", f"{min(med[k]):.2f}"); macro(f"resid{kn}Hi", f"{max(med[k]):.2f}")
    for q, t in (("nmi", ""), ("acc", "Acc"), ("ari", "Ari")):
        mx = sorted((r[5], r[2], r[4]) for r in regret(B, q) if r[5] == r[5]); D = {m: (v, mu) for v, m, mu in mx}; print("shortfall", q, [(m, round(v, 1), round(mu, 1)) for v, m, mu in mx[:5]])
        macro(f"sfLr{t}", f1_(D["LRimpn"][0])); macro(f"sfLin{t}", f1_(D["L1"][0])); macro(f"sfLrNs{t}", f1_(D["LRimp"][0])); macro(f"sfLrMean{t}", f1_(D["LRimpn"][1])); macro(f"sfLinMean{t}", f1_(D["L1"][1])); macro(f"sfThird{t}", f1_([v for v, m, _ in mx if m not in ("LRimpn", "L1")][0]))
        assert {mx[0][1], mx[1][1]} == {"LRimpn", "L1"}, mx[:3]
    assert next(m for v, m, _ in sorted((r[5], r[2], r[4]) for r in regret(B) if r[5] == r[5])) == "LRimpn"
    macro("nMethodsReal", len({r[2] for r in regret(B)}))
    for g, t in (("cortex_stage2", "Six"), ("cortex_stage2_no3c", "Five")):
        for m, k in (("Lr", "LRimp"), ("LrStep", "LRimpn"), ("Knn", "Kimp"), ("KnnStep", "Kimpn"), ("Al", real[g]["ba"][1]), ("Lin", "L1")): macro(f"cx{m}{t}", f1_(real[g]["r"][k]))
    U = rule_rows(B)
    for kind, t in (("real", "Real"), ("bench", "Bench")):
        T_ = [x for x in X if x["kind"] == kind and (kind, x["name"]) in U]
        for nm, fn in (("Lin", lambda x: x["r"]["L1"]), ("Lr", lambda x: x["r"]["LRimpn"]), ("Rule", lambda x: U[x["kind"], x["name"]][1])): v = [max(x["ba"][0], x["bi"][0]) - fn(x) for x in T_]; macro(f"fx{t}{nm}", f1_(np.mean(v))); macro(f"fx{t}{nm}Max", f1_(max(v)))
    stepr = {(k, g): x["r"][k + "n"] - x["r"][k] for g, x in real.items() for k in ("Kimp", "LRimp")}
    oth = [g for g in real if not g.startswith("cortex")]; macro("stepOtherLo", sg(min(stepr[k, g] for k in ("Kimp", "LRimp") for g in oth))); macro("stepOtherHi", sg(max(stepr[k, g] for k in ("Kimp", "LRimp") for g in oth)))
    SRC = json.load(open(B / "r1/source_summary.json"))
    for g, t in (("cortex_stage2", "Six"), ("cortex_stage2_no3c", "Five")):
        for k, kn in (("patchseq", "Patch"), ("methylome", "Meth")):
            macro(f"srcGap{kn}{t}", sg(SRC[g]["gap"][k]["gap"])); macro(f"srcGap{kn}{t}Ns", sg(SRC[g]["gap"][k]["gap_nostep"]))
    macro("gapBenchLo", sg(min(x["gap"] for x in RB))); macro("gapBenchHi", sg(max(x["gap"] for x in RB))); macro("nBenchPos", sum(x["gap"] > 0 for x in RB)); macro("nBenchLinLeads", sum(x["r"]["L1"] > max(x["r"][k] for k in UIMPUTE + ("Aimp", "RecFormer") if x["r"].get(k, float("nan")) == x["r"].get(k, float("nan"))) for x in RB)); macro("nBench", len(RB))
    b7 = next(x for x in RB if x["name"] == "caltech101_7_chain"); assert b7["gap"] < 0 and all(x["gap"] > 0 for x in RB if x is not b7), "alignment leads on every benchmark cell but the Caltech101-7 chain"
    stepb = [x["r"][k + "n"] - x["r"][k] for x in RB for k in ("Kimp", "LRimp")]; macro("stepBenchLo", sg(min(stepb))); macro("stepBenchHi", sg(max(stepb)))
    hwt = [x for x in RB if x["name"] == "handwritten_thin05"][0]
    macro("gapHWthin", f1_(hwt["gap"])); macro("gapHWthinNoWP", f1_(max(hwt["r"][k] for k in FA.ALIGN if k != "Cwp" and hwt["r"].get(k, float("nan")) == hwt["r"].get(k, float("nan"))) - hwt["bi"][0]))
    _, SH, _ = star_rows(B)
    for r in SH:
        t = {"HandWritten": "HW", "Caltech101-7": "CalSeven", "Caltech101-20": "CalTwenty"}[r["dataset"]]
        macro(f"starChain{t}", sg(r["chain"]["gap"])); macro(f"starChg{t}", sg(-r["gap_drop"])); macro(f"starP{t}", f"{r['p']:.3f}"); macro(f"starHubGap{t}", sg(r["star"]["gap"]))
    T = [r for r in times(B) if r["exit"] == 0]; tm = {(r["method"], r["setting"]): r["seconds"] for r in T}; DEEP = ("RecFormer", "FreeCSL", "DVIMC", "GHICMC")
    def rng_(ms, tag):
        v = [r["seconds"] for r in T if r["method"] in ms]; macro(f"time{tag}Lo", secs(min(v))); macro(f"time{tag}Hi", secs(max(v)))
    for ms, tag in ((("L1",), "Lin"), (("Diag",), "Diag"), (("Kimp", "Kimpn"), "Knn"), (("LRimp", "LRimpn"), "Lr"), (("LRimpn",), "LrStep"), (("StabMap",), "Stab"), (("A", "C", "ALw", "Aimp"), "Host"), (DEEP, "Deep"), (("Cwp",), "Wp")):
        rng_(ms, tag)
    q_ = [tm["LRimpn", g] / tm["L1", g] for g, _ in REAL]; macro("timeRatioLo", f"{min(q_):.0f}"); macro("timeRatioHi", f"{max(q_):.0f}"); macro("timeStepMax", f"{max(tm[m + 'n', g] - tm[m, g] for m in ('Kimp', 'LRimp') for g, _ in REAL):.1f}")
    two = lambda x: f"{float(f'{x:.2g}'):.0f}"
    for ms, tag in ((DEEP, "Deep"), (("C", "ALw"), "Host"), (("StabMap",), "Stab")):
        q_ = [x / tm["L1", g] for (m, g), x in tm.items() if m in ms]; macro(f"time{tag}RatioLo", two(min(q_))); macro(f"time{tag}RatioHi", two(max(q_)))
        if tag == "Deep": macro("timeDeepTimes", 50); assert min(q_) > 50, min(q_)
    tot = {}; sh = {}
    for r in clean(B): sh.setdefault((r["method"], r["setting"]), []).append(r)
    sh = {k: v for k, v in sh.items() if len(v) > 1}; assert len(sh) == 72 and all(len(v) == 3 for v in sh.values())
    for v in sh.values():
        for k, r in enumerate(sorted(v, key=lambda r: r["start"])): tot[k] = tot.get(k, 0) + r["seconds"]
    macro("timeDrift", f"{100 * (max(tot.values()) / min(tot.values()) - 1):.1f}"); assert max(tot.values()) < 1.15 * min(tot.values()), tot
    dev = {k: max(abs(r["seconds"] - tm[k]) for r in v) for k, v in sh.items()}; macro("timeDevRel", f"{100 * max(x / tm[k] for k, x in dev.items()):.0f}"); macro("timeDevLin", f"{max(x for (m, _), x in dev.items() if m == 'L1'):.1f}")
    old = {(r["method"], r["setting"]): r["seconds"] for r in L_time(B / "eswa/time.jsonl") if r["exit"] == 0 and (r["method"], r["setting"]) not in OOM}
    q_ = [x / old["L1", g] for (m, g), x in old.items() if m in DEEP]; macro("timeOldDeepRatioLo", two(min(q_))); assert 50 < min(q_) < min(tm[k] / tm["L1", k[1]] for k in tm if k[0] in DEEP)
    assert sum(old[k] for k in old if k in tm and k[0] != "LRimp") > 1.2 * sum(tm[k] for k in old if k in tm and k[0] != "LRimp")
    for ms, tag in ((("RecFormer", "FreeCSL", "DVIMC", "GHICMC"), "Net"), (("S", "ALw"), "Hst")):
        d_ = [real[g]["r"]["L1"] - max(x for k in ms if (x := real[g]["r"].get(k, float("nan"))) == x) for g, _ in REAL]; up = [x for x in d_ if x > 0]; dn = [-x for x in d_ if x <= 0]
        macro(f"lin{tag}UpLo", f1_(min(up))); macro(f"lin{tag}UpHi", f1_(max(up))); macro(f"lin{tag}DnLo", f1_(min(dn))); macro(f"lin{tag}DnHi", f1_(max(dn))); assert len(up) == len(dn) == 3, d_
    macro("gpuLinMax", f"{max((r['peak_gpu_gb'] for r in T if r['method'] == 'L1'), default=float('nan')):.1f}")
    assert all(r["peak_gpu_gb"] == 0 for r in T if r["method"] in ("Diag", "L1", "Kimp", "Kimpn", "StabMap"))
    return out


def L_time(p):
    from .results import load as L_
    return L_(p)


def clean(B):
    return [r for r in L_time(B / "r1/time_all.jsonl") if not r["other_gpu"] and r["other_cpu"] <= 2 and (r["method"], r["setting"]) not in OOM]


def times(B):
    D = {}
    for r in clean(B): D.setdefault((r["method"], r["setting"]), []).append(r)
    return [{"method": m, "setting": g, "exit": max((abs(r["exit"]) for r in v)), "seconds": float(np.median([r["seconds"] for r in v])), "peak_rss_gb": max(r["peak_rss_gb"] for r in v), "peak_gpu_gb": max(r["peak_gpu_gb"] for r in v)} for (m, g), v in D.items()]


def secs(x):
    return f"{x:.0f}" if x >= 9.95 else f"{x:.1f}"


def table_time(B):
    cols = [g for g, _ in REAL]; T = {(r["method"], r["setting"]): r for r in times(B)}
    L = [r"\begin{table}[!htbp]",
         r"\caption{Cost of one run (seed 0) on one A100 GPU with eight CPU threads: wall-clock seconds of the whole run (loading, preprocessing, fitting and clustering) on every real setting, and the largest peak memory of the host (RSS) and of the GPU over the settings. All methods were timed in one session, one job at a time. The published deep methods and joint WP were run once, all others three times (median). The rows with the fusion step run both versions of the clustering. Joint WP ran single-threaded, as in its main runs. --: not run; OOM: out of memory.}",
         r"\label{tab:time}", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{l " + "r" * len(cols) + " rr}", r"\toprule",
         r" & \multicolumn{" + str(len(cols)) + r"}{c}{seconds} & \multicolumn{2}{c}{peak GB}\\", r"\cmidrule(lr){2-" + str(1 + len(cols)) + r"}\cmidrule(lr){" + str(2 + len(cols)) + "-" + str(3 + len(cols)) + "}",
         "Method & " + " & ".join(n for _, n in REAL) + r" & host & GPU\\", r"\midrule"]
    for fam, rows in [("Label-free diagnostics", [("Graph, hub coverage, predictability", "Diag")])] + list(ROWS):
        L.append(r"\multicolumn{" + str(3 + len(cols)) + r"}{l}{\textit{" + fam + "}}" + r"\\")
        for name, v in rows:
            cells = []; ok = []
            for g in cols:
                r = T.get(("C" if v == "S" else v, g))
                if (v, g) in OOM: cells.append("OOM")
                elif r is None: cells.append("--")
                else: assert r["exit"] == 0, (v, g); cells.append(secs(r["seconds"])); ok.append(r)
            L.append(r"\hspace{0.6em}" + name + " & " + " & ".join(cells) + (f" & {max(r['peak_rss_gb'] for r in ok):.1f} & {max(r['peak_gpu_gb'] for r in ok):.1f}" if ok else " & -- & --") + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}", r"\end{table}"]
    return wrap(L)


def table_resid(B):
    from .results import load as L_
    R = L_(B / "eswa/edge_resid.jsonl"); names = dict(REAL)
    rows = [(n, [r for r in R if r["data"] == g and r["topology"] == "natural"]) for g, n in REAL]
    for d, dn in DSN.items():
        for t, tn in (("chain", "chain"), ("thin05", "thin")):
            rows.append((f"{dn} {tn}", [r for r in R if r["data"] == d and r["topology"] == t]))
    L = [r"\begin{table}[!htbp]",
         r"\caption{How close the edges are to an orthogonal relation: relative residual $\|Z_u\hat R_{uv}-Z_v\|/\|Z_v\|$ of the Procrustes fit of every edge with at least $d=32$ co-observed instances, for the per-view embeddings of linear graph synchronisation (median and range over edges; benchmarks: edges of ten masks). Permuted: the same fit after the co-observed rows of one view are permuted, so that no correspondence remains. Linear: an unconstrained least-squares map, which bounds what any linear relation reaches.}",
         r"\label{tab:resid}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l c ccc}", r"\toprule",
         r"Setting & edges & Procrustes & permuted & linear\\", r"\midrule"]
    for nm, rr in rows:
        if not rr: continue
        q = lambda k: (np.median([r[k] for r in rr]), min(r[k] for r in rr), max(r[k] for r in rr))
        a, b, c = q("res"), q("res_perm"), q("res_ls")
        ne = len({(r["u"], r["v"]) for r in rr})
        L.append(f"{nm} & {ne} & {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] & {b[0]:.2f} & {c[0]:.2f}" + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


def table_source(B):
    S = json.load(open(B / "r1/source_summary.json"))
    gs = [("cortex_stage2_no3c", "Cortex 5"), ("cortex_stage2", "Cortex 6")]; subs = [("all", "all"), ("patchseq", "Patch-seq"), ("methylome", "methylome")]
    L = [r"\begin{table}[!htbp]",
         r"\caption{The cortex graphs scored by source (NMI $\times100$; every method clusters all 2\,697 neurons, rerun with saved labels: ten seeds, five for the published deep methods). All: every neuron; Patch-seq: the 709 Patch-seq neurons, whose labels come from a transcriptomic taxonomy; methylome: the 1\,988 snmCAT and snm3C nuclei, whose labels are methylome clusters. The rerun reproduces Table~\ref*{M-tab:realnmi} of the main paper on all neurons except for the host on imputed views, whose main run used another GPU. Bottom: best alignment minus best imputation within each subset.}",
         r"\label{tab:source}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{l ccc ccc}", r"\toprule",
         r" & \multicolumn{3}{c}{Cortex 5} & \multicolumn{3}{c}{Cortex 6}\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         "Method & " + " & ".join(n for _, n in subs) + " & " + " & ".join(n for _, n in subs) + r"\\", r"\midrule"]
    for fam, rows in ROWS:
        L.append(r"\multicolumn{7}{l}{\textit{" + fam + "}}" + r"\\")
        for name, v in rows:
            key = "C" if v == "S" else v
            cells = []
            for g, _ in gs:
                m = S[g]["methods"].get(key)
                cells += ["--"] * 3 if m is None else [f"{m[k]['nmi']:.1f}" for k, _ in subs]
            L.append(r"\hspace{0.6em}" + name + " & " + " & ".join(cells) + r"\\")
        L.append(r"\midrule")
    L.append(r"\textit{gap} & " + " & ".join(f"${S[g]['gap'][k]['gap']:+.1f}$" for g, _ in gs for k, _ in subs) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return wrap(L)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--build", type=Path, required=True); ap.add_argument("--sections", type=Path, required=True)
    a = ap.parse_args()
    for fn, L in (("table_real_nmi.tex", table_real(a.build, "nmi")), ("table_real_acc.tex", table_real(a.build, "acc")),
                  ("table_gap.tex", table_gap(a.build)), ("table_benchfam.tex", table_benchfam(a.build)), ("table_benchfam_acc.tex", table_benchfam(a.build, "acc")),
                  ("table_regret.tex", table_regret(a.build)), ("table_grid1.tex", table_grid(a.build, ["complete", "random-2", "star", "ring"], "tab:grid", "1")), ("table_grid2.tex", table_grid(a.build, ["chain", "two-comp", "thin05"], "tab:grid2", "2")), ("table_shift.tex", table_shift(a.build)), ("stats.tex", stats(a.build)), ("table_aw.tex", table_aw(a.build)), ("table_star.tex", table_star(a.build)),
                  ("table_tuned.tex", table_tuned(a.build)), ("stats_eswa.tex", stats_eswa(a.build)), ("table_time.tex", table_time(a.build)),
                  ("table_resid.tex", table_resid(a.build)), ("table_source.tex", table_source(a.build))):
        (a.sections / fn).write_text("\n".join(L) + "\n"); print("wrote", fn)


if __name__ == "__main__":
    main()
