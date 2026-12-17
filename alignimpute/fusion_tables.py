from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as SS
from . import family_analysis as FA, confirm_analyze as CF, rule_stats as ST
from .style import BLUE, GREEN, GREY, INK, ORANGE, RED
from .make_nc_figures import GRID, INK2, W
from .make_nc_tables import REAL

AL = ("L1", "S", "ALw")
_f = lambda m: (abs(m["LRimpn"] - m["LRimp"]) + abs(m["Kimpn"] - m["Kimp"])) / 2
_a = lambda m: abs(max(m[k] for k in AL if k in m) - max(m[k] for k in FA.KM4))
QS = [("lr", "step, low-rank imputation", lambda m: m["LRimpn"] - m["LRimp"]), ("knn", "step, kNN imputation", lambda m: m["Kimpn"] - m["Kimp"]), ("fam", "low-rank with step $-$ linear sync.", lambda m: m["LRimpn"] - m["L1"]),
      ("F", "$F$: size of the step effect", _f), ("A", "$A$: size of the family gap", _a), ("FA", "$F-A$", lambda m: _f(m) - _a(m))]
SRCS = ("PBMC", "BMMC", "TCGA", "Cortex", "Cell lines")


def summary(S, fn):
    x = [fn(s["nmi"]) for s in S]; g = np.array([s["group"] for s in S]); by = {k: (float(np.mean(np.array(x)[g == k])), int((g == k).sum())) for k in sorted(set(g))}; m = np.array([v[0] for v in by.values()]); n = len(m); h = SS.t.ppf(.975, n - 1) * m.std(ddof=1) / np.sqrt(n)
    lo, hi = ST.boot(S, x); return dict(mean=float(m.mean()), lo=lo, hi=hi, tlo=float(m.mean() - h), thi=float(m.mean() + h), by=by, pos=int((m > 0).sum()), spos=int(np.sum(np.array(x) > 0)), n=len(S))


def fusion_rows(B):
    return {(g, q, k): summary(ST.collect(B, q)[g], fn) for q in ("nmi", "ari", "acc") for g in ("newreal", "e1") for k, _, fn in QS}


pm = lambda x: "$" + f"{x:+.1f}" + "$"
ci = lambda r, d=1: f"[{r['lo']:.{d}f}, {r['hi']:.{d}f}]".replace("-", "$-$")


def table_fusion(B, R):
    n = R["newreal", "nmi", "lr"]["by"]; fm = lambda k: (lambda v: f"{v:.1f}") if k in "FA" and k != "FA" else pm
    L = [r"\begin{table}[!htbp]", r"\caption{The fusion step on " + str(R["newreal", "nmi", "lr"]["n"]) + r" further real graphs that were run after the questions and the criteria had been fixed (points $\times100$). Top: NMI, mean over the graphs of each source; number of graphs in brackets. Bottom: mean over the five sources with equal weight, with its 95\% interval over resampled sources. $F$ is the mean size of the change that the step brings to kNN and to low-rank imputation, $A$ the size of the gap between the best alignment and the best imputation method, both with the step available. Last column: the same quantities on the 98 hub benchmarks (Section~\ref{sec:rule}), which were not part of the test.}",
         r"\label{tab:fusion}", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}l ccccc@{}}", r"\toprule", "By source, NMI & " + " & ".join(f"{s} ({n[s][1]})" for s in SRCS) + r"\\", r"\midrule"]
    for i, (k, lab, _) in enumerate(QS):
        if i == 3: L.append(r"\addlinespace")
        L.append(lab[0].upper() + lab[1:] + " & " + " & ".join(fm(k)(R["newreal", "nmi", k]["by"][s][0]) for s in SRCS) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}}", "", r"\vspace{6pt}", r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}l llll@{}}", r"\toprule", r" & \multicolumn{3}{c}{all sources} & benchmarks\\", r"\cmidrule(lr){2-4}\cmidrule(l){5-5}", r"Mean and interval & NMI & ARI & ACC & NMI\\", r"\midrule"]
    for i, (k, lab, _) in enumerate(QS):
        if i == 3: L.append(r"\addlinespace")
        L.append(lab[0].upper() + lab[1:] + "".join(f" & {fm(k)(R[g, q, k]['mean'])} {ci(R[g, q, k])}" for g, q in (("newreal", "nmi"), ("newreal", "ari"), ("newreal", "acc"), ("e1", "nmi"))) + r"\\")
    return L + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]


def fig_fusion(B, out):
    S = FA.real_settings(B); fig, ax = plt.subplots(1, 2, figsize=(W * 1.08, 2.75), gridspec_kw=dict(width_ratios=[1.05, 1]))
    a = ax[0]; y = np.arange(len(REAL))[::-1]
    for yi, (g, _) in zip(y, REAL):
        r = S["real", g][0]; al = max(r[k] for k in FA.ALIGN if r.get(k, float("nan")) == r.get(k, float("nan")))
        for k, dy, mk, col in (("Kimp", -.2, "s", ORANGE), ("LRimp", .2, "^", GREEN)):
            u, v = r[k], r[k + "n"]; a.plot([u, v], [yi + dy] * 2, color=col, lw=1, zorder=2); a.scatter(u, yi + dy, marker=mk, s=17, facecolor="#ffffff", edgecolor=col, lw=.9, zorder=3); a.scatter(v, yi + dy, marker=mk, s=17, color=col, lw=.9, zorder=3)
        a.plot([al, al], [yi - .42, yi + .42], color=BLUE, lw=1.6, zorder=1); a.plot([r["L1"]] * 2, [yi - .42, yi + .42], color=BLUE, lw=1.1, ls=(0, (1.5, 1.2)), zorder=1)
    a.set_yticks(y, [n for _, n in REAL], fontsize=7.5); a.set_xlim(40, 95); a.set_xlabel("NMI"); a.grid(axis="x", color=GRID, lw=.5); a.set_axisbelow(True); a.set_title("(a)", loc="left", fontsize=8, pad=27)
    key = [plt.Line2D([], [], color=BLUE, lw=1.6, label="best alignment"), plt.Line2D([], [], color=BLUE, lw=1.1, ls=(0, (1.5, 1.2)), label="linear graph sync."), plt.Line2D([], [], ls="", marker="s", ms=4, mfc=ORANGE, mec=ORANGE, label="kNN imputation"), plt.Line2D([], [], ls="", marker="^", ms=4, mfc=GREEN, mec=GREEN, label="low-rank imputation"),
           plt.Line2D([], [], ls="", marker="o", ms=4, mfc="#ffffff", mec=INK2, label="without the step"), plt.Line2D([], [], ls="", marker="o", ms=4, mfc=INK2, mec=INK2, label="with the step")]
    a.legend(handles=key, frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(-.02, .99), ncol=3, handletextpad=.3, columnspacing=.8, borderaxespad=.1, handlelength=1.4)
    P = ST.collect(B)["newreal"]; b = ax[1]; rng = np.random.default_rng(0)
    for j, (k, col, mk, lab) in enumerate((("lr", GREEN, "^", "step (low-rank)"), ("fam", BLUE, "o", "low-rank with step $-$ linear sync."))):
        fn = next(q[2] for q in QS if q[0] == k)
        for i, s in enumerate(SRCS):
            v = np.array([fn(t["nmi"]) for t in P if t["group"] == s]); x = i + (j - .5) * .36; b.scatter(x + rng.uniform(-.1, .1, len(v)) * (len(v) > 1), v, s=7, marker=mk, color=col, alpha=.45, lw=0, zorder=2); b.plot([x - .15, x + .15], [v.mean()] * 2, color=col, lw=1.8, zorder=3)
    b.axhline(0, color=INK, lw=.8, zorder=1); b.set_xticks(range(len(SRCS)), [f"{s}\n({sum(t['group'] == s for t in P)})" for s in SRCS], fontsize=7); b.set_ylabel("NMI points"); b.grid(axis="y", color=GRID, lw=.5); b.set_axisbelow(True); b.set_title("(b)", loc="left", fontsize=8, pad=27)
    b.legend(handles=[plt.Line2D([], [], ls="", marker="^", ms=4, color=GREEN, label="low-rank imputation: with $-$ without the step"), plt.Line2D([], [], ls="", marker="o", ms=4, color=BLUE, label="low-rank with the step $-$ linear graph sync.")], frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(-.02, .99), ncol=1, handletextpad=.1, borderaxespad=.1)
    fig.tight_layout(w_pad=1.2); fig.savefig(out / "fusion_step.pdf", bbox_inches="tight"); plt.close(fig)


E7 = [("dsa", "Daily activities", "sensor"), ("har", "Smartphone activities", "sensor"), ("gas", "Gas sensors", "sensor"), ("crop", "Crop mapping", "remote sensing"), ("landuse", "LandUse-21", "image"), ("scene15", "Scene-15", "image"), ("leaves", "100 Leaves", "image"), ("fma", "FMA music", "audio"), ("bbc", "BBC segments", "text"), ("cora", "Cora", "text and links"), ("prok", "Prokaryotic", "genomic")]


def e7_meta(B):
    M = {}
    for d, _, _ in E7: M.update({d: json.load(open(B / f"r1/e7_sel/{d}.json"))[d]})
    return M


def e7_rows(B, metric="nmi"):
    S = [s for s in CF.collect(B, metric) if all(m in s["v"] for m in CF.NEED)]; return {d: [s for s in S if s["data"] == d] for d, _, _ in E7}, S


def table_e7(B):
    M = e7_meta(B); T, S = e7_rows(B); mx = lambda s, ks: max(s["v"][k] for k in ks); av = lambda d, f: float(np.mean([f(s) for s in T[d]]))
    L = [r"\begin{table}[!htbp]", r"\caption{Eleven data sets that were not used before the test (NMI $\times100$, means over nine graphs per data set, five seeds). Complete: $k$-means on the concatenated principal components of the complete views, next to a random partition with the same cluster sizes. $r$: range of the predictability over the nine graphs. Imputation: the better of kNN and low-rank imputation, without and with the fusion step (the latter over both versions). Gap: the better of linear graph synchronisation and the trained host minus imputation.}", r"\label{tab:confirm}",
         r"\centering\footnotesize\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}ll rrr cc c rr rr rr@{}}", r"\toprule", r" & & & & & \multicolumn{2}{c}{complete} & & \multicolumn{2}{c}{alignment} & \multicolumn{2}{c}{imputation} & \multicolumn{2}{c}{gap}\\", r"\cmidrule(lr){6-7}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(l){13-14}", r"Data set & kind & $n$ & views & classes & NMI & random & $r$ & linear & host & without & with & without & with\\", r"\midrule"]
    for d, nm, kind in E7:
        m = M[d]; r = [s["r"] for s in T[d]]; al = lambda s: mx(s, ("L1", "S")); fr = lambda v: f"{v + 0.0:.2f}".replace("-0.00", "0.00").replace("-", "$-$")
        L.append(f"{nm} & {kind} & " + f"{m['n']:,}".replace(",", r"\,") + f" & {len(m['dims'])} & {m['K']} & {100 * m['nmi_complete']:.1f} & {100 * m['nmi_random']:.1f} & {fr(min(r))} to {fr(max(r))} & " + " & ".join(f"{av(d, f):.1f}" for f in (lambda s: s["v"]["L1"], lambda s: s["v"]["S"], lambda s: mx(s, ("Kimp", "LRimp")), lambda s: mx(s, FA.KM4)))
                 + " & " + " & ".join(pm(av(d, f)) for f in (lambda s: al(s) - mx(s, ("Kimp", "LRimp")), lambda s: al(s) - mx(s, FA.KM4))) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return [r"\resizebox{\textwidth}{!}{" + x if x.startswith(r"\begin{tabular}") else (x + "}" if x == r"\end{tabular}" else x) for x in L]


def macros(B, R):
    M = {}; g = lambda x, d=1: (f"{x:.{d}f}").replace("-", "$-$"); s2 = lambda x, d=1: "$" + f"{x:+.{d}f}" + "$"
    for k, nm in (("lr", "Lr"), ("knn", "Knn"), ("fam", "Fam"), ("F", "F"), ("A", "A"), ("FA", "Fa")):
        for q, t in (("nmi", ""), ("ari", "Ari"), ("acc", "Acc")):
            for grp, u in (("newreal", "Real"), ("e1", "Hub")): r = R[grp, q, k]; M[f"fs{u}{nm}{t}"], M[f"fs{u}{nm}{t}Ci"], M[f"fs{u}{nm}{t}T"] = (s2(r["mean"]) if k not in "FA" or k == "FA" else g(r["mean"])), f"[{g(r['lo'])}, {g(r['hi'])}]", f"[{g(r['tlo'])}, {g(r['thi'])}]"
    M["fsRealLrAbs"], M["fsRealFamAbs"], M["fsRealKnnAbs"], M["fsRealFaAbs"] = (g(abs(R["newreal", "nmi", k]["mean"])) for k in ("lr", "fam", "knn", "FA")); M["fsRealLrPbmc"], M["fsRealLrCortex"], M["fsRealLrTcga"] = (s2(R["newreal", "nmi", "lr"]["by"][k][0]) for k in ("PBMC", "Cortex", "TCGA"))
    r = R["newreal", "nmi", "fam"]; M["fsRealN"], M["fsRealFamWins"] = r["n"], r["spos"]; M["fsRealFamWinsAri"], M["fsRealFamWinsAcc"] = R["newreal", "ari", "fam"]["spos"], R["newreal", "acc", "fam"]["spos"]
    for q in ("nmi",):
        a, b, c, d = (R["newreal", q, k] for k in ("fam", "lr", "knn", "FA")); assert -1 < a["lo"] < 0 and b["lo"] > 0 and c["lo"] < 0 and d["lo"] > 0; assert all(x["tlo"] < 0 < x["thi"] for x in (a, b, c, d)), "the wider interval contains zero everywhere"
    assert R["newreal", "ari", "FA"]["lo"] > 0 > R["newreal", "acc", "FA"]["lo"] and R["newreal", "ari", "lr"]["lo"] < 0 and R["newreal", "acc", "lr"]["lo"] < 0
    T, S = e7_rows(B); E = CF.endpoints(S); p = lambda k: E[k]
    for iv, t in (("frozen", "Ns"), ("strict", "")):
        for lab, u in (("low", "Low"), ("high", "High"), ("all", "All")):
            for q, v in (("P1", "One"), ("P2", "Two"), ("linear", "Lin"), ("host", "Host")): e = p((lab, iv, q)); M[f"cf{u}{v}{t}"], M[f"cf{u}{v}{t}Ci"], M[f"cf{u}{v}{t}Pos"], M[f"cf{u}{v}{t}N"] = s2(e["mean"]), f"[{g(e['lo'])}, {g(e['hi'])}]", e["spos"], e["settings"]; M[f"cf{u}{v}{t}Sets"], M[f"cf{u}{v}{t}SetsN"] = e["pos"], e["n"]
    assert all(p(("low", iv, q))["lo"] < 0 < p(("low", iv, q))["hi"] for iv in ("frozen", "strict") for q in ("P1", "P2")), "neither endpoint is confirmed"
    for q, t in (("ari", "Ari"), ("acc", "Acc")): e = CF.endpoints(e7_rows(B, q)[1])["all", "strict", "P1"]; M[f"cfAllOne{t}"], M[f"cfAllOne{t}Ci"] = s2(e["mean"]), f"[{g(e['lo'])}, {g(e['hi'])}]"
    M["cfN"], M["cfSets"] = len(S), len({s["data"] for s in S}); st = CF.interval(S, lambda s: s["v"]["LRimpn"] - s["v"]["LRimp"]); sk = CF.interval(S, lambda s: s["v"]["Kimpn"] - s["v"]["Kimp"])
    M["cfStepLr"], M["cfStepLrCi"], M["cfStepKnn"], M["cfStepKnnCi"] = s2(st["mean"]), f"[{g(st['lo'])}, {g(st['hi'])}]", s2(sk["mean"]), f"[{g(sk['lo'])}, {g(sk['hi'])}]"; M["cfBbcNs"], M["cfBbc"] = (f"{np.mean([s['v'][k] for s in T['bbc']]):.0f}" for k in ("LRimp", "LRimpn"))
    fx = {k: float(np.mean([np.mean([max(s["v"].values()) - s["v"][k] for s in T[d]]) for d in T])) for k in CF.NEED}; mxs = {k: max(np.mean([max(s["v"].values()) - s["v"][k] for s in T[d]]) for d in T) for k in CF.NEED}; print("E7 mean / largest shortfall per data set", {k: (round(v, 1), round(mxs[k], 1)) for k, v in fx.items()})
    for k, t in (("L1", "Lin"), ("S", "Host"), ("Kimpn", "Knn"), ("LRimpn", "Lr"), ("LRimp", "LrNs"), ("Kimp", "KnnNs")): M[f"cfSf{t}"], M[f"cfSfMax{t}"] = g(fx[k]), g(mxs[k])
    return M


ABL = [(g, n) for g, n in REAL] + [("handwritten", "HandWritten chain"), ("caltech101_7", "Caltech101-7 chain"), ("caltech101_20", "Caltech101-20 chain")]; VER = ("none", "unit", "reduce", "both")


def ablate_rows(B):
    G = {}
    for d, _ in ABL:
        f = B / f"r1/ablate/{d}.jsonl"; f = f if f.exists() else B / f"r1/ablate/{d}_chain.jsonl"
        for r in map(json.loads, open(f)): G.setdefault((d, r["method"], r["version"]), []).append(r)
    assert all(len(v) == 10 for v in G.values()), {k: len(v) for k, v in G.items() if len(v) != 10}
    return {k: {q: 100 * float(np.mean([r[q] for r in v])) for q in ("nmi", "nmi_cohort", "eta2")} for k, v in G.items()}


def table_ablate(B):
    G = ablate_rows(B)
    L = [r"\begin{table}[!htbp]", r"\caption{The two parts of the fusion step (NMI $\times100$, ten seeds). The completed views are clustered as they are (none), with every instance scaled to unit length (unit), with every view reduced to 50 principal components (reduced), and with both, which is the step. Cohort: NMI between the clustering and the cohort, that is, the set of views that an instance records, without and with the step. Length: share of the variance of the instance lengths that the cohort explains, before the step (\%).}", r"\label{tab:ablate}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l cccc cc c cccc cc c@{}}", r"\toprule",
         r" & \multicolumn{7}{c}{kNN imputation} & \multicolumn{7}{c}{low-rank imputation}\\", r"\cmidrule(lr){2-8}\cmidrule(l){9-15}", r" & \multicolumn{4}{c}{NMI} & \multicolumn{2}{c}{cohort} & length & \multicolumn{4}{c}{NMI} & \multicolumn{2}{c}{cohort} & length\\", r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){9-12}\cmidrule(lr){13-14}",
         "Setting" + r" & none & unit & reduced & both & without & with & " * 2 + r"\\", r"\midrule"]
    for i, (d, n) in enumerate(ABL):
        if i == len(REAL): L.append(r"\midrule")
        L.append(n + "".join(" & " + " & ".join(f"{G[d, m, v]['nmi']:.1f}" for v in VER) + f" & {G[d, m, 'none']['nmi_cohort']:.1f} & {G[d, m, 'both']['nmi_cohort']:.1f} & {G[d, m, 'none']['eta2']:.0f}" for m in ("Kimp", "LRimp")) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return [r"\resizebox{\textwidth}{!}{" + x if x.startswith(r"\begin{tabular}") else (x + "}" if x == r"\end{tabular}" else x) for x in L]


def ablate_macros(B):
    G = ablate_rows(B); M = {}; f = lambda x: f"{x:.1f}"
    for d, t in (("cortex_stage2", "Six"), ("cortex_stage2_no3c", "Five")):
        for m, k in (("LRimp", "Lr"), ("Kimp", "Knn")):
            for v in VER: M[f"ab{k}{v.capitalize()}{t}"] = f(G[d, m, v]["nmi"])
            M[f"ab{k}Coh{t}"], M[f"ab{k}CohStep{t}"], M[f"ab{k}Len{t}"] = f(G[d, m, "none"]["nmi_cohort"]), f(G[d, m, "both"]["nmi_cohort"]), f"{G[d, m, 'none']['eta2']:.0f}"
    L = {d: G[d, "LRimp", "none"]["eta2"] for d, _ in ABL}; U = {d: G[d, "LRimp", "unit"]["nmi"] - G[d, "LRimp", "none"]["nmi"] for d, _ in ABL}; hi = [d for d in L if L[d] > 40]; lo = [d for d in L if L[d] < 5]
    assert set(hi) == {"cortex_stage2", "cortex_stage2_no3c", "tcga_legacy9"} and len(lo) == 5 and set(L) - set(hi) - set(lo) == {"tcga_pancan"} and min(U[d] for d in hi) > max(abs(U[d]) for d in lo) and max(U[d] for d in lo) < U["tcga_pancan"] < min(U[d] for d in hi)
    for k, x, w in (("LenHi", L, hi), ("UnitHi", U, hi)): M[f"ab{k}Min"], M[f"ab{k}Max"] = (f"{g(x[d] for d in w):.{0 if k == 'LenHi' else 1}f}" for g in (min, max))
    M["abLenLoMax"], M["abUnitLoMax"], M["abLenPan"], M["abUnitPan"] = f"{max(L[d] for d in lo):.0f}", f(max(abs(U[d]) for d in lo)), f"{L['tcga_pancan']:.0f}", f(U["tcga_pancan"])
    for t, d in (("Six", "cortex_stage2"), ("Five", "cortex_stage2_no3c")): assert G[d, "Kimp", "reduce"]["nmi"] - G[d, "Kimp", "none"]["nmi"] > 20 > 5 > abs(G[d, "Kimp", "unit"]["nmi"] - G[d, "Kimp", "none"]["nmi"]), t
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", type=Path, default=Path("../build")); a = ap.parse_args(); R = fusion_rows(a.build)
    for k, r in R.items(): print(k, f"{r['mean']:+.2f} boot [{r['lo']:+.2f}, {r['hi']:+.2f}] t [{r['tlo']:+.2f}, {r['thi']:+.2f}] settings + {r['spos']}/{r['n']}", {a: (round(b[0], 1), b[1]) for a, b in r["by"].items()})
    print(macros(a.build, R))
