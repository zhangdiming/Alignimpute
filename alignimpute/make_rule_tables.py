from __future__ import annotations
import argparse, glob, json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import fusion_tables as CT, rule_stats as ST
from .results import load
from .style import BLUE, GREEN, GREY, INK, ORANGE, RED
from .make_nc_figures import GRID, INK2, W
from .rule import IMC, POL, SRC, choose, control, evaluate

BN = {"handwritten": "HandWritten", "caltech101_7": "Caltech101-7", "caltech101_20": "Caltech101-20", "outdoorscene": "OutdoorScene", "aloi": "ALOI", "nuswide": "NUS-WIDE", "proteinfold": "ProteinFold"}
RN = {"pbmc_mimitou": "PBMC", "bmmc_site1": "BMMC", "tcga_legacy9": "TCGA 9", "tcga_pancan": "PanCan", "cortex_stage2_no3c": "Cortex 5", "cortex_stage2": "Cortex 6"}


def fig_rule(P, out):
    E = P["e1"]; fig, ax = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.15]))
    cs = sorted({float(s["spec"].split(":")[2]) for s in E})
    for tag, col, mk, lab in (("best", ORANGE, "o", "most predictive hub"), ("worst", BLUE, "s", "least predictive hub")):
        Y = []
        for d in BN:
            g = {float(s["spec"].split(":")[2]): ST.gap(s) for s in E if s["data"] == d and s["tag"] == tag}
            if len(g) < len(cs): continue
            ax[0].plot(cs, [g[c] for c in cs], color=col, lw=.6, alpha=.35, zorder=1); Y.append([g[c] for c in cs])
        if Y: ax[0].plot(cs, np.mean(Y, 0), color=col, lw=1.8, marker=mk, ms=3.8, zorder=3, label=lab)
    ax[0].set_xlabel("hub coverage $h$"); ax[0].set_ylabel("alignment $-$ imputation (NMI)"); ax[0].set_title("(a)", loc="left", fontsize=8, pad=14); ax[0].legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-.02, .99), ncol=2, handlelength=1.6, columnspacing=1, borderaxespad=.1)
    for nm, T, mk, col in (("benchmarks", P["e1"] + P["e4d"], "o", BLUE), ("real graphs", P["newreal"], "D", RED)):
        ax[1].scatter([s["r"] for s in T], [ST.gap(s) for s in T], s=11, marker=mk, facecolor=[col if s["h"] >= .9 else "#ffffff" for s in T], edgecolor=col, lw=.7, label=nm, zorder=2)
    ax[1].axvline(.5, color=INK2, lw=.8, ls=(0, (3, 2))); ax[1].text(.49, .985, "$r=0.5$", transform=ax[1].get_xaxis_transform(), fontsize=7, va="top", ha="right", color=INK2)
    ax[1].set_xlabel("predictability of the other views from the hub, $r$"); ax[1].set_title("(b)", loc="left", fontsize=8, pad=14)
    key = [plt.Line2D([], [], ls="", marker=m, ms=3.6, mfc=f, mec=c, mew=.7, label=l) for m, f, c, l in (("o", "#ffffff", BLUE, "benchmarks"), ("D", "#ffffff", RED, "real graphs"), ("s", INK2, INK2, "$h\\geq0.9$"), ("s", "#ffffff", INK2, "$h<0.9$"))]
    ax[1].legend(handles=key, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(-.02, .99), ncol=4, handletextpad=.1, columnspacing=.9, borderaxespad=.1)
    for a in ax: a.axhline(0, color=INK, lw=.8, zorder=0); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
    fig.tight_layout(w_pad=1.2); fig.savefig(out / "rule_map.pdf", bbox_inches="tight"); plt.close(fig)


SY = {"private": "view-specific content", "noise": "noise", "shift": "shift of class proportions", "flat": "spread of the spectrum", "linear": "non-orthogonal maps", "pairs": "pairs on one edge", "mispair": "mispaired fraction"}


def synth(B):
    R = load(B / "r1/norm/synth.jsonl"); G = defaultdict(list)
    for r in R: G[r["factor"], r["value"]].append(r)
    return {k: {m: (float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v], ddof=1) / np.sqrt(len(v)))) for m in v[0] if m not in ("factor", "value", "seed")} for k, v in G.items()}


def fig_sens(B, out, facs=("private", "shift", "linear", "pairs", "mispair"), name="sensitivity.pdf"):
    G = synth(B); fig, ax = plt.subplots(2, len(facs), figsize=(W * 1.25, 2.9), sharey="row")
    for j, f in enumerate(facs):
        v = sorted(k[1] for k in G if k[0] == f); x = np.arange(len(v))
        for m, col, mk, ls, lab in (("nmi_complete", GREY, None, (0, (2, 2)), "complete views"), ("nmi_L1", BLUE, "o", "-", "linear graph sync."), ("nmi_Kimpn", ORANGE, "s", "-", "kNN imputation"), ("nmi_LRimpn", GREEN, "^", "-", "low-rank imputation")):
            y = [G[f, a][m] for a in v]; ax[0, j].errorbar(x, [a[0] for a in y], [a[1] for a in y], color=col, marker=mk, ms=3, lw=1.2, ls=ls, label=lab, elinewidth=.6)
        y = [G[f, a]["frame_err"] for a in v]; ax[1, j].errorbar(x, [a[0] for a in y], [a[1] for a in y], color=BLUE, marker="o", ms=3, lw=1.2, elinewidth=.6)
        for i in (0, 1): ax[i, j].set_xticks(x, [f"{a:g}" for a in v] if i else [], fontsize=6); ax[i, j].grid(axis="y", color=GRID, lw=.5); ax[i, j].set_axisbelow(True)
        ax[1, j].set_xlabel(SY[f], fontsize=7.5)
    ax[0, 0].set_ylabel("NMI"); ax[1, 0].set_ylabel("frame error"); ax[1, 0].set_ylim(0, 1.05); h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, 1.04)); fig.tight_layout(w_pad=.5, h_pad=.4); fig.savefig(out / name, bbox_inches="tight"); plt.close(fig)


RULES = [("Rule", "R0"), ("\\hspace{0.6em}coverage condition only", "coverage only (h >= 0.9)"), ("\\hspace{0.6em}predictability condition only", "predictability only"), None,
         ("Always align, method as in the rule", "always align (S on chains)"), ("Always linear graph sync.", "always L1"), ("Always low-rank imputation", "always LRimp"), ("Always kNN imputation", "always Kimp"), ("\\hspace{0.6em}low-rank, without the fusion step", "always LRimp, no step"), ("\\hspace{0.6em}kNN, without the fusion step", "always Kimp, no step"), None,
         ("Always align, host on raw features$^\\dagger$", "post hoc: always align, host on raw"), ("Rule, host on raw features$^\\dagger$", "post hoc: rule, host on raw")]


def table_rule(P):
    cols = [("sub", "First settings"), ("e1", "Hub benchmarks"), ("newreal", "Further real graphs")]; L = [r"\begin{table}[!htbp]",
        r"\caption{The prespecified label-free rule against fixed choices and against the best method chosen with labels. NMI: mean over the settings. Regret: NMI points behind the best candidate (linear graph synchronisation, the host with in-loop synchronisation where it ran, kNN and low-rank imputation, each with and without the fusion step), mean and largest. Family: share of the settings in which the chosen family holds the best candidate. Imputation uses the fusion step unless stated. The rule was fixed after the first group of settings and before the other two were run. $^\dagger$: suggested by the hub benchmarks, not prespecified; aligns with the host on raw features whatever the diameter, and with linear graph synchronisation on principal components.}",
        r"\label{tab:rule}", r"\centering\footnotesize\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}l" + " cccc" * len(cols) + r"@{}}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{n} ({len(P[k])})}}" for k, n in cols) + r"\\", "".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(cols))),
        "Choice" + " & NMI & mean & largest & family" * len(cols) + r"\\", r"\midrule"]
    for x in RULES:
        if x is None: L.append(r"\midrule"); continue
        E = [evaluate(P[k], POL[x[1]]) for k, _ in cols]; L.append(x[0] + "".join(f" & {e['nmi']:.1f} & {e['regret']:.1f} & {e['worst']:.1f} & {100 * e['family']:.0f}\\%" for e in E) + r"\\")
    b = [np.mean([max(ST.cand(s).values()) for s in P[k]]) for k, _ in cols]; L += [r"\midrule", "best candidate, chosen with labels" + "".join(f" & {v:.1f} & 0.0 & 0.0 & 100\\%" for v in b) + r"\\", r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return [r"\resizebox{\textwidth}{!}{" + x if x.startswith(r"\begin{tabular}") else (x + "}" if x == r"\end{tabular}" else x) for x in L]


def wrap(L): return [r"\resizebox{\textwidth}{!}{" + x if x.startswith(r"\begin{tabular}") else (x + "}" if x == r"\end{tabular}" else x) for x in L]


def e2(B):
    R = load(B / "r1/e2_shift.jsonl"); K = ("overlap", "weighted", "target", "target_vs_mean_imputation"); out = []
    for lab, T in [(("no shift" if al == 0 else rf"$\alpha={al:g}$"), [r for r in R if r.get("alpha") == al]) for al in (0.0, 1.0, 0.3, 0.1)] + [("TCGA 9, one cancer type left out", [r for r in R if r["data"] == "tcga_legacy9"]), ("PBMC, one batch left out", [r for r in R if r["data"] == "pbmc_mimitou"])]:
        out.append((lab, len(T), [float(np.mean([r[k] for r in T])) for k in K], [float(np.mean([abs(r[k] - r["target"]) for r in T])) for k in ("overlap", "weighted")]))
    return out


def table_e2(B):
    L = [r"\begin{table}[!htbp]", r"\caption{Does the predictability measured on co-observed instances hold where a view has to be imputed? $R^2$ of kNN regression from the hub to another view: cross-validated on the overlap, the same with importance weights that move the overlap towards the instances to be imputed, and the true value on those instances, whose view is held back here. Last of the $R^2$ columns: the true value against imputation by the mean of the overlap. Error: mean absolute difference to the true value over the cases (data set, seed and view, or view and left-out source). Benchmarks: HandWritten, Caltech101-7, Caltech101-20, OutdoorScene and ALOI, class proportions of the cohorts drawn from a Dirichlet distribution with parameter $\alpha$.}",
         r"\label{tab:e2}", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule", r" & & \multicolumn{4}{c}{$R^2$} & \multicolumn{2}{c}{error}\\", r"\cmidrule(lr){3-6}\cmidrule(l){7-8}", r"Population & cases & overlap & weighted & true & true, against the mean & overlap & weighted\\", r"\midrule"]
    for i, (lab, n, m, e) in enumerate(e2(B)):
        if i == 4: L.append(r"\midrule")
        L.append(f"{lab} & {n} & " + " & ".join(f"${x:.2f}$" for x in m + e) + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


E5M = [("Alignment", [("Linear graph sync.", "L1"), ("Host, in-loop sync.", "S"), ("Linear-sync first assignment", "ALw"), ("StabMap", "StabMap")]),
       ("Imputation", [("kNN imputation + $k$-means", "Kimp"), ("kNN imputation + fusion step", "Kimpn"), ("Low-rank imputation + $k$-means", "LRimp"), ("Low-rank imputation + fusion step", "LRimpn"), ("RecFormer", "RecFormer"), ("ATTMVC on imputed views", "ATTMVC")]),
       ("Deep IMVC", [("FreeCSL", "FreeCSL"), ("DVIMC", "DVIMC"), ("DIMVC-HIA", "DIMVC-HIA")])]
E5R = [("pbmc_mimitou", "natural", "PBMC"), ("bmmc_site1", "natural", "BMMC"), ("tcga_pancan", "natural", "PanCan"), ("cortex_stage2_no3c", "natural", "Cortex 5"), ("cortex_stage2", "natural", "Cortex 6"), ("tcga_legacy9", "natural", "TCGA 9")]
E5B = [(d, t, n) for t, n in (("chain", "chain"), ("thin05", "thin")) for d in ("handwritten", "caltech101_7", "caltech101_20")]


def e5(B, metric="nmi"):
    out = {}
    for f in glob.glob(str(B / "r1/e5/*.jsonl")):
        D = {}
        for r in map(json.loads, open(f)): D[r["cfg_id"], r["seed"]] = r
        z = {c: r["nmi"] for (c, s), r in D.items() if s == 0}; r0 = next(iter(D.values())); k = (r0["method"], r0["dataset"], r0["topology"])
        if len(z) < 8: continue
        if max(z.values()) < 0: out[k] = None; continue
        b = max(range(8), key=lambda c: z[c]); v = [100 * D[b, s][metric] for s in range(1, 6) if (b, s) in D and D[b, s]["status"] == "ok"]
        if len(v) >= 3: out[k] = (float(np.mean(v)), float(np.std(v, ddof=1)), b, len(v))
    return out


def table_e5(B):
    T = e5(B); cols = E5R + E5B; best = {c: max((v[0] for k, v in T.items() if v and k[1:] == c[:2]), default=None) for c in cols}
    L = [r"\begin{table}[!htbp]", r"\caption{Every method tuned with the same budget (NMI $\times100$): eight configurations per method and setting, among them the one used elsewhere in this paper; the configuration with the highest NMI on seed 0, chosen with labels for every method alike, is run on seeds 1 to 5, whose mean is given. Bold: best mean per column. --: did not finish. In \budBadTestCells{} cells of DIMVC-HIA and FreeCSL some of the five runs failed, and the mean is over the others. Standard deviations and the selected configurations are in the Supplementary Material.}",
         r"\label{tab:budget}", r"\centering\footnotesize\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{@{}l" + "c" * 6 + " " + "c" * 6 + r"@{}}", r"\toprule", r" & & & & & & & \multicolumn{3}{c}{chain} & \multicolumn{3}{c}{5\% thin edge}\\", r"\cmidrule(lr){8-10}\cmidrule(l){11-13}",
         "Method & " + " & ".join(n for *_, n in E5R) + " & HW & Cal-7 & Cal-20 & HW & Cal-7 & Cal-20" + r"\\", r"\midrule"]
    for i, (fam, ms) in enumerate(E5M):
        if i: L.append(r"\midrule")
        L.append(r"\multicolumn{13}{@{}l}{\textit{" + fam + r"}}\\")
        for n, m in ms:
            c = []
            for q in cols:
                v = T.get((m, *q[:2])); c.append("--" if not v else (r"\textbf{%.1f}" if v[0] == best[q] else "%.1f") % v[0])
            L.append(r"\hspace{0.6em}" + n + " & " + " & ".join(c) + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def table_e5std(B):
    T = e5(B); cols = E5R + E5B
    L = [r"\begin{table}[!htbp]", r"\caption{Equal tuning budget: standard deviation over seeds 1 to 5 of the NMI values ($\times100$) of Table~\ref*{M-tab:budget}, and after the slash the selected configuration, numbered from 1 in the order in which the text lists the values, the last one varying fastest; 1 is the configuration used in the rest of the paper.}",
         r"\label{tab:budgetstd}", r"\centering\footnotesize\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{@{}l" + "c" * 6 + " " + "c" * 6 + r"@{}}", r"\toprule", r" & & & & & & & \multicolumn{3}{c}{chain} & \multicolumn{3}{c}{5\% thin edge}\\", r"\cmidrule(lr){8-10}\cmidrule(l){11-13}",
         "Method & " + " & ".join(n for *_, n in E5R) + " & HW & Cal-7 & Cal-20 & HW & Cal-7 & Cal-20" + r"\\", r"\midrule"]
    for fam, ms in E5M:
        for n, m in ms: L.append(n + " & " + " & ".join("--" if not T.get((m, *q[:2])) else "%.1f\\,/\\,%d" % (T[(m, *q[:2])][1], T[(m, *q[:2])][2] + 1) for q in cols) + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def e6(B):
    G = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(B / "r1/e6/*.jsonl")):
        for r in map(json.loads, open(f)): G[r["data"], "@a" in r["spec"], int(r["spec"].split(":")[-1])][r["method"]].append((100 * r["nmi"], 100 * r.get("nmi_component", np.nan)))
    N = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(B / "r1/norm/e6/*.jsonl")):
        for r in map(json.loads, open(f)): N[r["data"], "@a" in r["spec"], int(r["spec"].split(":")[-1])][r["method"]].append((100 * r["nmi"], 100 * r.get("nmi_component", np.nan)))
    for k, d in G.items(): assert set(N[k]) == set(IMC), k; d.update(N[k])
    return {k: {m: np.mean(v, 0) for m, v in d.items()} for k, d in G.items()}


def e3real(B):
    G = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(str(B / "r1/e3/mis_*.jsonl")):
        for r in map(json.loads, open(f)): G[r["data"], float(r["spec"].split(":")[-1])][r["method"]].append(100 * r["nmi"])
    for (d, sp, _), m in control(B, "e3").items(): G[d, float(sp.split(":")[-1])].update({a: [100 * x for x in v.values()] for a, v in m.items()}); assert all(len(v) == 5 for v in m.values()), (d, sp)
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in G.items()}


NM = {**BN, **RN}
MS = [("L1", "linear sync."), ("Kimpn", "kNN"), ("LRimpn", "low-rank")]; M5 = ("L1", *IMC)


MISD = ("handwritten", "caltech101_7", "caltech101_20", "cortex_stage2")


def mis_rows(B):
    G = {}; base = {s["name"]: s["nmi"] for s in ST.retro(B)}; h = lambda d: "ALw" if d == "cortex_stage2" else "S"
    for (d, q), v in e3real(B).items(): G[d, q] = {m: v[m] for m in M5 if m in v}; G[d, q].update({"host": v[h(d)]} if h(d) in v else {})
    for d in MISD:
        n = base.get("cortex_stage2" if d == "cortex_stage2" else f"{d}_chain")
        if n: G[d, 0.0] = {**{m: n[m] for m in M5}, "host": n[h(d)]}
    return G


def table_mis(B):
    G = mis_rows(B); ds = [d for d in MISD if any(k[0] == d and k[1] > 0 for k in G)]; fr = sorted({k[1] for k in G}); C = MS + [("host", "host")]; w = len(C)
    L = [r"\begin{table}[!htbp]", r"\caption{Wrong pairs on real views (NMI $\times100$): in every cohort, the given fraction of the instances receives one view of another instance of the cohort; these instances are not scored. Benchmarks: the chains of Section~\ref*{M-sec:bench}; host: in-loop synchronisation. Cortex~6: the natural graph; host: linear-sync first assignment. kNN and low-rank: imputation with the fusion step. Ten seeds without wrong pairs and five otherwise. Bold: best of the four.}", r"\label{tab:mis}",
         r"\centering\footnotesize\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}l" + (" " + "c" * w) * len(ds) + r"@{}}", r"\toprule", " & " + " & ".join(rf"\multicolumn{{{w}}}{{c}}{{{NM[d]}}}" for d in ds) + r"\\", "".join(rf"\cmidrule(lr){{{2 + w * i}-{1 + w * (i + 1)}}}" for i in range(len(ds))), "Fraction" + " & linear & kNN & low-rank & host" * len(ds) + r"\\", r"\midrule"]
    for q in fr:
        c = []
        for d in ds:
            g = G.get((d, q), {}); b = max((round(g[m], 1) for m, _ in C if m in g), default=0); c += [("--" if m not in g else (r"\textbf{%.1f}" if round(g[m], 1) == b else "%.1f") % g[m]) for m, _ in C]
        L.append(f"{100 * q:.0f}\\% & " + " & ".join(c) + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def table_e6(B):
    G = e6(B); ds = ("handwritten", "caltech101_7", "caltech101_20"); ms = sorted({k[2] for k in G}); C = [("L1", "linear"), ("PM", "matched"), ("Kimpn", "kNN"), ("LRimpn", "low-rank"), ("S", "host")]
    L = [r"\begin{table}[!htbp]", r"\caption{Joining two components (NMI $\times100$, ten seeds, five for the host): the middle edge of the six-view chains keeps $m$ co-observed instances; with $m=0$ the graph has two components. Linear: linear graph synchronisation; matched: the same per component, with the components joined by matching their cluster prototypes without any pair (Theorem~\ref*{M-supp:thm:t1p}(b)); kNN and low-rank: imputation with the fusion step; host: in-loop synchronisation. Bottom: cohorts with class proportions from a Dirichlet distribution with parameter 0.3.}", r"\label{tab:bridge}",
         r"\centering\footnotesize\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}r" + (" " + "c" * len(C)) * len(ds) + r"@{}}", r"\toprule", " & " + " & ".join(rf"\multicolumn{{{len(C)}}}{{c}}{{{BN[d]}}}" for d in ds) + r"\\", "".join(rf"\cmidrule(lr){{{2 + len(C) * i}-{1 + len(C) * (i + 1)}}}" for i in range(len(ds))), "$m$" + "".join(f" & {n}" for _ in ds for _, n in C) + r"\\", r"\midrule"]
    for sh in (False, True):
        if sh: L.append(r"\midrule")
        for m in ms:
            if not any((d, sh, m) in G for d in ds): continue
            L.append(f"{m}" + "".join(" & " + (f"{G[d, sh, m][k][0]:.1f}" if (d, sh, m) in G and k in G[d, sh, m] else "--") for d in ds for k, _ in C) + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def table_hub(P):
    H = (.5, .6, .7, .8, .9, .95, 1.)
    L = [r"\begin{table}[!htbp]", r"\caption{Hub benchmarks (NMI points, five seeds): best of linear graph synchronisation and the host with in-loop synchronisation minus the best of kNN and low-rank imputation with and without the fusion step, and the same for linear graph synchronisation alone, at seven hub coverages. $r$: range of the predictability over the seven coverages. Best and worst: the hub that predicts the other views best and worst.}",
         r"\label{tab:hub}", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lll rrrrrrr@{}}", r"\toprule", r" & & & \multicolumn{7}{c}{hub coverage}\\", r"\cmidrule(l){4-10}", "Benchmark, hub & $r$ & gap & " + " & ".join("%g" % h for h in H) + r"\\", r"\midrule"]
    tf = lambda s: s["nmi"]["L1"] - max(s["nmi"][m] for m in IMC)
    for d in BN:
        for t in ("best", "worst"):
            T = {round(float(s["spec"].split(":")[-1]), 2): s for s in P["e1"] if s["data"] == d and s["tag"] == t}
            if len(T) < 7: continue
            rs = [s["r"] for s in T.values()]
            L.append(f"{BN[d]}, {t} & {min(rs):.2f} to {max(rs):.2f} & family & ".replace("-0.00", "0.00").replace("-0.", "$-$0.") + " & ".join(pmt(ST.gap(T[round(h, 2)])) for h in H) + r"\\"); L.append(" & & linear & " + " & ".join(pmt(tf(T[round(h, 2)])) for h in H) + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


pmt = lambda x: ("$+" if round(x, 1) >= 0 else "$-") + f"{abs(x):.1f}$"


def table_thr(P):
    HS, RS = (0, .6, .7, .8, .9, .95, 1.01), (-1, .2, .3, .4, .5, .6, 1.01); S = P["new"]; al = ST.macro(S, [ST.regret(s, choose(s, h0=9)[1]) for s in S]); v = {(h, r): ST.macro(S, [ST.regret(s, choose(s, h0=h, r0=r)[1]) for s in S]) for h in HS for r in RS}; b = min(round(x, 1) for x in v.values())
    L = [r"\begin{table}[!htbp]", rf"\caption{{Thresholds of the rule: mean regret over the {len(S)} new settings (NMI points behind the best candidate, imputation with the fusion step, every source data set with equal weight). A row gives the smallest coverage and a column the smallest predictability that make the hub a pivot. `None': the condition is dropped; `never': no hub is a pivot, so the rule always aligns ({al:.1f}). Italic: the prespecified thresholds; bold: the smallest values.}}", r"\label{tab:thr}",
         r"\centering\footnotesize\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}l" + "c" * len(RS) + "@{}}", r"\toprule", rf" & \multicolumn{{{len(RS)}}}{{c}}{{predictability $r\ge$}}\\", rf"\cmidrule(l){{2-{len(RS) + 1}}}", r"Coverage $h\ge$ & none & " + " & ".join("%g" % r for r in RS[1:-1]) + r" & never\\", r"\midrule"]
    for h in HS: L.append(("none" if h == 0 else "never" if h > 1 else "%g" % h) + " & " + " & ".join((r"\textit{%.1f}" if (h, r) == (.9, .5) else r"\textbf{%.1f}" if round(v[h, r], 1) == b else "%.1f") % v[h, r] for r in RS) + r"\\")
    return L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]


def graphs(B):
    G = defaultdict(list); out = {}
    for x in ("e4a", "e4b", "e4c", "e4d"):
        for f in glob.glob(str(B / f"r1/{x}/*.jsonl")):
            for r in map(json.loads, open(f)): G[x, r["data"], r["spec"]].append(r)
    N = {x: control(B, x) for x in ("e4a", "e4b", "e4c", "e4d")}
    for k, R in G.items():
        m = defaultdict(dict)
        for r in R: m[r["method"]][r["seed"]] = 100 * r["nmi"]
        c = N[k[0]].get((k[1], k[2], "")); assert c and set(c) == set(IMC) and all(len(v) >= len(m["L1"]) for v in c.values()), (k, c and {a: len(v) for a, v in c.items()})
        for a, v in c.items(): m[a] = {s_: 100 * x for s_, x in v.items()}
        one = list({r["seed"]: r for r in R}.values()); g = {q: float(np.mean([r[q] for r in one])) for q in ("n", "n_components", "diameter", "hub_cov", "hub_r2", "min_edge")}; out[k] = (g, {a: (float(np.mean(list(v.values()))), len(v)) for a, v in m.items()})
    return out


GM = [("L1", "linear"), ("S", "host"), ("ALw", "lin. first"), ("Kimp", "kNN"), ("Kimpn", "with step"), ("LRimp", "low-rank"), ("LRimpn", "with step")]


def table_graphs(B):
    G = graphs(B); rows = GRAPH_ROWS
    L = [r"\begin{table}[!htbp]", r"\caption{Larger and more complex graphs (NMI $\times100$). Top: large or long graphs. Bottom: real assemblies cut into two groups of views that are linked by a given number of instances; with no link the graph has two components. $n$: instances; diam.: diameter, within components if there are several; $h$, $r$: hub coverage and predictability. Linear: linear graph synchronisation; host: in-loop synchronisation; lin.\ first: linear-sync first assignment; with step: the method to its left, clustered after the fusion step. Bold: best of the row; --: not run (on BMMC the hosts ran out of memory).}", r"\label{tab:graphs}",
         r"\centering\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l rcccc ccc cccc@{}}", r"\toprule", r" & & & & & & \multicolumn{3}{c}{alignment} & \multicolumn{4}{c}{imputation}\\", r"\cmidrule(lr){7-9}\cmidrule(l){10-13}", "Graph & $n$ & views & diam. & $h$ & $r$ & " + " & ".join(n for _, n in GM) + r"\\", r"\midrule"]
    for k, nm in rows:
        if k is None: L.append(r"\midrule"); continue
        if k not in G: continue
        g, m = G[k]; b = max(round(m[a][0], 1) for a, _ in GM if a in m)
        L.append(f"{nm} & " + f"{g['n']:,.0f}".replace(",", r"\,") + f" & {VIEWS[k[1]]} & {g['diameter']:.0f} & {g['hub_cov']:.2f} & " + ("--" if g["hub_r2"] != g["hub_r2"] else f"{g['hub_r2'] + 0.0:.2f}".replace("-0.00", "0.00").replace("-0.", "$-$0.")) + " & " + " & ".join("--" if a not in m else (r"\textbf{%.1f}" if round(m[a][0], 1) == b else "%.1f") % m[a][0] for a, _ in GM) + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


VIEWS = {"bmmc_all": 3, "depmap9": 9, "proteinfold": 12, "cortex_stage2": 6, "tcga_legacy9": 9, "tcga_pancan": 4}
GRAPH_ROWS = [(("e4a", "bmmc_all", "natural"), "BMMC, all sites"), (("e4b", "depmap9", "natural"), "Cell lines"), (("e4d", "proteinfold", "chain"), "ProteinFold chain"), (("e4d", "proteinfold", "thin05"), "ProteinFold thin"), (None, "")] + [(("e4c", d, f"natural|bridge:{b}:{m}"), f"{n}, {m if m else 'no'} links") for d, b, n, ms in (("cortex_stage2", "0.1.2", "Cortex 6", (128, 32, 8, 2, 0)), ("tcga_legacy9", "0.1.2.3.4.8", "TCGA 9", (512, 128, 32, 8, 0)), ("tcga_pancan", "0.1", "PanCan", (512, 128, 32, 8, 0))) for m in ms]


def subs(B):
    return ST.runs(B, "e4e", "E4e")


def table_sub(B):
    S = [s for s in subs(B) if all(m in s["nmi"] for m in ("L1", *IMC))]; n3 = lambda q: [s for s in S if q(s)]
    C = [("all", lambda s: True), ("Cortex 6", lambda s: s["data"] == "cortex_stage2"), ("TCGA 9", lambda s: s["data"] == "tcga_legacy9"), None, ("connected", lambda s: s["comps"] == 1), ("two or more components", lambda s: s["comps"] > 1), ("an edge with fewer than 32 pairs", lambda s: s["min_edge"] < 32), ("diameter of three", lambda s: s["diam"] >= 3)]
    L = [r"\begin{table}[!htbp]", rf"\caption{{{len(S)} sub-assemblies of Cortex~6 and TCGA~9 with their natural masks (NMI $\times100$, three seeds): means over the sub-assemblies with the stated property. Lin.\ first: host with a linear-sync first assignment. Linear ahead: share of the sub-assemblies in which linear graph synchronisation is ahead of low-rank imputation, without and with the fusion step.}}", r"\label{tab:sub}", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lr cc cccc rr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{alignment} & \multicolumn{2}{c}{kNN imputation} & \multicolumn{2}{c}{low-rank imputation} & \multicolumn{2}{c}{linear ahead}\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}", r"Sub-assemblies & number & linear & lin.\ first & without & with & without & with & without & with\\", r"\midrule"]
    for c in C:
        if c is None: L.append(r"\midrule"); continue
        T = n3(c[1])
        if not T: continue
        q = lambda m: ("%.1f" % np.mean([s["nmi"][m] for s in T])) if all(m in s["nmi"] for s in T) else "--"; w = lambda m: 100 * np.mean([s["nmi"]["L1"] >= s["nmi"][m] for s in T])
        L.append(f"{c[0]} & {len(T)} & " + " & ".join(q(m) for m in ("L1", "ALw", "Kimp", "Kimpn", "LRimp", "LRimpn")) + f" & {w('LRimp'):.0f}\\% & {w('LRimpn'):.0f}\\%" + r"\\")
    return wrap(L + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def metric_rows(B):
    out = {}
    for q in ("nmi", "ari", "acc"):
        P = ST.collect(B, q); S = P["new"]; R, A = POL["R0"], POL["always align (S on chains)"]; x = [ST.regret(s, R(s)[1]) - ST.regret(s, A(s)[1]) for s in S]; lo, hi = ST.boot(S, x); T = e5(B, q); w = 0
        for c in E5R + E5B:
            v = {f_: max(T[(m, *c[:2])][0] for _, m in ms if T.get((m, *c[:2]))) for f_, ms in E5M if any(T.get((m, *c[:2])) for _, m in ms)}; w += v["Alignment"] > max(b for f_, b in v.items() if f_ != "Alignment")
        n = lambda T_: (sum(ST.gap(s) >= 0 for s in T_), len(T_)); n0 = lambda T_: (sum(ST.gap(s, ("Kimp", "LRimp")) >= 0 for s in T_), len(T_)); out[q] = dict(hub=n(P["e1"]), real=n(P["newreal"]), hub0=n0(P["e1"]), real0=n0(P["newreal"]), all=n(S), all0=n0(S), low=n([s for s in S if s["r"] < .5]), high=n([s for s in S if s["r"] >= .5]), fam=(evaluate(S, R)["family"], evaluate(S, A)["family"]), gain=(-ST.macro(S, x), -hi, -lo), bud=w, cal=n([s for s in P["e1"] if s["data"].startswith("caltech")]))
    return out


def table_metric(B):
    M = metric_rows(B); Q = ("nmi", "ari", "acc"); c = lambda k: " & ".join(f"{M[q][k][0]} of {M[q][k][1]}" for q in Q); pm = lambda x: (f"$-${abs(x):.2f}" if round(x, 2) < 0 else f"{abs(x):.2f}")
    L = [r"\begin{table}[!htbp]", r"\caption{The comparison of the two families by each of the three measures. Alignment ahead: number of settings in which the better of the two alignment candidates is ahead of the best imputation candidate, with the fusion step available to imputation unless stated. Gain: regret of always aligning minus regret of the rule, equal weight for each source data set, with the 95\% interval over resampled sources. The last row counts the settings of Table~\ref*{M-tab:budget}, tuned by NMI in every column.}", r"\label{tab:metric}", r"\centering\footnotesize", r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r" & NMI & ARI & ACC\\", r"\midrule",
         "Alignment ahead, hub benchmarks & " + c("hub") + r"\\", r"\hspace{0.6em}without the step & " + c("hub0") + r"\\", "Alignment ahead, further real graphs & " + c("real") + r"\\", r"\hspace{0.6em}without the step & " + c("real0") + r"\\", "Alignment ahead, all new settings with $r<0.5$ & " + c("low") + r"\\", "Alignment ahead, all new settings with $r\\ge0.5$ & ".replace("\\\\", "\\") + c("high") + r"\\", r"\midrule",
         "Better family chosen, rule & " + " & ".join(f"{100 * M[q]['fam'][0]:.0f}\\%" for q in Q) + r"\\", "Better family chosen, always aligning & " + " & ".join(f"{100 * M[q]['fam'][1]:.0f}\\%" for q in Q) + r"\\", "Gain of the rule over always aligning (points) & " + " & ".join(f"{pm(M[q]['gain'][0])} [{pm(M[q]['gain'][1])}, {pm(M[q]['gain'][2])}]" for q in Q) + r"\\", r"\midrule",
         "Alignment ahead, equal tuning budget & " + " & ".join(f"{M[q]['bud']} of 12" for q in Q) + r"\\", r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return wrap(L)


def macros(B, P):
    M = {}; f = lambda x: f"{x:.1f}"
    if (B / "r1/norm/synth.jsonl").exists():
        G = synth(B); g = lambda a, v, m: G[a, v][f"nmi_{m}"][0]
        for nm, a, v in (("PrivOne", "private", 1), ("PrivTwo", "private", 2), ("ShiftFull", "shift", 1), ("LinMax", "linear", 1.5), ("PairTwo", "pairs", 2), ("PairSixteen", "pairs", 16), ("PairNone", "pairs", 0), ("PairThirtyTwo", "pairs", 32), ("MisSixty", "mispair", .6), ("NoiseMax", "noise", .8), ("Base", "private", .5)):
            for k, m in (("Lin", "L1"), ("Knn", "Kimpn"), ("Lr", "LRimpn"), ("All", "complete")): M[f"syn{nm}{k}"] = f(g(a, v, m))
            M[f"syn{nm}Frame"] = f"{G[a, v]['frame_err'][0]:.2f}"
        for v in (2, 4, 8): assert g("pairs", v, "L1") > max(g("pairs", v, m) for m in IMC) + 5
        for m in ("LRimp", "LRimpn"): assert g("private", 2, m) > g("private", 2, "L1") + 30 and g("private", 1, m) > g("private", 1, "L1") + 5
        for a, v in (("mispair", .6), ("mispair", .8), ("shift", 1)): assert g(a, v, "L1") > max(g(a, v, m) for m in IMC) + 5
    if (B / "r1/e3/synth_dim.jsonl").exists():
        T = load(B / "r1/e3/synth_dim.jsonl"); q = lambda v, k: float(np.mean([r[k] for r in T if r["a"] == v])); M["dimKeptNone"] = f"{100 * q(0, 'kept16'):.0f}"; M["dimKeptTwo"] = f"{100 * q(2, 'kept16'):.0f}"; M["dimKeptTwoWide"] = f"{100 * q(2, 'kept32'):.0f}"; M["dimNmiTwoWide"] = f(q(2, "nmi32")); M["dimNmiOneWide"] = f(q(1, "nmi32"))
    R = {r[0]: r for r in e2(B)}
    for nm, k in (("None", "no shift"), ("One", r"$\alpha=1$"), ("Mid", r"$\alpha=0.3$"), ("Strong", r"$\alpha=0.1$"), ("Tcga", "TCGA 9, one cancer type left out"), ("Pbmc", "PBMC, one batch left out")):
        for q, i in (("Over", 0), ("Wt", 1), ("True", 2), ("Mean", 3)): M[f"pred{nm}{q}"] = f"{R[k][2][i]:.2f}"
        M[f"pred{nm}ErrOver"], M[f"pred{nm}ErrWt"] = f"{R[k][3][0]:.2f}", f"{R[k][3][1]:.2f}"
    M["nHubBench"], M["nNewReal"], M["nNew"], M["nNewSrc"] = len(P["e1"]), len(P["newreal"]), len(P["new"]), len({s["group"] for s in P["new"]})
    G3 = mis_rows(B); mi = lambda k: max(G3[k][m] for m in IMC); Z = [k for k in G3 if k[1] >= .2 and k[0] != "cortex_stage2"]; lead = [G3[k]["L1"] - mi(k) for k in Z]; assert len(Z) == 9 and min(lead) > 0, "linear sync. leads on the benchmark chains from 20% wrong pairs on"
    M["misLeadAll"], M["misLeadMin"], M["misLeadMax"] = len(lead), f"{min(lead):.1f}", f"{max(lead):.1f}"; cx = {q: G3["cortex_stage2", q] for q in (0.0, .1, .2, .4, .6)}; cg = [cx[q]["LRimpn"] - cx[q]["L1"] for q in cx]; assert min(cg) > 0 and cg[-1] == min(cg); M["misCxLeadZero"], M["misCxLeadSixty"] = f(cg[0]), f(cg[-1])
    M["misCxLinSixty"], M["misCxLrSixty"], M["misCxHostSixty"], M["misCxKnnSixty"] = (f(cx[.6][m]) for m in ("L1", "LRimpn", "host", "Kimpn"))
    for nm, d in (("Hw", "handwritten"), ("Cs", "caltech101_7"), ("Ct", "caltech101_20"), ("Cx", "cortex_stage2")):
        if (d, .6) in G3 and "L1" in G3[d, .6]:
            for q, m in (("Lin", "L1"), ("Knn", "Kimpn"), ("Lr", "LRimpn"), ("Host", "host")):
                if m in G3[d, .6]: M[f"misDrop{nm}{q}"] = f"{G3[d, 0.0][m] - G3[d, .6][m]:.1f}"
    G6 = {k: {m: v[0] for m, v in x.items()} for k, x in e6(B).items() if not k[1]}
    for nm, d in (("Hw", "handwritten"), ("Cs", "caltech101_7"), ("Ct", "caltech101_20")):
        for mm, w_ in ((0, "Zero"), (1, "One"), (2, "Two"), (8, "Eight"), (16, "Sixteen"), (128, "Many")):
            for q, m in (("Lin", "L1"), ("Match", "PM"), ("Knn", "Kimpn"), ("Lr", "LRimpn"), ("Host", "S")):
                if m in G6.get((d, False, mm), {}): M[f"br{nm}{w_}{q}"] = f"{G6[d, False, mm][m]:.1f}"
    for nm, d in (("Hw", "handwritten"), ("Cs", "caltech101_7"), ("Ct", "caltech101_20")):
        for q, m in (("Lin", "L1"), ("Knn", "Kimpn"), ("Host", "S")): M[f"br{nm}Zero{q}Comp"] = f"{e6(B)[d, False, 0][m][1]:.1f}"
    for nm in ("Hw", "Cs", "Ct"):
        assert float(M[f"br{nm}OneHost"]) < float(M[f"br{nm}ZeroHost"]) and float(M[f"br{nm}SixteenHost"]) > max(float(M[f"br{nm}Sixteen{q}"]) for q in ("Lin", "Knn", "Lr"))
        ms_ = (1, 2, 4, 8, 16, 32, 64, 128); d = {"Hw": "handwritten", "Cs": "caltech101_7", "Ct": "caltech101_20"}[nm]; ah = [G6[d, False, m]["L1"] > max(G6[d, False, m][k] for k in ("Kimpn", "LRimpn")) for m in ms_]; fr = next(i for i in range(len(ms_)) if all(ah[i:])); assert not any(ah[:fr]); M[f"br{nm}LinFrom"] = ms_[fr]
    assert G3["cortex_stage2", .4]["host"] < G3["cortex_stage2", .4]["L1"] and G3["cortex_stage2", .2]["host"] > G3["cortex_stage2", .2]["L1"]
    T5 = e5(B); cols = [q[:2] for q in E5R + E5B]; low = [q for q in cols if q[0].startswith("cortex") or q[1] != "natural"]; fam = {f_: [m for _, m in ms] for f_, ms in E5M}; top = lambda q, ms: max((T5[(m, *q)][0], m) for m in ms if T5.get((m, *q)))
    others = [m for f_, ms in fam.items() if f_ != "Alignment" for m in ms]; gb = {q: top(q, fam["Alignment"])[0] - top(q, others)[0] for q in cols}; M["budMissing"] = sum((m, *q) not in T5 for ms in fam.values() for m in ms for q in cols)
    M["budRealLead"], M["budBenchLead"] = (sum(gb[q] > 0 for q in c) for c in (cols[:6], cols[6:])); M["budRealLo"], M["budRealHi"] = (f"${x:+.1f}$" for x in (min(gb[q] for q in cols[:6]), max(gb[q] for q in cols[:6]))); M["budBenchLo"], M["budBenchHi"] = f(min(gb[q] for q in cols[6:])), f(max(gb[q] for q in cols[6:])); M["budLead"], M["budLowLead"], M["budHighLead"] = sum(v > 0 for v in gb.values()), sum(gb[q] > 0 for q in low), sum(gb[q] > 0 for q in cols if q not in low); M["budLowLo"], M["budLowHi"] = f"{min(gb[q] for q in low):.1f}", f"{max(gb[q] for q in low):.1f}"
    at = [top(q, [m for ms in fam.values() for m in ms])[0] - T5["ATTMVC", *q][0] for q in cols]; M["budAttLo"], M["budAttHi"] = f"{min(at):.1f}", f"{max(at):.1f}"; M["budAttOverLr"] = sum(T5["ATTMVC", *q][0] > T5["LRimpn", *q][0] for q in cols); M["budLrnReg"], M["budLrnMax"] = (f(x) for x in (lambda v: (np.mean(v), max(v)))([top(q, [m for ms in fam.values() for m in ms])[0] - T5["LRimpn", *q][0] for q in cols[:6]])); M["budLinReg"], M["budLinMax"] = (f(x) for x in (lambda v: (np.mean(v), max(v)))([top(q, [m for ms in fam.values() for m in ms])[0] - T5["L1", *q][0] for q in cols[:6]]))
    lin = [top(q, others)[0] - T5["L1", *q][0] for q in cols]; M["budLinLead"], M["budLinLowLead"] = sum(x < 0 for x in lin), sum(top(q, others)[0] < T5["L1", *q][0] for q in low)
    gn = defaultdict(list); bad = defaultdict(int)
    for q in glob.glob(str(B / "r1/e5/*.jsonl")):
        R_ = {(r["cfg_id"], r["seed"]): r for r in load(Path(q))}; z = {c: r["nmi"] for (c, s_), r in R_.items() if s_ == 0}; m = next(iter(R_.values()))["method"]; bad[m] += sum(r["status"] != "ok" for r in R_.values() if "status" in r)
        if len(z) == 8 and z[0] >= 0: gn[m].append(100 * (max(z.values()) - z[0]))
    for m, q in (("L1", "Lin"), ("S", "Host"), ("ALw", "First"), ("StabMap", "Stab"), ("Kimp", "Knn"), ("LRimp", "Lr"), ("RecFormer", "Rec"), ("ATTMVC", "Att"), ("FreeCSL", "Free"), ("DVIMC", "Dvimc"), ("DIMVC-HIA", "Hia")): M[f"budGain{q}"] = f(np.mean(gn[m]))
    dg = [np.mean(gn[m]) for m in ("RecFormer", "FreeCSL", "DVIMC", "DIMVC-HIA")]; M["budGainDeepLo"], M["budGainDeepHi"] = f(min(dg)), f(max(dg)); M["budBadHia"] = bad["DIMVC-HIA"]
    ts = [(r["dataset"], r["topology"], r["method"]) for q in glob.glob(str(B / "r1/e5/*.jsonl")) for r in {(r["cfg_id"], r["seed"]): r for r in load(Path(q))}.values() if r["seed"] > 0 and r.get("status", "ok") != "ok"]; M["budBadTest"], M["budBadTestCells"] = len(ts), len(set(ts)); print("diverged runs", dict(bad), "cells with a default", {m: len(v) for m, v in gn.items()})
    al_ = {q: max(fam["Alignment"], key=lambda m: T5[(m, *q)][0]) for q in cols}; M["budBestHost"] = sum(v in ("S", "ALw") for v in al_.values()); M["budBestLin"] = sum(v == "L1" for v in al_.values())
    net = ("RecFormer", "ATTMVC", "FreeCSL", "DVIMC", "DIMVC-HIA"); dn = {q: top(q, net)[0] for q in cols}; M["budNetLead"], M["budNetLeadLr"], M["budNetLeadLin"] = sum(top(q, fam["Alignment"])[0] > dn[q] for q in cols), sum(T5["LRimpn", *q][0] > dn[q] for q in cols), sum(T5["L1", *q][0] > dn[q] for q in cols); print("best network minus best alignment", {"%s %s" % q: round(dn[q] - top(q, fam["Alignment"])[0], 1) for q in cols})
    dp = [m for m in ("RecFormer", "ATTMVC", "FreeCSL", "DVIMC", "DIMVC-HIA")]; M["budDeepOverSimple"] = sum(max(T5[(m, *q)][0] for m in dp if T5.get((m, *q))) > max(T5[m, *q][0] for m in IMC) for q in cols)
    print("budget gaps", {"%s %s" % k: round(v, 1) for k, v in gb.items()}, "missing cells", M["budMissing"])
    G4 = graphs(B); v4 = lambda k, m: G4[k][1][m][0]; kb, kd = ("e4a", "bmmc_all", "natural"), ("e4b", "depmap9", "natural")
    for m, q in (("L1", "Lin"), ("Kimpn", "Knn"), ("LRimpn", "Lr"), ("Kimp", "KnnNs"), ("LRimp", "LrNs")): M[f"gBm{q}"], M[f"gCl{q}"] = f(v4(kb, m)), f(v4(kd, m))
    M["gBmR"] = f"{G4[kb][0]['hub_r2']:.2f}"; M["gClH"] = f"{G4[kd][0]['hub_cov']:.2f}"; M["gClR"] = f"{abs(G4[kd][0]['hub_r2']):.2f}"; M["gClFirst"], M["gClHost"] = f(v4(kd, "ALw")), f(v4(kd, "S"))
    sec = lambda m: [r["seconds"] for r in load(B / "r1/e4a/bmmc_all.jsonl") if r["method"] == m]; M["gBmLinS"] = f"{min(sec('L1')):.0f} to {max(sec('L1')):.0f}"; M["gBmKnnMin"] = f"{min(sec('Kimp')) / 60:.0f} to {max(sec('Kimp')) / 60:.0f}"; M["gBmLrMin"] = f"{min(sec('LRimp')) / 60:.0f} to {max(sec('LRimp')) / 60:.0f}"
    pf = defaultdict(dict)
    for q in glob.glob(str(B / "r1/e4d/*.jsonl")) + glob.glob(str(B / "r1/e4d_ref/*.jsonl")):
        for r in load(Path(q)): pf[r["spec"], r["method"]][r["seed"]] = (100 * r["nmi"], 100 * r["ari"])
    for sp, w_ in (("chain", "Ch"), ("complete", "Co")):
        for m, q in (("L1", "Lin"), ("S", "Host")):
            if pf.get((sp, m)): a_ = np.mean(list(pf[sp, m].values()), 0); M[f"gPf{w_}{q}"], M[f"gPf{w_}{q}Ari"] = f(a_[0]), f(a_[1])
    pn, pa = control(B, "e4d")["proteinfold", "chain", ""], control(B, "e4d", "ari")["proteinfold", "chain", ""]
    for m, q in (("Kimpn", "Knn"), ("LRimpn", "Lr"), ("Kimp", "KnnNs"), ("LRimp", "LrNs")): M[f"gPfCh{q}"], M[f"gPfCh{q}Ari"] = f(100 * np.mean(list(pn[m].values()))), f(100 * np.mean(list(pa[m].values())))
    M["gPfRand"] = "16.8"
    ch_ = ("e4d", "proteinfold", "chain"); assert abs(v4(kb, "L1") - max(v4(kb, m) for m in IMC)) < .5 and max(v4(ch_, m) for m in ("Kimp", "LRimp")) < 16.8 < min(v4(ch_, m) for m in ("L1", "S", "Kimpn", "LRimpn")) and max(v4(ch_, m) for m in ("L1", "S", "Kimpn", "LRimpn")) < 25
    cut = {k: g for k, g in G4.items() if k[0] == "e4c"}; a1 = lambda m: max(m[q][0] for q in ("L1", "ALw")); i1 = lambda m: max(m[q][0] for q in IMC); i0 = lambda m: max(m[q][0] for q in ("Kimp", "LRimp")); lk = lambda k: int(k[2].rsplit(":", 1)[1])
    L_ = {k: g[1] for k, g in cut.items() if lk(k) > 0}; M["gCutN"], M["gCutLead"], M["gCutLeadNs"], M["gCutLrWins"] = len(L_), sum(a1(m) > i1(m) for m in L_.values()), sum(a1(m) > i0(m) for m in L_.values()), sum(m["LRimpn"][0] > m["L1"][0] for m in L_.values()); x_ = [m["LRimpn"][0] - m["L1"][0] for m in L_.values()]; M["gCutLrMean"], M["gCutLrLo"], M["gCutLrHi"] = f(np.mean(x_)), f"${min(x_):+.1f}$", f"${max(x_):+.1f}$"
    for d, q in (("cortex_stage2", "Cx"), ("tcga_legacy9", "Tc"), ("tcga_pancan", "Pa")):
        z_ = next(g[1] for k, g in cut.items() if k[1] == d and lk(k) == 0); M[f"gCut{q}Al"], M[f"gCut{q}Im"], M[f"gCut{q}Match"], M[f"gCut{q}Lin"], M[f"gCut{q}Lr"] = f(a1(z_)), f(i1(z_)), f(z_["PM"][0]), f(z_["L1"][0]), f(z_["LRimpn"][0]); t_ = max((k for k in cut if k[1] == d), key=lk); M[f"gCut{q}Top"], M[f"gCut{q}TopLr"] = f(a1(cut[t_][1])), f(cut[t_][1]["LRimpn"][0])
        o_ = [cut[k][1] for k in sorted((k for k in cut if k[1] == d and lk(k) > 0), key=lk)]; assert all(x(u_) <= x(v_) + .05 for x in (a1, i1) for u_, v_ in zip(o_, o_[1:])) or d == "tcga_pancan", "a family does not fall with the links"; assert all(x(o_[0]) < x(o_[-1]) for x in (a1, i1))
        if q == "Cx": M["gCutCxTwo"], M["gCutCxTwoLr"] = f(a1(o_[0])), f(o_[0]["LRimpn"][0])
    assert float(M["gCutCxAl"]) > float(M["gCutCxIm"]) and float(M["gCutTcAl"]) < float(M["gCutTcIm"]) and float(M["gCutPaAl"]) < float(M["gCutPaIm"])
    SB = [s for s in subs(B) if all(m in s["nmi"] for m in ("L1", *IMC))]; con, dis = [s for s in SB if s["comps"] == 1], [s for s in SB if s["comps"] > 1]; gl = lambda T, m="LRimpn": [s["nmi"][m] - s["nmi"]["L1"] for s in T]; M["subN"], M["subCon"], M["subDis"] = len(SB), len(con), len(dis)
    for t, T in (("", SB), ("Con", con), ("Dis", dis)):
        for m, q in (("LRimpn", "Lr"), ("LRimp", "LrNs"), ("Kimpn", "Knn"), ("Kimp", "KnnNs")): x_ = gl(T, m); M[f"sub{t}{q}Wins"], M[f"sub{t}{q}Gap"] = sum(v > 0 for v in x_), f"${np.mean(x_):+.1f}$"
    M["subLrGapAbs"], M["subLrNsGapAbs"] = (M[k].strip("$").lstrip("+-") for k in ("subLrGap", "subLrNsGap")); assert M["subLrGap"][1] == "+" and M["subLrNsGap"][1] == "-"
    M["subLrWorst"] = f(max(-v for v in gl(SB))); M["subMatchLead"], M["subMatchGap"] = sum(s["nmi"]["PM"] > s["nmi"]["L1"] for s in dis), f(np.mean([s["nmi"]["PM"] - s["nmi"]["L1"] for s in dis])); assert M["subLrWins"] > .9 * len(SB) and M["subLrNsWins"] < .5 * len(SB)
    MR = metric_rows(B); n_ = {"nmi": "Nmi", "ari": "Ari", "acc": "Acc"}
    for q, x in MR.items():
        for k in ("hub", "real", "all", "low", "high", "cal", "hub0", "real0", "all0"): k_ = k.capitalize().replace("0", "Ns"); M[f"m{n_[q]}{k_}"], M[f"m{n_[q]}{k_}N"] = x[k]
        M[f"m{n_[q]}Rule"], M[f"m{n_[q]}Align"], M[f"m{n_[q]}Bud"] = f"{100 * x['fam'][0]:.0f}", f"{100 * x['fam'][1]:.0f}", x["bud"]; M[f"m{n_[q]}Gain"] = f"{x['gain'][0]:.2f}"; assert x["gain"][1] < 0 < x["gain"][0] < .5 and max(x["fam"]) < .5
    S = P["new"]; lo, hi = [s for s in S if s["r"] < .5], [s for s in S if s["r"] >= .5]; tf = lambda s: s["nmi"]["L1"] - max(s["nmi"][m] for m in IMC)
    M["rLowRN"], M["rLowRLead"], M["rHighRN"], M["rHighRLead"] = len(lo), sum(ST.gap(s) >= 0 for s in lo), len(hi), sum(ST.gap(s) >= 0 for s in hi)
    M["rHubLinLead"], M["rRealLinLead"] = sum(tf(s) >= 0 for s in P["e1"]), sum(tf(s) >= 0 for s in P["newreal"]); M["rWtDiffer"] = sum(choose(s)[1] != choose(s, key="rw")[1] for s in S + P["sub"])
    pv = [s for s in P["newreal"] + [s for s in P["sub"] if s["kind"] == "real"] if choose(s)[0] == "impute"]; M["rRealPivN"], M["rRealPivImp"] = len(pv), sum(ST.gap(s) < 0 for s in pv); M["rRealPivGapMax"] = f"{max(abs(ST.gap(s)) for s in pv):.1f}"
    ch = {t: [] for t in ("best", "worst")}
    for d in BN:
        for t in ch: T = sorted([s for s in P["e1"] if s["data"] == d and s["tag"] == t], key=lambda s: s["h"]); ch[t].append(ST.gap(T[-1]) - ST.gap(T[0]))
    pm = lambda x, n=1: (f"$-{abs(x):.{n}f}$" if round(x, n) < 0 else f"{abs(x):.{n}f}")
    for nm, k in (("New", "new"), ("Hub", "e1"), ("Real", "newreal"), ("Old", "sub")):
        S = P[k]; reg = {p: [ST.regret(s, f_(s)[1]) for s in S] for p, f_ in POL.items()}; E = {p: evaluate(S, f_) for p, f_ in POL.items()}
        for q, p in (("Rule", "R0"), ("Align", "always align (S on chains)"), ("Lin", "always L1"), ("Lr", "always LRimp"), ("Knn", "always Kimp"), ("LrNs", "always LRimp, no step"), ("KnnNs", "always Kimp, no step"), ("RuleNs", "R0, no step"), ("Cov", "coverage only (h >= 0.9)"), ("Pred", "predictability only"), ("HostRaw", "post hoc: always align, host on raw"), ("RuleHost", "post hoc: rule, host on raw")):
            M[f"r{nm}{q}Reg"], M[f"r{nm}{q}Max"], M[f"r{nm}{q}Fam"] = f"{E[p]['regret']:.1f}", f"{E[p]['worst']:.1f}", f"{100 * E[p]['family']:.0f}"
        for q, p, o in (("RuleVsAlign", "R0", "always align (S on chains)"), ("RuleVsHost", "R0", "post hoc: always align, host on raw"), ("RuleHostVsHost", "post hoc: rule, host on raw", "post hoc: always align, host on raw")):
            x = [u - v for u, v in zip(reg[p], reg[o])]; lo, hi = ST.boot(S, x); M[f"r{nm}{q}"], M[f"r{nm}{q}Ci"] = pm(ST.macro(S, x), 2), f"[{pm(lo, 2)}, {pm(hi, 2)}]"
            if q == "RuleVsAlign": M[f"r{nm}Gain"], M[f"r{nm}GainCi"] = pm(-ST.macro(S, x), 2), f"[{pm(-hi, 2)}, {pm(-lo, 2)}]"
        M[f"r{nm}Piv"] = sum(choose(s)[0] == "impute" for s in S); M[f"r{nm}AlignLead"], M[f"r{nm}AlignLeadNs"] = sum(ST.gap(s) >= 0 for s in S), sum(ST.gap(s, ("Kimp", "LRimp")) >= 0 for s in S)
    M["hubChangeBest"], M["hubChangeWorst"] = pm(np.mean(ch["best"])), pm(np.mean(ch["worst"])); hw = sorted([s for s in P["e1"] if s["data"] == "handwritten" and s["tag"] == "best"], key=lambda s: s["h"]); assert all(ST.gap(s) < 0 for s in hw)
    M["hubHwLo"], M["hubHwHi"] = f"{min(-ST.gap(s) for s in hw):.1f}", f"{max(-ST.gap(s) for s in hw):.1f}"
    S = P["new"]; o, pick = ST.lodo(S); al = [ST.regret(s, choose(s, h0=9)[1]) for s in S]; x = [u - v for u, v in zip(o, al)]; lo, hi = ST.boot(S, x); M["rLodoGain"], M["rLodoGainCi"] = pm(-ST.macro(S, x), 2), f"[{pm(-hi, 2)}, {pm(-lo, 2)}]"
    z = ST.refit_boot(S); M["rThrH"], M["rThrR"] = "%.2g to %.2g" % z["h"], "%.1g to %.1g" % z["r"]; n, tot = ST.loo_sign(S); M["rSignMaj"], M["rSignH"], M["rSignR"], M["rSignHR"], M["rSignTot"] = n["majority"], n["h"], n["r"], n["h*r"], tot
    assert lo < 0 < hi, "LODO interval no longer includes zero"; assert max(n.values()) < tot / 2, "a descriptor predicts the family better than chance"; assert M["rWtDiffer"] == 0
    assert M["rRealPivImp"] == M["rRealPivN"], "imputation does not lead on every real graph with a pivot"
    M.update(CT.macros(B, CT.fusion_rows(B))); M.update(CT.ablate_macros(B)); M["cfComp"] = len(CT.E7); assert M["rRealAlignLead"] < .2 * len(P["newreal"]) and M["rHubAlignLead"] > .8 * len(P["e1"])
    return ["% generated by alignimpute/make_rule_tables.py; do not edit"] + [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in M.items()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--build", type=Path, default=Path("../build")); ap.add_argument("--sections", type=Path, required=True); ap.add_argument("--figures", type=Path, required=True); a = ap.parse_args()
    P = ST.collect(a.build); fig_rule(P, a.figures); w = lambda n, L: (a.sections / n).write_text("\n".join(L) + "\n"); w("table_rule.tex", table_rule(P)); w("table_fusion.tex", CT.table_fusion(a.build, CT.fusion_rows(a.build))); w("table_confirm.tex", CT.table_e7(a.build)); w("table_ablate.tex", CT.table_ablate(a.build)); CT.fig_fusion(a.build, a.figures); w("stats_r1.tex", macros(a.build, P)); w("table_e2.tex", table_e2(a.build)); w("table_budget.tex", table_e5(a.build)); w("table_budget_std.tex", table_e5std(a.build)); w("table_hub.tex", table_hub(P)); w("table_thr.tex", table_thr(P)); w("table_graphs.tex", table_graphs(a.build)); w("table_sub.tex", table_sub(a.build)); w("table_metric.tex", table_metric(a.build)); w("table_mis.tex", table_mis(a.build)); w("table_bridge.tex", table_e6(a.build))
    if (a.build / "r1/norm/synth.jsonl").exists(): fig_sens(a.build, a.figures); fig_sens(a.build, a.figures, ("noise", "flat"), "sensitivity_supp.pdf")


if __name__ == "__main__":
    main()
