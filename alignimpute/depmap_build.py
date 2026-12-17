from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from .tcga_build import pca


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args(); R = a.root
    M = pd.read_csv(R / "Model.csv").set_index("ModelID"); ccle = {c: m for m, c in M.CCLEName.dropna().items()}
    by_name = lambda X: X.assign(_m=[ccle.get(i) for i in X.index]).dropna(subset=["_m"]).set_index("_m"); wide = lambda f: pd.read_csv(R / f, index_col=0)
    mi = pd.read_csv(R / "CCLE_miRNA_20181103.gct", sep="\t", skiprows=2).set_index("Name").drop(columns="Description").T
    rr = pd.read_csv(R / "CCLE_RRBS_TSS1kb_20181022.txt.gz", sep="\t", na_values=["NaN", "    NaN", "     NaN", "     NA"], skipinitialspace=True, low_memory=False).set_index("locus_id").drop(columns=["CpG_sites_hg19", "avg_coverage"]).T
    me = pd.read_csv(R / "CCLE_metabolomics_20190502.csv").set_index("CCLE_ID").drop(columns="DepMap_ID"); ch = pd.read_csv(R / "CCLE_GlobalChromatinProfiling_20181130.csv").set_index("CellLineName").drop(columns="BroadID")
    pr = pd.read_csv(R / "protein.csv.gz", low_memory=False).set_index("Protein_Id"); pr = pr[[c for c in pr.columns if re.search(r"_TenPx\d+$", c)]].T; pr.index = [re.sub(r"_TenPx\d+$", "", c) for c in pr.index]
    V = {"CRISPR": wide("crispr.csv"), "RNA": wide("expr.csv"), "CNV": wide("cn.csv"), "RRBS": by_name(rr), "miRNA": by_name(np.log2(mi.apply(pd.to_numeric, errors="coerce") + 1)), "metabolites": by_name(me), "RPPA": by_name(wide("CCLE_RPPA_20181003.csv")), "chromatin": by_name(ch), "proteome": by_name(pr)}
    info = {"views": list(V)}; ids = sorted(i for i in set().union(*[set(x.index) for x in V.values()]) if i in M.index and isinstance(M.OncotreeLineage.get(i), str))
    cnt = pd.Series(0, index=ids)
    for x in V.values(): cnt[cnt.index.isin(x.index)] += 1
    ids = [i for i in ids if cnt[i] >= 2]; lin = M.OncotreeLineage[ids]; vc = lin.value_counts(); keep = sorted(vc.index[vc >= 30]); ids = [i for i in ids if lin[i] in keep]; pos = {s: i for i, s in enumerate(ids)}; n = len(ids)
    mask = np.zeros((n, len(V)), bool); out = {}
    for j, (name, X) in enumerate(V.items()):
        X = X[~X.index.duplicated()]; X = X.loc[[i for i in X.index if i in pos]].apply(pd.to_numeric, errors="coerce"); X = X.loc[:, X.isna().mean(0) < .2]; X = X.fillna(X.mean(0)); X = X.loc[:, X.var(0) > 0]
        if X.shape[1] > 5000: X = X[X.var(0).sort_values(ascending=False).index[:5000]]
        r = np.array([pos[i] for i in X.index]); Z = pca(X.values.astype(np.float64), 256); F = np.zeros((n, Z.shape[1]), np.float32); F[r] = Z; out[f"X{j}"] = F; mask[r, j] = True; info[name] = {"samples": int(len(r)), "features": int(X.shape[1])}; print(name, X.shape, flush=True)
    y = np.array([keep.index(lin[i]) for i in ids]); N = mask.T.astype(int) @ mask.astype(int); info.update(n=n, classes=keep, n_per_class=np.bincount(y).tolist(), n_uv=N.tolist())
    np.savez_compressed(a.out, **out, y=y, mask=mask, samples=np.array(ids)); Path(str(a.out) + ".json").write_text(json.dumps(info, indent=1)); print(n, len(keep), "\n", N, "\nhub coverage", mask.mean(0).round(3))


if __name__ == "__main__":
    main()
