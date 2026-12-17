import argparse, json
from pathlib import Path
from joblib import Parallel, delayed
from . import linsync
from .run_settings import knn_holdout, scaled

LV = dict(a1=dict(class_alpha=1.0), a03=dict(class_alpha=.3), s05=dict(size_sigma=.5), s1=dict(size_sigma=1.0), b03=dict(batch_scale=.3))


def one(src, kind, name, ds, topo, lv, seed):
    linsync.PRE.update(std=kind != "real", whiten=False); linsync.SHIFT.update({"class_alpha": 0.0, "size_sigma": 0.0, "batch_scale": 0.0, **LV.get(lv, {})})
    v, y, m = linsync.load(src / f"{ds}.npz", topo, seed); return dict(kind=kind, name=name, seed=seed, knn=knn_holdout(scaled(v, kind == "real"), m, seed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--jobs", type=int, default=20); a = ap.parse_args()
    J = [("real", g, g, "natural", "", s) for g in ("cortex_stage2", "cortex_stage2_no3c", "tcga_legacy9", "tcga_pancan", "pbmc_mimitou", "bmmc_site1") for s in range(5)]
    J += [("bench", f"{d}_{t}", d, t, "", s) for d in ("handwritten", "caltech101_7", "caltech101_20") for t in ("chain", "thin05") for s in range(5)]
    J += [("shift", f"{d}_{t}_{l}", d, t, l, s) for d in ("handwritten", "caltech101_7", "caltech101_20", "outdoorscene", "aloi") for t in ("chain", "thin05") for l in LV for s in range(5)]
    R = Parallel(a.jobs)(delayed(one)(a.data_dir, *j) for j in J); a.out.write_text("\n".join(json.dumps(r) for r in R) + "\n"); print(len(R))
