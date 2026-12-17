from __future__ import annotations
import numpy as np
from .topology import make_mask


def hubmix_mask(n, V, hub, c, seed):
    rng = np.random.default_rng(seed); order = rng.permutation(n); mask = np.zeros((n, V), bool)
    others = [v for v in range(V) if v != hub]; nh = int(round(c * n))
    for k, i in enumerate(order[:nh]):
        mask[i, hub] = True; mask[i, others[k % len(others)]] = True
    for k, i in enumerate(order[nh:]):
        j = k % (len(others) - 1); mask[i, others[j]] = True; mask[i, others[j + 1]] = True
    return mask


def op_bridge(mask, spec, rng):
    A = np.zeros(mask.shape[1], bool); A[[int(v) for v in spec[0].split(".")]] = True; m = int(spec[1])
    both = np.where(mask[:, A].any(1) & mask[:, ~A].any(1))[0]; keep = rng.choice(both, min(m, len(both)), replace=False)
    mask = mask.copy()
    for k, i in enumerate(rng.permutation(np.setdiff1d(both, keep))):
        mask[i, ~A if k % 2 == 0 else A] = False
    return mask


def op_hidehub(mask, spec, rng):
    c = float(spec[0]); mask = mask.copy(); h = int(np.argmax(mask.mean(0))); n = len(mask)
    can = np.where(mask[:, h] & (mask.sum(1) >= 2))[0]; k = int(mask[:, h].sum() - round(c * n))
    if k > len(can): raise SystemExit(f"hidehub: cannot reach coverage {c}")
    if k > 0: mask[rng.choice(can, k, replace=False), h] = False
    return mask


def op_mispair(views, mask, spec, rng):
    f = float(spec[0]); views = [v.copy() for v in views]; clean = np.ones(len(mask), bool); pats = {}
    for i in range(len(mask)): pats.setdefault(tuple(np.where(mask[i])[0]), []).append(i)
    for obs, rows in pats.items():
        k = int(round(f * len(rows)))
        if len(obs) < 2 or k < 2: continue
        sel = rng.choice(rows, k, replace=False); v = int(rng.choice(obs)); views[v][sel] = views[v][np.roll(sel, 1)]; clean[sel] = False
    return views, clean


def build(path, spec, seed):
    d = np.load(path, allow_pickle=True); y = d["y"]; V = len([k for k in d.files if k.startswith("X")])
    views = [np.asarray(d[f"X{i}"], dtype=np.float64) for i in range(V)]; n = len(y)
    base, *ops = [s.strip() for s in spec.split("|")]; clean = np.ones(n, bool)
    if base == "natural": mask = d["mask"].astype(bool)
    elif base.startswith("hubmix:"):
        _, h, c = base.split(":"); mask = hubmix_mask(n, V, int(h), float(c), seed)
    else:
        w = None; b = base
        if base.startswith("thin"): w = [1.0] * (V - 1); w[2] = float(base[4:]) / 100; b = "chain"
        alpha = 0.0
        if "@a" in b: b, al = b.split("@a"); alpha = float(al)
        mask, _ = make_mask(b, n, V, seed, cohort_weights=w, y=y, class_alpha=alpha)
    rng = np.random.default_rng(seed + 20261216)
    for op in ops:
        name, *arg = op.split(":")
        if name == "bridge": mask = op_bridge(mask, arg, rng)
        elif name == "hidehub": mask = op_hidehub(mask, arg, rng)
        elif name == "views":
            k = [int(v) for v in arg[0].split(".")]; o = mask[:, k].any(1); views = [views[v][o] for v in k]; mask = mask[np.ix_(o, k)]; y = y[o]; clean = clean[o]
        elif name == "mispair": views, clean = op_mispair(views, mask, arg, rng)
        else: raise SystemExit("unknown operator " + name)
    assert mask.any(1).all()
    return views, y, mask, clean
