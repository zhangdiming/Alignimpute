from __future__ import annotations
import contextlib, io, os, random, sys
from pathlib import Path
import numpy as np
import torch

REPO = Path(os.environ.get("ALIGNIMPUTE_EXTERNAL", Path(__file__).resolve().parents[1] / "external")) / "DIMVC-HIA"
CFG = dict(lr=1e-4, batch_size=200, mse_epochs=100, con_epochs=200, dims=[256, 512, 1024], high=1024, low=1024, beta=0.01, alpha=0.1, gamma=1.0, temperature_l=1.0, normalized=True)
_own = {k: sys.modules.pop(k) for k in ("metrics", "loss", "models", "layers", "utils", "dataprocessing") if k in sys.modules}
sys.path.insert(0, str(REPO)); import models as M, loss as LO
import layers as LA


class Net(LA.DIMVCHIANetwork):
    def compute_label_similarity(self, q_i, q_j, mask_i, mask_j, temperature_l, normalized=False):
        try: return super().compute_label_similarity(q_i, q_j, mask_i, mask_j, temperature_l, normalized)
        except RuntimeError as e:
            if "reshape" not in str(e) and "shape" not in str(e): raise
            return torch.tensor(0.0, device=q_i.device)

    def forward(self, xs):
        V = self.num_views; dev = xs[0].device; gm = [(x != 0).any(1) for x in xs]; masks = [m.cpu() for m in gm]; feats = [self.encoders[v](xs[v]) for v in range(V)]; q = [self.label_learning_module(f).cpu() for f in feats]
        dvs = [self.decoders[v](feats[v]) for v in range(V)]; sims = [self.compute_label_similarity(q[i], q[j], masks[i], masks[j], temperature_l=0.1, normalized=False) for i in range(V) for j in range(i + 1, V)]
        S = torch.zeros((V, V), device=q[0].device); k = 0
        for i in range(V):
            for j in range(i + 1, V): S[i, j] = S[j, i] = sims[k].detach(); k += 1
        pn, fn = [], []
        for i in range(V):
            p, f = q[i].clone(), feats[i].clone(); miss = ~masks[i]; filled = torch.zeros_like(miss)
            for idx in torch.argsort(S[i].to(dev), descending=True).tolist():
                ok = miss & masks[idx]
                if bool(ok.any()): p = torch.where(ok[:, None], q[idx], p); miss = miss & ~ok; filled = filled | ok
            if bool(filled.any()):
                c = p.argmax(1); O = torch.nn.functional.one_hot(c, self.num_clusters).to(f.dtype) * masks[i][:, None]; cnt = O.sum(0); use = (filled & (cnt[c] > 0)).to(dev); O, cnt, c = O.to(dev), cnt.to(dev), c.to(dev)
                f = torch.where(use[:, None], ((O.T @ f) / cnt.clamp(min=1)[:, None])[c], f)
            pn.append(p); fn.append(f)
        return pn, [self.decoders[v](fn[v]) for v in range(V)], feats, self.compute_cluster_consistency_loss(fn, pn), fn, sims

    def compute_cluster_consistency_loss(self, fl, pl):
        F, a = torch.cat(fl), torch.cat([p.argmax(1) for p in pl]).to(fl[0].device); tot = 0.0
        for c in range(self.num_clusters):
            s = a == c
            if bool(s.any()): e = self.ebm_list[c](F[s]); tot = tot + (e - e.min()).abs().mean()
        return tot / self.num_clusters


def seed_all(s): np.random.seed(s); random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


_mk = {}
def _corr(self, N):
    if N not in _mk: _mk[N] = _released_mask(self, N)
    return _mk[N]


_released_mask, LO.DeepMVCLoss.mask_correlated_samples = LO.DeepMVCLoss.mask_correlated_samples, _corr


class Data(torch.utils.data.Dataset):
    def __init__(self, X, device): self.data_views = [torch.from_numpy(x).to(device) for x in X]; self.labels = np.zeros(len(X[0]), int); self.num_views = len(X)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return [x[i] for x in self.data_views], self.labels[i]


class Loader:
    def __init__(self, d, bs): self.d, self.bs = d, min(bs, len(d))
    def __iter__(self):
        p = torch.randperm(len(self.d), device=self.d.data_views[0].device)
        for b in range(len(self.d) // self.bs): i = p[b * self.bs:(b + 1) * self.bs]; yield [x[i] for x in self.d.data_views], None


def minmax(Xz, mask):
    out = []
    for v, x in enumerate(Xz):
        o = mask[:, v]; lo, hi = x[o].min(0), x[o].max(0); z = np.clip((x - lo) / np.where(hi > lo, hi - lo, 1), 0, 1).astype(np.float32); z[~o] = 0; out.append(z)
    return out


def run_one(Xz, mask, K, seed):
    dev = torch.device("cuda"); seed_all(seed); X = minmax(Xz, mask); D = Data(X, dev)
    M.get_multiview_data = lambda mv, bs: (Loader(mv, bs), mv.num_views, len(mv.labels), K)
    net = Net(len(X), [x.shape[1] for x in X], CFG["dims"], CFG["high"], CFG["low"], K).to(dev); L = LO.DeepMVCLoss(CFG["batch_size"], K); opt = torch.optim.Adam(net.parameters(), lr=CFG["lr"])
    with contextlib.redirect_stdout(io.StringIO()):
        M.pre_train(net, D, CFG["batch_size"], CFG["mse_epochs"], opt)
        for ep in range(CFG["con_epochs"]): last = M.contrastive_train(net, D, L, CFG["batch_size"], CFG["beta"], CFG["alpha"], CFG["gamma"], CFG["temperature_l"], CFG["normalized"], ep, opt)
    if not np.isfinite(last): raise FloatingPointError("non-finite loss")
    net.eval(); P = []
    with torch.no_grad():
        for b in range(0, len(D), CFG["batch_size"]): q = net([x[b:b + CFG["batch_size"]] for x in D.data_views])[0]; P.append((sum(q) / len(q)).cpu())
    return torch.cat(P).argmax(1).numpy(), None, {"final_loss": float(last)}


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64); import warnings; warnings.filterwarnings("ignore")
    for s in range(3):
        seed_all(s); V, K, n = 4, 5, 60; net = Net(V, [12, 9, 15, 7], [16, 24], 20, 12, K).cuda(); X = [torch.rand(n, d).cuda() for d in (12, 9, 15, 7)]; m = np.zeros((n, V), bool); c = np.arange(n) % (V - 1); m[np.arange(n), c] = m[np.arange(n), c + 1] = True
        X = [x * torch.tensor(m[:, v:v + 1]).cuda() for v, x in enumerate(X)]; old = LA.DIMVCHIANetwork.forward(net, X); base = LA.DIMVCHIANetwork.compute_cluster_consistency_loss(net, old[4], old[0]); new = net(X)
        L = LO.DeepMVCLoss(n, K); tr = lambda o: sum(o[5][k] * (L.forward_label(o[0][i], o[0][j], 1.0, True) + L.forward_prob(o[0][i], o[0][j])) for k, (i, j) in enumerate((i, j) for i in range(V) for j in range(i + 1, V)))
        f = lambda o, e: sum((a ** 2).sum() for a in o[1]) + e + tr(o); g1 = torch.autograd.grad(f(old, base), net.parameters(), allow_unused=True); g2 = torch.autograd.grad(f(new, new[3]), net.parameters(), allow_unused=True)
        print(s, "training loss", abs(float(f(old, base)) - float(f(new, new[3]))), "probabilities", max(float((a - b).abs().max()) for a, b in zip(old[0], [t.cuda() for t in new[0]])), "reconstructions", max(float((a - b).abs().max()) for a, b in zip(old[1], new[1])), "energy loss", float((base - new[3]).abs()),
              "gradients", max(float((a - b).abs().max()) for a, b in zip(g1, g2) if a is not None))
