import argparse, json, os, subprocess, threading, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--cells", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--gpus", nargs="+", default=["0"]); ap.add_argument("--per-gpu", type=int, default=3)
ap.add_argument("--log", type=Path, default=Path("logs/e5/pool")); ap.add_argument("--external", type=Path); ap.add_argument("--big", type=int, default=99, help="at most this many RecFormer runs at a time per GPU"); a = ap.parse_args()
a.log.mkdir(parents=True, exist_ok=True); lock = threading.Lock(); busy = set(); big = {g: 0 for g in a.gpus}
ext = {tuple(l.split()[:3]) + (int(l.split()[3]), int(l.split()[4])) for l in open(a.external)} if a.external else set()


def done(c):
    f = a.out / f"{c[0]}_{c[1]}_{c[2]}.jsonl"; return {(r["cfg_id"], r["seed"]): r["nmi"] for r in map(json.loads, open(f))} if f.exists() else {}


def take(g):
    with lock:
        open_ = False; cells = [tuple(l.split()) for l in open(a.cells) if l.strip()]
        for c in cells:
            D = done(c); s0 = {k: D.get((k, 0)) for k in range(8)}; todo = [(k, 0) for k in range(8) if s0[k] is None]
            if not todo: b = max(range(8), key=s0.get); todo = [(b, s) for s in range(1, 6) if (b, s) not in D]
            open_ |= bool(todo)
            for k, s in todo:
                if (*c, k, s) not in busy and (*c, k, s) not in ext and (c[0] != "RecFormer" or big[g] < a.big): busy.add((*c, k, s)); big[g] += c[0] == "RecFormer"; return (*c, k, s)
        return None if open_ else "end"


def slot(g, i):
    while True:
        u = take(g)
        if u == "end": return
        if u is None: time.sleep(15); continue
        m, d, t, k, s = u
        with open(a.log / f"g{g}_{i}.log", "a") as f: subprocess.run(["python", "-W", "ignore", "baselines/tune.py", "--method", m, "--dataset", d, "--topology", t, "--out", str(a.out), "--unit", str(k), str(s)], stdout=f, stderr=f, env={**os.environ, "CUDA_VISIBLE_DEVICES": g})
        with lock: big[g] -= m == "RecFormer"


T = [threading.Thread(target=slot, args=(g, i)) for i in range(a.per_gpu) for g in a.gpus]; [t.start() for t in T]; [t.join() for t in T]
