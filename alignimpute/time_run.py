from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import threading
import time
from pathlib import Path

HZ = os.sysconf("SC_CLK_TCK")


def smi(dev, query):
    out = subprocess.run(["nvidia-smi", "-i", str(dev), query, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [x.strip() for x in out.strip().splitlines() if x.strip()]


def gpu_used(dev):
    return int(smi(dev, "--query-gpu=memory.used")[0])


def busy():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
    return (sum(v) - v[3] - v[4]) / HZ


def own():
    return sum(getattr(resource.getrusage(w), k) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN) for k in ("ru_utime", "ru_stime"))


def foreign(dev, sid):
    out = []
    for line in smi(dev, "--query-compute-apps=pid,process_name"):
        pid, name = [x.strip() for x in line.split(",", 1)]
        try:
            if os.getsid(int(pid)) != sid: out.append(f"{pid} {name}")
        except ProcessLookupError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--log-dir", type=Path, default=Path("logs/r1/time_all"))
    a = ap.parse_args(); a.log_dir.mkdir(parents=True, exist_ok=True); a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        for line in open(a.out):
            r = json.loads(line); done.add((r["method"], r["setting"], r["rep"]))
    for line in open(a.jobs):
        if not line.strip() or line.startswith("#"):
            continue
        method, setting, rep, cmd = line.rstrip("\n").split("\t"); rep = int(rep)
        if (method, setting, rep) in done:
            continue
        base = gpu_used(a.gpu); peak = [base]; others = set(); stop = threading.Event()
        log = open(a.log_dir / f"{method}_{setting}_{rep}.log", "w")
        b0, o0, start = busy(), own(), time.time(); t0 = time.perf_counter()
        p = subprocess.Popen(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

        def poll():
            k = 0
            while not stop.is_set():
                try:
                    peak[0] = max(peak[0], gpu_used(a.gpu))
                    if k % 25 == 0: others.update(foreign(a.gpu, p.pid))
                except Exception:
                    pass
                k += 1; time.sleep(0.2)
        th = threading.Thread(target=poll, daemon=True); th.start()
        _, status, ru = os.wait4(p.pid, 0)
        sec = time.perf_counter() - t0; stop.set(); th.join(); log.close()
        rec = {"method": method, "setting": setting, "rep": rep, "seconds": round(sec, 2), "peak_rss_gb": round(ru.ru_maxrss / 2 ** 20, 2),
               "peak_gpu_gb": round((peak[0] - base) / 1024, 2), "exit": os.waitstatus_to_exitcode(status), "start": round(start),
               "gpu_before_gb": round(base / 1024, 2), "other_gpu": sorted(others), "other_cpu": round(max(0.0, (busy() - b0) - (own() - o0)) / (time.perf_counter() - t0), 2), "cmd": cmd}
        with a.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "cmd"}), flush=True)


if __name__ == "__main__":
    main()
