"""Stage 4 utilization: sample CPU, memory, network (and GPU if nvidia-smi exists) on THIS VM.

Run it on every VM during a test (in tmux or with &), it stops by itself:
  python tools/util_monitor.py --duration 900 --label loadtest
Prints a one-line summary at the end and writes reports/util_<hostname>_<label>.csv
"""
from __future__ import annotations

import argparse
import csv
import shutil
import socket
import subprocess
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent


def gpu():
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    u, used, total = (float(x) for x in out.split("\n")[0].split(","))
    return u, used / total * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=900)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()
    host = socket.gethostname()
    out = ROOT / "reports" / f"util_{host}_{args.label}.csv"
    out.parent.mkdir(exist_ok=True)
    rows = []
    net0 = psutil.net_io_counters()
    psutil.cpu_percent(None)
    t_end = time.time() + args.duration
    print(f"sampling {host} every {args.interval}s for {args.duration}s -> {out}", flush=True)
    while time.time() < t_end:
        time.sleep(args.interval)
        net1 = psutil.net_io_counters()
        g = gpu()
        rows.append({"t": round(time.time(), 1), "cpu_pct": psutil.cpu_percent(None),
                     "mem_pct": psutil.virtual_memory().percent,
                     "net_rx_mbps": (net1.bytes_recv - net0.bytes_recv) * 8 / 1e6 / args.interval,
                     "net_tx_mbps": (net1.bytes_sent - net0.bytes_sent) * 8 / 1e6 / args.interval,
                     "gpu_pct": g[0] if g else "", "gpu_mem_pct": g[1] if g else ""})
        net0 = net1
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stat(k):
        v = [float(r[k]) for r in rows if r[k] != ""]
        return f"avg {sum(v) / len(v):.1f} / max {max(v):.1f}" if v else "n/a"
    print(f"{host} [{args.label}] cores={psutil.cpu_count()} | CPU% {stat('cpu_pct')} | MEM% {stat('mem_pct')} | "
          f"net rx Mb/s {stat('net_rx_mbps')} | tx Mb/s {stat('net_tx_mbps')} | GPU% {stat('gpu_pct')} | "
          f"GPU mem% {stat('gpu_mem_pct')}")


if __name__ == "__main__":
    main()
