#!/usr/bin/env python3
"""Benchmark unified verified `demos/httpd/httpd.gl` (1, 4, 8 workers via
SO_REUSEPORT `--workers N`) against Rust `hyper` / `hyper-mt` on keep-alive
and pipelined HTTP/1.1 workloads using `pload`.

Usage:
  python3 demos/httpd/bench_showcase.py --godel /path/to/httpd \
      --hyper /path/to/hyper-mt \
      --pload /path/to/pload \
      [--workers 1,4,8] [--seconds 3] [--rounds 3] [--json out.json]
"""
import argparse
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time


LIMITS = ["0", "60000", "60000", "60000", "60000", "0", "0", "1000", "4294967295"]


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_line(proc: subprocess.Popen, timeout: float = 10.0) -> str:
    t0 = time.monotonic()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"server exited early (rc={proc.poll()})")
    return line.strip()


def start_godel(exe: str, port: int, workers: int, base_cpu: int, extra_flags: list[str]) -> list[subprocess.Popen]:
    procs = []
    for i in range(workers):
        cmd = [
            "taskset", "-c", str(base_cpu + i),
            exe, "serve", str(port),
        ] + LIMITS + ["--workers", str(workers)] + extra_flags
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        line = wait_line(p)
        if not line.startswith("listening on 127.0.0.1:"):
            raise RuntimeError(f"unexpected godel banner: {line!r}")
        procs.append(p)
    return procs


def start_hyper(exe: str, port: int, workers: int, base_cpu: int) -> list[subprocess.Popen]:
    cpus = f"{base_cpu}-{base_cpu + workers - 1}" if workers > 1 else str(base_cpu)
    cmd = ["taskset", "-c", cpus, exe, "serve", str(port), str(workers)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    line = wait_line(p)
    if not line.startswith("listening on 127.0.0.1:"):
        raise RuntimeError(f"unexpected hyper banner: {line!r}")
    return [p]


def stop_procs(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        try:
            p.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass
    for p in procs:
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def run_pload(pload: str, port: int, conns: int, seconds: float, depth: int, client_cpus: str) -> dict:
    cmd = [
        "taskset", "-c", client_cpus,
        pload, str(port), str(conns), str(seconds), "/", str(depth), "0", "keep",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(r.stdout.strip())
    return {
        "rps": float(data.get("requests_per_second", 0.0)),
        "p50_us": float(data.get("round_us", {}).get("p50", 0.0)),
        "p99_us": float(data.get("round_us", {}).get("p99", 0.0)),
        "err": int(data.get("failed_rounds", 0)) + int(data.get("failed_connects", 0)) + int(data.get("other_status", 0)),
    }


def measure(label: str, starter, pload: str, workers: int, workload: str, seconds: float, rounds: int, base_cpu: int) -> dict:
    conns = (32 if workload == "keepalive" else 16) * workers
    depth = 1 if workload == "keepalive" else 16
    client_start = base_cpu + workers + 2
    client_end = client_start + max(4, workers) - 1
    client_cpus = f"{client_start}-{client_end}"
    rps_list = []
    p99_list = []
    errs = 0
    for _ in range(rounds):
        port = free_port()
        procs = starter(port)
        try:
            # brief warmup
            run_pload(pload, port, min(conns, 16 * workers), 0.3, depth, client_cpus)
            res = run_pload(pload, port, conns, seconds, depth, client_cpus)
            rps_list.append(res.get("rps", 0.0))
            p99_list.append(res.get("p99_us", 0.0))
            errs += int(res.get("err", 0))
        finally:
            stop_procs(procs)
    return {
        "label": label,
        "workers": workers,
        "workload": workload,
        "conns": conns,
        "depth": depth,
        "rps_median": statistics.median(rps_list),
        "rps_all": rps_list,
        "p99_us_median": statistics.median(p99_list),
        "errors": errs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", required=True)
    ap.add_argument("--hyper", default=os.environ.get("HYPER_MT", ""))
    ap.add_argument("--pload", default=os.environ.get("PLOAD", ""))
    ap.add_argument("--workers", default="1,4,8")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--base-cpu", type=int, default=4)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    worker_counts = [int(x) for x in args.workers.split(",") if x.strip()]
    results = []
    print(f"{'Workload':<10} {'W':>2}  {'Godel (req/s)':>15} {'p99(us)':>9}  {'Hyper (req/s)':>15} {'p99(us)':>9}  {'Speedup':>8}")
    print("-" * 80)
    for workload in ("keepalive", "pipelined"):
        for w in worker_counts:
            g = measure("godel-unified", lambda p, w=w: start_godel(args.godel, p, w, args.base_cpu, []),
                        args.pload, w, workload, args.seconds, args.rounds, args.base_cpu)
            h = measure("hyper-mt", lambda p, w=w: start_hyper(args.hyper, p, w, args.base_cpu),
                        args.pload, w, workload, args.seconds, args.rounds, args.base_cpu)
            ratio = g["rps_median"] / h["rps_median"] if h["rps_median"] > 0 else 0.0
            results.append({"godel": g, "hyper": h, "speedup": ratio})
            print(f"{workload:<10} {w:>2}  {g['rps_median']:>15,.0f} {g['p99_us_median']:>9,.1f}  "
                  f"{h['rps_median']:>15,.0f} {h['p99_us_median']:>9,.1f}  {ratio:>7.2f}x", flush=True)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
