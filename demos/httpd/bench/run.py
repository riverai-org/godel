#!/usr/bin/env python3
"""Measure demos/httpd against its C and Rust baselines.

    python3 demos/httpd/bench/run.py GODEL [--rounds N] [--seconds S] [--out DIR]

Builds everything into DIR (default: a `httpd-bench` directory under `tempfile.gettempdir()`): the Godel server with
both back ends, checked and unchecked; bench/base.c and bench/base.rs; the
load generator bench/load.c. Then, for every cell of a small grid (mode,
path, connections, pipelining depth), runs every server for S seconds, N
rounds, the servers interleaved within a round so that a busy minute hits
all of them alike.

Per run it records what the load generator saw (requests per second, round
time percentiles) and what the server process used: user plus system CPU
time from /proc/PID/stat divided by the requests it served, and its
resident memory (VmRSS and VmHWM). On a shared machine the CPU time per
request is the number to compare; wall-clock rates vary with the load.

Writes DIR/results.json and prints a table of medians (with the range of
requests per second over the rounds).
"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
CFLAGS = ["-O2", "-fno-stack-protector", "-fno-stack-clash-protection", "-U_FORTIFY_SOURCE"]
TICK = os.sysconf("SC_CLK_TCK")

GRID = [  # mode, path, connections, depth
    ("serve", "/", 1, 1),
    ("serve", "/", 16, 1),
    ("serve", "/", 64, 1),
    ("serve", "/", 64, 16),
    ("serve", "/static", 16, 1),
    ("serve", "/static", 64, 16),
    ("seq", "/", 1, 1),
    ("seq", "/", 1, 16),
]


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stdout}{r.stderr}")
    return r.stdout


def build(godel, out):
    os.makedirs(out, exist_ok=True)
    servers = {}
    for be in ("a64", "c"):
        for checked in (True, False):
            name = f"godel-{be}-{'checked' if checked else 'unchecked'}"
            exe = os.path.join(out, name)
            cmd = [godel, "build", "demos/httpd/httpd.gl", "-o", exe, "--backend", be]
            if not checked:
                cmd.append("--unchecked")
            sh(cmd, cwd=ROOT)
            servers[name] = exe
    exe = os.path.join(out, "c-baseline")
    sh(["gcc"] + CFLAGS + ["-o", exe, os.path.join(HERE, "base.c")])
    servers["c-baseline"] = exe
    sh(["gcc"] + CFLAGS + ["-static", "-s", "-o", exe + "-static", os.path.join(HERE, "base.c")])
    exe = os.path.join(out, "rust-baseline")
    sh(["rustc", "-C", "opt-level=3", "-C", "panic=abort", "-o", exe, os.path.join(HERE, "base.rs")])
    servers["rust-baseline"] = exe
    sh(["rustc", "-C", "opt-level=3", "-C", "panic=abort", "-C", "target-feature=+crt-static", "-C", "strip=symbols",
        "-o", exe + "-static", os.path.join(HERE, "base.rs")])
    load = os.path.join(out, "load")
    sh(["gcc"] + CFLAGS + ["-pthread", "-o", load, os.path.join(HERE, "load.c")])
    for name in ("c-baseline", "rust-baseline"):
        sh(["strip", "-o", servers[name] + "-stripped", servers[name]])
    return servers, load


def cpu_ticks(pid):
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])        # utime + stime


def memory_kb(pid):
    out = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            m = re.match(r"(VmRSS|VmHWM|VmData|VmStk):\s+(\d+) kB", line)
            if m:
                out[m.group(1)] = int(m.group(2))
    return out


def one(exe, load, mode, path, conns, depth, seconds):
    proc = subprocess.Popen([exe, mode, "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        line = proc.stdout.readline().decode()
        port = re.match(r"listening on 127\.0\.0\.1:(\d+)", line).group(1)
        before = cpu_ticks(proc.pid)
        mem0 = memory_kb(proc.pid)
        r = subprocess.run([load, port, str(conns), str(seconds), path, str(depth)], capture_output=True, text=True)
        after = cpu_ticks(proc.pid)
        mem = memory_kb(proc.pid)
        if r.returncode != 0 or proc.poll() is not None:
            return {"error": r.stdout + r.stderr, "status": proc.poll()}
        res = json.loads(r.stdout)
        res["server_cpu_us_per_request"] = (after - before) / TICK * 1e6 / max(res["requests"], 1)
        res["memory_kb"] = mem
        res["memory_kb_before_load"] = mem0
        return res
    finally:
        proc.terminate()
        proc.wait()


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)

    def opt(name, default):
        return args[args.index(name) + 1] if name in args else default

    godel = os.path.abspath(args[0])
    rounds = int(opt("--rounds", "5"))
    seconds = float(opt("--seconds", "2"))
    out = opt("--out", os.path.join(tempfile.gettempdir(), "httpd-bench"))
    servers, load = build(godel, out)
    sizes = {os.path.basename(p): os.path.getsize(p) for p in sorted(
        os.path.join(out, f) for f in os.listdir(out) if f.startswith(("godel-", "c-baseline", "rust-baseline")))}
    runs = []
    for rnd in range(rounds):
        for mode, path, conns, depth in GRID:
            for name, exe in servers.items():
                r = one(exe, load, mode, path, conns, depth, seconds)
                r.update({"server": name, "mode": mode, "round": rnd})
                r.setdefault("path", path)
                r.setdefault("conns", conns)
                r.setdefault("depth", depth)
                runs.append(r)
        print(f"round {rnd + 1} of {rounds} done", file=sys.stderr)
    loadavg = open("/proc/loadavg").read().split()[:3]
    summary = []
    for mode, path, conns, depth in GRID:
        for name in servers:
            rs = [r for r in runs if (r["server"], r["mode"], r["path"], r["conns"], r["depth"]) == (name, mode, path, conns, depth)
                  and "error" not in r]
            if not rs:
                summary.append({"server": name, "mode": mode, "path": path, "conns": conns, "depth": depth, "runs": 0})
                continue
            rps = [r["requests_per_second"] for r in rs]
            summary.append({
                "server": name, "mode": mode, "path": path, "conns": conns, "depth": depth, "runs": len(rs),
                "requests_per_second": {"median": statistics.median(rps), "min": min(rps), "max": max(rps)},
                "server_cpu_us_per_request": statistics.median(r["server_cpu_us_per_request"] for r in rs),
                "round_us_p50": statistics.median(r["round_us"]["p50"] for r in rs),
                "round_us_p99": statistics.median(r["round_us"]["p99"] for r in rs),
                "VmHWM_kb": max(r["memory_kb"].get("VmHWM", 0) for r in rs),
                "VmRSS_kb": statistics.median(r["memory_kb"].get("VmRSS", 0) for r in rs),
                "VmRSS_kb_before_load": statistics.median(r["memory_kb_before_load"].get("VmRSS", 0) for r in rs),
            })
    result = {"when": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "rounds": rounds, "seconds": seconds,
              "loadavg": loadavg, "cpus": os.cpu_count(), "sizes_bytes": sizes, "summary": summary, "runs": runs}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"load average {' '.join(loadavg)} on {os.cpu_count()} CPUs; {rounds} rounds of {seconds} s; medians")
    print("| mode | path | conns | depth | server | requests/s (min..max) | server CPU us/request | round p50 us | round p99 us | VmHWM kB |")
    print("|---|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for s in summary:
        if not s["runs"]:
            print(f"| {s['mode']} | {s['path']} | {s['conns']} | {s['depth']} | {s['server']} | failed | | | | |")
            continue
        q = s["requests_per_second"]
        print(f"| {s['mode']} | {s['path']} | {s['conns']} | {s['depth']} | {s['server']} | "
              f"{q['median']:.0f} ({q['min']:.0f}..{q['max']:.0f}) | {s['server_cpu_us_per_request']:.2f} | "
              f"{s['round_us_p50']:.0f} | {s['round_us_p99']:.0f} | {s['VmHWM_kb']} |")
    print()
    print("| executable | bytes |")
    print("|---|---:|")
    for k, v in sizes.items():
        print(f"| {k} | {v} |")


if __name__ == "__main__":
    main()
