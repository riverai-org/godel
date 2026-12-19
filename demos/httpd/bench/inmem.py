#!/usr/bin/env python3
"""The server's own work per request, without the system's: `EXE bench N`
parses and answers a batch of eight requests N times in memory.

    python3 demos/httpd/bench/inmem.py DIR [--rounds 5] [--batches 300000]

DIR is where bench/run.py built the executables. Every executable must print
the same number of response bytes. Reports, per executable, the median over
the rounds of requests per CPU second (user plus system time of the process,
from wait4), with the range, and the ratio to the Rust baseline. The
executables are interleaved within a round.
"""
import json
import os
import statistics
import subprocess
import sys

NAMES = ["godel-a64-checked", "godel-a64-unchecked", "godel-c-checked", "godel-c-unchecked", "c-baseline",
         "rust-baseline"]


def run(exe, batches):
    p = subprocess.Popen([exe, "bench", str(batches)], stdout=subprocess.PIPE)
    out = p.stdout.read().decode()
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = status
    return out.strip(), ru.ru_utime + ru.ru_stime


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)

    def opt(name, default):
        return args[args.index(name) + 1] if name in args else default

    d = args[0]
    rounds = int(opt("--rounds", "5"))
    batches = int(opt("--batches", "300000"))
    times = {n: [] for n in NAMES}
    answers = set()
    for _ in range(rounds):
        for n in NAMES:
            out, cpu = run(os.path.join(d, n), batches)
            answers.add(out)
            times[n].append(cpu)
    if len(answers) != 1:
        sys.exit(f"the executables disagree: {answers}")
    reqs = 8 * batches
    rate = {n: [reqs / t for t in ts] for n, ts in times.items()}
    rust = statistics.median(rate["rust-baseline"])
    result = {"batches": batches, "requests": reqs, "rounds": rounds, "answer": answers.pop(),
              "loadavg": open("/proc/loadavg").read().split()[:3],
              "requests_per_cpu_second": {n: {"median": statistics.median(r), "min": min(r), "max": max(r),
                                              "vs_rust": statistics.median(r) / rust} for n, r in rate.items()}}
    with open(os.path.join(d, "inmem.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"{reqs} requests per run, {rounds} rounds; {result['answer']}")
    print("| executable | requests per CPU second, median (min..max) | ns per request | vs Rust |")
    print("|---|---:|---:|---:|")
    for n in NAMES:
        q = result["requests_per_cpu_second"][n]
        print(f"| {n} | {q['median']:,.0f} ({q['min']:,.0f}..{q['max']:,.0f}) | {1e9 / q['median']:.0f} | {q['vs_rust']:.2f} |")


if __name__ == "__main__":
    main()
