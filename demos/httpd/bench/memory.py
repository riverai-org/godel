#!/usr/bin/env python3
"""Resident memory of a server under load, against the plan.

    python3 demos/httpd/bench/memory.py NAME=EXE.. [--conns 64] [--rounds 40] [--mode serve] [--json OUT]

For each executable: start `EXE serve 0`, read the port it prints, note
/proc/PID/status, hold `--conns` keep-alive connections that each fetch
`/static` `--rounds` times, and note /proc/PID/status and the resident
kilobytes of each mapping of /proc/PID/smaps while the connections are still
open. The server is then terminated. Nothing here is a benchmark of speed.
`--mode seq --conns 1` measures the server that holds one connection: what
it has resident beyond one connection's state is the fixed cost.

The plan (notes/httpd.md section 5) is printed beside the measurement for
the Godel server: the state declared in `Httpd.serve 64 4096 4096` plus the
size of the executable file.
"""
import json
import os
import re
import signal
import socket
import subprocess
import sys

# bytes of state declared in `Httpd.serve 64 4096 4096` (notes/httpd.md 5)
PLAN_STATE = 64 * 2 * (4096 + 8) + 1040 + 4096 + 65 * 8

REQUEST = b"GET /static HTTP/1.1\r\nHost: x\r\n\r\n"


def status(pid):
    out = {}
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            m = re.match(r"(VmHWM|VmRSS|VmData|VmStk|VmExe):\s+(\d+) kB", line)
            if m:
                out[m.group(1)] = int(m.group(2))
    return out


def smaps(pid):
    out = {}
    name = None
    with open(f"/proc/{pid}/smaps") as f:
        for line in f:
            m = re.match(r"[0-9a-f]+-[0-9a-f]+ \S+ \S+ \S+ \S+\s*(.*)", line)
            if m:
                name = m.group(1) or "[anon]"
                continue
            m = re.match(r"Rss:\s+(\d+) kB", line)
            if m and int(m.group(1)):
                out[name] = out.get(name, 0) + int(m.group(1))
    return out


def read_response(s):
    """One response with a Content-Length body."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = s.recv(65536)
        if not chunk:
            raise SystemExit("the server closed a connection")
        data += chunk
    head, rest = data.split(b"\r\n\r\n", 1)
    m = re.search(rb"Content-Length: (\d+)", head)
    need = int(m.group(1)) if m else 0
    while len(rest) < need:
        chunk = s.recv(65536)
        if not chunk:
            raise SystemExit("the server closed a connection")
        rest += chunk
    return head


def measure(exe, conns, rounds, mode):
    p = subprocess.Popen([exe, mode, "0"], stdout=subprocess.PIPE)
    try:
        line = p.stdout.readline().decode()
        m = re.search(r":(\d+)\s*$", line)
        if not m:
            raise SystemExit(f"{exe}: no port in {line!r}")
        port = int(m.group(1))
        before = status(p.pid)
        socks = []
        for _ in range(conns):
            s = socket.create_connection(("127.0.0.1", port))
            socks.append(s)
        ok = 0
        for _ in range(rounds):
            for s in socks:
                s.sendall(REQUEST)
            for s in socks:
                if read_response(s).startswith(b"HTTP/1.1 200"):
                    ok += 1
        after = status(p.pid)
        maps = smaps(p.pid)
        for s in socks:
            s.close()
    finally:
        p.send_signal(signal.SIGTERM)
        p.wait()
    return {"before": before, "after": after, "smaps_rss_kb": maps, "responses_200": ok,
            "requests": conns * rounds, "file_bytes": os.path.getsize(exe)}


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)

    def opt(name, default):
        return args[args.index(name) + 1] if name in args else default

    conns, rounds, mode = int(opt("--conns", "64")), int(opt("--rounds", "40")), opt("--mode", "serve")
    out = {}
    for a in args:
        if "=" not in a or a.startswith("--"):
            continue
        name, exe = a.split("=", 1)
        r = measure(exe, conns, rounds, mode)
        if name.startswith("godel") and mode == "serve":
            r["plan_bytes"] = PLAN_STATE + r["file_bytes"]
        out[name] = r
        plan = f"  plan {r['plan_bytes'] / 1024:.0f} kB" if "plan_bytes" in r else ""
        print(f"{name:24} resident {r['after']['VmRSS']:5} kB (peak {r['after']['VmHWM']}; before load "
              f"{r['before']['VmRSS']}); stack {r['smaps_rss_kb'].get('[stack]', 0)} kB; "
              f"{r['responses_200']}/{r['requests']} answered 200{plan}")
    path = opt("--json", None)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
