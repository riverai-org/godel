#!/usr/bin/env python3
"""Build the example programs of lib/http and ask each a few requests over real TCP.

    python3 demos/httpd/examples/check.py [--godel EXE] [--backend a64|c] [--keep DIR]

For each example: `godel build` (GODEL_OWN_REV=5: an example must be accepted by the proved
ownership rules), start `EXE serve 0`, read where it listens, send each request of its table on a
connection of its own and compare the answer with the table: the status line, the lines the table
names, the body. The `Date` line must be this second's or one of its two neighbours. Then SIGTERM:
the status must be 0. One line per example; exit status 0 exactly when every example passed.

The tables are the documentation of what a program of that size gets from the library without
writing it: 404, 405 with `Allow`, 501, 400, 413, 415.
"""
import email.utils
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
H = b"Host: example\r\n"
J = b'{"a": [1, 2, 3], "b": "x"}'

# (request, status line, {header: value} that must be there, [headers that must not], body or None for "not looked at")
HELLO = [
    (b"GET / HTTP/1.1\r\n" + H + b"\r\n", b"HTTP/1.1 200 OK", {b"Content-Type": b"text/plain", b"Content-Length": b"6"}, [], b"hello\n"),
    (b"HEAD / HTTP/1.1\r\n" + H + b"\r\n", b"HTTP/1.1 200 OK", {b"Content-Length": b"6"}, [], b""),
    (b"POST / HTTP/1.1\r\n" + H + b"Content-Length: 0\r\n\r\n", b"HTTP/1.1 405 Method Not Allowed", {b"Allow": b"GET, HEAD"}, [], b""),
    (b"GET /x HTTP/1.1\r\n" + H + b"\r\n", b"HTTP/1.1 404 Not Found", {b"Content-Length": b"0"}, [b"Connection"], b""),
    (b"BREW / HTTP/1.1\r\n" + H + b"\r\n", b"HTTP/1.1 501 Not Implemented", {}, [], b""),
    (b"GET / HTTP/1.1\r\n\r\n", b"HTTP/1.1 400 Bad Request", {b"Connection": b"close"}, [], b""),
    (b"GET / HTTP/1.1\r\n" + H + b"\r\n" + b"GET / HTTP/1.1\r\n" + H + b"Connection: close\r\n\r\n", b"HTTP/1.1 200 OK", {}, [], None),
]
ECHO = [
    (b"POST /echo HTTP/1.1\r\n" + H + b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(J) + J,
     b"HTTP/1.1 200 OK", {b"Content-Type": b"application/json", b"Content-Length": b"%d" % len(J)}, [], J),
    (b"POST /echo HTTP/1.1\r\n" + H + b"content-type:   application/json  \r\nContent-Length: 2\r\n\r\n[]",
     b"HTTP/1.1 200 OK", {b"Content-Type": b"application/json"}, [], b"[]"),
    (b"POST /echo HTTP/1.1\r\n" + H + b"Content-Type: text/plain\r\nContent-Length: 2\r\n\r\nhi",
     b"HTTP/1.1 415 Unsupported Media Type", {b"Content-Length": b"0"}, [], b""),
    (b"GET /count HTTP/1.1\r\n" + H + b"\r\n", b"HTTP/1.1 200 OK", {b"Content-Type": b"text/plain"}, [], b"2\n"),
    (b"GET /echo HTTP/1.1\r\n" + H + b"\r\n", b"HTTP/1.1 405 Method Not Allowed", {b"Allow": b"POST"}, [], b""),
    (b"POST /echo HTTP/1.1\r\n" + H + b"Content-Type: application/json\r\nContent-Length: 5000\r\n\r\n",
     b"HTTP/1.1 413 Content Too Large", {b"Connection": b"close"}, [], b""),
]
EXAMPLES = (("hello", HELLO), ("echo", ECHO))


def ask(port, req):
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    s.sendall(req)
    s.shutdown(socket.SHUT_WR)
    out = b""
    while True:
        b = s.recv(65536)
        if not b:
            break
        out += b
    s.close()
    return out


def judge(got, line, have, lack, body, t0, t1):
    head, sep, rest = got.partition(b"\r\n\r\n")
    if not sep:
        return "no end of a head"
    lines = head.split(b"\r\n")
    if lines[0] != line:
        return f"status line {lines[0]!r}, wanted {line!r}"
    fields = {}
    for l in lines[1:]:
        k, _, v = l.partition(b": ")
        fields[k] = v
    ok = {email.utils.formatdate(x, usegmt=True).encode() for x in range(int(t0) - 1, int(t1) + 2)}
    if fields.get(b"Date") not in ok:
        return f"Date {fields.get(b'Date')!r} is not a second of this connection"
    for k, v in have.items():
        if fields.get(k) != v:
            return f"{k.decode()}: {fields.get(k)!r}, wanted {v!r}"
    for k in lack:
        if k in fields:
            return f"{k.decode()} is there and must not be"
    if body is not None and rest != body:
        return f"body {rest[:60]!r}, wanted {body[:60]!r}"
    return None


def main():
    a = sys.argv[1:]

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    godel = opt("--godel", os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel")))
    backend = opt("--backend", "a64")
    work = opt("--keep", None) or tempfile.mkdtemp(prefix="godel-http-examples-")
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ, GODEL_OWN_REV="5")
    failed = 0
    for name, table in EXAMPLES:
        src = os.path.join("demos", "httpd", "examples", name + ".gl")
        exe = os.path.join(work, f"{name}.{backend}")
        b = subprocess.run([godel, "build", src, "-o", exe, "--backend", backend], cwd=ROOT, env=env, capture_output=True, text=True)
        if b.returncode != 0 or not os.path.exists(exe) or "revision 6" in b.stderr:
            print(f"FAIL  {name} ({backend}): it does not build under the proved ownership rules: {(b.stderr or b.stdout).strip()[-200:]}")
            failed += 1
            continue
        p = subprocess.Popen([exe, "serve", "0"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        m = re.match(r"listening on 127\.0\.0\.1:(\d+)", p.stdout.readline().decode())
        if not m:
            print(f"FAIL  {name} ({backend}): it does not say where it listens")
            p.kill()
            failed += 1
            continue
        port, bad = int(m.group(1)), []
        for req, line, have, lack, body in table:
            t0 = time.time()
            try:
                got = ask(port, req)
            except OSError as e:
                bad.append(f"{req.split(b' HTTP')[0].decode()}: {e!r}")
                continue
            why = judge(got, line, have, lack, body, t0, time.time())
            if why:
                bad.append(f"{req.split(b' HTTP')[0].decode()}: {why}")
        p.send_signal(signal.SIGTERM)
        try:
            status = p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            status = "none within 15 s"
        if status != 0:
            bad.append(f"status {status} after SIGTERM")
        size = os.path.getsize(exe)
        lines = sum(1 for l in open(os.path.join(ROOT, src)) if l.strip() and not l.startswith(("import ", "module ", "--")))
        if bad:
            failed += 1
            print(f"FAIL  {name} ({backend}): " + "; ".join(bad[:4]))
        else:
            print(f"PASS  {name} ({backend}): {len(table)} requests answered as its table says, status 0 after SIGTERM; "
                  f"{size} bytes")
    print(f"examples: {len(EXAMPLES) - failed} of {len(EXAMPLES)} pass ({backend})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
