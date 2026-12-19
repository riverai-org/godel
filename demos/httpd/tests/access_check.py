#!/usr/bin/env python3
"""The access record of std/http/access.gl against an independent account.

    python3 demos/httpd/tests/access_check.py [GODEL] [--backend a64|c|interp]

Builds demos/httpd/tests/access_test.gl with every run-time check and
compares its output with what Python computes: the time of six chosen
seconds and a sum over the times of EVERY day from 1970-01-01 through
9999-12-31 (`datetime`, which shares nothing with std/http/date.gl), and
four records: an ordinary one, one for bytes that were not a request, one
with the largest numbers and a method longer than a record keeps, and one
whose target is cut at 256 bytes. Each record must have exactly seven
fields and one line end, whatever the request was.
Exit status 0 when everything agrees.
"""
import datetime
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GODEL_PATH") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
EPOCH = datetime.datetime(1970, 1, 1)
SAMPLES = (0, 784111777, 951782400, 1709251199, 4107542400, 253402300799)
DAYS = 2932897
BIG = 18446744073709551615
LONG = "/" + "0123456789abcdef" * 16 + "-and-more"
RECORDS = [(17, "GET", "/find?q=two+words", 200, 115, 3), (0, "", "", 400, 144, 0),
           (BIG, "PROPPATCHPROPPATCHX", "/", 501, BIG, BIG), (3, "POST", LONG, 204, 90, 12)]


def iso(unix):
    t = EPOCH + datetime.timedelta(seconds=unix)
    return f"{t.year:04}-{t.month:02}-{t.day:02}T{t.hour:02}:{t.minute:02}:{t.second:02}Z"


def sweep():
    h, mask = 1469598103934665603, (1 << 64) - 1
    for day in range(DAYS):
        for b in iso(day * 86400 + (day * 7919) % 86400).encode():
            h = ((h ^ b) * 1099511628211) & mask
    return h


def record(conn, method, target, status, nbytes, ms):
    return f"{iso(1795353537)} {conn} {(method or '-')[:16]} {(target or '-')[:256]} {status} {nbytes} {ms}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in ("a64", "c", "interp")]
    godel = args[0] if args else os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
    backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "a64"
    lib = ["--std", os.path.join(ROOT, "std"), "--lib", os.path.join(ROOT, "lib")] if os.environ.get("GODEL_PATH") else []
    src = os.path.join("demos", "httpd", "tests", "access_test.gl")
    with tempfile.TemporaryDirectory(prefix="access-check-", dir=os.environ.get("HTTPD_SCRATCH") or None) as d:
        if backend == "interp":
            r = subprocess.run([godel, "run", src, "--backend", "interp"] + lib, cwd=ROOT, capture_output=True, text=True)
        else:
            exe = os.path.join(d, "access_test")
            b = subprocess.run([godel, "build", src, "-o", exe, "--backend", backend] + lib, cwd=ROOT, capture_output=True, text=True)
            if b.returncode != 0:
                print("access check: FAIL: the test does not build:", (b.stderr or b.stdout).strip().split("\n")[-1][:200])
                return 1
            r = subprocess.run([exe], capture_output=True, text=True)
    got = r.stdout.split("\n")
    want = [iso(u) for u in SAMPLES] + [str(sweep())] + [record(*x) for x in RECORDS] + [""]
    seven = all(len(l.split(" ")) == 7 for l in got[7:11])
    ok = r.returncode == 0 and got == want and seven
    print(f"access check ({backend}): {'PASS' if ok else 'FAIL'}: the time of {len(SAMPLES)} chosen seconds and the sum over {DAYS} days; "
          f"{len(RECORDS)} records, each of seven fields and one line; status {r.returncode}")
    if not ok:
        for i, (a, b) in enumerate(zip(got, want)):
            if a != b:
                print(f"    line {i}: got {a[:160]!r}, want {b[:160]!r}")
                break
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
