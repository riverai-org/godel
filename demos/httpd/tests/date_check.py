#!/usr/bin/env python3
"""The `Date` value of std/http/date.gl against an independent calendar.

    python3 demos/httpd/tests/date_check.py [GODEL] [--backend a64|c]

Builds demos/httpd/tests/date_test.gl with every run-time check, runs it,
and compares its output with Python's `datetime`: six chosen seconds (the
epoch, the RFC's example, two leap days, a century that is not a leap
year, the last second of 9999) and a sum over the dates of EVERY day from
1970-01-01 through 9999-12-31, each at a second of the day that moves with
the day. The whole domain of `Http.civil` (2,932,897 days) is therefore
executed with its checks on: a trap would be a finding against one of its
range obligations, of which `godel prove` leaves four open.
Exit status 0 when everything agrees.
"""
import datetime
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
WK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MO = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
EPOCH = datetime.datetime(1970, 1, 1)
SAMPLES = (0, 784111777, 951782400, 1709251199, 4107542400, 253402300799)
DAYS = 2932897


def fmt(unix):
    t = EPOCH + datetime.timedelta(seconds=unix)
    return f"{WK[t.weekday()]}, {t.day:02} {MO[t.month - 1]} {t.year:04} {t.hour:02}:{t.minute:02}:{t.second:02} GMT"


def sweep():
    h, mask = 1469598103934665603, (1 << 64) - 1
    for day in range(DAYS):
        for b in fmt(day * 86400 + (day * 7919) % 86400).encode():
            h = ((h ^ b) * 1099511628211) & mask
    return h


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    godel = args[0] if args else os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
    backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "a64"
    with tempfile.TemporaryDirectory(prefix="date-check-", dir=os.environ.get("HTTPD_SCRATCH") or None) as d:
        exe = os.path.join(d, "date_test")
        b = subprocess.run([godel, "build", os.path.join("demos", "httpd", "tests", "date_test.gl"), "-o", exe, "--backend", backend],
                           cwd=ROOT, capture_output=True, text=True)
        if b.returncode != 0:
            print("date check: FAIL: the test does not build:", (b.stderr or b.stdout).strip().split("\n")[-1][:200])
            return 1
        r = subprocess.run([exe], capture_output=True, text=True)
    got = r.stdout.split("\n")
    want = [fmt(u) for u in SAMPLES] + [str(sweep())]
    ok = r.returncode == 0 and got[:len(want)] == want
    print(f"date check ({backend}): {'PASS' if ok else 'FAIL'}: {len(SAMPLES)} chosen seconds and the sum over {DAYS} days "
          f"(every day from 1970 to 9999), status {r.returncode}"
          + ("" if ok else f"; got {got[:len(want)]}, want {want}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
