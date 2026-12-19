#!/usr/bin/env python3
"""`Http.field` and `Http.query` of std/http/request.gl on one request.

    python3 demos/httpd/tests/request_check.py [GODEL] [--backend a64|c|interp]

Builds demos/httpd/tests/request_test.gl with every run-time check. The
request has six header lines (a name twice, a value with white space on
both sides, an empty value, a name in another case) and a query of five
pairs (a key twice, a key without `=`, an empty value). The expected
answers are computed here with Python's `email` parser for the header
lines and `urllib.parse.parse_qsl` for the query: readers this project did
not write. Until the parser separates the query from the path (thread
`http-proto`'s item for the request target), `req.query` is empty and
every query lookup is `none`; the check says which of the two it saw.
Exit status 0 when every lookup agrees.
"""
import email.parser
import os
import subprocess
import sys
import tempfile
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GODEL_PATH") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
TARGET = "/find?q=two+words&lang=en&flag&q=second&empty="
HEAD = "Host: example.org\r\nAccept:  text/html, */*;q=0.8 \t\r\nX-Empty:\r\nCONTENT-TYPE: a/b\r\nAccept: second\r\n\r\n"
FIELDS = ["host", "Accept", "x-empty", "content-type", "Content-Length", "Acc", "Accept-Language"]
KEYS = ["q", "lang", "flag", "empty", "Q", "la"]


def show(v):
    return "none" if v is None else f"[{v}]"


def expected(split_query):
    msg = email.parser.Parser().parsestr(HEAD)
    out = []
    for name in FIELDS:
        v = msg.get(name)                       # first line of that name, any case
        out.append(show(None if v is None else v.strip(" \t")))
    pairs = urllib.parse.parse_qsl(TARGET.split("?", 1)[1], keep_blank_values=True, encoding="latin-1") if split_query else []
    raw = dict(reversed([tuple((p.split("=", 1) + [""])[:2]) for p in TARGET.split("?", 1)[1].split("&")])) if split_query else {}
    for k in KEYS:
        out.append(show(raw.get(k)))            # the bytes as sent: the library does not decode
        assert not split_query or (k in raw) == any(a == k for a, _ in pairs)
    out.append(TARGET.split("?", 1)[0] if split_query else TARGET)
    return "\n".join(out) + "\n"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in ("a64", "c", "interp")]
    godel = args[0] if args else os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
    backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "a64"
    lib = ["--std", os.path.join(ROOT, "std"), "--lib", os.path.join(ROOT, "lib")] if os.environ.get("GODEL_PATH") else []
    src = os.path.join("demos", "httpd", "tests", "request_test.gl")
    with tempfile.TemporaryDirectory(prefix="request-check-", dir=os.environ.get("HTTPD_SCRATCH") or None) as d:
        if backend == "interp":
            r = subprocess.run([godel, "run", src, "--backend", "interp"] + lib, cwd=ROOT, capture_output=True)
        else:
            exe = os.path.join(d, "request_test")
            b = subprocess.run([godel, "build", src, "-o", exe, "--backend", backend] + lib, cwd=ROOT, capture_output=True, text=True)
            if b.returncode != 0:
                print("request check: FAIL: the test does not build:", (b.stderr or b.stdout).strip().split("\n")[-1][:200])
                return 1
            r = subprocess.run([exe], capture_output=True)
    got = r.stdout.decode("latin-1")
    which = "the query is separated" if got == expected(True) else \
        "the path is the whole target (the parser's item for the query is not in): every query lookup is none" if got == expected(False) else None
    ok = r.returncode == 0 and which is not None
    print(f"request check ({backend}): {'PASS' if ok else 'FAIL'}: {len(FIELDS)} header lookups against Python's email parser, "
          f"{len(KEYS)} query lookups" + (f"; {which}" if ok else f"; status {r.returncode}"))
    if not ok:
        for i, (a, b) in enumerate(zip(got.split("\n"), expected(False).split("\n"))):
            if a != b:
                print(f"    line {i}: got {a!r}, want {b!r}")
                break
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
