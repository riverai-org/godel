#!/usr/bin/env python3
"""The response writer of std/http/response.gl against an independent
account of the same bytes, and against an independent reader.

    python3 demos/httpd/tests/response_check.py [GODEL] [--backend a64|c|interp]

Builds demos/httpd/tests/response_test.gl with every run-time check and
compares its output with what this file computes by itself:

1. 3,060 heads (`Http.write_head`): 34 status codes (the 29 with a phrase,
   five without), three sets of handler lines, fifteen lengths around every
   digit count up to 2^64 - 1, both endings, with the stamp of one second
   (`Http.stamp`). Each head
   must equal the bytes built here from the rules of
   notes/httpd-interface.md 2.3, and each is then READ by Python's
   `http.client`, which must find the same status, phrase and fields: a
   reader that this project did not write.
2. The phrases are compared with `http.HTTPStatus` where Python names the
   code (RFC 9110 renamed three; they are listed).
3. `UInt.put_dec` (std/digits.gl): a sum over the digits of every number below 300,000 and
   around every power of ten.
4. `Http.fields_ok` on 22 inputs and `Http.Response.valid` on 19 values.
5. `Http.write_continue`.
Exit status 0 when everything agrees.
"""
import http
import http.client
import io
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GODEL_PATH") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
DATE = "Sun, 06 Nov 1994 08:49:37 GMT"
REASON = {200: "OK", 201: "Created", 204: "No Content", 301: "Moved Permanently", 302: "Found", 303: "See Other",
          304: "Not Modified", 307: "Temporary Redirect", 308: "Permanent Redirect", 400: "Bad Request",
          401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 405: "Method Not Allowed", 408: "Request Timeout",
          409: "Conflict", 410: "Gone", 411: "Length Required", 413: "Content Too Large", 414: "URI Too Long",
          415: "Unsupported Media Type", 417: "Expectation Failed", 422: "Unprocessable Content",
          429: "Too Many Requests", 431: "Request Header Fields Too Large", 500: "Internal Server Error",
          501: "Not Implemented", 503: "Service Unavailable", 505: "HTTP Version Not Supported"}
RENAMED = {413: "Request Entity Too Large", 414: "Request-URI Too Long", 422: "Unprocessable Entity"}   # before RFC 9110
CODES = sorted(REASON) + [299, 418, 599, 600, 999]
FIELDS = ["", "Content-Type: text/plain\r\n",
          "Content-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nX-B: two words\r\n"]
LENS = [0, 5, 9, 10, 99, 100, 999, 1000, 9999, 10000, 12345, 99999, 100000, 4294967295, 18446744073709551615]
LINES = [True, True, True, True, False, False, False, False, False, False, False, False, False, False, False,
         False, False, False, False, False, True, True]
VALUES = [True, True, True, True, True, True, True, False, False, False, True, False, False, False, False, False, False,
          False, True]


def head(status, fields, length, close):
    s = f"HTTP/1.1 {status} {REASON.get(status, '')}\r\nDate: {DATE}"
    if status not in (204, 304):
        s += f"\r\nContent-Length: {length}"
    return (s + "\r\n" + fields + ("Connection: close\r\n\r\n" if close else "\r\n")).encode()


class Wire:
    def __init__(self, data):
        self.f = io.BytesIO(data)

    def makefile(self, *a, **k):
        return self.f


def read(data, status, fields, length, close):
    """What Python's client reads from the head; the list of differences."""
    r = http.client.HTTPResponse(Wire(data), method="HEAD")
    r.begin()
    bad = []
    if r.status != status or r.version != 11:
        bad.append(f"status {r.status} version {r.version}")
    if r.reason != REASON.get(status, ""):
        bad.append(f"phrase {r.reason!r}")
    if r.getheader("Date") != DATE:
        bad.append(f"Date {r.getheader('Date')!r}")
    want_len = None if status in (204, 304) else str(length)
    if r.getheader("Content-Length") != want_len:
        bad.append(f"Content-Length {r.getheader('Content-Length')!r}")
    if r.getheader("Connection") != ("close" if close else None):
        bad.append(f"Connection {r.getheader('Connection')!r}")
    for line in fields.split("\r\n"):
        if line:
            k, v = line.split(": ", 1)
            if r.getheader(k) != v:
                bad.append(f"{k} {r.getheader(k)!r}")
    if len(r.getheaders()) != 1 + (want_len is not None) + close + fields.count("\r\n"):
        bad.append(f"{len(r.getheaders())} fields")
    return bad


def dec_sum():
    mask = (1 << 64) - 1

    def into(h, x):
        s = str(x).encode()
        for b in s:
            h = ((h ^ b) * 1099511628211) & mask
        return ((h ^ len(s)) * 1099511628211) & mask
    h = 1469598103934665603
    for x in range(300000):
        h = into(h, x)
    p = 1
    for _ in range(19):
        p *= 10
        for x in (p - 1, p, p + 1):
            h = into(h, x)
    return into(h, 18446744073709551615)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in ("a64", "c", "interp")]
    godel = args[0] if args else os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
    backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "a64"
    lib = []
    if os.environ.get("GODEL_PATH"):
        lib = ["--std", os.path.join(ROOT, "std"), "--lib", os.path.join(ROOT, "lib")]
    with tempfile.TemporaryDirectory(prefix="response-check-", dir=os.environ.get("HTTPD_SCRATCH") or None) as d:
        src = os.path.join("demos", "httpd", "tests", "response_test.gl")
        if backend == "interp":
            r = subprocess.run([godel, "run", src, "--backend", "interp"] + lib, cwd=ROOT, capture_output=True)
        else:
            exe = os.path.join(d, "response_test")
            b = subprocess.run([godel, "build", src, "-o", exe, "--backend", backend] + lib, cwd=ROOT, capture_output=True, text=True)
            if b.returncode != 0:
                print("response check: FAIL: the test does not build:", (b.stderr or b.stdout).strip().split("\n")[-1][:200])
                return 1
            r = subprocess.run([exe], capture_output=True)
    out, pos, wrong, misread, shown = r.stdout, 0, 0, 0, []
    total = 0
    for status in CODES:
        if True:
            for fields in FIELDS:
                for length in LENS:
                    for close in (False, True):
                        total += 1
                        nl = out.find(b"\n", pos)
                        if nl < 0 or not out[pos:nl].isdigit():
                            wrong += 1
                            continue
                        n = int(out[pos:nl])
                        got = out[nl + 1:nl + 1 + n]
                        pos = nl + 1 + n
                        want = head(status, fields, length, close)
                        if got != want:
                            wrong += 1
                            if len(shown) < 3:
                                shown.append(f"{status} {fields!r} {length} {close}: got {got!r}, want {want!r}")
                            continue
                        bad = read(got, status, fields, length, close)
                        if bad:
                            misread += 1
                            if len(shown) < 3:
                                shown.append(f"{status} {fields!r} {length} {close}: http.client reads {bad}")
    rest = out[pos:].split(b"\n", 3)
    want_dec = str(dec_sum()).encode()
    want_lines = "".join("true" if x else "false" for x in LINES).encode()
    want_values = "".join("true" if x else "false" for x in VALUES).encode()
    tail_ok = [len(rest) == 4 and rest[0] == want_dec, len(rest) == 4 and rest[1] == want_lines,
               len(rest) == 4 and rest[2] == want_values, len(rest) == 4 and rest[3] == b"HTTP/1.1 100 Continue\r\n\r\n"]
    named = [c for c in REASON if c in http.HTTPStatus._value2member_map_]
    same = [c for c in named if http.HTTPStatus(c).phrase == REASON[c]]
    renamed = [c for c in named if c not in same and RENAMED.get(c) == http.HTTPStatus(c).phrase]
    other = [c for c in named if c not in same and c not in renamed]
    ok = r.returncode == 0 and wrong == 0 and misread == 0 and all(tail_ok) and not other
    print(f"response check ({backend}): {'PASS' if ok else 'FAIL'}: {total - wrong} of {total} heads equal to the rule's bytes, "
          f"{total - wrong - misread} of them read back by http.client with the same status, phrase and fields; "
          f"phrases: {len(same)} of {len(named)} as Python's, {len(renamed)} by RFC 9110's newer name, {len(other)} other; "
          f"decimals {'equal' if tail_ok[0] else 'DIFFER'}; fields_ok {'22 of 22' if tail_ok[1] else 'DIFFERS'}; "
          f"valid {'19 of 19' if tail_ok[2] else 'DIFFERS'}; 100 Continue {'equal' if tail_ok[3] else 'DIFFERS'}; status {r.returncode}")
    for s in shown:
        print("   ", s[:400])
    if not all(tail_ok) and len(rest) == 4:
        print("    tail:", rest[0][:40], rest[1][:140], rest[2][:120], rest[3][:40])
        print("    want:", want_dec, want_lines, want_values)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
