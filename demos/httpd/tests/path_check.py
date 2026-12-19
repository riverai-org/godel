#!/usr/bin/env python3
"""`Http.Path.decode` of std/http/path.gl against Python's decoder.

    python3 demos/httpd/tests/path_check.py [GODEL] [--backend a64|c|interp]

Builds demos/httpd/tests/path_test.gl with every run-time check. Three
parts, each with its expected output computed here:

1. 22 chosen paths. The rule (which `%` is refused) is written here from
   the comment of the function; the decoded bytes of an accepted path are
   `urllib.parse.unquote_to_bytes`'s, a decoder this project did not write.
2. Room: a buffer of 8 that holds 3 refuses a path of 7 and is unchanged,
   takes one of 5 and then one of 2.
3. `/a%XY/b` for all 65,536 pairs of bytes X, Y, appended to a buffer that
   holds one byte: the number accepted (477 = 22 * 22 pairs of hexadecimal
   digits less the seven that name NUL, `.`, `/` and `\\`), a sum over
   (pair, decoded byte), and the number of answers where the buffer is not
   what the rule says (prefix kept; six bytes on true; one on false).

Exit status 0 when all three agree.
"""
import os
import subprocess
import sys
import tempfile
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GODEL_PATH") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
HEX = b"0123456789abcdefABCDEF"
PATHS = [b"", b"/", b"/a%20b", b"/%41%7a%7E", b"/caf%C3%A9/menu", b"/a%25b", b"/a%2Bb+c", b"/..%41", b"%", b"/a%", b"/a%4",
         b"/a%4g", b"/a%g4", b"/x%%41", b"/%2e%2e/etc", b"/%2E", b"/a%2fb", b"/a%2Fb", b"/a%5cb", b"/a%5Cb", b"/a%00",
         b"/ok%20then%"]
MASK = (1 << 64) - 1


def accepted(p):
    """The rule of the function's comment: every `%` has two hexadecimal digits that do not name NUL . / or backslash."""
    for k, c in enumerate(p):
        if c == 37:
            d = p[k + 1:k + 3]
            if len(d) < 2 or d[0] not in HEX or d[1] not in HEX or int(d, 16) in (0, 46, 47, 92):
                return False
    return True


def decode(p):
    return urllib.parse.unquote_to_bytes(p) if accepted(p) else None


def expected():
    out = []
    for p in PATHS:
        d = decode(p)
        out.append(b"refused 0" if d is None else b"[" + d + b"]")
    held = b"xyz"
    for p in (b"/%41%42", b"/a%20", b"/b"):
        if len(held) + len(p) <= 8 and accepted(p):
            held += decode(p)
            out.append(b"took %d" % len(p))
        else:
            out.append(b"no room for %d" % len(p))
        out.append(held)
    good, h = 0, 1469598103934665603
    for x in range(256):
        for y in range(256):
            d = decode(b"/a%" + bytes([x, y]) + b"/b")
            if d is not None:
                assert len(d) == 5
                good += 1
                h = ((h ^ ((x * 256 + y) * 256 + d[2])) * 1099511628211) & MASK
    out += [b"%d" % good, b"%d" % h, b"0"]
    return b"\n".join(out) + b"\n", good


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in ("a64", "c", "interp")]
    godel = args[0] if args else os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
    backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "a64"
    lib = ["--std", os.path.join(ROOT, "std"), "--lib", os.path.join(ROOT, "lib")] if os.environ.get("GODEL_PATH") else []
    src = os.path.join("demos", "httpd", "tests", "path_test.gl")
    with tempfile.TemporaryDirectory(prefix="path-check-", dir=os.environ.get("HTTPD_SCRATCH") or None) as d:
        if backend == "interp":
            r = subprocess.run([godel, "run", src, "--backend", "interp"] + lib, cwd=ROOT, capture_output=True)
        else:
            exe = os.path.join(d, "path_test")
            b = subprocess.run([godel, "build", src, "-o", exe, "--backend", backend] + lib, cwd=ROOT, capture_output=True, text=True)
            if b.returncode != 0:
                print("path check: FAIL: the test does not build:", (b.stderr or b.stdout).strip().split("\n")[-1][:200])
                return 1
            r = subprocess.run([exe], capture_output=True)
    want, good = expected()
    ok = r.returncode == 0 and r.stdout == want
    print(f"path check ({backend}): {'PASS' if ok else 'FAIL'}: {len(PATHS)} paths against urllib's decoder and the rule, "
          f"3 appends to a buffer of 8, and all 65536 `%XY` ({good} decode, the buffer as the rule says in every one)"
          + ("" if ok else f"; status {r.returncode}"))
    if not ok:
        for i, (a, b) in enumerate(zip(r.stdout.split(b"\n"), want.split(b"\n"))):
            if a != b:
                print(f"    line {i}: got {a!r}, want {b!r}")
                break
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
