#!/usr/bin/env python3
"""The route combinators of std/http/route.gl on a site of five routes.

    python3 demos/httpd/tests/route_check.py [GODEL] [--backend a64|c|interp]

Builds demos/httpd/tests/route_test.gl with every run-time check: a site
with a counter, an echo, a removal, an asset and a subtree, asked sixteen
requests through `Http.parse` and `Http.Req.view`, each answer completed as
the library completes it (`Http.unrouted_answer`). The expected answers are
computed here from the table of routes by a function of ten lines that
shares no code with the library: which handler, 404, 405 with its `Allow`
line in the order RFC 9110 lists nothing about (the library's: GET, HEAD,
POST, PUT, DELETE, OPTIONS, PATCH), 501 for a method without a name.
Exit status 0 when all sixteen and the counter agree.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GODEL_PATH") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ORDER = ["GET", "HEAD", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"]
# (methods, path, exact?, what the handler answers as (status, fields, body))
ROUTES = [
    (("GET", "HEAD"), "/", True, "home"),
    (("POST",), "/echo", True, "echo"),
    (("DELETE",), "/echo", True, "remove"),
    (("GET", "HEAD"), "/logo.png", True, "logo"),
    (("GET", "HEAD"), "/files", False, "files"),
]
ASKED = [("GET", "/", ""), ("HEAD", "/", ""), ("GET", "/?q=1", ""), ("POST", "/", ""), ("POST", "/echo", '{"a":1}'),
         ("GET", "/echo", ""), ("DELETE", "/echo", ""), ("PUT", "/echo", ""), ("GET", "/logo.png", ""),
         ("GET", "/files", ""), ("GET", "/files/a/b.txt", ""), ("GET", "/filesx", ""), ("POST", "/files/a", ""),
         ("GET", "/nothing", ""), ("BREW", "/", ""), ("get", "/", "")]


def matches(route, path):
    _, p, exact, _ = route
    return path == p if exact else (path == p or path.startswith(p + "/"))


def answer(method, path, body, hits):
    """(text, hits) for one request by the table alone."""
    if method not in ORDER:
        return "501 [] -", hits
    mine = [r for r in ROUTES if matches(r, path)]
    for r in mine:
        if method in r[0]:
            if r[3] == "home":
                hits += 1
                return f"200 [Content-Type: text/plain\r\n] hello, visitor {hits}\n", hits
            if r[3] == "echo":
                return f"200 [Content-Type: application/json\r\n] {body}", hits
            if r[3] == "remove":
                return "204 [] -", hits
            if r[3] == "logo":
                return "200 [Content-Type: image/png\r\n] asset 0 40960", hits
            return f"200 [Content-Type: text/plain\r\n] {path}", hits
    if not mine:
        return "404 [] -", hits
    allow = [m for m in ORDER if any(m in r[0] for r in mine)]
    return f"405 [Allow: {', '.join(allow)}\r\n] -", hits


def expected(split_query):
    out, hits = [], 0
    for method, target, body in ASKED:
        path = target.split("?", 1)[0] if split_query else target
        text, hits = answer(method, path, body, hits)
        out.append(text)
    return "".join(t + "\n==\n" for t in out) + f"{hits}\n"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in ("a64", "c", "interp")]
    godel = args[0] if args else os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
    backend = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "a64"
    lib = ["--std", os.path.join(ROOT, "std"), "--lib", os.path.join(ROOT, "lib")] if os.environ.get("GODEL_PATH") else []
    src = os.path.join("demos", "httpd", "tests", "route_test.gl")
    with tempfile.TemporaryDirectory(prefix="route-check-", dir=os.environ.get("HTTPD_SCRATCH") or None) as d:
        if backend == "interp":
            r = subprocess.run([godel, "run", src, "--backend", "interp"] + lib, cwd=ROOT, capture_output=True)
        else:
            exe = os.path.join(d, "route_test")
            b = subprocess.run([godel, "build", src, "-o", exe, "--backend", backend] + lib, cwd=ROOT, capture_output=True, text=True)
            if b.returncode != 0:
                print("route check: FAIL: the test does not build:", (b.stderr or b.stdout).strip().split("\n")[-1][:200])
                return 1
            r = subprocess.run([exe], capture_output=True)
    got = r.stdout.decode("latin-1")
    which = "the path ends at `?`" if got == expected(True) else "the path is the whole target (the parser's item for the query is not in)" if got == expected(False) else None
    ok = r.returncode == 0 and which is not None
    print(f"route check ({backend}): {'PASS' if ok else 'FAIL'}: {len(ASKED)} requests to a site of {len(ROUTES)} routes"
          + (f", every answer and the counter as the table says; {which}" if ok else f"; status {r.returncode}"))
    if not ok:
        g, w = got.split("\n==\n"), expected(False).split("\n==\n")
        for i, (a, b) in enumerate(zip(g, w)):
            if a != b:
                print(f"    request {i} {ASKED[i] if i < len(ASKED) else ''}: got {a!r}, want {b!r}")
                break
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
