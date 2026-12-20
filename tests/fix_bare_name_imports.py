#!/usr/bin/env python3
"""Rewrite `import M` lines into `import M.{names}` for every bare name the checker reports
as "declared in imported module M, which is not open for bare names".

Usage: python3 tests/fix_bare_name_imports.py GODEL FILE [FILE...]

Idempotent: existing `import M.{a, b}` lines are extended, not duplicated. Only the import
lines change; the file is then formatted with `godel fmt -w` (and left otherwise untouched).
"""
import re
import subprocess
import sys
from collections import defaultdict

ERR = re.compile(
    r"error\[scope\]: '([A-Za-z_][A-Za-z0-9_.]*)' is declared in imported module ([A-Za-z_][A-Za-z0-9_.]*), which is not open for bare names"
)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def fix(godel, path):
    out = run([godel, "check", "--no-cache", "--all", path])
    if out.returncode == 0:
        return 0, "clean"
    need = defaultdict(set)
    for m in ERR.finditer(out.stderr):
        # the message names the full member path (`Ed25519.sign`); importing that path is
        # exactly what the diagnostic's help suggests (`import M.{Ed25519.sign}`)
        need[m.group(2)].add(m.group(1))
    if not need:
        return 0, "no bare-name errors"
    src = open(path, encoding="utf-8").read()
    changed = 0
    for mod, names in need.items():
        pat = re.compile(r"^import " + re.escape(mod) + r"(\.\{([^}]*)\})?\s*$", re.M)
        m = pat.search(src)
        if not m:
            # the module is imported under an alias or not at all: add a plain import line
            # after the last import line (or after the module line)
            line = f"import {mod}.{{{', '.join(sorted(names))}}}"
            imports = list(re.finditer(r"^import .*$", src, re.M))
            if imports:
                pos = imports[-1].end()
                src = src[:pos] + "\n" + line + src[pos:]
            else:
                src = re.sub(r"^module .*$", lambda mm: mm.group(0) + "\n\n" + line, src, count=1, flags=re.M)
            changed += 1
            continue
        have = {s.strip() for s in (m.group(2) or "").split(",") if s.strip()}
        merged = sorted(have | names)
        new = f"import {mod}.{{{', '.join(merged)}}}"
        src = src[: m.start()] + new + src[m.end():]
        changed += 1
    open(path, "w", encoding="utf-8").write(src)
    run([godel, "fmt", "-w", path])
    return changed, f"updated {changed} import line(s): " + "; ".join(f"{m}: +{len(n)}" for m, n in sorted(need.items()))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    godel = sys.argv[1]
    bad = 0
    for path in sys.argv[2:]:
        # one round resolves names; a second round catches names revealed by the first
        total = 0
        for _ in range(3):
            n, msg = fix(godel, path)
            total += n
            if n == 0:
                break
        out = run([godel, "check", "--no-cache", path])
        ok = out.returncode == 0
        bad += not ok
        first = next((l for l in out.stderr.splitlines() if l.startswith("error")), "")
        print(f"{'ok  ' if ok else 'FAIL'} {path}: {msg}" + ("" if ok else f" | remaining: {first[:120]}"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
