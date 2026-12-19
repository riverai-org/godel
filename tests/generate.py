#!/usr/bin/env python3
"""Regenerate the generated part of the suite. Not part of Godel.

    tests/generate.py            run every family in tests/gen/, then gen_expected.py
    tests/generate.py --check    change nothing; fail if a generated file is stale
    tests/generate.py --count    print the number of tests each family makes

A family is a module tests/gen/fam_NAME.py with a function `generate(emit)`.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "gen"))
import emit as emit_mod  # noqa: E402


def main(argv):
    check = "--check" in argv
    em = emit_mod.Emitter()
    counts = []
    for f in sorted(os.listdir(os.path.join(HERE, "gen"))):
        if f.startswith("fam_") and f.endswith(".py"):
            before = sum(1 for r in em.written if r.endswith(".gdl"))
            em.begin(f[:-3])
            importlib.import_module(f[:-3]).generate(em)
            counts.append((f[:-3], sum(1 for r in em.written if r.endswith(".gdl")) - before))
    if "--count" in argv:
        for name, n in counts:
            print(f"{n:5}  {name}")
        print(f"{sum(n for _, n in counts):5}  generated tests")
        return 0
    changed, removed = em.flush(check=check)
    total = sum(n for _, n in counts)
    if check:
        for rel in changed:
            print(f"FAIL  tests/{rel}: stale; run tests/generate.py")
        for rel in removed:
            print(f"FAIL  tests/{rel}: generated, but no family makes it")
        print(f"{total} generated tests, {len(changed) + len(removed)} problems")
        return 1 if changed or removed else 0
    print(f"{total} generated tests: {len(changed)} files written, {len(removed)} removed")
    return subprocess.call([sys.executable, os.path.join(HERE, "gen_expected.py")])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
