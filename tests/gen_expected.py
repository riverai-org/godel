#!/usr/bin/env python3
"""Generate NAME.expected for every test from its oracle. Not part of Godel.

    tests/gen_expected.py            write the .expected files
    tests/gen_expected.py --check    change nothing; fail if anything is stale
    tests/gen_expected.py NAME ..    only these tests

For tests/run/NAME.gdl and tests/trap/NAME.gdl the oracle is
tests/oracle/NAME.py. It is run with the test's arguments and standard
input, and must end the way the test says it ends: status 0, the status of
the `-- exit:` directive, or a trap of the class in the `-- trap:` directive.
Its standard output becomes NAME.expected.
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import suite  # noqa: E402


def run_oracle(t):
    oracle = os.path.join(suite.TESTS, "oracle", t.name + ".py")
    if not os.path.exists(oracle):
        return None, f"no oracle tests/oracle/{t.name}.py"
    p = subprocess.run([sys.executable, oracle] + t.args, input=t.stdin, capture_output=True, timeout=300)
    err = p.stderr.decode("utf-8", "replace").strip()
    if t.kind == "trap":
        if p.returncode != suite.TRAP_STATUS:
            return None, f"oracle did not trap (status {p.returncode}) {err[-300:]}"
        if err != f"trap: {t.trap}":
            return None, f"oracle trapped with {err!r}, test says {t.trap!r}"
    elif p.returncode != t.exit:
        return None, f"oracle ended with status {p.returncode}, test says {t.exit}: {err[-600:]}"
    elif err:
        return None, f"oracle wrote to standard error: {err[-300:]}"
    return p.stdout, None


def main(argv):
    check = "--check" in argv
    only = [a for a in argv[1:] if not a.startswith("--")]
    tests = suite.discover(("run", "trap"), include_libs=True)
    bad = 0
    names = {}
    for t in tests:
        if t.name in names:
            print(f"FAIL  {t.path}: same name as {names[t.name]}")
            bad += 1
        names[t.name] = t.path
    written = same = skipped = 0
    todo = []
    for t in tests:
        if only and t.name not in only:
            continue
        for p in t.problems:
            print(f"FAIL  {t.path}: {p}")
            bad += 1
        if t.missing:
            # its oracle needs the same thing; the .expected that is there stays
            skipped += 1
        elif not t.lib:
            todo.append(t)
    with concurrent.futures.ThreadPoolExecutor(max_workers=suite.JOBS) as pool:
        outcomes = list(pool.map(run_oracle, todo))
    for t, (out, err) in zip(todo, outcomes):
        if err:
            print(f"FAIL  {t.path}: {err}")
            bad += 1
            continue
        if out == t.expected:
            same += 1
        elif check:
            print(f"FAIL  {t.path}: .expected is stale or missing")
            bad += 1
        else:
            with open(t.base + ".expected", "wb") as f:
                f.write(out)
            written += 1
    if not only:
        for kind in ("run", "trap"):
            d = os.path.join(suite.TESTS, kind)
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                base, ext = os.path.splitext(f)
                if ext in (".expected", ".args", ".stdin") and not os.path.exists(os.path.join(d, base + ".gdl")):
                    print(f"FAIL  tests/{kind}/{f}: no test of that name")
                    bad += 1
        d = os.path.join(suite.TESTS, "oracle")
        for f in sorted(os.listdir(d)):
            if f.endswith(".py") and f != "gd.py" and f[:-3] not in names:
                print(f"FAIL  tests/oracle/{f}: no test of that name")
                bad += 1
    n = sum(1 for t in tests if not t.lib and (not only or t.name in only))
    note = f", {skipped} skipped (this machine lacks what they need)" if skipped else ""
    print(f"{n} tests: {same} up to date, {written} written, {bad} problems{note}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
