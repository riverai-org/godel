#!/usr/bin/env python3
"""End-to-end verification runner for Blind Spot #3 (`godelc/lin/` deduplication
and shared verified IR utilities in `godelc/lin/ir/util.gl`)."""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))

UTIL_MOD = "godelc/lin/ir/util.gl"
TEST_UNIT = "tests/bs3_lin_cleanup/test_lin_util.gl"


def run_cmd(cmd, label):
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = (time.monotonic() - t0) * 1000.0
    if r.returncode != 0:
        sys.stderr.write(f"FAIL [{label}] exit={r.returncode} ({dt:.0f} ms)\n")
        if r.stdout:
            sys.stderr.write("--- stdout ---\n" + r.stdout + "\n")
        if r.stderr:
            sys.stderr.write("--- stderr ---\n" + r.stderr + "\n")
        sys.exit(1)
    print(f"PASS [{label}] ({dt:.0f} ms)")
    return r


def main():
    files = [UTIL_MOD, TEST_UNIT]
    run_cmd([GODEL, "fmt", "--check"] + files, "fmt --check")
    r_lint = run_cmd([GODEL, "lint", "--strict"] + files, "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", (
        f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"
    )
    run_cmd(
        [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500"] + files,
        "prove --no-cache --strict-slow",
    )
    run_cmd([GODEL, "test", TEST_UNIT], "godel test test_lin_util.gl")
    print("ALL BS3 LIN CLEANUP CHECKS PASSED")


if __name__ == "__main__":
    main()
