#!/usr/bin/env python3
"""Verification runner for Task F4 (`godelc/mach/opt/ifconv_sched.gl`)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST_DIR = pathlib.Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def main() -> int:
    units_gl = str(TEST_DIR / "test_f4_units.gl")
    oob_gl = str(TEST_DIR / "test_f4_oob_trap.gl")

    print(f"[F4] Compiler: {GODEL}")
    run([GODEL, "fmt", "--check", units_gl, oob_gl])
    run([GODEL, "lint", "--strict", units_gl, oob_gl])
    p = run([GODEL, "prove", "--no-cache", "--jobs", "4", units_gl])
    print("[F4] prove test_f4_units.gl: PASS")

    # Verify branchless codegen on key F4 test functions
    for fn_name in ("fp4_ladder", "swar_1b_punct", "swar_16b_e2m1_bounded", "swar_32b_mask_bounded"):
        asm = run([GODEL, "asm", units_gl, "--fn", fn_name]).stdout
        for bad in ("b.eq", "b.ne", "b.lo", "b.hs", "b.hi", "b.ls", "cbz", "cbnz", "br "):
            if f"  {bad}" in asm:
                print(f"[F4] FAIL: unexpected branch `{bad}` in `{fn_name}`:\n{asm}")
                return 1
        print(f"[F4] asm {fn_name}: 0 branches (PASS)")

    with tempfile.TemporaryDirectory(prefix="f4_tests_") as td:
        u_bin = os.path.join(td, "test_f4_units")
        u_bin_u = os.path.join(td, "test_f4_units_u")
        oob_bin = os.path.join(td, "test_f4_oob_trap")

        run([GODEL, "build", "--no-cache", units_gl, "-o", u_bin])
        out = run([u_bin]).stdout.strip()
        if out != "PASS f4_units":
            print(f"[F4] FAIL checked units: {out}")
            return 1
        print("[F4] checked test_f4_units: PASS")

        run([GODEL, "build", "--no-cache", "--unchecked", units_gl, "-o", u_bin_u])
        out_u = run([u_bin_u]).stdout.strip()
        if out_u != "PASS f4_units":
            print(f"[F4] FAIL unchecked units: {out_u}")
            return 1
        print("[F4] unchecked test_f4_units: PASS")

        run([GODEL, "build", "--no-cache", oob_gl, "-o", oob_bin])
        res = run([oob_bin], check=False)
        if res.returncode == 0 or "index out of bounds" not in res.stderr:
            print(f"[F4] FAIL oob_trap: rc={res.returncode} stderr={res.stderr}")
            return 1
        print("[F4] oob_trap runtime bounds check preserved: PASS")

    print("[F4] ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
