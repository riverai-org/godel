#!/usr/bin/env python3
"""Verification runner for Task F10 (`godelc/lin/scalar/ivsr_fastmod.gl`)."""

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
    units_gl = str(TEST_DIR / "test_f10_units.gl")
    trap_gl = str(TEST_DIR / "test_f10_trap_safety.gl")

    print(f"[F10] Compiler: {GODEL}")
    run([GODEL, "fmt", "--check", units_gl, trap_gl])
    run([GODEL, "lint", "--strict", units_gl, trap_gl])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", units_gl])
    print("[F10] prove test_f10_units.gl: PASS")

    # 1. Verify 0 hardware `sdiv` in signed constant div/rem functions
    for fn_name in ("f10_sdiv_i64_pos", "f10_sdiv_i64_neg", "f10_sdiv_i32_all", "f10_sdiv_i64_min", "f10_sdiv_i32_min", "f10_floor_i64"):
        asm = run([GODEL, "asm", units_gl, "--fn", fn_name]).stdout
        body = "\n".join(l for l in asm.splitlines() if not l.startswith("fn "))
        if "sdiv" in body:
            print(f"[F10] FAIL: unexpected `sdiv` in `{fn_name}`:\n{asm}")
            return 1
        print(f"[F10] asm {fn_name}: 0 sdiv (PASS)")

    # 2. Verify modular ring stepping has 0 udiv and 0 umulh
    for fn_name in ("f10_ring_step_const", "f10_ring_step_one_const"):
        asm = run([GODEL, "asm", units_gl, "--fn", fn_name]).stdout
        body = "\n".join(l for l in asm.splitlines() if not l.startswith("fn "))
        for bad in ("udiv", "umulh"):
            if bad in body:
                print(f"[F10] FAIL: unexpected `{bad}` in `{fn_name}`:\n{asm}")
                return 1
        print(f"[F10] asm {fn_name}: 0 udiv, 0 umulh (PASS)")

    # 3. Verify IVSR removes multiply from loop body in f10_ivsr_const_stride & f10_ivsr_2d_sum
    asm_cs = run([GODEL, "asm", units_gl, "--fn", "f10_ivsr_const_stride"]).stdout
    body_cs = "\n".join(l for l in asm_cs.splitlines() if not l.startswith("fn "))
    if "  mul " in body_cs or "\tmul\t" in body_cs:
        print(f"[F10] FAIL: unexpected `mul` in `f10_ivsr_const_stride`:\n{asm_cs}")
        return 1
    print("[F10] asm f10_ivsr_const_stride: 0 mul (PASS)")

    asm_2d = run([GODEL, "asm", units_gl, "--fn", "f10_ivsr_2d_sum"]).stdout
    body_2d = "\n".join(l for l in asm_2d.splitlines() if not l.startswith("fn "))
    mul_2d = sum(1 for l in body_2d.splitlines() if "  mul " in l or "\tmul\t" in l)
    if mul_2d != 1:
        print(f"[F10] FAIL: expected exactly 1 preheader `mul` (0 in loop) in `f10_ivsr_2d_sum` (got {mul_2d}):\n{asm_2d}")
        return 1
    print("[F10] asm f10_ivsr_2d_sum: 1 preheader mul, 0 in loop (PASS)")

    # 4. Verify runtime fastmod loops emit at most 1 preheader udiv (not in loop) and use umulh
    for fn_name in ("f10_loop_fastmod_u32", "f10_loop_fastmod_u64"):
        asm = run([GODEL, "asm", units_gl, "--fn", fn_name]).stdout
        body = "\n".join(l for l in asm.splitlines() if not l.startswith("fn "))
        udiv_cnt = body.count("udiv")
        if udiv_cnt != 1 or "umulh" not in body:
            print(f"[F10] FAIL: expected 1 preheader udiv + umulh in `{fn_name}` (got udiv={udiv_cnt}):\n{asm}")
            return 1
        print(f"[F10] asm {fn_name}: 1 preheader udiv + umulh fastmod (PASS)")

    with tempfile.TemporaryDirectory(prefix="f10_tests_") as td:
        u_bin = os.path.join(td, "test_f10_units")
        u_bin_u = os.path.join(td, "test_f10_units_u")
        trap_bin = os.path.join(td, "test_f10_trap_safety")

        run([GODEL, "build", "--no-cache", units_gl, "-o", u_bin])
        out = run([u_bin]).stdout.strip()
        if out != "PASS f10_units":
            print(f"[F10] FAIL checked units: {out}")
            return 1
        print("[F10] checked test_f10_units: PASS")

        run([GODEL, "build", "--no-cache", "--unchecked", units_gl, "-o", u_bin_u])
        out_u = run([u_bin_u]).stdout.strip()
        if out_u != "PASS f10_units":
            print(f"[F10] FAIL unchecked units: {out_u}")
            return 1
        print("[F10] unchecked test_f10_units: PASS")

        run([GODEL, "build", "--no-cache", trap_gl, "-o", trap_bin])
        res = run([trap_bin], check=False)
        if res.returncode == 0 or "overflow" not in res.stderr:
            print(f"[F10] FAIL trap_safety: rc={res.returncode} stderr={res.stderr}")
            return 1
        print("[F10] trap_safety checked mul overflow preserved: PASS")

    print("[F10] ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
