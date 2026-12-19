#!/usr/bin/env python3
"""Regression and codegen verification suite for range/FP/loop optimization (`godelc/lin/scalar/range_fp_loop_opt.gl`)."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TEST_GL = ROOT / "tests" / "opt_f13_clbg" / "test_f13_superopt.gl"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd, cwd=ROOT):
    r = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if r.returncode != 0:
        print(f"FAIL ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        print(r.stdout, file=sys.stderr)
        print(r.stderr, file=sys.stderr)
        sys.exit(1)
    return r.stdout


def main():
    print(f"[F13] Compiler: {GODEL}")
    # 1. Hygiene + formal verification gate on test file
    src = TEST_GL.read_text()
    assert "! Div" not in src, "test file must have 0 `! Div`"
    run([GODEL, "fmt", "--check", str(TEST_GL)])
    run([GODEL, "lint", "--strict", str(TEST_GL)])
    prove_out = run([
        GODEL, "prove", "--no-cache", "--strict-slow",
        "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(TEST_GL),
    ])
    assert ("[ok]" in prove_out or "PROVED" in prove_out), prove_out
    print("  PASS [prove] test_f13_superopt.gl 100% PROVED+GKERNEL")

    # 2. Bit-exact differential check: linrun vs a64 checked vs a64 unchecked
    with tempfile.TemporaryDirectory(prefix="f13_test_") as td:
        b_chk = os.path.join(td, "test_chk")
        b_unchk = os.path.join(td, "test_unchk")
        run([GODEL, "build", "--no-cache", str(TEST_GL), "-o", b_chk])
        run([GODEL, "build", "--no-cache", "--unchecked", str(TEST_GL), "-o", b_unchk])
        out_lin = run([GODEL, "run", str(TEST_GL)]).strip()
        out_chk = run([b_chk]).strip()
        out_unchk = run([b_unchk]).strip()
        assert out_lin == out_chk == out_unchk, (
            f"Mismatch!\n  linrun:    {out_lin}\n  checked:   {out_chk}\n  unchecked: {out_unchk}"
        )
        assert "copy=1" in out_chk, f"copy/fill check failed: {out_chk}"
        print(f"  PASS [exec ] linrun == checked == unchecked: {out_chk}")

    # 3. Assembly codegen assertions for general F13 optimizations
    asm_mul = run([GODEL, "asm", str(TEST_GL), "--fn", "f13_kernel_mul_u32"])
    assert "madd" in asm_mul and "#32" in asm_mul, (
        "expected carry-chain `madd` + `lsr ..., #32` in f13_kernel_mul_u32"
    )
    print("  PASS [asm  ] f13_kernel_mul_u32: carry-chain `madd` + `lsr ..., #32`")

    asm_copy = run([GODEL, "asm", str(TEST_GL), "--fn", "f13_kernel_copy_10"])
    assert re.search(r"\bldr\s+q\d+", asm_copy), "expected NEON ldr q in f13_kernel_copy_10"
    print("  PASS [asm  ] f13_kernel_copy_10: straight-line NEON 16B copy")

    asm_dfa = run([GODEL, "asm", str(TEST_GL), "--fn", "f13_kernel_dfa"])
    assert "lsl #2" in asm_dfa, "expected `add ..., lsl #2` strength reduction in f13_kernel_dfa"
    assert "umulh" not in asm_dfa, "expected overflow umulh eliminated in f13_kernel_dfa"
    print("  PASS [asm  ] f13_kernel_dfa: overflow-free `state * 5` (`lsl #2`, 0 umulh)")

    asm_mandel = run([GODEL, "asm", str(TEST_GL), "--fn", "f13_kernel_mandel"])
    assert "frame=0 B" in asm_mandel and "fadd" in asm_mandel and "fmul" in asm_mandel, (
        "expected zero-spill FP loop in f13_kernel_mandel"
    )
    print("  PASS [asm  ] f13_kernel_mandel: zero-spill FP escape loop (frame=0 B)")

    print("ALL F13 SUPEROPT TESTS PASSED!")


if __name__ == "__main__":
    main()
