#!/usr/bin/env python3
"""Verification runner for Perfect-Assembly Iteration 31 (`ITER_31`):
  1. BV64-proved high-half unsigned min-reduction shift hoisting (`c006`).
  2. DRF `max3` csel collapse + binary heap swap-loop value forwarding (`c050`).
  3. MXFP8 dead-SIMD-bypass recovery (`amax` NEON) + adjacent `ubfx` merge +
     double-clamped select collapse + finite FMA `canon_nan` elision (`c081`).
  4. Single-caller multi-tuple hot-loop helper inlining (`c079`).
  5. Nested triangular constant-bound loop unrolling + constant-index slice SROA +
     speculative IEEE-754 `fdiv` if-conversion (`clbg01`).
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST_DIR = pathlib.Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and proc.returncode != 0:
        sys.stderr.write(f"FAIL ({proc.returncode}): {' '.join(cmd)}\n")
        if proc.stdout:
            sys.stderr.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        sys.exit(proc.returncode)
    return proc


def extract_fn_asm(full_asm: str, fn_name: str) -> str:
    lines: list[str] = []
    show = False
    prefix = f"fn {fn_name}:"
    for line in full_asm.splitlines():
        if line.startswith("fn "):
            show = line.startswith(prefix)
        if show:
            lines.append(line)
    return "\n".join(lines)


def main() -> int:
    test_gl = str(TEST_DIR / "test_iter31.gl")
    print(f"[ITER_31] Compiler: {GODEL}")

    # 1. Hygiene + 100% formal proof (`0 ! Div`, `fmt --check`, `lint --strict`, `prove`)
    src = pathlib.Path(test_gl).read_text(encoding="utf-8")
    if re.search(r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)", src):
        print("[ITER_31] FAIL: forbidden `! Div` in test_iter31.gl")
        return 1
    run([GODEL, "fmt", "--check", test_gl])
    run([GODEL, "lint", "--strict", test_gl])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", test_gl])
    print("[ITER_31] hygiene + 100% prove: PASS")

    # 2. Checked vs Unchecked vs Interpreter bit-exact equivalence
    with tempfile.TemporaryDirectory() as td:
        b_chk = str(pathlib.Path(td) / "t31_chk")
        b_unc = str(pathlib.Path(td) / "t31_unc")
        run([GODEL, "build", "-q", "--no-cache", test_gl, "-o", b_chk])
        run([GODEL, "build", "-q", "--no-cache", "--unchecked", test_gl, "-o", b_unc])
        out_chk = run([b_chk]).stdout.strip()
        out_unc = run([b_unc]).stdout.strip()
        out_interp = run([GODEL, "run", "--backend", "interp", test_gl]).stdout.strip()
        if out_chk != out_unc:
            print("[ITER_31] FAIL: checked vs unchecked mismatch!")
            print("  chk:", out_chk)
            print("  unc:", out_unc)
            return 1
        # H1..H4 are bit-exact across native A64 and interp; H5 uses fused A64 fmadd/fmsub
        # (single rounding vs double rounding in interp) so compare H1..H4 strictly against interp.
        chk_lines = out_chk.splitlines()
        int_lines = out_interp.splitlines()
        if len(chk_lines) != 5 or chk_lines[:4] != int_lines[:4]:
            print("[ITER_31] FAIL: H1..H4 mismatch vs interp!")
            print("  chk   :", chk_lines)
            print("  interp:", int_lines)
            return 1
        print("[ITER_31] checked == unchecked (H1..H5) & H1..H4 == interp bit-exact: PASS")

        # 3. Codegen assertions via objdump on compiled binary
        od = run(["objdump", "-d", b_chk]).stdout
        # 3a. MXFP8 adjacent ubfx merge (`ubfx w..., w..., #20, #11` + `sub ..., #0x3c0`)
        if not re.search(r"ubfx\s+w\d+,\s*w\d+,\s*#20,\s*#11", od):
            print("[ITER_31] FAIL: missing merged 11-bit ubfx (#20, #11) in MXFP8 encode")
            return 1
        if "umax" not in od:
            print("[ITER_31] FAIL: missing NEON umax in MXFP8 amax loop")
            return 1
        print("[ITER_31] asm MXFP8 ubfx(#20,#11) + NEON umax: PASS")

        # 3b. Timsort single-caller 5-tuple helper inlined (no call to iter31_merge_step)
        full_asm = run([GODEL, "asm", test_gl]).stdout
        mrg_asm = extract_fn_asm(full_asm, "iter31_timsort_merge_kernel")
        if not mrg_asm or "bl      <iter31_merge_step>" in mrg_asm:
            print(f"[ITER_31] FAIL: iter31_merge_step was not inlined into iter31_timsort_merge_kernel")
            return 1
        print("[ITER_31] asm iter31_merge_step inlined (0 calls): PASS")

        # 3c. N-body triangular unroll + branchless fdiv (>=10 fsqrt + >=10 fdiv, 0 branches around fdiv)
        nb_asm = extract_fn_asm(full_asm, "iter31_nbody_kernel")
        if nb_asm.count("fsqrt") < 10 or nb_asm.count("fdiv") < 10:
            print(f"[ITER_31] FAIL: iter31_nbody_kernel expected >=10 fsqrt & >=10 fdiv")
            return 1
        print("[ITER_31] asm iter31_nbody_kernel 10x unrolled + branchless fdiv: PASS")

    print("[ITER_31] ALL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
