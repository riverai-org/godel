#!/usr/bin/env python3
"""Verification harness for Iteration 09 (lin_autovec.gl affine, non-zero start, f32x4, fabs/max, gemm4x4).

Checks:
  1. Zero `! Div`, canonical formatting, and strict lint on `test_iter09.gl`.
  2. 100% formal verification (`PROVED+GKERNEL`) on `test_iter09.gl` (`--strict-slow --slow-vc-ms 500`).
  3. 5-engine differential equivalence (`linrun`, `a64_chk`, `a64_unchk`, `x86_64`, `wasm32`) on `test_iter09.gl`.
  4. NEON AArch64 disassembly check confirming `v.4s` (`fmla`/`fmul`/`fadd`/`umax`), `v.2d` (`fmla`), and `ldr/str q` emission.
  5. Checked-mode out-of-bounds trap preservation on an affine-indexed loop with short output slice.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

OOB_SRC = """module test_iter09_oob
import std.io
import std.slice
import std.vec

fn affine_oob_write(a: Slice<f32>, mut out: Slice<f32>, base: usize, lo: usize, hi: usize) {
  for i in lo..hi {
    out[base + i] = a[base + i] * 2.0 + 1.0
  }
}

fn main() ! {IO, Alloc} {
  var a: Vec<f32> = Vec.filled(64, 1.0)
  var out: Vec<f32> = Vec.filled(20, 0.0)
  affine_oob_write(a[..], &out[..], 8, 2, 20)
  print_str("UNEXPECTED_NO_TRAP\\n")
}
"""


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    if check and p.returncode != 0:
        sys.stderr.write(f"FAIL: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}\n")
        sys.exit(p.returncode)
    return p


def main() -> int:
    units = HERE / "test_iter09.gl"

    print(f"=== Iter09 AutoVec Unit, ASM & Soundness Suite (GODEL={GODEL}) ===")
    src_txt = units.read_text()
    if "! Div" in src_txt:
        sys.stderr.write("FAIL: test_iter09.gl contains `! Div`\n")
        return 1
    run([GODEL, "fmt", "--check", str(units)])
    run([GODEL, "lint", "--strict", str(units)])
    print("  PASS [fmt+lint+0-div]")

    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(units)])
    print("  PASS [prove] test_iter09.gl 100% PROVED+GKERNEL")

    sys.path.insert(0, str(ROOT / "tests" / "diff_fuzz"))
    import run_diff_fuzz as rdf

    _, ok, msg = rdf.test_one_program("test_iter09", units, str(pathlib.Path(GODEL).resolve()), rdf.ALL_ENGINES, 45.0)
    print(f"  {msg}")
    if not ok:
        return 1

    with tempfile.TemporaryDirectory(prefix="iter09_asm_") as td:
        bin_u = pathlib.Path(td) / "test_iter09_bin"
        run([GODEL, "build", "--no-cache", str(units), "-o", str(bin_u)])
        dis = run(["objdump", "-d", str(bin_u)]).stdout
        n_4s = len(re.findall(r"\bf(?:add|sub|mul|div|sqrt|neg|ml[as])\s+v\d+\.4s\b", dis))
        n_2d = len(re.findall(r"\bf(?:add|sub|mul|div|sqrt|neg|ml[as])\s+v\d+\.2d\b", dis))
        n_umax = len(re.findall(r"\bumax\s+v\d+\.4s\b", dis))
        n_mla = len(re.findall(r"\b(?:mla|mul)\s+v\d+\.4s\b", dis))
        n_q = len(re.findall(r"\b(?:ldr|str)\s+q\d+", dis))
        print(f"  ASM [test_iter09] v.4s_fp={n_4s} v.2d_fp={n_2d} umax.4s={n_umax} int_mul/mla.4s={n_mla} q_ldst={n_q}")
        if n_4s < 4 or n_2d < 4 or n_umax < 1 or n_mla < 2 or n_q < 10:
            sys.stderr.write("FAIL [asm]: expected NEON v.4s, v.2d, umax.4s, int mul/mla.4s, and q_ldst\n")
            return 1
        print("  PASS [asm] NEON f32x4 + f64x2 + umax.4s + gemm4x4 verified")

        oob_gl = pathlib.Path(td) / "test_iter09_oob.gl"
        oob_bin = pathlib.Path(td) / "oob_bin"
        oob_gl.write_text(OOB_SRC)
        run([GODEL, "build", "--no-cache", str(oob_gl), "-o", str(oob_bin)])
        p = subprocess.run([str(oob_bin)], text=True, capture_output=True)
        if p.returncode == 0 or "UNEXPECTED_NO_TRAP" in p.stdout:
            sys.stderr.write(f"FAIL [oob_trap]: expected non-zero trap, got rc={p.returncode} out={p.stdout!r}\n")
            return 1
        print(f"  PASS [oob_trap] trapped cleanly in checked mode (rc={p.returncode})")

    print("=== ALL ITER09 UNIT, ASM & SOUNDNESS CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
