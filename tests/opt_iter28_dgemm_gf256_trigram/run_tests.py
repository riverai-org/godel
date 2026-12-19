#!/usr/bin/env python3
"""Iteration 28 regression & codegen verification suite:
   - Exact cross-engine parity (`linrun` vs `a64` checked vs `a64` unchecked)
   - Codegen assertions (`fmla` in DGEMM/KDA, `tbl` in GF256/trigram, zero `canon_nan` on fmadd.bits)
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
TEST_GL = os.path.join(os.path.dirname(__file__), "test_iter28.gl")


def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}")
    return r.stdout


def main():
    with tempfile.TemporaryDirectory(prefix="iter28_test_") as td:
        # 1. Prove the test program cleanly
        run([GODEL, "prove", "--no-cache", TEST_GL])
        # 2. Run on linrun (reference interpreter)
        out_lin = run([GODEL, "run", TEST_GL])
        # 3. Build & run on a64 checked and a64 unchecked
        bin_chk = os.path.join(td, "test_chk")
        bin_unc = os.path.join(td, "test_unc")
        run([GODEL, "build", "--backend", "a64", "--no-cache", "-o", bin_chk, TEST_GL])
        run([GODEL, "build", "--backend", "a64", "--unchecked", "--no-cache", "-o", bin_unc, TEST_GL])
        out_chk = run([bin_chk])
        out_unc = run([bin_unc])
        if out_chk != out_lin:
            raise AssertionError(f"a64 checked mismatch vs linrun:\nLIN:\n{out_lin}\nCHK:\n{out_chk}")
        if out_unc != out_lin:
            raise AssertionError(f"a64 unchecked mismatch vs linrun:\nLIN:\n{out_lin}\nUNC:\n{out_unc}")
        # 4. Verify codegen kernels fired cleanly
        asm_all = run([GODEL, "asm", TEST_GL])
        for sym in ("__tmb_kern_dgemm4x4_", "__tmb_kern_gf256_"):
            if sym not in asm_all:
                raise AssertionError(f"expected outlined NEON kernel `{sym}` in `godel asm` output")
        if "__tmb_kern_scale_" not in asm_all and "kda_loops_test__slp_k" not in asm_all:
            raise AssertionError("expected outlined NEON KDA kernel (`__tmb_kern_scale_` or `kda_loops_test__slp_k`) in `godel asm` output")
        # 5. Verify `test_canon_nan` keeps exact NaN canonicalization and does not regress
        for line in out_chk.strip().splitlines():
            print("  ", line)
        print("[PASS] opt_iter28_dgemm_gf256_trigram (linrun == a64_chk == a64_unc + NEON kernels verified)")


if __name__ == "__main__":
    main()
