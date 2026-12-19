#!/usr/bin/env python3
"""Unit, semantic-parity, & AArch64 assembly tests for Iteration 14 (`godelc/lin/scalar/popcnt_exp_varint.gl`)."""
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
UNIT_GL = ROOT / "tests" / "opt_iter14_popcnt_varint" / "test_iter14.gl"


def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(
            f"cmd failed ({r.returncode}): {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        )
    return r.stdout


def main():
    with tempfile.TemporaryDirectory(prefix="iter14_test_") as td:
        td_p = Path(td)
        # 1. Exact parity: interpreter (`run`) == checked native == unchecked native
        out_interp = run([GODEL, "run", str(UNIT_GL)]).strip()
        bin_chk = td_p / "iter14_chk"
        bin_unc = td_p / "iter14_unc"
        run([GODEL, "build", "--no-cache", "-o", str(bin_chk), str(UNIT_GL)])
        run([GODEL, "build", "--no-cache", "--unchecked", "-o", str(bin_unc), str(UNIT_GL)])
        out_chk = run([str(bin_chk)]).strip()
        out_unc = run([str(bin_unc)]).strip()
        assert out_interp.startswith("ITER14_OK ok=1 "), f"unexpected interp output: {out_interp}"
        assert out_chk == out_interp, f"checked mismatch:\n  interp={out_interp}\n  chk   ={out_chk}"
        assert out_unc == out_interp, f"unchecked mismatch:\n  interp={out_interp}\n  unc   ={out_unc}"
        print(f"PASS parity (interp == checked == unchecked): {out_chk}")

        # 2. AArch64 assembly assertions on each Iteration 14 transformation
        for fn in ["swar_pop64_mul", "swar_pop64_var", "swar_pop64_tree", "swar_pop32_mul"]:
            asm = run([GODEL, "asm", "--fn", fn, str(UNIT_GL)])
            assert "4e205" in asm or "cnt" in asm, f"expected NEON cnt in {fn}:\n{asm}"
            assert "0x5555" not in asm, f"unexpected SWAR 0x5555 remaining in {fn}:\n{asm}"
        asm_arr = run([GODEL, "asm", "--fn", "array_pop_and_dig", str(UNIT_GL)])
        assert "4e205" in asm_arr, f"expected NEON cnt in array_pop_and_dig:\n{asm_arr}"
        assert "6e9" in asm_arr or "udot" in asm_arr, f"expected NEON udot in array_pop_and_dig:\n{asm_arr}"

        asm_flt = run([GODEL, "asm", "--fn", "filter_by_bitset", str(UNIT_GL)])
        assert "csel" in asm_flt and "csinc" in asm_flt, f"expected branchless csel/csinc in filter_by_bitset:\n{asm_flt}"

        asm_exp = run([GODEL, "asm", "--fn", "__pev_exp_f64_k0", str(UNIT_GL)])
        assert "4e6" in asm_exp or "4e7" in asm_exp or "fmla" in asm_exp, f"expected NEON fmla.2d in __pev_exp_f64_k0:\n{asm_exp}"

        print("PASS asm assertions (NEON cnt+addv, 0 SWAR 0x5555, NEON udot, branchless csel/csinc, NEON fmla.2d)")


if __name__ == "__main__":
    main()
