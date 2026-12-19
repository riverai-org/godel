#!/usr/bin/env python3
"""Unit, proof, parity, and AArch64 assembly tests for Iteration 15
(`godelc/lin/scalar/intfmt_rev_tbl.gl`)."""
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
UNIT_GL = ROOT / "tests" / "opt_iter15_intfmt_rev" / "test_iter15.gl"


def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(
            f"cmd failed ({r.returncode}): {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        )
    return r.stdout


def fn_asm_slice(asm: str, fn_name: str) -> str:
    m = re.search(rf"^fn {re.escape(fn_name)}:.*?(?=^fn |\Z)", asm, re.M | re.S)
    if m:
        return m.group(0)
    m2 = re.search(rf"^{re.escape(fn_name)}:.*?(?=^[A-Za-z0-9_$.]+:|\Z)", asm, re.M | re.S)
    return m2.group(0) if m2 else ""


def main():
    # 1. Hygiene & 100% formal verification gate on test_iter15.gl
    src = UNIT_GL.read_text()
    assert "! Div" not in src and "Div" not in src.split("main()")[0], "unexpected ! Div in test_iter15.gl"
    run([GODEL, "fmt", "--check", str(UNIT_GL)])
    run([GODEL, "lint", "--strict", str(UNIT_GL)])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(UNIT_GL)])
    print("PASS hygiene + 100% PROVED (0 slow VCs) on test_iter15.gl")

    with tempfile.TemporaryDirectory(prefix="iter15_test_") as td:
        td_p = Path(td)
        # 2. Bit-exact parity: interpreter == checked native == unchecked native
        out_interp = run([GODEL, "run", str(UNIT_GL)]).strip()
        bin_chk = td_p / "iter15_chk"
        bin_unc = td_p / "iter15_unc"
        run([GODEL, "build", "--no-cache", "-o", str(bin_chk), str(UNIT_GL)])
        run([GODEL, "build", "--no-cache", "--unchecked", "-o", str(bin_unc), str(UNIT_GL)])
        out_chk = run([str(bin_chk)]).strip()
        out_unc = run([str(bin_unc)]).strip()
        assert out_interp.startswith("ITER15_OK "), f"unexpected interp output: {out_interp}"
        assert out_chk == out_interp, f"checked mismatch:\n  interp={out_interp}\n  chk   ={out_chk}"
        assert out_unc == out_interp, f"unchecked mismatch:\n  interp={out_interp}\n  unc   ={out_unc}"
        print(f"PASS parity (interp == checked == unchecked): {out_chk}")

        # 3. Verify key AArch64 assembly idioms via `godel asm` (real optimized pipeline!)
        dis = run([GODEL, "asm", str(UNIT_GL)])

        # 3a. Base-100 2-digit LUT: `write_u32_dec_bounded` uses `ldrh` from 00..99 LUT and magic / 100 (0x51eb851f)!
        w32 = fn_asm_slice(dis, "write_u32_dec_bounded")
        assert "ldrh" in w32, f"expected base-100 LUT ldrh in write_u32_dec_bounded:\n{w32[:800]}"
        assert "851f" in w32 or "51eb" in w32, f"expected /100 magic multiply in write_u32_dec_bounded:\n{w32[:800]}"

        # 3b. Consecutive constant-byte multi-store merging in `write_html_byte` (or inlined into `main_2`):
        whtml = fn_asm_slice(dis, "write_html_byte") or fn_asm_slice(dis, "main_2")
        assert "str     w" in whtml or "strh    w" in whtml, (
            f"expected merged multi-byte str/strh in write_html_byte:\n{whtml[:800]}"
        )

        # 3c. NEON `tbl` (`0x4e..0...` / `tbl`) 16-byte reversal in `reverse_u8_inc` and `revcomp_buf`:
        rev_u8 = fn_asm_slice(dis, "reverse_u8_inc")
        assert "tbl" in rev_u8 or "0x4e100" in rev_u8, f"expected NEON tbl in reverse_u8_inc:\n{rev_u8[:800]}"

        revcomp = fn_asm_slice(dis, "revcomp_buf")
        assert "cmeq" in revcomp, f"expected NEON cmeq newline scan in revcomp_buf:\n{revcomp[:800]}"
        assert "umaxv" in revcomp, f"expected NEON umaxv any_nonzero in revcomp_buf:\n{revcomp[:800]}"
        assert "tbl" in revcomp or "0x4e100" in revcomp or "0x4e030" in revcomp, (
            f"expected NEON tbl in revcomp_buf:\n{revcomp[:800]}"
        )

        print("PASS asm assertions (base-100 ldrh + /100, multi-store str/strh, NEON tbl + cmeq + umaxv)")


if __name__ == "__main__":
    main()
