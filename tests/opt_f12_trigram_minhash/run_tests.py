#!/usr/bin/env python3
"""Unit & regression tests for Task F12 (`godelc/lin/scalar/trigram_minhash_opt.gl`)."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
UNIT_GL = ROOT / "tests" / "opt_f12_trigram_minhash" / "test_f12_units.gl"


def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed ({r.returncode}): {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r.stdout


def main():
    with tempfile.TemporaryDirectory(prefix="f12_test_") as td:
        td_p = Path(td)
        # 1. Verify exact parity between interpreter (`run`), checked native, and unchecked native!
        out_interp = run([GODEL, "run", str(UNIT_GL)]).strip()
        bin_chk = td_p / "units_chk"
        bin_unchk = td_p / "units_unchk"
        run([GODEL, "build", "--no-cache", "-o", str(bin_chk), str(UNIT_GL)])
        run([GODEL, "build", "--no-cache", "--unchecked", "-o", str(bin_unchk), str(UNIT_GL)])
        out_chk = run([str(bin_chk)]).strip()
        out_unchk = run([str(bin_unchk)]).strip()
        assert out_interp.startswith("F12_OK "), f"unexpected interp output: {out_interp}"
        assert out_chk == out_interp, f"checked mismatch:\n  interp={out_interp}\n  chk   ={out_chk}"
        assert out_unchk == out_interp, f"unchecked mismatch:\n  interp={out_interp}\n  unchk ={out_unchk}"
        print(f"PASS parity (interp == checked == unchecked): {out_chk}")

        # 2. Verify key AArch64 assembly optimizations on test_f12_units.gl
        asm = run([GODEL, "asm", "--unchecked", str(UNIT_GL)])
        # IPCP pow2 modulo eliminated all udiv
        assert len(re.findall(r"\budiv\b", asm)) == 0, "expected 0 udiv after IPCP pow2 modulo!"
        # Narrow signed-load widening fused ldrsh w + sxtw -> ldrsh x
        assert len(re.findall(r"\bsxtw\b", asm)) == 0, "expected 0 sxtw after signed-load widening!"
        # Bit-test canonicalization emitted tbz/tbnz (.inst 0x36/0x37 or tbz/tbnz)
        has_tbz = bool(re.search(r"\btb[n]?z\b|\.inst\s+0x3[67]", asm))
        assert has_tbz, "expected tbz/tbnz bit-test fusion on bloom_probe4!"
        # quad_form_16 vectorized with NEON fmla + faddp (no extract stack spill)
        has_fmla = bool(re.search(r"fmla|\.inst\s+0x4e6|\.inst\s+0x4e7", asm))
        has_faddp = bool(re.search(r"faddp|\.inst\s+0x7e70d", asm))
        assert has_fmla and has_faddp, "expected NEON fmla + faddp on quad_form_16!"
        print("PASS asm assertions (0 udiv, 0 sxtw, tbz/tbnz, NEON fmla + faddp)")


if __name__ == "__main__":
    main()
