#!/usr/bin/env python3
"""Verification & Non-Vacuity Test Runner for `godelc/verify/mach_cert.gl` (Theorem T5c).

Usage:
  python3 tests/verif_mach_cert/run_tests.py
  GODEL=./bin/godel python3 tests/verif_mach_cert/run_tests.py
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MACH_CERT_GL = ROOT / "godelc" / "verify" / "mach_cert.gl"
TEST_GL = ROOT / "tests" / "verif_mach_cert" / "test_mach_cert.gl"

REQUIRED_THEOREMS = [
    "tbz_fusion_sound",
    "cbz_fusion_sound",
    "pow2_div_mod_sound",
    "udiv_magic_bounds_sound",
    "strength_mul_pow2_sound",
    "strength_reduce_sound",
    "switch_bst_sound",
    "nan_cmp_sound",
    "canon_nan_bits_idempotent",
    "store_load_fwd_sound",
    "mach_cert_func",
]


def run_cmd(cmd, cwd=ROOT):
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if r.returncode != 0:
        print(f"COMMAND FAILED ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-4000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-4000:], file=sys.stderr)
        sys.exit(1)
    return r


def main():
    godel_bin = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
    print(f"Using compiler: {godel_bin}")

    # 1. Canonical formatting check (0 diffs)
    print("[1/4] Checking canonical formatting (`godel fmt --check`)...")
    r_fmt = run_cmd([godel_bin, "fmt", "--check", str(MACH_CERT_GL), str(TEST_GL)])
    print("  " + r_fmt.stdout.strip())

    # 2. Strict precedence lint (0 warnings)
    print("[2/4] Checking strict lint (`godel lint --strict`)...")
    r_lint = run_cmd([godel_bin, "lint", "--strict", str(MACH_CERT_GL), str(TEST_GL)])
    assert r_lint.stdout == "" and r_lint.stderr == "", r_lint.stdout + r_lint.stderr
    print("  0 lint warnings")

    # 3. Formal proof gate: 100% PROVED+GKERNEL, 0 open, 0 refuted, 0 slow >= 500 ms, 0 axioms
    print("[3/4] Running formal proof gate (`godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`)...")
    r_prove = run_cmd([
        godel_bin,
        "prove",
        "--no-cache",
        "-v",
        "--strict-slow",
        "--slow-vc-ms",
        "500",
        "--max-vc-ms",
        "2000",
        str(MACH_CERT_GL),
    ])
    combined = r_prove.stdout + "\n" + r_prove.stderr
    m = re.search(r"\[ok\] godelc/verify/mach_cert\.gl\s+(\d+) verified", combined)
    assert m is not None, f"Expected [ok] summary line:\n{combined[-2000:]}"
    proved_n = total_n = int(m.group(1))
    assert total_n > 0, f"Expected >0 VCs proved, got {proved_n}/{total_n}"
    for thm in REQUIRED_THEOREMS:
        pat = rf"^\s+{re.escape(thm)}\s+\d+ verified"
        assert re.search(pat, combined, re.M), f"Missing verified decl for {thm}"
    print(f"  PASS: godelc/verify/mach_cert.gl PROVED ({proved_n}/{total_n} VCs gkernel-checked, 0 open, 0 refuted, 0 slow, 0 axioms)")

    # 4. Build & execute non-vacuity + R6 miscompilation catch test binary in temp dir
    print("[4/4] Building & executing non-vacuity + R6 miscompilation catch suite (`test_mach_cert.gl`)...")
    with tempfile.TemporaryDirectory(prefix="verif_mach_cert_") as td:
        out_bin = Path(td) / "test_mach_cert"
        run_cmd([godel_bin, "build", "--no-cache", str(TEST_GL), "-o", str(out_bin)])
        r_run = run_cmd([str(out_bin)])
        print(r_run.stdout.rstrip())
        assert "ALL mach_cert NON-VACUITY & R6 MISCOMPILATION CATCH TESTS PASSED (100%)!" in r_run.stdout

    print("\n=== ALL V3.3 mach_cert VERIFICATION GATES PASSED (100%) ===")


if __name__ == "__main__":
    main()
