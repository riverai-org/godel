#!/usr/bin/env python3
"""Verification & soundness test harness for Task V3.2 (`godelc/verify/regalloc_cert.gl`).

Runs the complete verification gate:
  1. `godel fmt --check` on `godelc/verify/regalloc_cert.gl` and `tests/verif_regalloc_cert/test_regalloc_cert.gl`
  2. `godel lint --strict` on both files (0 warnings)
  3. Zero-axiom check + `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 godelc/verify/regalloc_cert.gl`
     (asserts 100% PROVED+GKERNEL, 0 open, 0 refuted, 0 slow, 0 axioms)
  4. Compiles and executes `tests/verif_regalloc_cert/test_regalloc_cert.gl` (non-vacuity completeness
     on real `regalloc.gl` & `x86_64.gl` outputs + 17/17 injected bug soundness rejection).
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
CERT_GL = ROOT / "godelc" / "verify" / "regalloc_cert.gl"
TEST_GL = ROOT / "tests" / "verif_regalloc_cert" / "test_regalloc_cert.gl"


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


def check_zero_axioms():
    src = CERT_GL.read_text(encoding="utf-8")
    for lineno, line in enumerate(src.splitlines(), 1):
        stripped = line.strip()
        if re.match(r"^(axiom|assume|admit)\b", stripped):
            print(
                f"ERROR: forbidden axiom/assume/admit at {CERT_GL}:{lineno}: {stripped}",
                file=sys.stderr,
            )
            sys.exit(1)


def main():
    print("[1/4] Checking formatting (`godel fmt --check`)...")
    run_cmd([GODEL, "fmt", "--check", str(CERT_GL), str(TEST_GL)])
    print("  PASS: 0 formatting diffs")

    print("[2/4] Checking strict lint (`godel lint --strict`)...")
    lint_res = run_cmd([GODEL, "lint", "--strict", str(CERT_GL), str(TEST_GL)])
    assert lint_res.stdout == "" and lint_res.stderr == "", f"Unexpected lint output:\n{lint_res.stdout}\n{lint_res.stderr}"
    print("  PASS: 0 lint warnings")

    print("[3/4] Formally proving `godelc/verify/regalloc_cert.gl` (100% PROVED+GKERNEL, 0 slow, 0 axioms)...")
    check_zero_axioms()
    prove_res = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            str(CERT_GL),
        ]
    )
    summary_lines = [ln for ln in prove_res.stdout.splitlines() if "regalloc_cert.gl:" in ln]
    assert summary_lines, f"Missing prover summary line:\n{prove_res.stdout[-1000:]}"
    summary = summary_lines[-1]
    assert "[ok]" in summary and "verified" in summary, f"Unexpected prover summary: {summary}"
    assert "[fail]" not in prove_res.stderr
    print(f"  PASS: {summary}")

    print("[4/4] Building & running non-vacuity + soundness rejection suite...")
    with tempfile.TemporaryDirectory(prefix="regalloc_cert_test_") as tmpdir:
        bin_path = Path(tmpdir) / "test_regalloc_cert"
        run_cmd([GODEL, "build", "--no-cache", str(TEST_GL), "-o", str(bin_path)])
        run_res = run_cmd([str(bin_path)])
        print(run_res.stdout, end="")
        assert "ALL V3.2 TESTS PASSED" in run_res.stdout, "Missing final PASS marker"

    print("\nALL V3.2 MANDATORY VERIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
