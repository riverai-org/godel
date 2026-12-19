#!/usr/bin/env python3
"""End-to-end verification runner for Task V2.2 (`godelc/verify/anf_cert.gl`, Theorem T3).

Gates enforced:
  1. `godel fmt --check` on `godelc/verify/anf_cert.gl` and `tests/verif_anf_cert/test_anf_cert.gl`
  2. `godel lint --strict` on `godelc/verify/anf_cert.gl` and `tests/verif_anf_cert/test_anf_cert.gl`
  3. `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 godelc/verify/anf_cert.gl`
     -> 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 axioms)
  4. Native build + execution of `tests/verif_anf_cert/test_anf_cert.gl`:
     - Non-vacuity completeness on real elaborated `godelc` `AnfProgram`s (pre-pass & post-pass),
       including multi-module `std` + `godelc.verify.enc_verified` and `linear struct` samples
     - 100% rejection of synthetic buggy `AnfProgram`s across all 4 certificate pillars
"""
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
CERT_GL = "godelc/verify/anf_cert.gl"
TEST_GL = "tests/verif_anf_cert/test_anf_cert.gl"


def run_cmd(cmd, label):
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = (time.monotonic() - t0) * 1000.0
    if r.returncode != 0:
        sys.stderr.write(f"FAIL [{label}] exit={r.returncode} ({dt:.0f} ms)\n")
        if r.stdout:
            sys.stderr.write("--- stdout ---\n" + r.stdout + "\n")
        if r.stderr:
            sys.stderr.write("--- stderr ---\n" + r.stderr + "\n")
        sys.exit(1)
    print(f"PASS [{label}] ({dt:.0f} ms)")
    return r


def main():
    print(f"=== Task V2.2 Verification Suite: godelc/verify/anf_cert.gl ({GODEL}) ===")

    # 1. Zero-diff formatting check
    run_cmd([GODEL, "fmt", "--check", CERT_GL, TEST_GL], "fmt --check")

    # 2. Zero-warning strict precedence lint
    r_lint = run_cmd([GODEL, "lint", "--strict", CERT_GL, TEST_GL], "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"

    # 3. 100% PROVED+GKERNEL with strict slow-VC gate (0 open, 0 refuted, 0 slow, 0 axioms)
    r_prove = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            CERT_GL,
        ],
        "prove --no-cache --strict-slow",
    )
    m = re.search(r"\[ok\] godelc/verify/anf_cert\.gl\s+(\d+) verified", r_prove.stdout)
    assert m is not None, f"missing [ok] summary line:\n{r_prove.stdout}"
    proved_n = total_n = int(m.group(1))
    assert total_n >= 1500, f"unexpected VC count: {proved_n}/{total_n}"
    assert "[fail]" not in r_prove.stderr
    assert "prove-slow" not in r_prove.stderr
    with open(os.path.join(ROOT, CERT_GL), "r", encoding="utf-8") as f:
        src = f.read()
    assert re.search(r"^\s*axiom\s+", src, re.MULTILINE) is None, "axiom found in godelc/verify/anf_cert.gl"
    print(f"  -> {proved_n}/{total_n} VCs 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 axioms)")

    # 4. Build and run non-vacuity + negative soundness suite in a temporary directory
    with tempfile.TemporaryDirectory(prefix="godel-anf-cert-") as td:
        bin_path = os.path.join(td, "test_anf_cert")
        run_cmd(
            [
                GODEL,
                "build",
                "--no-cache",
                "--root",
                ROOT,
                "--path",
                ROOT,
                "-o",
                bin_path,
                TEST_GL,
            ],
            "build test_anf_cert.gl",
        )
        r_run = run_cmd([bin_path], "run test_anf_cert")
        for line in r_run.stdout.splitlines():
            print("  " + line)
        assert "ALL_ANF_CERT_TESTS_PASSED" in r_run.stdout
        pass_count = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS "))
        assert pass_count >= 30, f"expected >= 30 PASS cases, got {pass_count}"
        print(f"  -> {pass_count} runtime assertions passed (real elaborated + negative bug-catching)")

    print("=== ALL V2.2 GATES PASSED ===")


if __name__ == "__main__":
    main()
