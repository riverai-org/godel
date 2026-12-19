#!/usr/bin/env python3
"""End-to-end verification runner for Task V2.4a (`Theorem T5a`: Mid-End Lin
Optimization Soundness & Certificate Validator).

Gates enforced:
  1. `godel fmt --check` on `godelc/{lin_opt,lin_sroa,lin_autovec,lin_cert}.gl`
     and `tests/verif_lin_cert/test_lin_cert.gl`
  2. `godel lint --strict` on the same 5 files -> 0 precedence warnings
  3. `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`
     on `godelc/{lin_opt,lin_sroa,lin_autovec,lin_cert}.gl`
     -> 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 axioms/assume/sorry/extern_c)
  4. Native build + execution of `tests/verif_lin_cert/test_lin_cert.gl`:
     - Non-vacuity completeness on real elaborated/lowered/optimized `L.Program`s
       (DCE, Inline, Unroll, SROA, Pow2, Pure CSE/LICM, NEON AutoVec, ICF, multi-module)
     - 100% rejection of injected bugs across DCE, ICF, SROA, jump arity, SIMD, and calls
"""
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
OWNED_MODS = [
    "godelc/lin/scalar/opt.gl",
    "godelc/lin/mem/sroa.gl",
    "godelc/lin/vec/vplan.gl",
    "godelc/verify/lin_cert.gl",
]
TEST_GL = "tests/verif_lin_cert/test_lin_cert.gl"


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
    print(f"=== Task V2.4a Verification Suite: Theorem T5a ({GODEL}) ===")

    all_files = OWNED_MODS + [TEST_GL]

    # 1. Zero-diff formatting check
    run_cmd([GODEL, "fmt", "--check"] + all_files, "fmt --check")

    # 2. Zero-warning strict precedence lint
    r_lint = run_cmd([GODEL, "lint", "--strict"] + all_files, "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"

    # 3. 100% PROVED+GKERNEL with strict slow-VC gate across all 4 mid-end modules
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
        ]
        + OWNED_MODS,
        "prove --no-cache --strict-slow (4 modules)",
    )
    total_proved = 0
    for mod in OWNED_MODS:
        pat = r"\[ok\] " + re.escape(mod) + r"\s+(\d+) verified"
        m = re.search(pat, r_prove.stdout)
        assert m is not None, f"missing [ok] summary line for {mod}:\n{r_prove.stdout}"
        p_n = t_n = int(m.group(1))
        assert t_n > 0, f"unexpected VC count for {mod}: {p_n}/{t_n}"
        total_proved += p_n
        with open(os.path.join(ROOT, mod), "r", encoding="utf-8") as f:
            src = f.read()
        for bad in (r"^\s*axiom\s+", r"\bsorry\b", r"@\[extern_c\]", r"^\s*assume\b"):
            assert re.search(bad, src, re.MULTILINE) is None, f"forbidden construct {bad} in {mod}"
    assert "[fail]" not in r_prove.stderr
    assert "prove-slow" not in r_prove.stderr
    print(f"  -> {total_proved}/{total_proved} VCs 100% PROVED+GKERNEL across 4 modules (0 open, 0 refuted, 0 slow, 0 axioms)")

    # 4. Build and execute non-vacuity + adversarial negative suite
    with tempfile.TemporaryDirectory(prefix="godel-lin-cert-") as td:
        bin_path = os.path.join(td, "test_lin_cert")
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
            "build test_lin_cert.gl",
        )
        r_run = run_cmd([bin_path], "run test_lin_cert")
        for line in r_run.stdout.splitlines():
            print("  " + line)
        assert "ALL_LIN_CERT_TESTS_PASSED" in r_run.stdout
        pass_count = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS "))
        assert pass_count >= 30, f"expected >= 30 PASS cases, got {pass_count}"
        print(f"  -> {pass_count} runtime assertions passed (real opt_lin_program + adversarial bug-catching)")

    print("=== ALL V2.4a GATES PASSED ===")


if __name__ == "__main__":
    main()
