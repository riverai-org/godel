#!/usr/bin/env python3
"""End-to-end verification runner for Task D1a (`godelc/verify/sim_anf_lin.gl`:
CompCert-Grade `Mem.inject` Operational Bisimulation Link 1 `ANF -> Lin`).

Gates enforced:
  1. `godel fmt --check` on `godelc/verify/sim_anf_lin.gl` and
     `tests/verif_mem_inject_anf/{fixture_workload,test_sim_anf_lin}.gl`
  2. `godel lint --strict` on the same 3 files -> 0 precedence warnings
  3. `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`
     with `--export-cic` on `godelc/verify/sim_anf_lin.gl`
     -> 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 axioms/assume/sorry/extern_c)
  4. Dual external CIC kernel check on the exported `.ndjson`:
     - External Rust `godel-kernel` (`0 rejected, 0 hit a limit, 0 not supported`, `axioms: none`)
     - Standalone sealed `k1check --sealed` (`declined 0 invalid 0 internal 0 native 0`)
  5. Native build + execution of `tests/verif_mem_inject_anf/test_sim_anf_lin.gl`:
     - Static certification (`certify_anf_lin_inject`) of real `build.anf_to_linir` functions
       with heap `Box`, scope-exit `SDrop`, structs, ADTs, branches, loops, calls, and I/O
     - Step-by-step `SemAnf == SemLin` trace & return-value bisimulation + `AnfLinInject` checks
     - Deterministic rejection of planted premature-`SDrop` UAF, double-free, inverted-`TIf`,
       swapped-`TIf`-bodies, `CheckElim` `OpAdd->OpAddWrap` downgrade, dropped I/O, and loop bugs
"""
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
RUST_KERNEL = os.environ.get("RUST_KERNEL", "/tmp/godel-scratch/target/release/godel-kernel")
K1CHECK = os.environ.get("GKERNEL_BIN", "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check")

SIM_GL = "godelc/verify/sim_anf_lin.gl"
FIXTURE_GL = "tests/verif_mem_inject_anf/fixture_workload.gl"
TEST_GL = "tests/verif_mem_inject_anf/test_sim_anf_lin.gl"


def run_cmd(cmd, label, env=None):
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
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
    print(f"=== Task D1a Verification Suite: godelc/verify/sim_anf_lin.gl ({GODEL}) ===")
    all_files = [SIM_GL, FIXTURE_GL, TEST_GL]

    # 1. Zero-diff formatting check
    run_cmd([GODEL, "fmt", "--check"] + all_files, "fmt --check")

    # 2. Zero-warning strict precedence lint
    r_lint = run_cmd([GODEL, "lint", "--strict"] + all_files, "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"

    # 3 & 4. 100% PROVED+GKERNEL + dual external CIC kernel verification
    with tempfile.TemporaryDirectory(prefix="godel-sim-anf-lin-") as td:
        ndjson_path = os.path.join(td, "sim_anf_lin.ndjson")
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
                "--export-cic",
                ndjson_path,
                SIM_GL,
            ],
            "prove --no-cache --strict-slow --export-cic",
        )
        m = re.search(
            r"\[ok\] godelc/verify/sim_anf_lin\.gl\s+(\d+) verified",
            r_prove.stdout,
        )
        assert m is not None, f"missing [ok] summary line:\n{r_prove.stdout}"
        proved_n = total_n = int(m.group(1))
        assert total_n >= 500, f"unexpected VC count: {proved_n}/{total_n}"
        assert "[fail]" not in r_prove.stderr
        assert "prove-slow" not in r_prove.stderr

        with open(os.path.join(ROOT, SIM_GL), "r", encoding="utf-8") as f:
            src = f.read()
        for bad in (r"^\s*axiom\s+", r"\bsorry\b", r"@\[extern_c\]", r"^\s*assume\b"):
            assert re.search(bad, src, re.MULTILINE) is None, f"forbidden construct {bad} in {SIM_GL}"
        print(
            f"  -> {proved_n}/{total_n} VCs 100% PROVED+GKERNEL "
            "(0 open, 0 refuted, 0 slow, 0 axioms)"
        )

        # Dual external CIC kernel check 1: Rust godel-kernel
        if os.path.isfile(RUST_KERNEL) and os.access(RUST_KERNEL, os.X_OK):
            r_rk = run_cmd([RUST_KERNEL, ndjson_path], "CIC audit: Rust godel-kernel")
            assert "0 rejected, 0 hit a limit, 0 not supported" in r_rk.stdout, r_rk.stdout
            assert re.search(r"^axioms: none$", r_rk.stdout, re.MULTILINE) is not None, r_rk.stdout
            for line in r_rk.stdout.splitlines():
                if line.startswith("declarations:") or line.startswith("axioms:"):
                    print("  [godel-kernel] " + line)
        else:
            sys.stderr.write(f"FAIL: Rust godel-kernel not found at {RUST_KERNEL}\n")
            sys.exit(1)

        # Dual external CIC kernel check 2: standalone sealed k1check
        if os.path.isfile(K1CHECK) and os.access(K1CHECK, os.X_OK):
            env = dict(os.environ)
            env["GKERNEL_BIN"] = K1CHECK
            r_k1 = run_cmd(
                ["sh", os.path.join(ROOT, "gkernel", "kernel", "run.sh"), "--sealed", ndjson_path],
                "CIC audit: standalone k1check --sealed",
                env=env,
            )
            assert "declined 0 invalid 0 internal 0 native 0" in r_k1.stdout, r_k1.stdout
            for line in r_k1.stdout.splitlines():
                if line.startswith("T accepted"):
                    print("  [k1check     ] " + line)
        else:
            sys.stderr.write(f"FAIL: k1check not found at {K1CHECK}\n")
            sys.exit(1)

        # 5. Native build & execute end-to-end simulation + adversarial suite
        bin_path = os.path.join(td, "test_sim_anf_lin")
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
            "build test_sim_anf_lin.gl",
        )
        r_run = run_cmd([bin_path], "run test_sim_anf_lin")
        for line in r_run.stdout.splitlines():
            print("  " + line)
        assert "ALL_MEM_INJECT_ANF_TESTS_PASSED" in r_run.stdout
        pass_count = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS "))
        assert pass_count >= 35, f"expected >= 35 PASS cases, got {pass_count}"
        print(
            f"  -> {pass_count} runtime assertions passed "
            "(real build.anf_to_linir certification + SemAnf==SemLin bisim + adversarial rejection)"
        )

    print("=== ALL D1a GATES PASSED ===")


if __name__ == "__main__":
    main()
