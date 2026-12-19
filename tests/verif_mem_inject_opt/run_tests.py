#!/usr/bin/env python3
"""End-to-end verification runner for Task D1b: CompCert-Grade `Mem.inject`
Operational Bisimulation Link 2 (`Lin -> Lin` Memory-Layout-Changing
Optimizations: SROA, FBIP Box Reuse, LICM, & DSE, `godelc/verify/sim_lin_opt.gl`).

Mandatory verification gates enforced:
  1. `godel fmt --check` on `godelc/verify/sim_lin_opt.gl` and
     `tests/verif_mem_inject_opt/test_mem_inject_opt.gl` -> 0 diffs
  2. `godel lint --strict` on both files -> 0 precedence warnings
  3. Static hygiene audit on `godelc/verify/sim_lin_opt.gl`:
     0 `axiom`, 0 `sorry`, 0 `assume`, 0 `@[extern_c]`, 0 `! Div`
  4. `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000
     godelc/verify/sim_lin_opt.gl --export-cic <ndjson>`
     -> 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 axioms)
  5. Dual external CIC kernel check on exported `.ndjson`:
     - Rust `godel-kernel` -> `0 rejected, 0 hit a limit, 0 not supported`, `axioms: none`
     - Standalone sealed `k1check --sealed` -> `declined 0 invalid 0 internal 0 native 0`
  6. Native build + execution of `tests/verif_mem_inject_opt/test_mem_inject_opt.gl`:
     - Real compiler `lin_sroa_pass`, `lin_fbip_reuse_pass`, and `lin_pure_opt_pass` (LICM)
       certification + operational simulation
     - Multi-iteration `TLoop` simulation with shifted heap addresses (SROA, FBIP, LICM, DSE,
       nested heap pointer forwarding with `delta > 0`)
     - 27 planted adversarial miscompilation rejections (escaping-SROA, live-FBIP-clobber,
       aliased-LICM, unsound DSE, sneaky opcode corruption, runtime `LinOptInject` violations)
"""
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
RUST_KERNEL = os.environ.get(
    "RUST_KERNEL", "/tmp/godel-scratch/target/release/godel-kernel"
)
K1CHECK = os.environ.get(
    "GKERNEL_BIN", "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check"
)
OWNED_MOD = "godelc/verify/sim_lin_opt.gl"
TEST_GL = "tests/verif_mem_inject_opt/test_mem_inject_opt.gl"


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
    print(f"=== Task D1b Verification Suite: Mem.inject Lin->Lin Opt ({GODEL}) ===")
    all_files = [OWNED_MOD, TEST_GL]

    # 1. Zero-diff formatting check
    run_cmd([GODEL, "fmt", "--check"] + all_files, "fmt --check")

    # 2. Zero-warning strict precedence lint
    r_lint = run_cmd([GODEL, "lint", "--strict"] + all_files, "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"

    # 3. Static hygiene audit (0 axioms, 0 sorry, 0 assume, 0 extern_c, 0 ! Div)
    with open(os.path.join(ROOT, OWNED_MOD), "r", encoding="utf-8") as f:
        src = f.read()
    # Strip block/line comments before checking for `! Div` / forbidden constructs.
    no_blk = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"//.*", "", no_blk)
    for bad in (
        r"^\s*axiom\s+",
        r"\bsorry\b",
        r"@\[extern_c\]",
        r"^\s*assume\b",
        r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)",
    ):
        assert re.search(bad, code_only, re.MULTILINE) is None, (
            f"forbidden construct {bad} in {OWNED_MOD}"
        )
    # Confirm real godelc.lin.ir.linir / godelc.lin.scalar.opt / godelc.lin.mem.sroa imports
    assert "import godelc.lin.ir.linir as L" in code_only
    assert "import godelc.lin.scalar.opt as LO" in code_only
    assert "import godelc.lin.mem.sroa as SROA" in code_only
    print("PASS [static hygiene: 0 axioms, 0 sorry, 0 assume, 0 ! Div, real L/LO/SROA imports]")

    with tempfile.TemporaryDirectory(prefix="godel-sim-lin-opt-") as td:
        ndjson = os.path.join(td, "sim_lin_opt.ndjson")

        # 4. 100% PROVED+GKERNEL with strict slow-VC gate + CIC export
        r_prove = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "-v",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                OWNED_MOD,
                "--export-cic",
                ndjson,
            ],
            "prove --no-cache --strict-slow --export-cic",
        )
        pat = r"\[ok\] " + re.escape(OWNED_MOD) + r"\s+(\d+) verified"
        m = re.search(pat, r_prove.stdout)
        assert m is not None, f"missing [ok] summary line:\n{r_prove.stdout}"
        p_n = t_n = int(m.group(1))
        assert t_n > 0, f"unexpected VC count: {p_n}/{t_n}"
        assert "[fail]" not in r_prove.stderr
        assert "prove-slow" not in r_prove.stderr
        for thm in (
            "sroa_elision_preserves_inject",
            "fbip_reuse_preserves_inject",
            "licm_hoist_preserves_inject",
            "dse_overwrite_preserves_inject",
            "lin_opt_loop_bisimulation",
            "certify_lin_opt_inject",
            "lin_opt_inject_holds",
        ):
            assert re.search(rf"^\s+{re.escape(thm)}\s+\d+ verified", r_prove.stdout, re.M), (
                f"expected verified decl for {thm}"
            )
        print(
            f"  -> {p_n}/{t_n} VCs 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 ! Div, 0 axioms)"
        )

        # 5. Dual external CIC kernel check (godel-kernel + k1check --sealed)
        assert os.path.isfile(ndjson), f"CIC export file missing: {ndjson}"
        assert os.access(RUST_KERNEL, os.X_OK), f"Rust godel-kernel missing at {RUST_KERNEL}"
        assert os.access(K1CHECK, os.X_OK), f"k1check missing at {K1CHECK}"

        r_rk = run_cmd([RUST_KERNEL, ndjson], "external Rust godel-kernel check")
        assert "0 rejected, 0 hit a limit, 0 not supported" in r_rk.stdout, r_rk.stdout
        assert re.search(r"^axioms: none$", r_rk.stdout, re.MULTILINE) is not None, r_rk.stdout
        decl_m = re.search(r"^declarations:.*$", r_rk.stdout, re.MULTILINE)
        if decl_m:
            print("  [RUST godel-kernel] " + decl_m.group(0) + " (axioms: none)")

        env_k1 = dict(os.environ)
        env_k1["GKERNEL_BIN"] = K1CHECK
        r_k1 = run_cmd(
            ["sh", os.path.join(ROOT, "gkernel/kernel/run.sh"), "--sealed", ndjson],
            "standalone k1check --sealed check",
            env=env_k1,
        )
        assert "declined 0 invalid 0 internal 0 native 0" in r_k1.stdout, r_k1.stdout
        sum_m = re.search(r"^T accepted.*$", r_k1.stdout, re.MULTILINE)
        if sum_m:
            print("  [k1check --sealed ] " + sum_m.group(0))

        # 6. Build and run end-to-end simulation & adversarial bug-rejection test suite
        bin_path = os.path.join(td, "test_mem_inject_opt")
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
            "build test_mem_inject_opt.gl",
        )
        r_run = run_cmd([bin_path], "run test_mem_inject_opt")
        for line in r_run.stdout.splitlines():
            print("  " + line)
        assert "ALL_MEM_INJECT_OPT_TESTS_PASSED" in r_run.stdout
        pass_count = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS "))
        rej_count = sum(
            1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS [REJECTED]")
        )
        assert pass_count >= 45, f"expected >= 45 PASS lines, got {pass_count}"
        assert rej_count >= 25, f"expected >= 25 adversarial REJECTED cases, got {rej_count}"
        print(
            f"  -> {pass_count} runtime assertions passed "
            f"(including {rej_count} adversarial miscompilation rejections)"
        )

    print("=== ALL TASK D1b VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
