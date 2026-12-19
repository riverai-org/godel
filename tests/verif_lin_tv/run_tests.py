#!/usr/bin/env python3
"""End-to-end verification runner for Modular Translation Verification Pillar 2
(`TV_2`: `godelc/verify/lin_tv_cert.gl` — Modular `Lin -> Lin` Translation Validator
for Inlining, `IPCP`, `Auto-LUT`, `MMut` SROA, Pow2 Modulo, & BCE).

Mandatory verification gates enforced:
  1. `godel fmt --check` on `godelc/verify/lin_tv_cert.gl` and
     `tests/verif_lin_tv/test_lin_tv.gl` -> 0 diffs
  2. `godel lint --strict` on both files -> 0 precedence warnings
  3. Static hygiene audit on BOTH files:
     0 `axiom`, 0 `sorry`, 0 `assume`, 0 `@[extern_c]`, 0 `! Div`,
     real imports of `godelc.verify.sim_lin_opt`, `godelc.verify.lin_cert`, `godelc.front.intrinsic_spec`
  4. `godel prove --no-cache -v --strict-slow --slow-vc-ms 500
     godelc/verify/lin_tv_cert.gl tests/verif_lin_tv/test_lin_tv.gl`
     -> 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 axioms)
     Confirming all 7 soundness theorems proved:
       - `auto_lut_exhaustive_sound`
       - `opaque_intrinsic_guard_sound`
       - `inline_beta_disjoint_sound`
       - `ipcp_const_arg_sound`
       - `mmut_slice_sroa_sound`
       - `pow2_mod_guard_sound`
       - `dominator_bce_sound`
  5. `--export-cic` + dual external CIC kernel check on `godelc/verify/lin_tv_cert.gl`:
     - Rust `godel-kernel` -> `0 rejected, 0 hit a limit, 0 not supported`, `axioms: none`
     - Standalone sealed `k1check --sealed` -> `declined 0 invalid 0 internal 0 native 0`
  6. Native build + execution of `tests/verif_lin_tv/test_lin_tv.gl`:
     - All positive real-compiler pass validations (`lin_auto_lut_pass`, `opt_lin_program`,
       `lin_ipacp_pass`, `lin_pow2_mod_pass`, `lin_inline_pass_ex`, `F11.lin_f11_mid_pass`,
       `MMut` slice SROA, `requires` pow2 mod, dominator BCE, dense switch tabulation)
     - All >= 8 (15 assertions across 12 distinct classes) negative bug-injection rejections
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
OWNED_MOD = "godelc/verify/lin_tv_cert.gl"
TEST_GL = "tests/verif_lin_tv/test_lin_tv.gl"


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


def audit_hygiene(rel_path, require_tv_imports=False):
    with open(os.path.join(ROOT, rel_path), "r", encoding="utf-8") as f:
        src = f.read()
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
            f"forbidden construct {bad} in {rel_path}"
        )
    if require_tv_imports:
        assert "import godelc.verify.sim_lin_opt as SIM" in code_only
        assert "import godelc.verify.lin_cert as LC" in code_only
        assert "import godelc.front.intrinsic_spec as IS" in code_only


def main():
    print(f"=== TV_2 Verification Suite: Modular Lin->Lin Translation Validator ({GODEL}) ===")
    all_files = [OWNED_MOD, TEST_GL]

    # 1. Zero-diff formatting check
    run_cmd([GODEL, "fmt", "--check"] + all_files, "fmt --check")

    # 2. Zero-warning strict precedence lint
    r_lint = run_cmd([GODEL, "lint", "--strict"] + all_files, "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", (
        f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"
    )

    # 3. Static hygiene audit (0 axioms, 0 sorry, 0 assume, 0 extern_c, 0 ! Div)
    audit_hygiene(OWNED_MOD, require_tv_imports=True)
    audit_hygiene(TEST_GL, require_tv_imports=False)
    print("PASS [static hygiene: 0 axioms, 0 sorry, 0 assume, 0 ! Div, real SIM/LC/IS imports]")

    with tempfile.TemporaryDirectory(prefix="godel-lin-tv-") as td:
        ndjson = os.path.join(td, "lin_tv_cert.ndjson")

        # 4. 100% PROVED+GKERNEL with strict slow-VC gate on BOTH files
        r_prove_both = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "-v",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                OWNED_MOD,
                TEST_GL,
            ],
            "prove --no-cache --strict-slow --slow-vc-ms 500 (lin_tv_cert + test_lin_tv)",
        )
        total_vcs = 0
        for mod in all_files:
            pat = r"\[ok\] " + re.escape(mod) + r"\s+(\d+) verified"
            m = re.search(pat, r_prove_both.stdout)
            assert m is not None, f"missing [ok] summary line for {mod}:\n{r_prove_both.stdout}"
            n_vc = int(m.group(1))
            assert n_vc > 0, f"unexpected VC count for {mod}: {n_vc}"
            total_vcs += n_vc
        assert "[fail]" not in r_prove_both.stderr
        assert "prove-slow" not in r_prove_both.stderr
        for thm in (
            "auto_lut_exhaustive_sound",
            "opaque_intrinsic_guard_sound",
            "inline_beta_disjoint_sound",
            "ipcp_const_arg_sound",
            "mmut_slice_sroa_sound",
            "pow2_mod_guard_sound",
            "dominator_bce_sound",
            "lin_tv_cert_soundness_summary",
        ):
            assert re.search(rf"^\s+{re.escape(thm)}\s+\d+ verified", r_prove_both.stdout, re.M), (
                f"expected verified decl for {thm}"
            )
        print(
            f"  -> {total_vcs}/{total_vcs} VCs 100% PROVED+GKERNEL across both files "
            f"(0 open, 0 refuted, 0 slow, 0 ! Div, 0 axioms)"
        )

        # 5. Export CIC proof terms & run dual external CIC kernel verification
        run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "400",
                OWNED_MOD,
                "--export-cic",
                ndjson,
            ],
            "prove --strict-slow --slow-vc-ms 400 --export-cic (lin_tv_cert.gl)",
        )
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

        # 6. Build and run end-to-end positive + negative bug-injection test suite
        bin_path = os.path.join(td, "test_lin_tv")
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
            "build test_lin_tv.gl",
        )
        r_run = run_cmd([bin_path], "run test_lin_tv")
        for line in r_run.stdout.splitlines():
            print("  " + line)
        assert "ALL_LIN_TV_TESTS_PASSED" in r_run.stdout
        ok_count = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS [OK]"))
        rej_count = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS [REJECTED]"))
        chk_count = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS [CHECK]"))
        assert ok_count >= 10, f"expected >= 10 positive PASS [OK] cases, got {ok_count}"
        assert rej_count >= 14, f"expected >= 14 negative bug-injection REJECTED cases, got {rej_count}"
        print(
            f"  -> {ok_count} positive validations + {chk_count} structural checks + "
            f"{rej_count} injected optimizer bugs deterministically REJECTED"
        )

    print("=== ALL TV_2 VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
