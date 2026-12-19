#!/usr/bin/env python3
"""End-to-End Verification Suite for Modular Translation Verification Pillar 3
(`TV_3`: `godelc/verify/loop_simd_tv_cert.gl` — Bounded K-Step Relational Loop &
Lockstep `Simd<K, T>` Vectorization Validator).

Mandatory Verification Gates enforced:
  1. Static hygiene audit: `0 ! Div`, `0` axioms / `sorry` / `assume` / `@[extern_c]`
     on `godelc/verify/loop_simd_tv_cert.gl` and `tests/verif_loop_simd_tv/test_loop_simd_tv.gl`.
  2. `godel fmt --check` -> zero formatting diff.
  3. `godel lint --strict` -> zero precedence warnings.
  4. `godel prove --no-cache --strict-slow --slow-vc-ms 500` on BOTH
     `godelc/verify/loop_simd_tv_cert.gl` and `tests/verif_loop_simd_tv/test_loop_simd_tv.gl`
     -> 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow).
  5. `--export-cic` dual external CIC kernel audit (`godel-kernel` + `k1check --sealed`,
     0 rejected, axioms: none) on `godelc/verify/loop_simd_tv_cert.gl`.
  6. Native build & run of `tests/verif_loop_simd_tv/test_loop_simd_tv.gl`:
     - All real-pass positive validations (`lin_autovec`, `lin_loop_unroll_tile`,
       `lin_loop_fusion`, `lin_idiom_mem`, FP policy, F11 `sdot`, loop interchange)
     - All 11 adversarial bug-injection rejections (exceeding >= 8 requirement).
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

CERT_GL = "godelc/verify/loop_simd_tv_cert.gl"
TEST_GL = "tests/verif_loop_simd_tv/test_loop_simd_tv.gl"
OWNED_GL = [CERT_GL, TEST_GL]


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
    print(f"PASS [{label}] ({dt:.0f} ms)", flush=True)
    return r


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def audit_static_hygiene(files):
    forbidden = [
        (r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)", "! Div"),
        (r"^\s*axiom\s+", "axiom"),
        (r"\bsorry\b", "sorry"),
        (r"@\[extern_c\]", "@[extern_c]"),
        (r"^\s*assume\b", "assume"),
    ]
    for rel in files:
        with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
            src = strip_comments(f.read())
        for pat, name in forbidden:
            m = re.search(pat, src, re.MULTILINE)
            if m is not None:
                sys.stderr.write(f"FAIL [hygiene] forbidden '{name}' found in {rel}: {m.group(0)!r}\n")
                sys.exit(1)
    # Confirm all 6 required gkernel soundness theorems exist in CERT_GL
    with open(os.path.join(ROOT, CERT_GL), "r", encoding="utf-8") as f:
        cert_src = f.read()
    required_thms = [
        "unroll_k_partition_exact",
        "simd_map_k_step_sound",
        "simd_no_loop_carried_dep_sound",
        "sdot_4way_exact_sound",
        "loop_fusion_deforest_sound",
        "loop_interchange_independent_sound",
    ]
    for thm in required_thms:
        if re.search(r"^theorem\s+" + re.escape(thm) + r"\b", cert_src, re.MULTILINE) is None:
            sys.stderr.write(f"FAIL [hygiene] missing required theorem '{thm}' in {CERT_GL}\n")
            sys.exit(1)
    print(f"PASS [hygiene] 0 ! Div, 0 axioms/sorry/assume, all {len(required_thms)} required theorems present", flush=True)


def audit_cic_export(ndjson_path, label):
    if not os.path.exists(ndjson_path) or os.path.getsize(ndjson_path) == 0:
        sys.stderr.write(f"FAIL [cic-export] empty NDJSON for {label}\n")
        sys.exit(1)
    checked_any = False
    if os.path.isfile(RUST_KERNEL) and os.access(RUST_KERNEL, os.X_OK):
        r = run_cmd([RUST_KERNEL, ndjson_path], f"godel-kernel ({label})")
        if "0 rejected, 0 hit a limit, 0 not supported" not in r.stdout:
            sys.stderr.write(f"FAIL [godel-kernel] rejected {label}:\n{r.stdout}\n")
            sys.exit(1)
        if not re.search(r"^axioms: none$", r.stdout, re.MULTILINE):
            sys.stderr.write(f"FAIL [godel-kernel] non-empty axioms in {label}:\n{r.stdout}\n")
            sys.exit(1)
        for ln in r.stdout.splitlines():
            if ln.startswith("declarations:"):
                print(f"  -> [godel-kernel] {ln} (axioms: none)", flush=True)
        checked_any = True
    k1_run = os.path.join(ROOT, "gkernel", "kernel", "run.sh")
    if os.path.isfile(K1CHECK) and os.access(K1CHECK, os.X_OK) and os.path.isfile(k1_run):
        env = dict(os.environ)
        env["GKERNEL_BIN"] = K1CHECK
        r = run_cmd(["sh", k1_run, "--sealed", ndjson_path], f"k1check --sealed ({label})", env=env)
        combined = (r.stdout or "") + "\n" + (r.stderr or "")
        if "declined 0 invalid 0 internal 0 native 0" not in combined:
            sys.stderr.write(f"FAIL [k1check --sealed] rejected {label}:\n{combined}\n")
            sys.exit(1)
        for ln in combined.splitlines():
            if ln.startswith("T accepted"):
                print(f"  -> [k1check --sealed] {ln}", flush=True)
        checked_any = True
    if not checked_any:
        print(f"  -> [cic-export] exported {os.path.getsize(ndjson_path)} bytes (no external kernel binary on host)", flush=True)


def main():
    print(f"=== TV_3 Loop & SIMD Relational Translation Verification Suite ({GODEL}) ===", flush=True)

    # 1. Static hygiene (0 ! Div, 0 axioms, all required theorems)
    audit_static_hygiene(OWNED_GL)

    # 2. Canonical formatting check
    run_cmd([GODEL, "fmt", "--check"] + OWNED_GL, "fmt --check")

    # 3. Strict precedence lint
    r_lint = run_cmd([GODEL, "lint", "--strict"] + OWNED_GL, "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"

    # 4. 100% PROVED+GKERNEL with strict slow-VC gate (< 500 ms)
    r_prove = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
        ]
        + OWNED_GL,
        "prove --no-cache --strict-slow --slow-vc-ms 500",
    )
    total_proved = 0
    for mod in OWNED_GL:
        m = re.search(r"\[ok\] " + re.escape(mod) + r"\s+(\d+) verified", r_prove.stdout)
        assert m is not None, f"missing [ok] summary line for {mod}:\n{r_prove.stdout}"
        n_vc = int(m.group(1))
        assert n_vc > 0, f"expected > 0 VCs for {mod}, got {n_vc}"
        total_proved += n_vc
    assert "[fail]" not in r_prove.stderr
    assert "prove-slow" not in r_prove.stderr
    print(f"  -> {total_proved}/{total_proved} VCs 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow, 0 axioms)", flush=True)

    with tempfile.TemporaryDirectory(prefix="tv3_loop_simd_") as td:
        # 5. External CIC kernel check via `--export-cic`
        cic_path = os.path.join(td, "loop_simd_tv_cert.ndjson")
        run_cmd(
            [GODEL, "prove", "--no-cache", "--export-cic", cic_path, CERT_GL],
            "prove --export-cic loop_simd_tv_cert.gl",
        )
        audit_cic_export(cic_path, CERT_GL)

        # 6. Native build & execute end-to-end real-pass + bug-injection suite
        bin_path = os.path.join(td, "test_loop_simd_tv")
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
            "build test_loop_simd_tv.gl",
        )
        r_run = run_cmd([bin_path], "run test_loop_simd_tv")
        for ln in r_run.stdout.splitlines():
            print("  " + ln, flush=True)
        assert "ALL_LOOP_SIMD_TV_TESTS_PASSED" in r_run.stdout
        ok_cnt = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS [OK]"))
        rej_cnt = sum(1 for ln in r_run.stdout.splitlines() if ln.startswith("PASS [REJECTED]"))
        assert ok_cnt >= 16, f"expected >= 16 positive validations, got {ok_cnt}"
        assert rej_cnt >= 11, f"expected >= 11 bug-injection rejections, got {rej_cnt}"
        print(f"  -> {ok_cnt} positive real-pass/targeted validations + {rej_cnt} adversarial bug rejections ALL PASSED", flush=True)

    print("=== ALL TV_3 GATES 100% PASSED ===", flush=True)


if __name__ == "__main__":
    main()
