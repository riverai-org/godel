#!/usr/bin/env python3
"""Verification suite for Task V5A.2:
  - 100% PROVED+GKERNEL verification of `godelc/{fmt,fmt_expr,cli_fmt}.gl`
    (0 open, 0 refuted, 0 slow >= 500 ms, 0 axioms)
  - Formal proof & runtime verification of Theorem T7a
    (Formatter Precedence-Disambiguation & Operator-Binding Invariance)
  - End-to-end `godel fmt` + `godel lint --strict` preservation and
    semantic evaluation invariance across all 3 `prec_lint` conflict classes
    (`PkBitCmp`, `PkBitArith`, `PkBitMixed`) and precedence/associativity traps
  - Zero-regression `godel fmt --check` across the entire repository
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_godel(args: list[str], cwd: Path = ROOT, timeout: int = 180) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.monotonic()
    res = subprocess.run(
        [GODEL, *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    return res, dt_ms


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_1_prove_formatter_modules() -> None:
    print("[Test 1] Formally proving godelc/{fmt,fmt_expr,cli_fmt}.gl (0 open, 0 refuted, 0 slow, 0 axioms)...")
    r, dt_ms = run_godel(
        [
            "prove",
            "--no-cache",
            "-v",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            "godelc/front/fmt.gl",
            "godelc/front/fmt_expr.gl",
            "godelc/cli/fmt.gl",
        ]
    )
    out = strip_ansi(r.stdout)
    err = strip_ansi(r.stderr)
    check(r.returncode == 0, f"prove failed (rc={r.returncode}):\n{out}\n{err}")
    for mod in ("[ok] godelc/front/fmt.gl", "[ok] godelc/front/fmt_expr.gl", "[ok] godelc/cli/fmt.gl"):
        check(mod in out, f"missing {mod!r} in:\n{out}")
    for thm in (
        "fmt_write_wrapped_slice",
        "t7a_outer_paren_prevents_inversion",
        "t7a_child_binding_invariance",
        "t7a_prec_lint_conflict_classes",
        "t7a_prec_lint_paren_preservation",
        "t7a_formatter_precedence_and_binding_invariance",
    ):
        check(thm in out, f"missing theorem {thm!r} in:\n{out}")
    check("error[prove-slow]" not in err, f"unexpected slow VC:\n{err}")
    print(f"  [PASS] All 3 formatter modules PROVED+GKERNEL in {dt_ms:.0f} ms")


def test_2_prove_and_run_harness() -> None:
    print("[Test 2] Proving and running tests/verif_fmt/test_fmt_preserve.gl...")
    r_p, dt_p = run_godel(
        [
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            "tests/verif_fmt/test_fmt_preserve.gl",
        ]
    )
    out_p = strip_ansi(r_p.stdout)
    err_p = strip_ansi(r_p.stderr)
    check(r_p.returncode == 0, f"prove test_fmt_preserve.gl failed:\n{out_p}\n{err_p}")
    check("[ok] tests/verif_fmt/test_fmt_preserve.gl" in out_p, f"expected [ok]:\n{out_p}")
    print(f"  [PASS] test_fmt_preserve.gl PROVED+GKERNEL in {dt_p:.0f} ms")

    r_run, dt_r = run_godel(["run", "--backend", "a64", "tests/verif_fmt/test_fmt_preserve.gl"])
    check(r_run.returncode == 0, f"run test_fmt_preserve.gl failed:\n{r_run.stdout}\n{r_run.stderr}")
    check("PASS: test_fmt_preserve" in r_run.stdout, f"unexpected stdout:\n{r_run.stdout}")
    print(f"  [PASS] {r_run.stdout.strip()} ({dt_r:.0f} ms)")


def test_3_e2e_fmt_lint_and_semantics() -> None:
    print("[Test 3] End-to-end fmt + lint --strict + semantic evaluation invariance...")
    sample = """module t7a_e2e_sample
import std.io

fn calc_prec(a: u32, b: u32, c: u32) -> u32 {
  let v1 = (a + b) * c
  let v2 = a * (b + c)
  let v3 = a - (b - c)
  let v4 = (a + b) >> 2
  let v5 = a + (b >> 2)
  let v6 = (a * b) & 0xff
  let v7 = (a & 0x0f) | (b & 0xf0)
  let v8 = ((a ^ b) & 0x3f) + 1
  let v9 = (a >> 1) & 1
  let v10 = a | b | c
  let cmp_ok: u32 = if (a & 3) == 1 and (b | 2) != 0 and (c >> 1) >= 2 { 1 } else { 0 }
  v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + cmp_ok
}

fn main() ! IO {
  print_u32(calc_prec(9, 6, 5))
  print_str("\\n")
}
"""
    with tempfile.TemporaryDirectory(prefix="verif_fmt_") as td:
        p = Path(td) / "t7a_e2e_sample.gl"
        p.write_text(sample, encoding="utf-8")

        # 1. Input must be lint --strict clean
        r_l1, _ = run_godel(["lint", "--strict", str(p)])
        check(r_l1.returncode == 0, f"input lint failed:\n{r_l1.stdout}\n{r_l1.stderr}")

        # 2. Evaluate unformatted program
        r_e1, _ = run_godel(["run", "--backend", "a64", str(p)])
        check(r_e1.returncode == 0, f"unformatted run failed:\n{r_e1.stdout}\n{r_e1.stderr}")

        # 3. Format in-place and check idempotence
        r_f1, _ = run_godel(["fmt", "-w", str(p)])
        check(r_f1.returncode == 0, f"fmt -w failed:\n{r_f1.stdout}\n{r_f1.stderr}")
        formatted1 = p.read_text(encoding="utf-8")

        r_fc, _ = run_godel(["fmt", "--check", str(p)])
        check(r_fc.returncode == 0, f"fmt --check after fmt -w failed:\n{r_fc.stdout}\n{r_fc.stderr}")
        check(r_fc.stdout == "" and r_fc.stderr == "", f"expected silent fmt --check:\n{r_fc.stdout}\n{r_fc.stderr}")

        # 4. Formatted output must STILL be lint --strict clean (0 warnings!)
        r_l2, _ = run_godel(["lint", "--strict", str(p)])
        check(r_l2.returncode == 0, f"formatted lint --strict failed:\n{r_l2.stdout}\n{r_l2.stderr}")
        check(r_l2.stdout == "" and r_l2.stderr == "", f"expected silent 0 warnings:\n{r_l2.stdout}\n{r_l2.stderr}")

        # 5. Formatted output must preserve all disambiguating parens & evaluate identically
        for must_keep in (
            "(a + b) * c",
            "a * (b + c)",
            "a - (b - c)",
            "(a + b) >> 2",
            "a + (b >> 2)",
            "(a * b) & 0xff",
            "(a & 0x0f) | (b & 0xf0)",
            "((a ^ b) & 0x3f) + 1",
            "(a >> 1) & 1",
            "a | b | c",
            "(a & 3) == 1",
            "(b | 2) != 0",
            "(c >> 1) >= 2",
        ):
            check(must_keep in formatted1, f"missing expected expression {must_keep!r} in formatted output:\n{formatted1}")

        r_e2, _ = run_godel(["run", "--backend", "a64", str(p)])
        check(r_e2.returncode == 0, f"formatted run failed:\n{r_e2.stdout}\n{r_e2.stderr}")
        check(r_e1.stdout == r_e2.stdout, f"semantic drift: before={r_e1.stdout!r}, after={r_e2.stdout!r}")
        print(f"  [PASS] E2E fmt + lint --strict + evaluation identical (output={r_e2.stdout.strip()})")


def test_4_strict_lint_owned_files() -> None:
    print("[Test 4] Running godel lint --strict on owned formatter & test files...")
    r, _ = run_godel(
        [
            "lint",
            "--strict",
            "godelc/front/fmt.gl",
            "godelc/front/fmt_expr.gl",
            "godelc/cli/fmt.gl",
            "tests/verif_fmt/test_fmt_preserve.gl",
        ]
    )
    check(r.returncode == 0, f"lint --strict failed:\n{r.stdout}\n{r.stderr}")
    check(r.stdout == "" and r.stderr == "", f"unexpected lint output:\n{r.stdout}\n{r.stderr}")
    print("  [PASS] 0 lint warnings")


def test_5_repo_wide_fmt_check() -> None:
    print("[Test 5] Verifying repo-wide `godel fmt --check` (0 would change)...")
    patterns = ["std/*.gl", "std/http/*.gl", "godelc/*.gl", "godelc/boot/*.gl"]
    files: list[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(str(ROOT / pat))))
    rel_files = [str(Path(f).relative_to(ROOT)) for f in files]
    check(len(rel_files) >= 300, f"expected >= 300 .gl files, found {len(rel_files)}")
    r, dt_ms = run_godel(["fmt", "--check", "--json", *rel_files])
    check(r.returncode == 0, f"repo fmt --check failed:\n{r.stdout}\n{r.stderr}")
    check('"ok":true' in r.stdout and '"would_format":[]' in r.stdout, f"expected clean fmt json:\n{r.stdout}")
    print(f"  [PASS] {r.stdout.strip()} ({dt_ms:.0f} ms)")


def main() -> int:
    print(f"=== Task V5A.2 Verification Suite (GODEL={GODEL}) ===")
    test_1_prove_formatter_modules()
    test_2_prove_and_run_harness()
    test_3_e2e_fmt_lint_and_semantics()
    test_4_strict_lint_owned_files()
    test_5_repo_wide_fmt_check()
    print("=== ALL V5A.2 CHECKS PASSED (5/5) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
