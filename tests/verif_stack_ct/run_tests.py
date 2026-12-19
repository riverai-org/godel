#!/usr/bin/env python3
"""End-to-end verification suite for Task V3.1 (`Theorem T6a`):
  - Formally verified stack-bound certification & overflow saturation (`godelc/codegen/max_stack.gl`)
  - Formally verified Mach IR constant-time verifier (`godelc/codegen/max_stack.gl`)
  - `fmt --check`, `lint --strict`, `check --no-cache godelc/cli/godel.gl`
  - `prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000` (100% PROVED+GKERNEL, 0 axioms)
  - Native execution of `tests/verif_stack_ct/test_stack_ct.gl` (diamond call graph, 2^63 & >= 1 GiB
    overflow rejection, cycle & indirect call rejection, CT-SAFE + div/branch/switch/mem/interproc CT)
  - Live `--verify-ct --max-stack 65536 --print-stack` certification on `demos/aead_tunnel/main.gl`
  - Negative CLI rejection tests for `--verify-ct` and `--max-stack`
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_godel(
    args: list[str], cwd: Path = ROOT, timeout: int = 180
) -> tuple[subprocess.CompletedProcess[str], float]:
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


def test_1_fmt_and_strict_lint() -> None:
    print("[Gate 1] godel fmt --check & godel lint --strict on max_stack.gl + test_stack_ct.gl...")
    files = ["godelc/codegen/max_stack.gl", "tests/verif_stack_ct/test_stack_ct.gl"]
    r_fmt, dt_fmt = run_godel(["fmt", "--check", *files])
    check(r_fmt.returncode == 0, f"fmt --check failed:\n{r_fmt.stdout}\n{r_fmt.stderr}")
    r_lint, dt_lint = run_godel(["lint", "--strict", *files])
    check(r_lint.returncode == 0, f"lint --strict failed:\n{r_lint.stdout}\n{r_lint.stderr}")
    check(r_lint.stdout == "" and r_lint.stderr == "", f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}")
    print(f"  [PASS] fmt --check ({dt_fmt:.0f} ms) & lint --strict ({dt_lint:.0f} ms): 0 diffs, 0 warnings")


def test_2_check_compiler_boot() -> None:
    print("[Gate 2] godel check --no-cache godelc/cli/godel.gl (caller signature compatibility)...")
    r, dt = run_godel(["check", "--no-cache", "godelc/cli/godel.gl"])
    check(r.returncode == 0, f"godel check godelc/cli/godel.gl failed:\n{r.stdout}\n{r.stderr}")
    check(r.stdout == "", f"unexpected check output:\n{r.stdout}")
    print(f"  [PASS] godelc/cli/godel.gl checked ok in {dt:.0f} ms")


def test_3_prove_max_stack() -> None:
    print("[Gate 3] godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 godelc/codegen/max_stack.gl...")
    src = (ROOT / "godelc" / "codegen" / "max_stack.gl").read_text(encoding="utf-8")
    check(
        re.search(r"^\s*axiom\b", src, re.MULTILINE) is None,
        "godelc/codegen/max_stack.gl must have 0 axioms",
    )
    r, dt = run_godel(
        [
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            "godelc/codegen/max_stack.gl",
        ]
    )
    out = strip_ansi(r.stdout + "\n" + r.stderr)
    check(r.returncode == 0, f"prove godelc/codegen/max_stack.gl failed (rc={r.returncode}):\n{out}")
    check("[ok] godelc/codegen/max_stack.gl" in out, f"expected [ok] summary:\n{out}")
    check("warning[prove-slow]" not in out and "error[prove-slow]" not in out, f"slow VC found:\n{out}")
    check("[fail]" not in out, f"unproved VC:\n{out}")
    m = re.search(r"\[ok\] godelc/codegen/max_stack\.gl\s+(\d+) verified", out)
    check(m is not None and int(m.group(1)) > 0, f"unexpected VC count:\n{out}")
    print(f"  [PASS] godelc/codegen/max_stack.gl: {m.group(1)} verified, 0 slow, 0 axioms ({dt:.0f} ms)")


def test_4_prove_and_run_harness(tmp: Path) -> None:
    print("[Gate 4] Prove & natively run tests/verif_stack_ct/test_stack_ct.gl...")
    r_p, dt_p = run_godel(
        [
            "prove",
            "--path",
            ".",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            "tests/verif_stack_ct/test_stack_ct.gl",
        ]
    )
    p_out = strip_ansi(r_p.stdout + "\n" + r_p.stderr)
    check(r_p.returncode == 0, f"prove test_stack_ct.gl failed:\n{p_out}")
    check("[ok] tests/verif_stack_ct/test_stack_ct.gl" in p_out, f"expected [ok]:\n{p_out}")

    bin_path = tmp / "test_stack_ct"
    r_b, dt_b = run_godel(
        [
            "build",
            "--path",
            ".",
            "--no-cache",
            "tests/verif_stack_ct/test_stack_ct.gl",
            "-o",
            str(bin_path),
        ]
    )
    check(r_b.returncode == 0, f"build test_stack_ct.gl failed:\n{r_b.stdout}\n{r_b.stderr}")
    r_run = subprocess.run([str(bin_path)], text=True, capture_output=True, timeout=60)
    check(
        r_run.returncode == 0 and "PASS: all 8 Theorem T6a" in r_run.stdout,
        f"test_stack_ct runtime failed (rc={r_run.returncode}):\n{r_run.stdout}\n{r_run.stderr}",
    )
    print(f"  [PASS] test_stack_ct.gl proved ({dt_p:.0f} ms), built ({dt_b:.0f} ms), and passed all 8 runtime tests")


def test_5_aead_tunnel_verify_ct(tmp: Path) -> None:
    print("[Gate 5] godel build demos/aead_tunnel/main.gl --verify-ct --max-stack 65536 --print-stack...")
    bin_path = tmp / "aead_tunnel"
    r, dt = run_godel(
        [
            "build",
            "demos/aead_tunnel/main.gl",
            "--verify-ct",
            "--max-stack",
            "65536",
            "--print-stack",
            "--no-cache",
            "-o",
            str(bin_path),
        ]
    )
    out = strip_ansi(r.stdout + "\n" + r.stderr)
    check(r.returncode == 0, f"aead_tunnel --verify-ct failed (rc={r.returncode}):\n{out}")
    check("[ok] stack  exact worst-case stack =" in out, f"missing stack cert:\n{out}")
    expected_roots = [
        "Handshake_initiate_ct",
        "Handshake_respond_ct",
        "Handshake_finalize_ct",
        "Session_seal_ct",
        "Session_open_ct",
        "Session_rekey_ct",
    ]
    for root in expected_roots:
        check(
            f"[ok] ct     {root}:" in out and "0 divs, 0 secret-br, 0 secret-mem" in out,
            f"missing CT PASS for {root}:\n{out}",
        )
    print(f"  [PASS] demos/aead_tunnel/main.gl: 6/6 CT roots PASS + <64 KiB stack certified ({dt:.0f} ms)")


def test_6_negative_cli_ct_and_stack_rejection(tmp: Path) -> None:
    print("[Gate 6] Negative CLI rejection tests (--verify-ct secret branch/div & --max-stack limit)...")
    bad_ct = tmp / "bad_ct.gl"
    bad_ct.write_text(
        """module bad_ct

@[constant_time]
fn leaky_branch(secret: u64) -> u64 {
  if secret == 42 { 1 } else { 0 }
}

fn main() -> i32 {
  let x = leaky_branch(7)
  if x == 1 { 0 } else { 1 }
}
""",
        encoding="utf-8",
    )
    r_ct, _ = run_godel(
        ["build", str(bad_ct), "--verify-ct", "--no-cache", "-o", str(tmp / "bad_ct_bin")]
    )
    out_ct = strip_ansi(r_ct.stdout + "\n" + r_ct.stderr)
    check(r_ct.returncode != 0, f"expected --verify-ct failure on secret branch, got rc=0:\n{out_ct}")
    check("[fail] ct" in out_ct or "ct: FAIL" in out_ct, f"expected CT failure diagnostic:\n{out_ct}")

    big_stack = tmp / "big_stack.gl"
    big_stack.write_text(
        """module big_stack

fn main() -> i32 {
  var buf: [u64; 64] = [0; 64]
  buf[0] = 1
  if buf[0] == 1 { 0 } else { 1 }
}
""",
        encoding="utf-8",
    )
    r_st, _ = run_godel(
        [
            "build",
            str(big_stack),
            "--max-stack",
            "64",
            "--no-cache",
            "-o",
            str(tmp / "big_stack_bin"),
        ]
    )
    out_st = strip_ansi(r_st.stdout + "\n" + r_st.stderr)
    check(r_st.returncode != 0, f"expected --max-stack 64 failure, got rc=0:\n{out_st}")
    check("max_stack:" in out_st and "exceeds --max-stack limit" in out_st, f"unexpected max_stack error:\n{out_st}")
    print("  [PASS] Negative CLI --verify-ct and --max-stack rejections verified")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="verif_stack_ct_") as td:
        tmp = Path(td)
        test_1_fmt_and_strict_lint()
        test_2_check_compiler_boot()
        test_3_prove_max_stack()
        test_4_prove_and_run_harness(tmp)
        test_5_aead_tunnel_verify_ct(tmp)
        test_6_negative_cli_ct_and_stack_rejection(tmp)
    print("\nALL 6 VERIF_STACK_CT GATES PASSED (100%).")


if __name__ == "__main__":
    main()
