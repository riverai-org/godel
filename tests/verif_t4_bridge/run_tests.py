#!/usr/bin/env python3
"""Theorem T4 Verification Suite: `ProverIr` <-> `AnfFn` <-> `L.Function` Semantic Bridge
and `--unchecked` `CheckElim` Bisimulation (`godelc/verify/anf_vc_bridge.gl`).

Tests:
  1. Real `.gl` fixture proved 100% by `gkernel` (`godel prove --no-cache`).
  2. Real elaborated `.gl` functions accepted (`Ok(())`) by `anf_vc_bridge_check`,
     `lin_vc_bridge_check`, and `anf_lin_op_bridge_check`, and certified/stripped by
     `check_elim_strip_lin`.
  3. Negative soundness rejection (`Err(...)`) on 11 injected mismatches:
     - Checked `+` silently lowered to wrapping `+%` (`add_wrap` in ANF / `OpAddWrap` in LinIR)
     - Parameter arity mismatch
     - Parameter signedness (`u32` vs `i32`) and bit-width (`u32` vs `u64`) mismatch
     - Return type mismatch (`u32` vs `bool`)
     - Unexpected effectful `RExt` call injected into a pure proved function
     - Unverified foreign call target injected into a proved function
     - Unverified `SAssert` / `AeTrap` injected in ANF
     - Unproved `SAssert` / `TTrap` stripped under `CheckElim`
     - Unproved checked `OpAdd` stripped under `CheckElim`
     - Truncated / missing check-site certificate table under `CheckElim`
  4. Native execution parity between checked (`godel build`) and `--unchecked`
     (`godel build --unchecked`) binaries on the proved fixture.
"""

import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
DRIVER_GL = os.path.join(os.path.dirname(__file__), "test_t4_bridge.gl")

FIXTURE_SRC = r'''module t4_fixture
import std.io
import std.slice
import std.vec

fn checked_add_u32(a: u32, b: u32) -> u32
  requires a < 1000
  requires b < 1000
  ensures result == a + b
{
  a + b
}

fn wrapping_mix_u32(a: u32, b: u32) -> u32 {
  (a +% b) -% 1
}

fn safe_slice_get(xs: Slice<u64>, i: usize) -> u64
  requires i < xs.len
{
  xs[i]
}

fn guarded_div_u32(a: u32, b: u32) -> u32
  requires b > 0
{
  a / b
}

fn pure_caller(x: u32) -> u32
  requires x < 500
  ensures result == x + x
{
  checked_add_u32(x, x)
}

fn main() ! {IO, Alloc} {
  let r1 = checked_add_u32(17, 25)
  let r2 = wrapping_mix_u32(10, 5)
  var v: Vec<u64> = Vec.new()
  v.push(11)
  v.push(42)
  v.push(99)
  let r3 = safe_slice_get(v[..], 1)
  let r4 = guarded_div_u32(84, 2)
  let r5 = pure_caller(21)
  print_u32(r1)
  print_str(",")
  print_u32(r2)
  print_str(",")
  print_u64(r3)
  print_str(",")
  print_u32(r4)
  print_str(",")
  print_u32(r5)
  print_nl()
}
'''


def run(cmd, cwd=ROOT, check=True):
  res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
  if check and res.returncode != 0:
    print(f"COMMAND FAILED ({res.returncode}): {' '.join(cmd)}", file=sys.stderr)
    if res.stdout:
      print("STDOUT:\n" + res.stdout, file=sys.stderr)
    if res.stderr:
      print("STDERR:\n" + res.stderr, file=sys.stderr)
    sys.exit(1)
  return res


def main():
  if not os.path.exists(GODEL):
    print(f"ERROR: GODEL binary not found at {GODEL}", file=sys.stderr)
    sys.exit(2)

  with tempfile.TemporaryDirectory(prefix="godel_t4_bridge_") as td:
    fixture_gl = os.path.join(td, "t4_fixture.gl")
    with open(fixture_gl, "w", encoding="utf-8") as f:
      f.write(FIXTURE_SRC)

    # 1. Prove the real fixture with gkernel
    print("[1/4] Proving real fixture with gkernel...")
    p_res = run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", fixture_gl])
    assert "PROVED" in p_res.stdout, f"expected PROVED in output:\n{p_res.stdout}"
    print("  OK:", p_res.stdout.strip().splitlines()[-1])

    # 2. Build & run the T4 bridge driver against the real fixture
    print("[2/4] Building T4 bridge verification driver...")
    driver_bin = os.path.join(td, "test_t4_bridge")
    run([GODEL, "build", "--no-cache", DRIVER_GL, "-o", driver_bin, "--root", ROOT, "--path", ROOT])

    print("[3/4] Running positive completeness + negative soundness suite...")
    d_res = run([driver_bin, fixture_gl])
    print(d_res.stdout.strip())
    assert "ALL_T4_BRIDGE_CHECKS_PASSED" in d_res.stdout

    # 3. Runtime parity between checked and --unchecked native binaries
    print("[4/4] Verifying checked vs --unchecked native execution parity...")
    bin_checked = os.path.join(td, "fixture_checked")
    bin_unchecked = os.path.join(td, "fixture_unchecked")
    run([GODEL, "build", "--no-cache", fixture_gl, "-o", bin_checked])
    run([GODEL, "build", "--no-cache", "--unchecked", fixture_gl, "-o", bin_unchecked])
    out_c = run([bin_checked]).stdout.strip()
    out_u = run([bin_unchecked]).stdout.strip()
    assert out_c == "42,14,42,42,42", f"unexpected checked output: {out_c!r}"
    assert out_u == out_c, f"checked vs --unchecked mismatch: {out_c!r} != {out_u!r}"
    print(f"  OK: checked == --unchecked == {out_c!r}")

  print("tests/verif_t4_bridge: ALL TESTS PASSED")


if __name__ == "__main__":
  main()
