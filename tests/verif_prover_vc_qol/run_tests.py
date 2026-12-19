#!/usr/bin/env python3
"""Verification & QoL Test Suite for `godelc/prove/vc.gl` and `godelc/prove/auto.gl`.

Covers:
  1. Empty & dynamic `for i in lo..hi` range semantics (0 iterations when `lo >= hi`).
  2. Constant unsigned right-shift LIA bridge (`(x >> k) == x / 2^k`, `decreases v`
     on LEB128 `v = v >> 7`, shifts up to `k = 62`, and non-negative `i64`).
  3. `let ghost x = e` equality binding (direct, snapshot across mutation, chained).
  4. Multi-arm `match` `fuel - 1` / guard check deduplication.
  5. Negative bug-rejection tests (real OOB, false empty-loop postcondition, bad
     invariant, non-terminating `v >> 0` / `v +% 1`, unguarded signed right shift,
     false `let ghost` assertion).
  6. Native build & runtime execution parity.
"""

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))

POSITIVE_SRC = r'''module qol_positive
import std.io
import std.slice
import std.vec

// --- 1. Empty & Dynamic `for i in lo..hi` Range Semantics ---

fn empty_for_const() -> usize
  ensures result == 42
{
  var x: usize = 42
  for i in 5..2 {
    x = 0
  }
  x
}

fn empty_for_equal_bounds() -> usize
  ensures result == 99
{
  var x: usize = 99
  for i in 7..7 {
    x = 123
  }
  x
}

fn dynamic_for_range(xs: Slice<u64>, start: usize) -> usize
  ensures result <= xs.len
{
  var count: usize = 0
  for i in start..xs.len
    invariant count <= i
  {
    let _ = xs[i]
    count += 1
  }
  count
}

fn dynamic_for_empty_preserves(lo: usize, hi: usize) -> usize
  requires lo >= hi
  ensures result == 123
{
  var x: usize = 123
  for i in lo..hi {
    x = 0
  }
  x
}

fn for_zero_to_n_exact(n: usize) -> usize
  ensures result == n
{
  var acc: usize = 0
  for i in 0..n
    invariant acc == i
  {
    acc += 1
  }
  acc
}

// --- 2. Constant Unsigned Right-Shift LIA Bridge ---

fn leb128_len_u64(v0: u64) -> usize {
  var v: u64 = v0
  var n: usize = 0
  while v > 0
    decreases v
  {
    v = v >> 7
    n = n +% 1
  }
  n
}

fn leb128_len_u64_ne(v0: u64) -> usize {
  var v: u64 = v0
  var n: usize = 0
  while v != 0
    decreases v
  {
    v = v >> 7
    n = n +% 1
  }
  n
}

fn leb128_len_u32(v0: u32) -> usize {
  var v: u32 = v0
  var n: usize = 0
  while v > 0
    decreases v
  {
    v = v >> 7
    n = n +% 1
  }
  n
}

fn leb128_len_usize(v0: usize) -> usize {
  var v: usize = v0
  var n: usize = 0
  while v > 0
    decreases v
  {
    v = v >> 7
    n = n +% 1
  }
  n
}

fn bitscan_u64_shr1(v0: u64) -> usize {
  var v: u64 = v0
  var n: usize = 0
  while v > 0
    decreases v
  {
    v = v >> 1
    n = n +% 1
  }
  n
}

fn bitscan_u64_shr62(v0: u64) -> usize {
  var v: u64 = v0
  var n: usize = 0
  while v > 0
    decreases v
  {
    v = v >> 62
    n = n +% 1
  }
  n
}

fn shr_div_eq_u64(x: u64) -> u64
  ensures result == x / 128
{
  x >> 7
}

fn shr_div_eq_usize(x: usize) -> usize
  ensures result == x / 128
{
  x >> 7
}

fn shr_div_eq_u64_62(x: u64) -> u64
  ensures result == x / 4611686018427387904
{
  x >> 62
}

fn shr_div_eq_i64_nonneg(x: i64) -> i64
  requires x >= 0
  ensures result == x / 8
{
  x >> 3
}

fn shr_euclid_bound_u64(x: u64) -> u64
  requires x < 256
  ensures result < 2
{
  x >> 7
}

// --- 3. `let ghost x = e` Equality Binding ---

fn ghost_let_basic(x: usize) -> usize
  requires x < 100
  ensures result == x + 1
{
  let ghost g = x + 1
  let y = x + 1
  proof {
    assert y == g
  }
  y
}

fn ghost_let_snapshot(x0: usize) -> usize
  requires x0 < 100
  ensures result == x0 + 5
{
  var x = x0
  let ghost orig = x
  x = x + 5
  proof {
    assert x == orig + 5
  }
  x
}

fn ghost_let_chain(x: usize) -> usize
  requires x < 100
  ensures result == x + 3
{
  let ghost a = x + 1
  let ghost b = a + 2
  let y = x + 3
  proof {
    assert y == b
  }
  y
}

// --- 4. Multi-Arm Match `fuel - 1` Check Deduplication ---

enum MiniOp {
  MoA
  MoB
  MoC
  MoD
  MoE
  MoF
  MoG
  MoH
}

fn multi_arm_fuel(op: MiniOp, fuel: usize) -> usize
  decreases fuel
{
  if fuel == 0 {
    return 0
  }
  match op {
    MoA => multi_arm_fuel(MoB, fuel - 1)
    MoB => multi_arm_fuel(MoC, fuel - 1)
    MoC => multi_arm_fuel(MoD, fuel - 1)
    MoD => multi_arm_fuel(MoE, fuel - 1)
    MoE => multi_arm_fuel(MoF, fuel - 1)
    MoF => multi_arm_fuel(MoG, fuel - 1)
    MoG => multi_arm_fuel(MoH, fuel - 1)
    MoH => 1
  }
}

fn main() ! {IO, Alloc} {
  let a = empty_for_const()
  let b = empty_for_equal_bounds()
  var v: Vec<u64> = Vec.new()
  v.push(10)
  v.push(20)
  v.push(30)
  let c1 = dynamic_for_range(v[..], 1)
  let c2 = dynamic_for_range(v[..], 10)
  let d = leb128_len_u64(300)
  let e = ghost_let_snapshot(7)
  let f = multi_arm_fuel(MoA, 16)
  print_usize(a)
  print_str(",")
  print_usize(b)
  print_str(",")
  print_usize(c1)
  print_str(",")
  print_usize(c2)
  print_str(",")
  print_usize(d)
  print_str(",")
  print_usize(e)
  print_str(",")
  print_usize(f)
  print_nl()
}
'''

NEGATIVE_CASES = [
    (
        "neg_for_oob",
        r'''module neg_for_oob
import std.slice

fn bad_for_oob(xs: Slice<u64>, start: usize) -> u64 {
  var acc: u64 = 0
  for i in start..xs.len {
    acc = acc +% xs[i + 1]
  }
  acc
}
''',
    ),
    (
        "neg_empty_for_false_post",
        r'''module neg_empty_for_false_post

fn bad_empty_for_post() -> usize
  ensures result == 99
{
  var x: usize = 1
  for i in 5..2 {
    x = 99
  }
  x
}
''',
    ),
    (
        "neg_for_bad_invariant",
        r'''module neg_for_bad_invariant

fn bad_for_inv(n: usize) -> usize {
  var acc: usize = 5
  for i in 0..n
    invariant acc == i
  {
    acc += 1
  }
  acc
}
''',
    ),
    (
        "neg_shr_zero_nonterm",
        r'''module neg_shr_zero_nonterm

fn bad_shr_zero(v0: u64) -> usize {
  var v: u64 = v0
  var n: usize = 0
  while v > 0
    decreases v
  {
    v = v >> 0
    n = n +% 1
  }
  n
}
''',
    ),
    (
        "neg_nonterm_inc",
        r'''module neg_nonterm_inc

fn bad_nonterm(v0: u64) -> usize {
  var v: u64 = v0
  var n: usize = 0
  while v > 0
    decreases v
  {
    v = v +% 1
    n = n +% 1
  }
  n
}
''',
    ),
    (
        "neg_signed_shr_unguarded",
        r'''module neg_signed_shr_unguarded

fn bad_signed_shr(x: i64) -> i64
  ensures result == x / 2
{
  x >> 1
}
''',
    ),
    (
        "neg_ghost_let_false_assert",
        r'''module neg_ghost_let_false_assert

fn bad_ghost_assert(x: usize) -> usize
  requires x < 100
{
  let ghost g = x + 1
  proof {
    assert g == x + 2
  }
  x
}
''',
    ),
]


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

  with tempfile.TemporaryDirectory(prefix="godel_prover_vc_qol_") as td:
    # 1. Positive QoL proofs (100% PROVED+GKERNEL, 0 slow)
    pos_gl = os.path.join(td, "qol_positive.gl")
    with open(pos_gl, "w", encoding="utf-8") as f:
      f.write(POSITIVE_SRC)

    print("[1/3] Proving positive QoL suite (empty for, LSHR bridge, let ghost, match dedup)...")
    p_res = run([
        GODEL, "prove", "--no-cache", "--strict-slow",
        "--slow-vc-ms", "500", "--max-vc-ms", "2000", pos_gl,
    ])
    out = p_res.stdout
    assert "PROVED" in out and "FAILED" not in out, f"expected PROVED:\n{out}"

    # Verify LEB128 u64 loop proved fast and gkernel-checked
    m_leb = re.search(r"\[PROVED\+GKERNEL\] leb128_len_u64 \((\d+)/(\d+) VCs, (\d+) ms\)", out)
    assert m_leb, f"missing PROVED+GKERNEL line for leb128_len_u64:\n{out}"
    print(f"  OK leb128_len_u64: {m_leb.group(1)}/{m_leb.group(2)} VCs in {m_leb.group(3)} ms")

    # Verify multi_arm_fuel deduplicated fuel - 1 checks (without dedup, 7 recursive arms emit >= 14 VCs)
    m_match = re.search(r"\[PROVED\+GKERNEL\] multi_arm_fuel \((\d+)/(\d+) VCs, (\d+) ms\)", out)
    assert m_match, f"missing PROVED+GKERNEL line for multi_arm_fuel:\n{out}"
    match_vcs = int(m_match.group(1))
    assert match_vcs <= 6, f"expected deduplicated <= 6 VCs for multi_arm_fuel, got {match_vcs}"
    print(f"  OK multi_arm_fuel deduplicated to {match_vcs} VCs in {m_match.group(3)} ms")
    print("  OK:", out.strip().splitlines()[-1])

    # 2. Negative soundness rejection tests
    print(f"[2/3] Verifying {len(NEGATIVE_CASES)} negative bug-rejection cases fail...")
    for name, src in NEGATIVE_CASES:
      neg_gl = os.path.join(td, f"{name}.gl")
      with open(neg_gl, "w", encoding="utf-8") as f:
        f.write(src)
      n_res = run([
          GODEL, "prove", "--no-cache", "--max-vc-ms", "2000", neg_gl,
      ], check=False)
      assert n_res.returncode != 0, (
          f"SOUNDNESS BUG: negative test `{name}` unexpectedly passed!\n"
          f"STDOUT:\n{n_res.stdout}\nSTDERR:\n{n_res.stderr}"
      )
      assert "FAILED" in n_res.stdout or "REFUTED" in n_res.stdout or "OPEN" in n_res.stdout, (
          f"unexpected failure output for `{name}`:\n{n_res.stdout}\n{n_res.stderr}"
      )
      print(f"  OK rejected `{name}` (rc={n_res.returncode})")

    # 3. Native build & runtime parity
    print("[3/3] Building & running positive QoL fixture for runtime parity...")
    bin_path = os.path.join(td, "qol_positive_bin")
    run([GODEL, "build", pos_gl, "-o", bin_path])
    r_res = run([bin_path])
    got = r_res.stdout.strip()
    expected = "42,99,2,0,2,12,1"
    assert got == expected, f"runtime mismatch: got {got!r}, expected {expected!r}"
    print(f"  OK runtime output == {got}")

  print("PASS: all prover_vc / prover_auto QoL verification & soundness tests passed!")


if __name__ == "__main__":
  main()
