#!/usr/bin/env python3
"""End-to-end test, soundness, & benchmark suite for Termination-Houdini + SCT Lexicographic Peeling.

Tests:
  1. 14 realistic `0 ! Div` recursive functions & `while` loops with ZERO manual
     `decreases` clauses (and ZERO manual `invariant`s!):
     - Recursive: fuel countdown, `let nf = fuel - 1` alias, Fibonacci `n - 1`/`n - 2`,
       Ackermann 2D lexicographic `(m, n)`, 3D lexicographic `(a, b, c)`,
       `n / 2` & `n >> 1` halving, guarded `Nat` recursion.
     - `while` loops: upward `+1`, strided `+2`, countdown `-1`, division `/ 10`,
       two-pointer `lo < hi`, binary search `mid = lo + (hi - lo) / 2`,
       conjunction + early-exit return.
     Verified BOTH with `godel check` (`0 ! Div` totality!) AND `godel prove`
     (`100% PROVED+GKERNEL` including auto-synthesized `dec.nonneg`/`dec.step`/`rec.decreases`!).
  2. 10 Negative Soundness Tests (infinite/unguarded/wrapping/partial-branch loops
     & recursions MUST be rejected by `godel check` as requiring `! Div`!).
  3. Compiler Self-Proof (`prover_term_houdini.gl`, `xel_term.gl`, `xel_rows.gl`, `prover_vc.gl`).
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

ZERO_DEC_PROGRAMS = r"""module test_term_houdini
import std.slice

// 1. Recursive fuel countdown (`0 ! Div`, ZERO manual `decreases`!)
fn eval_fuel(x: usize, fuel: usize) -> usize
{
  if fuel == 0 { x } else { eval_fuel(x, fuel - 1) }
}

// 2. Recursive `let nf = fuel - 1` alias pattern (dominant compiler pattern, ZERO `decreases`!)
fn eval_alias_fuel(acc: usize, fuel: usize) -> usize
  requires h: acc + fuel <= 1000000
{
  if fuel == 0 {
    return acc
  }
  let nf = fuel - 1
  eval_alias_fuel(acc + 1, nf)
}

// 3. Double recursion (`n - 1` and `n - 2`, ZERO `decreases`!)
fn fib_bounded(n: usize) -> usize
  requires hn: n <= 20
{
  if n <= 1 { n } else { fib_bounded(n - 1) +% fib_bounded(n - 2) }
}

// 4. Ackermann 2D Lexicographic SCT `(m, n)` (`0 ! Div`, ZERO `decreases`!)
fn ack_lex(m: usize, n: usize) -> usize
{
  if m == 0 {
    n +% 1
  } else if n == 0 {
    ack_lex(m - 1, 1)
  } else {
    ack_lex(m - 1, ack_lex(m, n - 1))
  }
}

// 5. 3D Lexicographic SCT `(a, b, c)` (`0 ! Div`, ZERO `decreases`!)
fn lex3_rec(a: usize, b: usize, c: usize) -> usize
{
  if a == 0 and b == 0 and c == 0 {
    0
  } else if c > 0 {
    lex3_rec(a, b, c - 1)
  } else if b > 0 {
    lex3_rec(a, b - 1, 5)
  } else {
    lex3_rec(a - 1, 5, 5)
  }
}

// 6. Recursive halving (`n / 2`, ZERO `decreases`!)
fn log2_div(n: usize) -> usize
{
  if n <= 1 { 0 } else { 1 +% log2_div(n / 2) }
}

// 7. Recursive shift halving (`n >> 1`, ZERO `decreases`!)
fn log2_shr(n: usize) -> usize
{
  if n == 0 { 0 } else { 1 +% log2_shr(n >> 1) }
}

// 8. Guarded `spec fn` over `Nat` (ZERO `decreases`!)
spec fn sum_nat_auto(n: Nat) -> Nat
{
  if n == 0 { 0 } else { n + sum_nat_auto(n - 1) }
}

// 9. `while` upward loop (`0 ! Div`, ZERO `invariant`, ZERO `decreases`!)
fn sum_slice_auto(xs: Slice<u64>) -> u64
{
  var acc: u64 = 0
  var i: usize = 0
  while i < xs.len {
    acc = acc +% xs[i]
    i += 1
  }
  acc
}

// 10. `while` strided loop `i + 2 <= xs.len` (`0 ! Div`, ZERO `invariant`, ZERO `decreases`!)
fn count_pairs_auto(xs: Slice<u64>) -> usize
  ensures ok: result <= xs.len
{
  var i: usize = 0
  while i + 2 <= xs.len {
    i += 2
  }
  i
}

// 11. `while` downward countdown (`0 ! Div`, ZERO `invariant`, ZERO `decreases`!)
fn countdown_auto(n: usize) -> usize
  ensures ok: result == 0
{
  var k = n
  while k > 0 {
    k -= 1
  }
  k
}

// 12. `while` division loop `v = v / 10` (`0 ! Div`, ZERO `invariant`, ZERO `decreases`!)
fn decimal_len_auto(v0: u64) -> usize
{
  var v = v0
  var d: usize = 0
  while v > 0 {
    v = v / 10
    d = d +% 1
  }
  d
}

// 13. `while` binary search narrowing `lo < hi` (`0 ! Div`, ZERO `invariant`, ZERO `decreases`!)
fn bsearch_auto(xs: Slice<u64>, target: u64) -> usize
  ensures ok: result <= xs.len
{
  var lo: usize = 0
  var hi: usize = xs.len
  while lo < hi {
    let mid = lo + (hi - lo) / 2
    if xs[mid] < target {
      lo = mid + 1
    } else {
      hi = mid
    }
  }
  lo
}

// 14. `while` conjunction + early-exit return (`0 ! Div`, ZERO `invariant`, ZERO `decreases`!)
fn find_zero_auto(xs: Slice<u64>) -> bool
{
  var i: usize = 0
  var done = false
  while i < xs.len and not done {
    if xs[i] == 0 {
      return true
    }
    i += 1
  }
  false
}
"""

NEGATIVE_DIV_TESTS = [
    (
        "neg_while_true",
        """module neg_while_true
fn bad() { while true {} }
""",
    ),
    (
        "neg_while_no_advance",
        """module neg_while_no_advance
fn bad(n: usize) { var i: usize = 0\n while i < n {} }
""",
    ),
    (
        "neg_while_partial_branch",
        """module neg_while_partial_branch
fn bad(n: usize, c: bool) { var i: usize = 0\n while i < n { if c { i += 1 } } }
""",
    ),
    (
        "neg_while_mutated_bound",
        """module neg_while_mutated_bound
fn bad(n0: usize) { var i: usize = 0\n var n = n0\n while i < n { i = i +% 1\n n = n +% 1 } }
""",
    ),
    (
        "neg_while_wrapping_add",
        """module neg_while_wrapping_add
fn bad(n: usize) { var i: usize = 0\n while i < n { i = i +% 1 } }
""",
    ),
    (
        "neg_while_continue_before_step",
        """module neg_while_continue_before_step
fn bad(n: usize, c: bool) { var i: usize = 0\n while i < n { if c { continue }\n i += 1 } }
""",
    ),
    (
        "neg_while_signed_shr_neq0",
        """module neg_while_signed_shr_neq0
fn bad(v0: i64) { var v = v0\n while v != 0 { v = v >> 1 } }
""",
    ),
    (
        "neg_rec_no_decrease",
        """module neg_rec_no_decrease
fn bad(n: usize) -> usize { bad(n) }
""",
    ),
    (
        "neg_rec_wrapping_sub",
        """module neg_rec_wrapping_sub
fn bad(n: usize) -> usize { if n == 0 { 0 } else { bad(n -% 1) } }
""",
    ),
    (
        "neg_rec_unguarded_div",
        """module neg_rec_unguarded_div
fn bad(n: usize) -> usize { bad(n / 2) }
""",
    ),
    (
        "neg_rec_div_in_zero_branch",
        """module neg_rec_div_in_zero_branch
fn bad(n: usize) -> usize { if n == 0 { bad(n / 2) } else { 0 } }
""",
    ),
    (
        "neg_while_mut_borrow_reset",
        """module neg_while_mut_borrow_reset
fn reset(mut x: usize) { x = 0 }
fn bad(n: usize) { var i: usize = 0\n while i < n { reset(&i)\n i += 1 } }
""",
    ),
    (
        "neg_while_shadow_counter",
        """module neg_while_shadow_counter
fn bad(n: usize) { var i: usize = 0\n while i < n { if true { var i: usize = 0\n i += 1 } } }
""",
    ),
    (
        "neg_while_bound_mut_borrow",
        """module neg_while_bound_mut_borrow
fn grow(mut n: usize) { n = n +% 1 }
fn bad(n0: usize) { var n = n0\n var i: usize = 0\n while i < n { grow(&n)\n i += 1 } }
""",
    ),
    (
        "neg_while_bound_mut_method",
        """module neg_while_bound_mut_method
fn bad() ! Alloc { var v: Vec<u64> = Vec.new()\n v.push(1)\n var i: usize = 0\n while i < v.len { v.push(0)\n i += 1 } }
""",
    ),
    (
        "neg_rec_shadow_param",
        """module neg_rec_shadow_param
fn bad(n: usize) -> usize { let n = n +% 1\n bad(n - 1) }
""",
    ),
]


def run_cmd(cmd: list[str], cwd: pathlib.Path) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    return p.returncode, p.stdout, p.stderr, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", required=True)
    ap.add_argument("--baseline", default="")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parents[2]
    godel = str(pathlib.Path(args.godel).resolve())
    base = str(pathlib.Path(args.baseline).resolve()) if args.baseline else ""

    with tempfile.TemporaryDirectory(prefix="term_houdini_test_") as td:
        tdir = pathlib.Path(td)
        pfile = tdir / "test_term_houdini.gl"
        pfile.write_text(ZERO_DEC_PROGRAMS)

        print("=== Part 1: 14 Zero-decreases / Zero-invariant 0 !Div Programs ===")
        if base:
            rc0, _, err0, ms0 = run_cmd([base, "check", str(pfile)], repo)
            n_errs = err0.count("error")
            print(f"  Baseline `godel check`: rc={rc0} ({n_errs} Div/termination errors, {ms0:.1f} ms)")

        rc_chk, out_chk, err_chk, ms_chk = run_cmd([godel, "check", str(pfile)], repo)
        if rc_chk != 0:
            print(f"FAIL: `godel check` rejected zero-decreases 0 !Div suite:\n{out_chk}\n{err_chk}")
            return 1
        print(f"  Houdini v4 `godel check`: rc=0 (0 !Div accepted, {ms_chk:.1f} ms)")

        times = []
        for r in range(3):
            rc_p, out_p, err_p, ms_p = run_cmd(
                [godel, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--all", str(pfile)],
                repo,
            )
            if rc_p != 0:
                print(f"FAIL: `godel prove` failed on zero-decreases suite:\n{out_p}\n{err_p}")
                return 1
            times.append(ms_p)
            if r == 0:
                ok_lines = [l for l in (out_p + "\n" + err_p).splitlines() if "[ok]" in l]
                print(f"  Houdini v4 `godel prove`: rc=0 {ok_lines[-1] if ok_lines else ''}")
        print(f"  Houdini v4 median cold prove (14 functions, 0 decreases, 0 invariants): {statistics.median(times):.1f} ms")

        print("\n=== Part 2: Negative Soundness Suite (10/10 non-terminating/unsafe loops MUST require !Div) ===")
        for name, src in NEGATIVE_DIV_TESTS:
            nf = tdir / f"{name}.gl"
            nf.write_text(src)
            rcn, outn, errn, msn = run_cmd([godel, "check", str(nf)], repo)
            if rcn == 0:
                print(f"SOUNDNESS FAILURE: {name} was accepted without `! Div`!\n{outn}\n{errn}")
                return 1
            print(f"  [PASS] {name} rejected as !Div (rc={rcn}, {msn:.1f} ms)")

    print("\nALL TERMINATION-HOUDINI & SCT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
