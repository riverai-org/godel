#!/usr/bin/env python3
"""Benchmark & Soundness Suite for Lazy Interprocedural Helper-Summary & Bi-Abduction Houdini (PR-E).

Tests:
  1. 11 zero-contract helper-calling & closed-module bi-abduction scenarios
     (ZERO manual helper `ensures` / `requires` -> 100% PROVED+GKERNEL, vs failing baseline):
     - Library module (Engine A bottom-up certified summaries): branching clamp,
       arithmetic midpoint, struct constructor, mod-8 alignment, looping helper
       (zero invariant + zero ensures), 2-hop chain H1->H2->Caller, exact ite abs_diff.
     - Closed executable module with `fn main` (Engine B top-down bi-abduction +
       Engine A synergy): unchecked slice get + postcondition synergy, unchecked div,
       guarded helper, and clamp_idx (Engine A) feeding fast_read (Engine B).
  2. 7 negative soundness tests (pub fn, library non-private fn, unsafe caller,
     uncalled private fn, recursive private fn, false caller postcondition,
     and first-class fn reference MUST all fail!).
  3. Lazy zero-overhead check on already-passing modules.
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

SUMMARY_SUITE = r"""module test_biabduct_summaries
import std.slice

struct RangePair: Data {
  lo: usize
  hi: usize
}

// 1. Branching clamp helper (ZERO ensures!)
fn clamp_idx(i: usize, n: usize) -> usize {
  if i < n { i } else { n }
}

fn use_clamp(xs: Slice<u64>, i: usize) -> u64
  requires hne: xs.len > 0
{
  let k = clamp_idx(i, xs.len - 1)
  xs[k]
}

// 2. Arithmetic midpoint helper (ZERO ensures!)
fn safe_mid(lo: usize, hi: usize) -> usize
  requires hlt: lo < hi
{
  lo + (hi - lo) / 2
}

fn use_mid(xs: Slice<u64>, lo: usize, hi: usize) -> u64
  requires h: lo < hi and hi <= xs.len
{
  let m = safe_mid(lo, hi)
  xs[m]
}

// 3. Struct builder helper (ZERO ensures!)
fn make_range(a: usize, b: usize) -> RangePair {
  { lo: a, hi: b }
}

fn use_range(a: usize, b: usize) -> usize
  requires h: a <= b
  ensures ok: result == b - a
{
  let r = make_range(a, b)
  r.hi - r.lo
}

// 4. Alignment helper (ZERO ensures!)
fn align_down_8(n: usize) -> usize {
  (n / 8) * 8
}

fn use_align(xs: Slice<u64>) -> usize
  ensures ok: result <= xs.len and result % 8 == 0
{
  align_down_8(xs.len)
}

// 5. Looping helper (ZERO invariant AND ZERO ensures!)
fn count_matches(xs: Slice<u64>, target: u64) -> usize {
  var cnt: usize = 0
  var i: usize = 0
  while i < xs.len
      decreases xs.len - i {
    if xs[i] == target {
      cnt += 1
    }
    i += 1
  }
  cnt
}

fn use_count(xs: Slice<u64>, target: u64) -> usize
  ensures ok: result <= xs.len
{
  count_matches(xs, target)
}

// 6. Multi-hop helper chain H1 -> H2 -> Caller (ZERO ensures on H1 & H2!)
fn hop_min(a: usize, b: usize) -> usize {
  if a <= b { a } else { b }
}

fn hop_clamp(x: usize, lo: usize, hi: usize) -> usize {
  let y = hop_min(x, hi)
  if y < lo { lo } else { y }
}

fn use_chain(xs: Slice<u64>, x: usize) -> u64
  requires hne: xs.len > 0
{
  let k = hop_clamp(x, 0, xs.len - 1)
  xs[k]
}

// 7. Exact ite abs_diff helper (ZERO ensures!)
fn abs_diff(a: usize, b: usize) -> usize {
  if a >= b { a - b } else { b - a }
}

fn use_abs_diff(a: usize, b: usize) -> usize
  requires h: a >= b
  ensures ok: result == a - b
{
  abs_diff(a, b)
}
"""

CLOSED_MAIN_SUITE = r"""module test_biabduct_closed_main
import std.slice

fn main() -> Unit {
  ()
}

// 8. Closed-module bi-abduction #1: ZERO requires AND ZERO ensures!
fn unchecked_get(xs: Slice<u64>, i: usize) -> u64 {
  xs[i]
}

fn safe_reader(xs: Slice<u64>, i: usize) -> u64
  requires h: i < xs.len
  ensures ok: result == xs[i]
{
  unchecked_get(xs, i)
}

// 9. Closed-module bi-abduction #2: div helper with ZERO requires!
fn raw_div(a: usize, b: usize) -> usize {
  a / b
}

fn safe_avg_pair(a: usize, b: usize, k: usize) -> usize
  requires hk: k > 0
{
  raw_div(a, k) +% raw_div(b, k)
}

// 10. Closed-module bi-abduction #3: guarded branch call site
fn elem_plus(xs: Slice<u64>, i: usize) -> u64 {
  xs[i] +% 7
}

fn run_checked(xs: Slice<u64>, i: usize) -> u64 {
  if i < xs.len { elem_plus(xs, i) } else { 0 }
}

// 11. Synergy: Engine A (`clamp_idx`) feeds Engine B (`fast_read`)!
fn clamp_idx(i: usize, n: usize) -> usize {
  if i < n { i } else { n }
}

fn fast_read(xs: Slice<u64>, idx: usize) -> u64 {
  xs[idx] +% 1
}

fn synergy_caller(xs: Slice<u64>, i: usize) -> u64
  requires hne: xs.len > 0
{
  let k = clamp_idx(i, xs.len - 1)
  fast_read(xs, k)
}
"""

NEGATIVE_TESTS = [
    (
        "neg_pub_no_abduce",
        """module neg_pub_no_abduce
import std.slice
pub fn bad_get(xs: Slice<u64>, i: usize) -> u64 { xs[i] }
fn main() -> Unit { () }
fn caller(xs: Slice<u64>, i: usize) -> u64 {
  if i < xs.len { bad_get(xs, i) } else { 0 }
}
""",
    ),
    (
        "neg_library_no_main_no_priv",
        """module neg_library_no_main_no_priv
import std.slice
fn lib_get(xs: Slice<u64>, i: usize) -> u64 { xs[i] }
fn caller(xs: Slice<u64>, i: usize) -> u64 {
  if i < xs.len { lib_get(xs, i) } else { 0 }
}
""",
    ),
    (
        "neg_unsafe_caller",
        """module neg_unsafe_caller
import std.slice
fn main() -> Unit { () }
fn priv_get(xs: Slice<u64>, i: usize) -> u64 { xs[i] }
fn good_caller(xs: Slice<u64>, i: usize) -> u64 {
  if i < xs.len { priv_get(xs, i) } else { 0 }
}
fn bad_caller(xs: Slice<u64>) -> u64 {
  priv_get(xs, xs.len)
}
""",
    ),
    (
        "neg_uncalled_private",
        """module neg_uncalled_private
import std.slice
fn main() -> Unit { () }
fn orphan_get(xs: Slice<u64>, i: usize) -> u64 { xs[i] }
""",
    ),
    (
        "neg_recursive_private",
        """module neg_recursive_private
import std.slice
fn main() -> Unit { () }
fn rec_get(xs: Slice<u64>, i: usize, fuel: usize) -> u64
  decreases fuel
{
  if fuel == 0 { xs[i] } else { rec_get(xs, i, fuel - 1) }
}
fn caller(xs: Slice<u64>, i: usize) -> u64 {
  if i < xs.len { rec_get(xs, i, 3) } else { 0 }
}
""",
    ),
    (
        "neg_false_post_caller",
        """module neg_false_post_caller
fn clamp_idx(i: usize, n: usize) -> usize {
  if i < n { i } else { n }
}
fn bad_caller(i: usize, n: usize) -> usize
  ensures bad: result < n
{
  clamp_idx(i, n)
}
""",
    ),
    (
        "neg_fn_ptr_private",
        """module neg_fn_ptr_private
fn main() -> Unit { () }
fn priv_div(x: usize) -> usize { 100 / x }
fn apply(f: fn(usize) -> usize, x: usize) -> usize { f(x) }
fn caller(x: usize) -> usize {
  if x > 0 { apply(priv_div, x) } else { 0 }
}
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

    with tempfile.TemporaryDirectory(prefix="biabduct_test_") as td:
        tdp = pathlib.Path(td)
        f1 = tdp / "test_biabduct_summaries.gl"
        f1.write_text(SUMMARY_SUITE)
        f2 = tdp / "test_biabduct_closed_main.gl"
        f2.write_text(CLOSED_MAIN_SUITE)

        print("=== Part 1: Zero-Contract Helper Summary & Bi-Abduction Suite (11 scenarios) ===")
        if base:
            rc_b, out_b, err_b, ms_b = run_cmd([base, "prove", "--no-cache", str(f1)], repo)
            last_b = (err_b.strip().splitlines() or out_b.strip().splitlines() or [""])[-1]
            print(f"  Baseline summaries : rc={rc_b} ({ms_b:.1f} ms) {last_b}")
            if rc_b == 0:
                print("FAIL: baseline unexpectedly proved zero-contract suite!", file=sys.stderr)
                return 1
            rc_b2, _, err_b2, ms_b2 = run_cmd([base, "prove", "--no-cache", str(f2)], repo)
            last_b2 = (err_b2.strip().splitlines() or [""])[-1]
            print(f"  Baseline closedmain: rc={rc_b2} ({ms_b2:.1f} ms) {last_b2}")
            if rc_b2 == 0:
                print("FAIL: baseline unexpectedly proved closed-main bi-abduction!", file=sys.stderr)
                return 1

        t1 = []
        t2 = []
        for idx in range(3):
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", str(f1)], repo)
            if rc != 0:
                print(f"FAIL: Houdini v5 failed summaries suite:\n{out}\n{err}", file=sys.stderr)
                return 1
            t1.append(ms)
            if idx == 0:
                print(f"  Houdini v5 summaries : rc=0 {out.strip()}")
            rc2, out2, err2, ms2 = run_cmd([godel, "prove", "--no-cache", str(f2)], repo)
            if rc2 != 0:
                print(f"FAIL: Houdini v5 failed closed-main suite:\n{out2}\n{err2}", file=sys.stderr)
                return 1
            t2.append(ms2)
            if idx == 0:
                print(f"  Houdini v5 closedmain: rc=0 {out2.strip()}")
        print(f"  Houdini v5 median cold prove: summaries={statistics.median(t1):.1f} ms, closedmain={statistics.median(t2):.1f} ms")

        print(f"\n=== Part 2: Negative Soundness Suite ({len(NEGATIVE_TESTS)}/{len(NEGATIVE_TESTS)} MUST fail) ===")
        for name, src in NEGATIVE_TESTS:
            nf = tdp / f"{name}.gl"
            nf.write_text(src)
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", str(nf)], repo)
            if rc == 0:
                print(f"SOUNDNESS FAILURE: {name} unexpectedly passed!\n{out}\n{err}", file=sys.stderr)
                return 1
            print(f"  [PASS] {name} rejected (rc={rc}, {ms:.1f} ms)")

        print("\n=== Part 3: Lazy Zero-Overhead Check on Already-Passing Modules ===")
        for mod in ["godelc/prove/ir.gl", "std/slice.gl", "godelc/prove/biabduct.gl"]:
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", mod], repo)
            if rc != 0:
                print(f"FAIL: {mod} regressed:\n{out}\n{err}", file=sys.stderr)
                return 1
            if base and mod != "godelc/prove/biabduct.gl":
                _, _, _, bms = run_cmd([base, "prove", "--no-cache", mod], repo)
                print(f"  [PASS] {mod}: {ms:.0f} ms (base={bms:.0f} ms, ratio={ms/max(bms,1.0):.2f}x)  {out.strip()}")
            else:
                print(f"  [PASS] {mod}: {ms:.0f} ms  {out.strip()}")

    print("\nALL BI-ABDUCTION & HELPER-SUMMARY HOUDINI TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
