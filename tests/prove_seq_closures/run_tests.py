#!/usr/bin/env python3
"""End-to-end regression suite for W13-B:
  1. std.seq closure safety obligations (P0-4)
  2. Idiomatic <T: Eq> trait-bound diagnostics (P0-10a)
  3. Source-named loop havoc variables in prover counterexamples
  4. Soundness must-fail regression tests for Rev-W13B P0-1..P0-4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)


def expect_prove_fail(
    godel: str, tdir: Path, name: str, src: str, must_contain: list[str], failures: list[str]
) -> None:
    p_file = tdir / f"{name}.gl"
    p_file.write_text(src, encoding="utf-8")
    p = run_cmd([godel, "prove", "--no-cache", str(p_file)])
    out = p.stdout + p.stderr
    if p.returncode == 0:
        failures.append(f"{name}: expected prove failure, got rc=0:\n{out}")
        return
    for tok in must_contain:
        if tok not in out:
            failures.append(f"{name}: expected {tok!r} in output, got:\n{out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=str(ROOT / "bin" / "godel"))
    args = ap.parse_args()
    godel = args.godel

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="prove-seq-closures-") as td:
        tdir = Path(td)

        # 1. Core std.seq negative tests
        expect_prove_fail(
            godel,
            tdir,
            "bad_map",
            """module bad_map
import std.seq

pub fn seq_map_bad(xs: Slice<u64>, lut: Slice<u64>) -> u64 {
  xs.map(x => lut[x as usize]).sum_wrap()
}
""",
            ["bounds.index", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_foreach",
            """module bad_foreach
import std.seq

pub fn mark_flags_bad(xs: Slice<usize>, mut flags: Slice<bool>) {
  xs.for_each(x => { flags[x] = true })
}
""",
            ["bounds.slice_set", "refuted"],
            failures,
        )

        # 2. Positive std.seq tests (including valid early-return guard)
        good_seq = tdir / "good_seq.gl"
        good_seq.write_text(
            """module good_seq
import std.seq

pub fn seq_map_good(xs: Slice<u64>, lut: Slice<u64>) -> u64
  requires forall (i: usize) => i < xs.len ==> (xs[i] as usize) < lut.len
{
  xs.map(x => lut[x as usize]).sum_wrap()
}

pub fn range_map_good(xs: Slice<u64>) -> u64 {
  (0..xs.len).map(i => xs[i]).sum_wrap()
}

pub fn mark_flags(xs: Vec<usize>, mut flags: Slice<bool>)
  ensures flags.len == old(flags).len
{
  xs[..].for_each(x => { if x < flags.len { flags[x] = true } })
}

pub fn enum_copy(xs: Slice<u64>, mut dst: Slice<u64>)
  requires dst.len >= xs.len
  ensures dst.len == old(dst).len
{
  xs.enumerate().for_each(((i, x)) => { dst[i] = x })
}

pub fn incl_range_good(xs: Slice<u64>) -> u64
  requires xs.len > 0
{
  var acc: u64 = 0
  (0..=xs.len - 1).for_each(i => { acc = acc +% xs[i] })
  acc
}

pub fn filter_map_good(xs: Slice<usize>, lut: Slice<u64>) -> u64 {
  xs.filter(x => x < lut.len).map(x => lut[x]).sum_wrap()
}

pub fn fold_counter_good(xs: Slice<u64>) -> usize {
  xs.fold(0usize, (acc, x) => if x > 0u64 { acc + 1usize } else { acc })
}

pub fn early_return_div_good(xs: Slice<u64>) -> u64 {
  xs.map(x => {
    if x == 0u64 { return 0u64 }
    100u64 / x
  }).sum_wrap()
}
""",
            encoding="utf-8",
        )
        p = run_cmd([godel, "prove", "--no-cache", str(good_seq)])
        out = p.stdout + p.stderr
        if p.returncode != 0 or "[ok]" not in out:
            failures.append(f"good_seq expected [ok], got rc={p.returncode}:\n{out}")

        # 3. P0-10a <T: Eq> diagnostic
        bad_eq = tdir / "bad_eq.gl"
        bad_eq.write_text(
            """module bad_eq

pub fn eq_generic<T>(a: T, b: T) -> bool = a == b
""",
            encoding="utf-8",
        )
        p = run_cmd([godel, "check", str(bad_eq)])
        out = p.stdout + p.stderr
        if (
            p.returncode == 0
            or "`==`" not in out
            or "<T: Eq>" not in out
            or "[Eq T]" in out
            or "`=` compares" in out
        ):
            failures.append(f"bad_eq expected `==` and <T: Eq> without [Eq T], got:\n{out}")

        # 4. Source-named loop havoc vars
        bad_loop = tdir / "bad_loop.gl"
        bad_loop.write_text(
            """module bad_loop

pub fn bad_loop(n: usize) -> usize
  ensures result == 999
{
  var acc: usize = 0
  var idx: usize = 0
  while idx < n
      decreases n - idx {
    acc = acc +% 1
    idx = idx + 1
  }
  acc
}
""",
            encoding="utf-8",
        )
        p = run_cmd([godel, "prove", "--no-cache", str(bad_loop)])
        out = p.stdout + p.stderr
        if p.returncode == 0 or "acc_exit_" not in out or "idx_exit_" not in out:
            failures.append(f"bad_loop expected acc_exit_/idx_exit_ in cex, got:\n{out}")

        # 5. Rev-W13B P0-1 must-fail: closure-local return in for_each & fold
        expect_prove_fail(
            godel,
            tdir,
            "bug_foreach_ret",
            """module bug_foreach_ret
import std.seq

pub fn bug_foreach_ret() -> usize
  ensures result == 0usize
{
  var bad = 0usize
  (0..10).for_each(_i => {
    bad = 999usize
    return ()
  })
  bad
}
""",
            ["ensures"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_fold_cond_ret",
            """module bug_fold_cond_ret
import std.seq

pub fn bug_fold_cond_ret(xs: Slice<u64>) -> usize
  ensures result == 0usize
{
  xs.fold(0usize, (acc, x) => {
    if x == 1u64 { return 999usize }
    acc
  })
}
""",
            ["ensures"],
            failures,
        )

        # 6. Rev-W13B P0-2 must-fail: chained take / filter / enumerate / rev
        expect_prove_fail(
            godel,
            tdir,
            "bug_range_take_len",
            """module bug_range_take_len
import std.seq

pub fn bug_range_take_len() -> usize ! Alloc {
  let ys = (0..100).take(5).map(x => x).to_vec()
  ys[99]
}
""",
            ["bounds.index"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_filter_take_align",
            """module bug_filter_take_align
import std.seq

pub fn bug_filter_take_align(xs: Slice<u64>) -> u64
  requires xs.len >= 2
{
  xs.filter(x => x > 50u64).take(1).map(_x => {
    if xs[0] <= 50u64 { 1u64 / 0u64 } else { 1u64 }
  }).sum_wrap()
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_filter_enum_align",
            """module bug_filter_enum_align
import std.seq

pub fn bug_filter_enum_align(xs: Slice<u64>) -> u64 {
  xs.filter(x => x > 50u64).enumerate().map(((i, x)) => {
    if xs[i] != x { 1u64 / 0u64 } else { 1u64 }
  }).sum_wrap()
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_rev_enum_align",
            """module bug_rev_enum_align
import std.seq

pub fn bug_rev_enum_align(xs: Slice<u64>) -> u64 {
  xs.rev().enumerate().map(((i, x)) => {
    if xs[i] != x { 1u64 / 0u64 } else { 1u64 }
  }).sum_wrap()
}
""",
            ["div.nonzero"],
            failures,
        )

        # 7. Rev-W13B P0-3 must-fail: VckSub compound PsInt / overflow exploits
        expect_prove_fail(
            godel,
            tdir,
            "diff_neg_er",
            """module diff_neg_er

pub fn diff_neg_er(u: u64, xs: Slice<u64>, ys: Slice<u64>) -> u64 {
  u - (xs.len - ys.len)
}
""",
            ["range.sub"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "diff_big_el",
            """module diff_big_el

pub fn diff_big_el(r: u64) -> u64
  requires r == 0u64
{
  let big = 4_000_000_000 * 5_000_000_000
  big - r
}
""",
            ["range.sub"],
            failures,
        )

        # 8. Rev-W13B P0-4 must-fail: overwritten var invalidation in post-assumes
        expect_prove_fail(
            godel,
            tdir,
            "exploit_slice_oob",
            """module exploit_slice_oob

fn check_same_len(a: Slice<u64>, b: Slice<u64>)
  requires a.len == b.len
  ensures a.len == b.len
{}

pub fn exploit_slice_oob(mut xs: Vec<u64>, other: Vec<u64>) -> usize ! Alloc
  ensures xs.len == old(xs).len
{
  let snap = xs.clone()
  var tmp = other.clone()
  for _i in 0..1 {
    xs = tmp
    tmp = snap.clone()
    if tmp.len == snap.len {
      check_same_len(tmp[..], snap[..])
    }
  }
  xs.len
}
""",
            ["ensures"],
            failures,
        )

        # 9. Rev-W13B round-2 P0 must-fail: zero-arg impl method vs field, SkAssign return, inner for-loop return
        expect_prove_fail(
            godel,
            tdir,
            "exploit_dot_method",
            """module exploit_dot_method

struct Boxed { mag: u64 }
struct Signed { v: i64 }

impl Signed {
  pub fn mag(self) -> i64 = self.v
}

pub fn exploit_dot_method(x: i64) -> u64 {
  let o: Option<Signed> = Some(Signed { v: x })
  match o {
    Some(s) => {
      if s.mag < 0i64 { 1u64 / 0u64 } else { 1u64 }
    }
    None => 0u64
  }
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "exploit_assign_ret",
            """module exploit_assign_ret
import std.seq

pub fn exploit_assign_ret() -> usize
  ensures result == 0usize
{
  var bad = 0usize
  (0..5).for_each(_i => {
    bad = {
      bad = 999usize
      return ()
      0usize
    }
  })
  bad
}
""",
            ["ensures"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "exploit_for_inv_ret",
            """module exploit_for_inv_ret
import std.seq

pub fn exploit_for_inv_ret() -> usize
  ensures result == 0usize
{
  var bad = 0usize
  (0..1).for_each(_i => {
    for j in 0..5
        invariant h: bad == 0usize {
      if j == 0 {
        bad = 999usize
        return ()
      }
    }
  })
  bad
}
""",
            ["h"],
            failures,
        )

        # 10. Filter must conditionally guard for_each/fold and clear preds across enumerate
        expect_prove_fail(
            godel,
            tdir,
            "bug_filter_foreach_count",
            """module bug_filter_foreach_count
import std.seq

pub fn bug_filter_foreach_count(xs: Slice<u64>) -> usize
  ensures result == xs.len
{
  var n = 0usize
  xs.filter(x => x > 5u64).for_each(_x => { n = n +% 1usize })
  n
}
""",
            ["ensures"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_filter_fold_count",
            """module bug_filter_fold_count
import std.seq

pub fn bug_filter_fold_count(xs: Slice<u64>) -> usize
  ensures result == xs.len
{
  xs.filter(x => x > 5u64).fold(0usize, (acc, _x) => acc +% 1usize)
}
""",
            ["ensures"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_filter_enumerate_pred",
            """module bug_filter_enumerate_pred
import std.seq

pub fn bug_filter_enumerate_pred(xs: Slice<u64>) -> u64 {
  xs.filter(x => x > 5u64).enumerate().map(((_i, x)) => {
    if x <= 5u64 { 1u64 / 0u64 } else { 1u64 }
  }).sum_wrap()
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_rev_order",
            """module bug_rev_order
import std.seq

pub fn bug_rev_order(xs: Slice<u64>) -> u64
  requires xs.len == 2 and xs[0] == 1u64 and xs[1] == 2u64
  ensures result == 12u64
{
  var s = 0u64
  xs.rev().for_each(x => { s = s *% 10u64 +% x })
  s
}
""",
            ["ensures"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_take_foreach_overiter",
            """module bug_take_foreach_overiter
import std.seq

pub fn bug_take_foreach_overiter() -> usize
  ensures result == 95usize
{
  var n = 0usize
  (5..100).take(2).for_each(_x => { n = n +% 1usize })
  n
}
""",
            ["ensures"],
            failures,
        )

        # 11. W14-C PR #450 soundness polish: rev().enumerate()/zip() and filter snapshot on outer mutation
        expect_prove_fail(
            godel,
            tdir,
            "bug_rev_enum_order",
            """module bug_rev_enum_order
import std.seq

pub fn bug_rev_enum_order(xs: Slice<u64>) -> u64
  requires xs.len == 2 and xs[0] == 1u64 and xs[1] == 2u64
  ensures result == 12u64
{
  var s = 0u64
  xs.rev().enumerate().for_each(((_i, x)) => { s = s *% 10u64 +% x })
  s
}
""",
            ["ensures"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_rev_zip_order",
            """module bug_rev_zip_order
import std.seq

pub fn bug_rev_zip_order(xs: Slice<u64>, ys: Slice<u64>) -> u64
  requires xs.len == 2 and xs[0] == 1u64 and xs[1] == 2u64
  requires ys.len == 2 and ys[0] == 1u64 and ys[1] == 2u64
{
  xs.rev().zip(ys).map(((x, y)) => {
    if x != y { 1u64 / 0u64 } else { 1u64 }
  }).sum_wrap()
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_filter_mut_capture",
            """module bug_filter_mut_capture
import std.seq

pub fn bug_filter_mut_capture(xs: Slice<u64>) -> u64 {
  var k: u64 = 5u64
  var r: u64 = 0u64
  xs.filter(x => x > k).for_each(x => {
    r = 1u64 / (x -% k)
    k = x +% 1u64
  })
  r
}
""",
            ["div.nonzero"],
            failures,
        )

        good_filter_snap = tdir / "good_filter_snap.gl"
        good_filter_snap.write_text(
            """module good_filter_snap
import std.seq

pub fn filter_mut_snapshot_good(xs: Slice<u64>) -> u64 {
  var k: u64 = 5u64
  var r: u64 = 0u64
  xs.filter(x => x > k).for_each(x => {
    r = 1u64 / x
    k = x +% 1u64
  })
  r
}
""",
            encoding="utf-8",
        )
        p = run_cmd([godel, "prove", "--no-cache", str(good_filter_snap)])
        out = p.stdout + p.stderr
        if p.returncode != 0 or "[ok]" not in out:
            failures.append(f"good_filter_snap expected [ok], got rc={p.returncode}:\n{out}")

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("[ok] prove_seq_closures: 26/26 end-to-end & P0 soundness checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
