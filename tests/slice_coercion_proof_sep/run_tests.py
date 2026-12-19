#!/usr/bin/env python3
"""E2E test suite for W3A-3: Auto-Borrow Slice<T> Coercion & Proof Separation."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def expect_ok(name: str, res: subprocess.CompletedProcess[str]) -> None:
    if res.returncode != 0:
        raise AssertionError(
            f"[{name}] expected exit 0, got {res.returncode}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def expect_fail(name: str, res: subprocess.CompletedProcess[str], needle: str = "") -> None:
    if res.returncode == 0:
        raise AssertionError(
            f"[{name}] expected non-zero exit, got 0\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    combined = res.stdout + "\n" + res.stderr
    if needle and needle not in combined:
        raise AssertionError(
            f"[{name}] expected {needle!r} in output\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def test_struct_defaults_and_inits(godel: str, tmp: Path) -> None:
    src = """\
module test_struct_defaults
import std.slice.*
import std.vec.*

view struct Opts {
  count: usize = 0
  deps: Slice<str> = []
  tags: Slice<str> = ["default"]
}

pub fn mk_valid(v: Vec<str>, n: usize) -> Opts {
  let o = Opts { count: n + 1, deps: v, .. }
  o
}

test "struct Slice<str> defaults and initializers without [..]" {
  let o0: Opts = { .. }
  assert_eq(o0.deps.len, 0usize)
  assert_eq(o0.tags.len, 1usize)
  assert_eq(o0.tags[0], "default")

  let o1 = Opts { deps: [], .. }
  assert_eq(o1.deps.len, 0usize)
  assert_eq(o1.tags[0], "default")

  let o2 = Opts { deps: ["a", "b"], tags: ["t"], .. }
  assert_eq(o2.deps.len, 2usize)
  assert_eq(o2.deps[0], "a")
  assert_eq(o2.deps[1], "b")
  assert_eq(o2.tags[0], "t")

  let v: Vec<str> = Vec.new().push("x").push("y").push("z")
  let ov = mk_valid(v, 4usize)
  assert_eq(ov.count, 5usize)
  assert_eq(ov.deps.len, 3usize)
  assert_eq(ov.deps[0], "x")
  let o3 = Opts { deps: v, .. }
  assert_eq(o3.deps.len, 3usize)
  assert_eq(o3.deps[0], "x")
  assert_eq(o3.deps[2], "z")
  assert_eq(v.len, 3usize)

  let a: [str; 2] = ["p", "q"]
  let o4 = Opts { deps: a, .. }
  assert_eq(o4.deps.len, 2usize)
  assert_eq(o4.deps[0], "p")
  assert_eq(o4.deps[1], "q")

  let o5 = { ...o0, deps: v }
  assert_eq(o5.deps.len, 3usize)
  assert_eq(o5.deps[0], "x")
}
"""
    p = tmp / "struct_defaults.gl"
    p.write_text(src)
    expect_ok("struct_defaults test", run_cmd([godel, "test", str(p)]))


def test_slice_arg_coercion_and_prove(godel: str, tmp: Path) -> None:
    src = """\
module test_slice_coercion_prove
import std.classes
import std.slice.*
import std.vec.*

fn slice_len(xs: Slice<i64>) -> usize
  ensures result == xs.len
{
  xs.len
}

fn first_elem(xs: Slice<i64>) -> i64
  requires xs.len > 0
  ensures result == xs[0]
{
  xs[0]
}

fn gen_len<a>(xs: Slice<a>) -> usize
  ensures result == xs.len
{
  xs.len
}

fn apply_higher<T>(f: T -> usize, x: T) -> usize = f(x)

fn head_slice_tail(v: Vec<i64>) -> Slice<i64> { v }
fn head_slice_ret(v: Vec<i64>) -> Slice<i64> { return v }
fn wrap_opt_vec(v: Vec<i64>) -> Slice<i64>? = Some(v)

pub fn proved_literal_slice() -> usize
  ensures result == 3
{
  slice_len([1, 2, 3])
}

pub fn proved_repeat_slice() -> usize
  ensures result == 4
{
  slice_len([9i64; 4])
}

pub fn proved_array_slice() -> i64
  ensures result == 10
{
  let a: [i64; 3] = [10, 20, 30]
  first_elem(a)
}

pub fn proved_vec_slice(v: Vec<i64>) -> usize
  ensures result == v.len
{
  slice_len(v)
}

pub fn proved_vec_first(v: Vec<i64>) -> i64
  requires v.len > 0
  ensures result == v[0]
{
  first_elem(v)
}

test "auto-borrow coercion across literals, arrays, Vecs, generics, let, return, and Option" {
  let a: [i64; 3] = [10, 20, 30]
  let v: Vec<i64> = Vec.new().push(10).push(20).push(30)

  assert_eq(slice_len([1, 2, 3]), 3usize)
  assert_eq(slice_len([7i64; 5]), 5usize)
  assert_eq(slice_len(a), 3usize)
  assert_eq(slice_len(v), 3usize)
  assert_eq(first_elem(a), 10i64)
  assert_eq(first_elem(v), 10i64)
  assert_eq(gen_len(a), 3usize)
  assert_eq(gen_len(v), 3usize)
  assert_eq(apply_higher(slice_len, v), 3usize)
  assert_eq(apply_higher(slice_len, a), 3usize)

  let ht = head_slice_tail(v)
  let hr = head_slice_ret(v)
  assert_eq(ht[0], 10i64)
  assert_eq(hr[0], 10i64)
  match wrap_opt_vec(v) {
    Some(s) => assert_eq(s[0], 10i64)
    None => assert_eq(true, false)
  }

  // Explicit let binding borrows without moving v, and reading elements succeeds
  let sa: Slice<i64> = a
  let sv: Slice<i64> = v
  assert_eq(sa.len, 3usize)
  assert_eq(sa[0], 10i64)
  assert_eq(sv.len, 3usize)
  assert_eq(sv[0], 10i64)
  assert_eq(v.len, 3usize)
  assert_eq(v[0], 10i64)

  // Legacy [..] syntax stays 100% compatible
  assert_eq(slice_len(v[..]), 3usize)
  assert_eq(slice_len(a[..]), 3usize)
}
"""
    p = tmp / "slice_coercion_prove.gl"
    p.write_text(src)
    expect_ok("slice_coercion_prove test", run_cmd([godel, "test", str(p)]))
    expect_ok("slice_coercion_prove prove", run_cmd([godel, "prove", "--no-cache", str(p)]))


def test_branch_and_block_slice_expected_type(godel: str, tmp: Path) -> None:
    src = """\
module test_branch_slice_exp
import std.slice.*
import std.vec.*

view struct Opts {
  deps: Slice<str> = []
}

fn take_slice(xs: Slice<i64>) -> i64
  requires xs.len > 0
{
  xs[0] + (xs.len as i64)
}

test "preserve Slice<T> expected type across if, match, and block expressions" {
  let c1 = true
  let c2 = false

  let o1: Slice<i64>? = Some(if c1 { [1, 2] } else { [3, 4, 5] })
  match o1 {
    Some(s) => {
      assert_eq(s.len, 2usize)
      assert_eq(s[0], 1i64)
    }
    None => assert_eq(true, false)
  }
  let o2: Slice<i64>? = Some(if c2 { [1, 2] } else { [3, 4, 5] })
  match o2 {
    Some(s) => {
      assert_eq(s.len, 3usize)
      assert_eq(s[0], 3i64)
    }
    None => assert_eq(true, false)
  }

  let opt1 = Opts { deps: if c1 { ["a"] } else { ["b", "c"] } }
  assert_eq(opt1.deps.len, 1usize)
  assert_eq(opt1.deps[0], "a")
  let opt2 = Opts { deps: if c2 { ["a"] } else { ["b", "c"] } }
  assert_eq(opt2.deps.len, 2usize)
  assert_eq(opt2.deps[0], "b")
  assert_eq(opt2.deps[1], "c")

  let v: Vec<i64> = Vec.new().push(100).push(200)
  assert_eq(take_slice(if c1 { v } else { [7, 8, 9] }), 102i64)
  assert_eq(take_slice(if c2 { v } else { [7, 8, 9] }), 10i64)

  let s_blk: Slice<i64> = {
    let x = 42i64
    [x, 99i64]
  }
  assert_eq(s_blk.len, 2usize)
  assert_eq(s_blk[0], 42i64)
  assert_eq(s_blk[1], 99i64)

  let tag: u64 = 1u64
  let s_match: Slice<i64> = match tag {
    0u64 => [10i64]
    _ => [20i64, 30i64]
  }
  assert_eq(s_match.len, 2usize)
  assert_eq(s_match[0], 20i64)

  // Dynamic branch choosing an enclosing-scope Vec<i64> coerced to Slice<i64> at call site
  let _churn1: Vec<i64> = Vec.new().push(901).push(902)
  let _churn2: Vec<i64> = Vec.new().push(903).push(904)
  let chosen =
    if tag == 99u64 { Vec.new().push(11).push(22) } else { Vec.new().push(33).push(44) }
  assert_eq(take_slice(chosen), 35i64)
}
"""
    p = tmp / "branch_slice_exp.gl"
    p.write_text(src)
    expect_ok("branch_slice_exp test", run_cmd([godel, "test", str(p)]))


def test_vec_and_array_dot_methods(godel: str, tmp: Path) -> None:
    src = """\
module test_dot_methods
import std.classes
import std.ord.*
import std.seq
import std.slice.*
import std.text.*
import std.vec.*

test "std.seq and Slice dot-methods work directly on Vec<T> and [T; N]" {
  let my_vec: Vec<i64> = Vec.new().push(1).push(2).push(3).push(4)
  let out = my_vec.map(x => x + 1).filter(x => x > 2).to_vec()
  assert_eq(out.len, 3usize)
  assert_eq(out[0], 3i64)
  assert_eq(out[1], 4i64)
  assert_eq(out[2], 5i64)

  assert_eq([10, 20, 30].any(x => x == 20), true)
  assert_eq([10, 20, 30].all(x => x > 5), true)
  assert_eq([10, 20, 30].fold(0i64, (acc, x) => acc + x), 60i64)

  assert_eq(my_vec.contains(3i64), true)
  assert_eq(my_vec.contains(99i64), false)
  assert_eq(my_vec.binary_search(3i64), Some(2usize))

  let arr: [i64; 3] = [10, 20, 30]
  assert_eq(arr.contains(20i64), true)
  assert_eq(arr.binary_search(30i64), Some(2usize))

  let b1: Vec<u8> = Vec.from_slice("hello world".as_bytes())
  let b2: Vec<u8> = Vec.from_slice("hello world".as_bytes())
  assert_eq(b1.eq(b2), true)
  assert_eq(b1.starts_with("hello".as_bytes()), true)
  assert_eq(b1.find("world".as_bytes()), Some(6usize))

  let ab: [u8; 3] = [1u8, 2u8, 3u8]
  assert_eq(ab.starts_with([1u8, 2u8]), true)

  var mut_v: Vec<i64> = Vec.new().push(30).push(10).push(20)
  mut_v.sort()
  assert_eq(mut_v[0], 10i64)
  assert_eq(mut_v[1], 20i64)
  assert_eq(mut_v[2], 30i64)
}
"""
    p = tmp / "dot_methods.gl"
    p.write_text(src)
    expect_ok("dot_methods test", run_cmd([godel, "test", str(p)]))


def test_reject_mut_slice_rvalue(godel: str, tmp: Path) -> None:
    cases = [
        (
            "mut_rvalue_amp",
            """\
module bad_mut1
fn f(mut xs: Slice<i64>) -> usize = xs.len
pub fn main() -> usize = f(&[1, 2, 3])
""",
            "must be a `var`",
        ),
        (
            "mut_rvalue_no_amp",
            """\
module bad_mut2
fn f(mut xs: Slice<i64>) -> usize = xs.len
pub fn main() -> usize = f([1, 2, 3])
""",
            "write the argument as `&x`",
        ),
        (
            "mut_method_on_rvalue_array",
            """\
module bad_mut3
import std.ord.*
import std.slice.*
pub fn main() {
  [3i64, 1i64, 2i64].sort()
}
""",
            "mutates its receiver",
        ),
        (
            "mut_method_on_immutable_vec",
            """\
module bad_mut4
import std.slice.*
import std.vec.*
pub fn main() ! Alloc {
  let v: Vec<i64> = Vec.new().push(3).push(1)
  v.reverse()
}
""",
            "mutates its receiver",
        ),
    ]
    for name, src, needle in cases:
        p = tmp / f"{name}.gl"
        p.write_text(src)
        expect_fail(name, run_cmd([godel, "check", str(p)]), needle)


def test_reject_lifetime_escapes_and_v4_borrows(godel: str, tmp: Path) -> None:
    cases = [
        (
            "escape_param_array_opt",
            """\
module bad_esc_arr
fn wrap_opt_arr(a: [i64; 3]) -> Slice<i64>? = Some(a)
pub fn main() -> i64 {
  let a: [i64; 3] = [10, 20, 30]
  match wrap_opt_arr(a) { Some(s) => s[0], None => 0 }
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_local_vec_return",
            """\
module bad_esc_local_vec_ret
import std.vec.*
fn f() -> Slice<i64> ! Alloc {
  let v: Vec<i64> = Vec.new().push(1)
  return v
}
pub fn main() -> i64 ! Alloc { let s = f(); s[0] }
""",
            "borrow.view-escape",
        ),
        (
            "escape_local_vec_tail",
            """\
module bad_esc_local_vec_tail
import std.vec.*
fn f() -> Slice<i64> ! Alloc {
  let v: Vec<i64> = Vec.new().push(1)
  v
}
pub fn main() -> i64 ! Alloc { let s = f(); s[0] }
""",
            "borrow.view-escape",
        ),
        (
            "escape_own_vec",
            """\
module bad_esc_own_vec
import std.vec.*
fn f(own v: Vec<i64>) -> Slice<i64> { v }
pub fn main() -> i64 ! Alloc {
  let v: Vec<i64> = Vec.new().push(1)
  let s = f(v)
  s[0]
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_rvalue_vec_opt",
            """\
module bad_esc_rval_vec
import std.vec.*
fn f() -> Slice<i64>? ! Alloc = Some(Vec.new().push(1))
pub fn main() -> i64 ! Alloc {
  match f() { Some(s) => s[0], None => 0 }
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_repeat_literal",
            """\
module bad_esc_rep
fn rep(x: i64) -> Slice<i64> { [x; 4] }
pub fn main() -> i64 { let s = rep(5); s[0] }
""",
            "borrow.view-escape",
        ),
        (
            "escape_view_struct_local_vec",
            """\
module bad_esc_struct
import std.vec.*
view struct Opts { deps: Slice<str> = [] }
fn mk() -> Opts ! Alloc {
  let v: Vec<str> = Vec.new().push("a")
  Opts { deps: v }
}
pub fn main() -> usize ! Alloc { mk().deps.len }
""",
            "borrow.view-escape",
        ),
        (
            "escape_nested_result_option_vec",
            """\
module bad_esc_ok_some
import std.vec.*
fn uaf_ok_some() -> Result<Slice<i64>?, i64> ! Alloc {
  let v: Vec<i64> = Vec.new().push(777)
  Ok(Some(v))
}
pub fn main() -> i64 ! Alloc {
  match uaf_ok_some() {
    Ok(Some(s)) => s[0]
    _ => 0
  }
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_nested_some_tuple_arr",
            """\
module bad_esc_some_tuple
fn stack_some_tuple(a: [i64; 3]) -> (Slice<i64>, i64)? = Some((a, 1))
pub fn main() -> i64 {
  let a: [i64; 3] = [1, 2, 3]
  match stack_some_tuple(a) {
    Some((s, _)) => s[0]
    None => 0
  }
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_nested_outer_view_struct",
            """\
module bad_esc_outer_struct
import std.vec.*
view struct Opts { deps: Slice<i64> = [] }
view struct Outer { opts: Opts }
fn mk_outer() -> Outer ! Alloc {
  let v: Vec<i64> = Vec.new().push(42)
  Outer { opts: Opts { deps: v } }
}
pub fn main() -> usize ! Alloc { mk_outer().opts.deps.len }
""",
            "borrow.view-escape",
        ),
        (
            "escape_view_struct_maybe_deps_some",
            """\
module bad_esc_maybe_deps
import std.vec.*
view struct Opts { maybe_deps: Slice<i64>? = None }
fn mk_maybe() -> Opts ! Alloc {
  let v: Vec<i64> = Vec.new().push(42)
  Opts { maybe_deps: Some(v) }
}
pub fn main() -> i64 ! Alloc {
  match mk_maybe().maybe_deps {
    Some(s) => s[0]
    None => 0
  }
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_user_enum_holder_vec",
            """\
module bad_esc_holder_vec
import std.vec.*
enum Holder { Hold(Slice<i64>) }
fn mk_hold() -> Holder ! Alloc {
  let v: Vec<i64> = Vec.new().push(9)
  Holder.Hold(v)
}
pub fn main() -> i64 ! Alloc {
  match mk_hold() { Holder.Hold(s) => s[0] }
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_user_enum_holder_arr",
            """\
module bad_esc_holder_arr
enum Holder { Hold(Slice<i64>) }
fn mk_hold(a: [i64; 3]) -> Holder = Hold(a)
pub fn main() -> i64 {
  let a: [i64; 3] = [1, 2, 3]
  match mk_hold(a) { Hold(s) => s[0] }
}
""",
            "borrow.view-escape",
        ),
        (
            "escape_both_branches_temp_vec",
            """\
module bad_esc_both_branches
import std.vec.*
fn take(xs: Slice<i64>) -> usize = xs.len
fn check_it(c: bool) -> usize ! Alloc {
  take(if c { Vec.new().push(1) } else { Vec.new().push(2) })
}
pub fn main() -> usize ! Alloc = check_it(true)
""",
            "borrow.view-escape",
        ),
        (
            "escape_mixed_branch_temp_vec_and_lit",
            """\
module bad_esc_mixed_branch
import std.vec.*
fn take(xs: Slice<i64>) -> usize = xs.len
fn check_it(c: bool) -> usize ! Alloc {
  take(if c { Vec.new().push(1) } else { [2i64, 3i64] })
}
pub fn main() -> usize ! Alloc = check_it(true)
""",
            "borrow.view-escape",
        ),
        (
            "escape_two_step_let_slice_vec",
            """\
module bad_esc_two_step_vec
import std.vec.*
fn f() -> Slice<i64> ! Alloc {
  let v: Vec<i64> = Vec.new().push(1)
  let s: Slice<i64> = v
  s
}
pub fn main() -> i64 ! Alloc { let s = f(); s[0] }
""",
            "borrow.view-escape",
        ),
        (
            "escape_two_step_let_slice_rvalue",
            """\
module bad_esc_two_step_rval
import std.vec.*
fn f() -> Slice<i64> ! Alloc {
  let s: Slice<i64> = Vec.new().push(1)
  s
}
pub fn main() -> i64 ! Alloc { let s = f(); s[0] }
""",
            "borrow.view-escape",
        ),
        (
            "escape_two_step_let_opts",
            """\
module bad_esc_two_step_opts
import std.vec.*
view struct Opts { deps: Slice<i64> = [] }
fn f() -> Opts ! Alloc {
  let v: Vec<i64> = Vec.new().push(1)
  let o = Opts { deps: v }
  o
}
pub fn main() -> usize ! Alloc { f().deps.len }
""",
            "borrow.view-escape",
        ),
        (
            "v4_shared_view_projected_field_sort",
            """\
module bad_v4_proj_field_sort
import std.ord.*
import std.slice.*
import std.vec.*
view struct Opts { deps: Slice<i64> = [] }
pub fn main() -> i64 ! Alloc {
  let v: Vec<i64> = Vec.new().push(3).push(1)
  var o = Opts { deps: v }
  o.deps.sort()
  o.deps[0]
}
""",
            "borrow.shared-view",
        ),
        (
            "v4_shared_view_projected_index_sort",
            """\
module bad_v4_proj_idx_sort
import std.ord.*
import std.slice.*
fn bad(view_in: Slice<Slice<i64>>) -> i64 {
  var view = view_in
  view[0].sort()
  view[0][0]
}
pub fn main() -> i64 = 0
""",
            "borrow.shared-view",
        ),
        (
            "v4_shared_view_arr_store",
            """\
module bad_v4_shared_arr
pub fn main() -> i64 {
  let a = [10, 20, 30]
  var s: Slice<i64> = a
  s[0] = 999
  a[0]
}
""",
            "borrow.shared-view",
        ),
        (
            "v4_shared_view_vec_sort",
            """\
module bad_v4_shared_sort
import std.ord.*
import std.slice.*
import std.vec.*
pub fn main() -> i64 ! Alloc {
  let v = Vec.new().push(3).push(1)
  var s: Slice<i64> = v
  s.sort()
  s[0]
}
""",
            "borrow.shared-view",
        ),
        (
            "v4_source_in_use_vec",
            """\
module bad_v4_source_in_use
import std.vec.*
pub fn main() -> i64 ! Alloc {
  var v = Vec.new().push(1)
  var s: Slice<i64> = v
  v.push(2)
  s[0] = 99
  v[0]
}
""",
            "borrow.source-in-use",
        ),
        (
            "v4_view_overlap_arr",
            """\
module bad_v4_overlap
pub fn main() -> i64 {
  var a = [1, 2, 3]
  var s1: Slice<i64> = a
  var s2: Slice<i64> = a
  s1[0] = 10
  s2[0] = 20
  a[0]
}
""",
            "borrow.view-overlap",
        ),
    ]
    for name, src, needle in cases:
        p = tmp / f"{name}.gl"
        p.write_text(src)
        expect_fail(name, run_cmd([godel, "check", str(p)]), needle)


def test_where_proof_and_inline_proof_lint(godel: str, tmp: Path) -> None:
    bad_exec = tmp / "bad_inline_exec.gl"
    bad_exec.write_text(
        """\
module bad_inline_exec
fn f(x: u64) -> u64 {
  let y = by { exact x }
  y
}
"""
    )
    expect_fail(
        "lint rejects by in exec fn",
        run_cmd([godel, "lint", "--strict", "--idiom", str(bad_exec)]),
        "idiom.inline-proof-in-exec",
    )

    bad_where = tmp / "bad_inline_where.gl"
    bad_where.write_text(
        """\
module bad_inline_where
struct P {
  len: usize
  len_ok: len == len
}
fn mk(n: usize) -> P where {
  len = n
  len_ok = by exact h
}
"""
    )
    expect_fail(
        "lint rejects ungrouped by in where",
        run_cmd([godel, "lint", "--strict", "--idiom", str(bad_where)]),
        "idiom.inline-proof-in-exec",
    )

    bad_inst = tmp / "bad_inline_inst.gl"
    bad_inst.write_text(
        """\
module bad_inline_inst
trait Tr {
  fn f -> u64 -> u64
}
impl my_tr: Tr {
  fn f(x) = by exact x
}
"""
    )
    expect_fail(
        "lint rejects ungrouped by in impl instance",
        run_cmd([godel, "lint", "--strict", "--idiom", str(bad_inst)]),
        "idiom.inline-proof-in-exec",
    )

    bad_test = tmp / "bad_inline_test.gl"
    bad_test.write_text(
        """\
module bad_inline_test
test "bad by in test" {
  let _x = by { exact 1 }
}
"""
    )
    expect_fail(
        "lint rejects by in test block",
        run_cmd([godel, "lint", "--strict", "--idiom", str(bad_test)]),
        "idiom.inline-proof-in-exec",
    )

    bad_unclosed_proof = tmp / "bad_unclosed_proof.gl"
    bad_unclosed_proof.write_text(
        """\
module bad_unclosed_proof
struct P {
  len: usize
  len_ok: len == len
}
fn mk(n: usize) -> P where {
  len = n
  proof {
    len_ok = by exact h
"""
    )
    expect_fail(
        "parser rejects unclosed proof sub-block",
        run_cmd([godel, "check", str(bad_unclosed_proof)]),
        "expected `}` to close `proof` block",
    )

    ok_sep = tmp / "ok_proof_sep.gl"
    ok_sep.write_text(
        """\
module ok_proof_sep
struct P {
  ghost model: usize
  len: usize
  len_ok: len == model
}
fn mk(n: usize) -> P where {
  model = n
  len = n
  proof {
    len_ok = by exact h
  }
}
fn clean_fn(x: u64) -> u64 {
  let ghost _p = by { exact x }
  x
} proof {
  post => by exact x
}
theorem ok_thm(x: u64): x == x { by exact x }
spec fn ok_spec(x: u64) -> u64 = by exact x
"""
    )
    expect_ok(
        "lint accepts separated proof blocks",
        run_cmd([godel, "lint", "--strict", "--idiom", str(ok_sep)]),
    )


def test_examples_fusion(godel: str) -> None:
    fusion = str(ROOT / "examples" / "fusion.gl")
    expect_ok("examples/fusion.gl test", run_cmd([godel, "test", fusion]))
    expect_ok("examples/fusion.gl cold prove", run_cmd([godel, "prove", "--no-cache", fusion]))
    expect_ok("examples/fusion.gl strict idiom lint", run_cmd([godel, "lint", "--strict", "--idiom", "--doc", fusion]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--godel",
        default=os.environ.get("GODEL", str(ROOT / "bin" / "godel")),
        help="Path to the godel compiler binary under test",
    )
    args = ap.parse_args()
    godel = args.godel

    with tempfile.TemporaryDirectory(prefix="godel_w3a3_") as td:
        tmp = Path(td)
        tests = [
            ("struct_defaults_and_inits", lambda: test_struct_defaults_and_inits(godel, tmp)),
            ("slice_arg_coercion_and_prove", lambda: test_slice_arg_coercion_and_prove(godel, tmp)),
            ("branch_and_block_slice_expected_type", lambda: test_branch_and_block_slice_expected_type(godel, tmp)),
            ("vec_and_array_dot_methods", lambda: test_vec_and_array_dot_methods(godel, tmp)),
            ("reject_mut_slice_rvalue", lambda: test_reject_mut_slice_rvalue(godel, tmp)),
            ("reject_lifetime_escapes_and_v4_borrows", lambda: test_reject_lifetime_escapes_and_v4_borrows(godel, tmp)),
            ("where_proof_and_inline_proof_lint", lambda: test_where_proof_and_inline_proof_lint(godel, tmp)),
            ("examples_fusion", lambda: test_examples_fusion(godel)),
        ]
        for label, fn in tests:
            fn()
            print(f"[ok] {label}")

    print(f"ALL {len(tests)} E2E TESTS PASSED ({godel})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
