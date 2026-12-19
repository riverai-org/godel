#!/usr/bin/env python3
"""Comprehensive E2E test suite for strict linter rules and `godel fix` codemods (Task W4A-3).

Usage:
  python3 tests/strict_lint_fix/run_tests.py [--godel ./bin/godel]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_cmd(argv: List[str], cwd: Path | None = None) -> Tuple[int, str, str]:
    p = subprocess.run(
        argv,
        cwd=str(cwd or REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    return p.returncode, p.stdout, p.stderr


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def write_gl(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def lint_only(godel: str, rule: str, paths: List[Path], strict: bool = True, as_json: bool = False):
    cmd = [godel, "lint", "--color=never"]
    if strict:
        cmd.append("--strict")
    if as_json:
        cmd.append("--json")
    cmd.append(f"--only={rule}")
    cmd.extend(str(p) for p in paths)
    return run_cmd(cmd)


def test_lint_rules(godel: str, tmp: Path) -> None:
    print("== 1. Strict Linter Rules (positive + negative) ==")

    # 1. prove.artificial-fuel
    p_fuel_bad = write_gl(
        tmp / "fuel_bad.gl",
        """//! Fuel bad cases.
module fuel_bad
import godelc.front.syn.{Expr}

fn helper(x: u64, fuel: usize) -> u64
  decreases fuel
{
  if fuel == 0 { 0 } else { helper(x, fuel - 1) }
}

fn walk_ast(e: Expr, fuel: usize) -> u64
  decreases fuel
{
  if fuel == 0 { 0 } else { 1 }
}

fn caller(x: u64) -> u64 {
  var fuel: usize = 64
  var step_fuel: usize = 32
  let a = helper(x, 64)
  let b = other_fuel(x, 256)
  let c = run_with_fuel(x, 128)
  let d = custom_step(x, fuel: 16)
  a +% b +% c +% d +% (fuel as u64) +% (step_fuel as u64)
}

fn worklist_bad(mut xs: Vec<u64>) -> u64 {
  var acc: u64 = 0
  for _ in 0..64 {
    if let Some(v) = xs.pop() { acc = acc +% v }
  }
  acc
}
""",
    )
    rc, _, err = lint_only(godel, "prove.artificial-fuel", [p_fuel_bad])
    assert_true(rc == 1, f"expected prove.artificial-fuel to fail, got rc={rc}\n{err}")
    assert_true(err.count("prove.artificial-fuel") == 8, f"expected 8 artificial-fuel warnings:\n{err}")

    p_fuel_ok = write_gl(
        tmp / "fuel_ok.gl",
        """//! Fuel ok cases (align_f not flagged, DkTest skipped, worklist returning Err).
module fuel_ok
import godelc.front.syn.{Expr}

@[allow(artificial_fuel)]
fn walk_allowed(e: Expr, fuel: usize) -> u64 { fuel as u64 }

fn walk_with_arena(e: Expr, arena: Vec<u64>, fuel: usize) -> u64 {
  if arena.len > 0 { arena[0] } else { fuel as u64 }
}

fn align_f(x: u64, align: u64) -> u64 = x +% align

fn caller_ok(x: u64) -> u64 = align_f(x, 16)

fn worklist_ok(mut xs: Vec<u64>) -> Result<u64, u64> {
  var acc: u64 = 0
  for _ in 0..64 {
    if let Some(v) = xs.pop() { acc = acc +% v } else { return Ok(acc) }
  }
  Err(acc)
}

test "fuel exhaustion test is exempt" {
  let _ = other_fuel(1, 16)
  assert_eq(align_f(1, 16), 17)
}
""",
    )
    rc, _, err = lint_only(godel, "prove.artificial-fuel", [p_fuel_ok])
    assert_true(rc == 0, f"expected prove.artificial-fuel clean, got rc={rc}\n{err}")
    print("  [PASS] prove.artificial-fuel")

    # 2. prove.div-effect
    p_div_bad = write_gl(
        tmp / "div_bad.gl",
        """//! Div effect bad.
module div_bad
fn spin() -> u64 ! Div { spin() }
fn mix() -> u64 ! {IO, Div} { spin() }
""",
    )
    rc, _, err = lint_only(godel, "prove.div-effect", [p_div_bad])
    assert_true(rc == 1 and err.count("prove.div-effect") == 2, f"div-effect bad failed:\n{err}")

    p_div_ok = write_gl(
        tmp / "div_ok.gl",
        """//! Div effect ok.
module div_ok
fn pure_fn(x: u64) -> u64 = x +% 1
@[allow(div_effect)]
fn allowed_div() -> u64 ! Div { allowed_div() }
""",
    )
    rc, _, err = lint_only(godel, "prove.div-effect", [p_div_ok])
    assert_true(rc == 0, f"div-effect ok failed:\n{err}")
    print("  [PASS] prove.div-effect")

    # 3. idiom.redundant-full-slice
    p_slice_bad = write_gl(
        tmp / "slice_bad.gl",
        """//! Redundant slice bad.
module slice_bad
fn f(xs: Vec<u8>, ys: Vec<u8>) -> bool {
  let n = xs[..].len
  let e = xs[..].is_empty
  let q = xs[..].eq(ys[..])
  let a = xs[..].any(b => b == 0)
  n == 0 and e and q and a
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.redundant-full-slice", [p_slice_bad])
    assert_true(
        rc == 1 and err.count("idiom.redundant-full-slice") == 4,
        f"redundant-full-slice bad failed:\n{err}",
    )

    p_slice_ok = write_gl(
        tmp / "slice_ok.gl",
        """//! Redundant slice ok.
module slice_ok
fn take(s: Slice<u8>) -> usize = s.len
fn f(mut xs: Vec<u8>) -> usize {
  let _ = &xs[..]
  let _ = take(xs[..])
  xs.len
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.redundant-full-slice", [p_slice_ok])
    assert_true(rc == 0, f"redundant-full-slice ok failed:\n{err}")
    print("  [PASS] idiom.redundant-full-slice")

    # 4. idiom.static-method-call (Eq.eq must NOT be flagged; Slice/Bytes.eq require import std.slice)
    p_static_bad = write_gl(
        tmp / "static_bad.gl",
        """//! Static method call bad.
module static_bad
import std.slice.*
fn f(x: Vec<u8>, a: Slice<u8>, b: Slice<u8>, m: HashMap<u64, u64>, s: String) -> bool ! Alloc {
  let _ = Clone.clone(x)
  let _ = Eq.eq(a, b)
  let _ = Slice.eq(a, b)
  let _ = Bytes.eq(a, b)
  let _ = HashMap.get(m, 1)
  let _ = HashMap.contains(m, 1)
  let _ = IndexMap.get(m, 1)
  let _ = IndexMap.contains(m, 1)
  String.eq_str(s, "ok")
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.static-method-call", [p_static_bad])
    assert_true(
        rc == 1 and err.count("idiom.static-method-call") == 8,
        f"static-method-call bad failed (expected 8, Eq.eq exempt):\n{err}",
    )

    p_static_ok = write_gl(
        tmp / "static_ok.gl",
        """//! Static method call ok.
module static_ok
spec fn sp(a: Slice<u8>, b: Slice<u8>) -> bool = Slice.eq(a, b)
fn f(x: Vec<u8>, a: Slice<u8>, b: Slice<u8>) -> bool ! Alloc {
  let _ = x.clone()
  a.eq(b)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.static-method-call", [p_static_ok])
    assert_true(rc == 0, f"static-method-call ok failed:\n{err}")
    print("  [PASS] idiom.static-method-call")

    # 5. idiom.len-zero (must NOT fire in spec/theorem/contracts/ghost/fn is_empty!)
    p_lz_bad = write_gl(
        tmp / "lz_bad.gl",
        """//! Len zero bad.
module lz_bad
fn f(xs: Vec<u8>) -> bool {
  let a = xs.len == 0
  let b = 0 == xs.len
  let c = xs.len > 0
  let d = xs.len != 0
  a or b or c or d
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.len-zero", [p_lz_bad])
    assert_true(rc == 1 and err.count("idiom.len-zero") == 4, f"len-zero bad failed:\n{err}")

    p_lz_ok = write_gl(
        tmp / "lz_ok.gl",
        """//! Len zero ok in specs, contracts, ghost, and fn is_empty.
module lz_ok
spec fn empty_spec(xs: Vec<u8>) -> bool = xs.len == 0
theorem len_nonneg(xs: Vec<u8>)
  requires xs.len > 0
  ensures xs.len != 0
{ () }
struct Boxed { items: Vec<u8> }
impl Boxed {
  fn is_empty(self) -> bool = self.items.len == 0
}
fn f(xs: Vec<u8>) -> usize
  requires xs.len > 0
  ensures result == xs.len and xs.len != 0
{
  let ghost _g = xs.len == 0
  var i: usize = 0
  while i < xs.len
      invariant xs.len > 0 and i <= xs.len
      decreases xs.len - i {
    i = i + 1
  }
  i
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.len-zero", [p_lz_ok])
    assert_true(rc == 0, f"len-zero MUST NOT fire in contracts/spec/ghost/is_empty:\n{err}")
    print("  [PASS] idiom.len-zero (exec positive + contract/spec/ghost/is_empty negative)")

    # 6. idiom.match-simplifiable
    p_m_bad = write_gl(
        tmp / "match_bad.gl",
        """//! Match simplifiable bad.
module match_bad
fn f(o: u64?, mut acc: u64) -> u64? {
  let a = match o {
    Some(x) => x
    None => 42
  }
  match o {
    Some(v) => { acc = acc +% v }
    _ => ()
  }
  let _ = a +% acc
  match o {
    Some(x) => Some(x +% 1)
    None => None
  }
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.match-simplifiable", [p_m_bad])
    assert_true(
        rc == 1 and err.count("idiom.match-simplifiable") == 3,
        f"match-simplifiable bad failed:\n{err}",
    )

    p_m_ok = write_gl(
        tmp / "match_ok.gl",
        """//! Match simplifiable ok (elvis, optional chaining, if let, guarded match).
module match_ok
struct Pair { x: u64 }
fn f(o: u64?, p: Pair?, mut acc: u64) -> u64 {
  let a = o ?: 42
  let _ = p?.x
  if let Some(v) = o { acc = acc +% v }
  let g = match o {
    Some(v) if v > 10 => v
    None => 0
    Some(_) => 1
  }
  a +% acc +% g
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.match-simplifiable", [p_m_ok])
    assert_true(rc == 0, f"match-simplifiable ok failed:\n{err}")
    print("  [PASS] idiom.match-simplifiable")

    # 7. idiom.bool-simplifiable
    p_b_bad = write_gl(
        tmp / "bool_bad.gl",
        """//! Bool simplifiable bad.
module bool_bad
fn f(c: bool) -> bool {
  let a = c == true
  let b = c == false
  let d = c != true
  let e = c != false
  let g = if c { true } else { false }
  let h = if c { false } else { true }
  a and b and d and e and g and h
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.bool-simplifiable", [p_b_bad])
    assert_true(
        rc == 1 and err.count("idiom.bool-simplifiable") == 6,
        f"bool-simplifiable bad failed:\n{err}",
    )

    p_b_ok = write_gl(
        tmp / "bool_ok.gl",
        """//! Bool simplifiable ok.
module bool_ok
fn f(c: bool) -> u64 { if c { 1 } else { 2 } }
test "in assert_eq" {
  let b = true
  assert_eq(b == true, true)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.bool-simplifiable", [p_b_ok])
    assert_true(rc == 0, f"bool-simplifiable ok failed:\n{err}")
    print("  [PASS] idiom.bool-simplifiable")

    # 8a. idiom.range-for-each
    p_rfe_bad = write_gl(
        tmp / "rfe_bad.gl",
        """//! Range for_each bad.
module rfe_bad
fn f(n: usize) -> usize {
  var acc: usize = 0
  (0..n).for_each(i => { acc = acc +% i })
  let _ = (0..n).map(i => i +% 1)
  acc
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.range-for-each", [p_rfe_bad])
    assert_true(
        rc == 1 and err.count("idiom.range-for-each") == 2,
        f"range-for-each bad failed:\n{err}",
    )
    p_rfe_ok = write_gl(
        tmp / "rfe_ok.gl",
        """//! Range for_each ok.
module rfe_ok
fn f(xs: Vec<usize>) -> usize {
  var acc: usize = 0
  for i in 0..xs.len { acc = acc +% xs[i] }
  xs.for_each(x => { acc = acc +% x })
  acc
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.range-for-each", [p_rfe_ok])
    assert_true(rc == 0, f"range-for-each ok failed:\n{err}")
    print("  [PASS] idiom.range-for-each")

    # 8b. idiom.manual-while-counter
    p_mw_bad = write_gl(
        tmp / "mw_bad.gl",
        """//! Manual while counter bad.
module mw_bad
fn f(n: usize) -> usize {
  var acc: usize = 0
  var i: usize = 0
  while i < n {
    acc = acc +% i
    i = i + 1
  }
  var j: usize = 0
  while j < n {
    acc = acc +% j
    j += 1
  }
  acc
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.manual-while-counter", [p_mw_bad])
    assert_true(
        rc == 1 and err.count("idiom.manual-while-counter") == 2,
        f"manual-while-counter bad failed:\n{err}",
    )
    p_mw_ok = write_gl(
        tmp / "mw_ok.gl",
        """//! Manual while counter ok (mutated inside loop).
module mw_ok
fn f(n: usize, skip: bool) -> usize {
  var acc: usize = 0
  var i: usize = 0
  while i < n {
    if skip { i = i + 2 }
    acc = acc +% i
    i += 1
  }
  acc
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.manual-while-counter", [p_mw_ok])
    assert_true(rc == 0, f"manual-while-counter ok failed:\n{err}")
    print("  [PASS] idiom.manual-while-counter")

    # 8c. idiom.manual-string-build
    p_sb_bad = write_gl(
        tmp / "sb_bad.gl",
        """//! Manual string build bad.
module sb_bad
fn f(mut s: Vec<u8>) -> Vec<u8> ! Alloc {
  s.push_str("a")
  s.push(b':')
  s.push_str("b")
  let _ = String { bytes: format(f"hi") }
  let _ = Vec.from_slice("hello".as_bytes())
  s
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.manual-string-build", [p_sb_bad])
    assert_true(
        rc == 1 and err.count("idiom.manual-string-build") == 3,
        f"manual-string-build bad failed:\n{err}",
    )
    p_sb_ok = write_gl(
        tmp / "sb_ok.gl",
        """//! Manual string build ok.
module sb_ok
fn f(mut s: Vec<u8>) -> Vec<u8> ! Alloc {
  s.push_str("a")
  s.push_str("b")
  s
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.manual-string-build", [p_sb_ok])
    assert_true(rc == 0, f"manual-string-build ok failed:\n{err}")
    print("  [PASS] idiom.manual-string-build")

    # 8d. idiom.redundant-prefix
    p_rp_bad = write_gl(
        tmp / "godelc" / "front" / "front_demo.gl",
        """//! Redundant stage and file stem prefix.
module godelc.front.front_demo
fn front_demo_work() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "idiom.redundant-prefix", [p_rp_bad])
    assert_true(
        rc == 1 and err.count("idiom.redundant-prefix") == 2,
        f"redundant-prefix bad failed:\n{err}",
    )
    p_rp_ok = write_gl(
        tmp / "godelc" / "codegen" / "lin_ptx.gl",
        """//! Clean filename and allowed fn.
module godelc.codegen.lin_ptx
@[allow(redundant_prefix)]
fn lin_ptx_emit() -> u64 = 1
fn emit_kernel() -> u64 = 2
""",
    )
    rc, _, err = lint_only(godel, "idiom.redundant-prefix", [p_rp_ok])
    assert_true(rc == 0, f"redundant-prefix ok failed:\n{err}")
    print("  [PASS] idiom.redundant-prefix")

    # 9. test.bare-assert, test.boolean-assert-eq, test.empty-test (and --only=test.)
    p_t_bad = write_gl(
        tmp / "test_bad.gl",
        """//! Test rules bad.
module test_bad
enum CustomOutcome {
  COk
  CErr
}
impl CustomOutcome {
  fn is_ok(self) -> bool = self is COk
}
test "bare and bool" {
  let a: u64 = 1
  let b: u64 = 2
  assert a == 1
  assert a != b
  assert_eq(a == 1, true)
  assert_eq(a != b, false)
  let r: Result<u64, u64> = Ok(1)
  assert_eq(r.is_ok, true)
  assert_eq(r.is_err, false)
  let co = COk
  assert_eq(co.is_ok(), true)
}
test "empty test" {
  let x: u64 = 1
  let _ = x
}
""",
    )
    rc, _, err = lint_only(godel, "test.", [p_t_bad])
    assert_true(rc == 1, f"test. prefix failed to fire:\n{err}")
    assert_true(err.count("test.bare-assert") == 2, f"expected 2 test.bare-assert:\n{err}")
    assert_true(
        err.count("test.boolean-assert-eq") == 4,
        f"expected 4 test.boolean-assert-eq (custom is_ok exempt):\n{err}",
    )
    assert_true(err.count("test.empty-test") == 1, f"expected 1 test.empty-test:\n{err}")

    p_t_ok = write_gl(
        tmp / "test_ok.gl",
        """//! Test rules ok.
module test_ok
test "clean test" {
  assert_eq(1u64, 1u64)
  assert_ne(1u64, 2u64)
  let r: Result<u64, u64> = Ok(1)
  assert_ok(r)
}
""",
    )
    rc, _, err = lint_only(godel, "test.", [p_t_ok])
    assert_true(rc == 0, f"test. ok failed:\n{err}")
    print("  [PASS] test.bare-assert, test.boolean-assert-eq, test.empty-test (--only=test.)")

    # 10a. hygiene.wildcard-import
    p_wi_bad = write_gl(
        tmp / "wi_bad.gl",
        """//! Wildcard import bad.
module wi_bad
import foo.bar.*
import std.hashmap.*
fn f() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "hygiene.wildcard-import", [p_wi_bad])
    assert_true(
        rc == 1 and err.count("hygiene.wildcard-import") == 2,
        f"wildcard-import bad failed:\n{err}",
    )
    p_wi_ok = write_gl(
        tmp / "wi_ok.gl",
        """//! Wildcard import allowlist.
module wi_ok
import std.slice.*
import std.vec.*
import std.string.*
import std.text.*
import std.prelude.*
import std.gbuild.*
fn f() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "hygiene.wildcard-import", [p_wi_ok])
    assert_true(rc == 0, f"wildcard-import ok failed:\n{err}")
    print("  [PASS] hygiene.wildcard-import")

    # 10b. hygiene.unused-pub (multi-file)
    p_up_a = write_gl(
        tmp / "godelc" / "cli" / "up_a.gl",
        """//! Unused pub provider.
module godelc.cli.up_a
/// Referenced outside.
pub fn used_helper() -> u64 = 1
/// Never referenced outside.
pub fn dead_helper() -> u64 = 2
""",
    )
    p_up_b = write_gl(
        tmp / "godelc" / "cli" / "up_b.gl",
        """//! Unused pub consumer.
module godelc.cli.up_b
import godelc.cli.up_a.{used_helper}
fn run() -> u64 = used_helper()
""",
    )
    p_up_main = write_gl(
        tmp / "godelc" / "cli" / "main.gl",
        """//! Entrypoint excluded from unused-pub.
module godelc.cli.main
/// Exempt entrypoint helper.
pub fn cli_entry() -> u64 = 0
""",
    )
    rc, _, err = lint_only(godel, "hygiene.unused-pub", [p_up_a, p_up_b, p_up_main])
    assert_true(
        rc == 1 and err.count("hygiene.unused-pub") == 1 and "dead_helper" in err,
        f"unused-pub multi-file failed:\n{err}",
    )
    # Single-file run must NOT fire unused-pub
    rc, _, err = lint_only(godel, "hygiene.unused-pub", [p_up_a])
    assert_true(rc == 0, f"unused-pub single-file should be quiet:\n{err}")
    print("  [PASS] hygiene.unused-pub")

    # 10c. hygiene.stale-allow
    p_sa_bad = write_gl(
        tmp / "sa_bad.gl",
        """//! Stale allow bad.
module sa_bad
@[allow(div_effect)]
fn pure_fn(x: u64) -> u64 = x +% 1
@[allow(len_zero)]
fn no_len(xs: Vec<u8>) -> bool = xs.is_empty
""",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_sa_bad])
    assert_true(
        rc == 1 and err.count("hygiene.stale-allow") == 2,
        f"stale-allow bad failed:\n{err}",
    )
    p_sa_ok = write_gl(
        tmp / "sa_ok.gl",
        """//! Active allow ok.
module sa_ok
@[allow(div_effect)]
fn spin() -> u64 ! Div { spin() }
@[allow(len_zero)]
fn check_len(xs: Vec<u8>) -> bool = xs.len == 0
""",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_sa_ok])
    assert_true(rc == 0, f"stale-allow ok failed:\n{err}")
    print("  [PASS] hygiene.stale-allow")

    # 10d. hygiene.stage-dag
    p_dag_bad = write_gl(
        tmp / "godelc" / "front" / "dag_bad.gl",
        """//! Stage DAG violation.
module godelc.front.dag_bad
import godelc.elab.ctx.{Ctx}
import godelc.cli.lint.{lint_kind_code}
fn f() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "hygiene.stage-dag", [p_dag_bad])
    assert_true(
        rc == 1 and err.count("hygiene.stage-dag") == 2,
        f"stage-dag bad failed:\n{err}",
    )
    p_dag_ok = write_gl(
        tmp / "godelc" / "cli" / "dag_ok.gl",
        """//! Stage DAG valid.
module godelc.cli.dag_ok
import godelc.front.syn.{Span}
import godelc.cli.help.{format_unknown_flag}
fn f() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "hygiene.stage-dag", [p_dag_ok])
    assert_true(rc == 0, f"stage-dag ok failed:\n{err}")
    print("  [PASS] hygiene.stage-dag")

    # 10e. doc.no-midfile-inner-doc
    p_mid_bad = write_gl(
        tmp / "mid_bad.gl",
        """module mid_bad
import std.slice.*
//! Midfile inner doc must be flagged.
fn f() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "doc.no-midfile-inner-doc", [p_mid_bad])
    assert_true(
        rc == 1 and err.count("doc.no-midfile-inner-doc") == 1,
        f"no-midfile-inner-doc bad failed:\n{err}",
    )
    # Backwards-compat: existing `--strict --doc` still accepts //! after imports!
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--doc", str(p_mid_bad)])
    assert_true(rc == 0, f"backwards-compat --strict --doc should accept //! after imports:\n{err}")
    p_mid_ok = write_gl(
        tmp / "mid_ok.gl",
        """//! Leading inner doc.
module mid_ok
fn f() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "doc.no-midfile-inner-doc", [p_mid_ok])
    assert_true(rc == 0, f"no-midfile-inner-doc ok failed:\n{err}")
    print("  [PASS] doc.no-midfile-inner-doc (+ --strict --doc backwards compat)")

    # 10f. doc.meta-chatter
    p_mc_bad = write_gl(
        tmp / "mc_bad.gl",
        """//! Doc.
module mc_bad
// Wave 3 cleanup
// Phase 2 refactor
// Ported from Rust compiler
// Verify every VC in pass
/* Check all VCs here */
fn f() -> u64 = 1
""",
    )
    rc, _, err = lint_only(godel, "doc.meta-chatter", [p_mc_bad])
    assert_true(
        rc == 1 and err.count("doc.meta-chatter") == 5,
        f"doc.meta-chatter bad failed:\n{err}",
    )
    p_mc_ok = write_gl(
        tmp / "mc_ok.gl",
        """//! Clean obligation doc.
module mc_ok
// Verify every obligation cleanly.
fn check_vc_count() -> str = "Wave 3 Phase 2 Ported from VC VCs"
""",
    )
    rc, _, err = lint_only(godel, "doc.meta-chatter", [p_mc_ok])
    assert_true(rc == 0, f"doc.meta-chatter ok failed:\n{err}")
    print("  [PASS] doc.meta-chatter")

    # --strict-all & multi-rule --only & --json
    p_clean = write_gl(
        tmp / "clean_all.gl",
        """//! Clean module passing --strict-all.
module clean_all

/// Add one to `x`.
pub fn inc(x: u64) -> u64 = x +% 1

test "inc works" {
  assert_eq(inc(1), 2)
}
""",
    )
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict-all", str(p_clean)])
    assert_true(rc == 0, f"--strict-all should pass on clean module:\n{err}")

    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict-all", str(p_div_bad)])
    assert_true(rc == 1 and "prove.div-effect" in err, f"--strict-all failed to flag div:\n{err}")

    rc, out, err = lint_only(
        godel,
        "prove.div-effect,idiom.len-zero",
        [p_div_bad, p_lz_bad],
        strict=True,
        as_json=True,
    )
    assert_true(rc == 1, f"multi-rule --only --json expected rc=1, got {rc}:\n{err}")
    parsed = json.loads(out)
    codes = {w["code"] for w in parsed["warnings"]}
    assert_true(
        codes == {"prove.div-effect", "idiom.len-zero"},
        f"unexpected json codes: {codes}",
    )
    print("  [PASS] --strict-all, multi-rule --only=a,b, and --json")


def test_fix_rewrites(godel: str, tmp: Path) -> None:
    print("\n== 2. Deterministic `godel fix` Rewrites + Compile & `godel test` ==")

    # Combined single-file passes: slice, static-call, len-zero, bool, match, test-assert
    f_all = write_gl(
        tmp / "fix_target.gl",
        """//! Target for deterministic codemods.
module fix_target
import std.classes
import std.result
import std.slice.*
import std.string.*
import std.vec.*

/// Test helper exercising slice, static-call, len-zero, bool, and match.
pub fn run_all(xs: Vec<u8>, ys: Vec<u8>, opt: u64?, flag: bool) -> u64 ! Alloc {
  let n = xs[..].len
  let copy = Clone.clone(xs)
  let eq1 = Slice.eq(xs, ys)
  let e1 = copy.len == 0
  let e2 = xs.len > 0
  let b1 = flag == true
  let b2 = flag == false
  let b3 = if flag { true } else { false }
  let b4 = if flag { false } else { true }
  let v1 = match opt {
    Some(x) => x
    None => 7
  }
  let v2 = match opt {
    Some(x) => Some(x +% 1)
    None => None
  }
  var extra: u64 = 0
  match v2 {
    Some(k) => { extra = k }
    _ => ()
  }
  if eq1 and not e1 and e2 and b1 and not b2 and b3 and not b4 {
    (n as u64) +% v1 +% extra
  } else {
    0
  }
}

/// Must preserve len == 0 inside contracts and fn is_empty!
pub fn contract_ok(xs: Vec<u8>) -> bool
  requires xs.len > 0
  ensures result == (xs.len == 0)
{
  xs.len == 0
}

test "all rewrites compile and pass" {
  let a = Vec.new().push(1u8).push(2u8)
  let b = Vec.new().push(1u8).push(2u8)
  let res = run_all(a, b, Some(10), true)
  assert res == 23
  assert res != 0
  assert_eq(res == 23, true)
  assert_eq(res == 0, false)
  assert_eq(a.eq(b[..]), true)
  let ok_r: Result<u64, u64> = Ok(5)
  let err_r: Result<u64, u64> = Err(9)
  assert_eq(ok_r.is_ok, true)
  assert_eq(err_r.is_err, true)
  assert_eq(contract_ok(a), false)
}
""",
    )

    # First verify the input itself compiles & passes godel test before fixing
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_all)])
    assert_true(rc == 0, f"pre-fix godel test failed:\n{out}\n{err}")

    # Apply --only=all-safe
    rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(f_all)])
    assert_true(rc == 0, f"godel fix --only=all-safe failed:\n{out}\n{err}")

    fixed = f_all.read_text(encoding="utf-8")
    assert_true("xs.len" in fixed and "xs[..].len" not in fixed, f"slice fix missing:\n{fixed}")
    assert_true("xs.clone()" in fixed and "Clone.clone" not in fixed, f"Clone.clone fix missing:\n{fixed}")
    assert_true("xs.eq(ys)" in fixed and "Slice.eq" not in fixed, f"Slice.eq fix missing:\n{fixed}")
    assert_true("copy.is_empty" in fixed, f"len==0 fix missing:\n{fixed}")
    assert_true("not xs.is_empty" in fixed, f"len>0 fix missing:\n{fixed}")
    assert_true("requires xs.len > 0" in fixed, f"contract len>0 was wrongly modified:\n{fixed}")
    assert_true("ensures result == (xs.len == 0)" in fixed, f"ensures len==0 was wrongly modified:\n{fixed}")
    assert_true("opt ?: 7" in fixed, f"match elvis fix missing:\n{fixed}")
    assert_true("opt.map(x => x +% 1)" in fixed, f"match map fix missing:\n{fixed}")
    assert_true("if let Some(k) = v2" in fixed, f"match if-let fix missing:\n{fixed}")
    assert_true("assert_eq(res, 23)" in fixed, f"assert == fix missing:\n{fixed}")
    assert_true("assert_ne(res, 0)" in fixed, f"assert != fix missing:\n{fixed}")
    assert_true("assert_eq(a.eq(b[..]), true)" in fixed, f"cross-type Vec.eq(Slice) must stay untouched:\n{fixed}")
    assert_true("assert_ok(ok_r)" in fixed, f"assert_ok fix missing:\n{fixed}")
    assert_true("assert_err(err_r)" in fixed, f"assert_err fix missing:\n{fixed}")

    # Verify idempotence (--check exits 0)
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=all-safe", str(f_all)])
    assert_true(rc == 0, f"fix --only=all-safe not idempotent:\n{out}\n{err}")

    # Verify rewritten output compiles and passes `godel test`!
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_all)])
    assert_true(rc == 0, f"post-fix godel test failed:\n{out}\n{err}\n--- fixed ---\n{fixed}")

    # Verify fixed file passes strict lint on all rewritten categories!
    rc, _, err = lint_only(
        godel,
        "idiom.redundant-full-slice,idiom.static-method-call,idiom.len-zero,idiom.bool-simplifiable,idiom.match-simplifiable,test.bare-assert,test.boolean-assert-eq",
        [f_all],
    )
    assert_true(rc == 0, f"post-fix lint should be 100% clean:\n{err}\n--- fixed ---\n{fixed}")
    print("  [PASS] slice, static-call, len-zero, bool, match, test-assert, all-safe (compile + test + lint clean)")

    # Individual targeted --only passes (verify each flag name works standalone)
    for pass_name, src, expect in [
        ("slice", "module m\nfn f(xs: Vec<u8>) -> usize = xs[..].len\n", "xs.len"),
        ("static-call", "module m\nfn f(x: Vec<u8>) -> Vec<u8> ! Alloc = Clone.clone(x)\n", "x.clone()"),
        ("len-zero", "module m\nfn f(xs: Vec<u8>) -> bool = xs.len == 0\n", "xs.is_empty"),
        ("bool", "module m\nfn f(b: bool) -> bool = b == false\n", "not b"),
        ("match", "module m\nfn f(o: u64?) -> u64 = match o { Some(x) => x, None => 0 }\n", "o ?: 0"),
        ("test-assert", "module m\ntest \"t\" { assert 1 == 1 }\n", "assert_eq(1, 1)"),
    ]:
        p = write_gl(tmp / f"single_{pass_name}.gl", src)
        rc, out, err = run_cmd([godel, "fix", f"--only={pass_name}", str(p)])
        assert_true(rc == 0, f"fix --only={pass_name} failed:\n{out}\n{err}")
        got = p.read_text(encoding="utf-8")
        assert_true(expect in got, f"fix --only={pass_name} expected {expect!r} in:\n{got}")
    print("  [PASS] individual --only=<pass> selectors")

    # wildcard-imports rewrite across 2 files
    w_dir = tmp / "wild_ws"
    w_lib = write_gl(
        w_dir / "wild" / "lib.gl",
        """//! Helper library.
module wild.lib
/// Add two numbers.
pub fn add_two(a: u64, b: u64) -> u64 = a +% b
/// Unused helper.
pub fn unused_fn() -> u64 = 0
""",
    )
    w_app = write_gl(
        w_dir / "wild" / "app.gl",
        """//! App using wildcard import.
module wild.app
import std.vec.*
import wild.lib.*
fn run() -> u64 = add_two(2, 3)
test "add_two" {
  assert_eq(run(), 5)
}
""",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=wildcard-imports", str(w_lib), str(w_app)])
    assert_true(rc == 0, f"fix --only=wildcard-imports failed:\n{out}\n{err}")
    app_fixed = w_app.read_text(encoding="utf-8")
    assert_true("import wild.lib.{add_two}" in app_fixed, f"wildcard rewrite missing:\n{app_fixed}")
    assert_true("import std.vec.*" in app_fixed, f"allowlisted std.vec.* should stay:\n{app_fixed}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), "--path", str(w_dir), str(w_app)])
    assert_true(rc == 0, f"post-wildcard-fix test failed:\n{out}\n{err}")
    print("  [PASS] wildcard-imports rewrite (preserves allowlist + compiles/tests)")

    # prune-pub (--only=prune-pub and --prune-pub)
    p_dir = tmp / "prune_ws" / "godelc" / "cli"
    pp_a = write_gl(
        p_dir / "mod_a.gl",
        """//! Module A.
module godelc.cli.mod_a
/// Used externally.
pub fn keep_me() -> u64 = 10
/// Internal only.
pub fn drop_pub_me() -> u64 = 20
""",
    )
    pp_b = write_gl(
        p_dir / "mod_b.gl",
        """//! Module B.
module godelc.cli.mod_b
import godelc.cli.mod_a.{keep_me}
fn use_a() -> u64 = keep_me()
""",
    )
    rc, out, err = run_cmd([godel, "fix", "--prune-pub", str(pp_a), str(pp_b)])
    assert_true(rc == 0, f"fix --prune-pub failed:\n{out}\n{err}")
    a_fixed = pp_a.read_text(encoding="utf-8")
    assert_true("pub fn keep_me()" in a_fixed, f"keep_me lost pub:\n{a_fixed}")
    assert_true("\nfn drop_pub_me()" in a_fixed, f"drop_pub_me did not lose pub:\n{a_fixed}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=prune-pub", str(pp_a), str(pp_b)])
    assert_true(rc == 0, f"prune-pub not idempotent:\n{out}\n{err}")
    print("  [PASS] prune-pub (--prune-pub & --only=prune-pub idempotent)")


def test_rev_w4a3_regressions(godel: str, tmp: Path) -> None:
    print("\n== 3. Rev-W4A-3 Edge-Case & Real-Repo Regressions ==")

    # R1 & R3 & R6b: precedence of `not`, `?:`, `.map`, `if cond { true } else { false } and c`,
    # custom SpanBuf struct (no is_empty), None => return, impure map, PkLit match, true == false
    f_edge = write_gl(
        tmp / "edge_cases.gl",
        """//! Precedence and safety edge cases.
module edge_cases
import std.classes
import std.result
import std.slice.*
import std.string.*
import std.vec.*

/// Raw struct with `.len` field and NO `.is_empty` method.
pub struct SpanBuf {
  ptr: u64
  len: usize
}

/// Small box for optional chaining test.
pub struct BoxVal {
  val: u64
}

fn impure_inc(x: u64) -> u64 ! Alloc {
  let _: Vec<u8> = Vec.with_capacity(1)
  x +% 1
}

/// Exercise `not` precedence, `?:` precedence, custom structs, and non-rewritable matches.
pub fn check_edges(
  x: bool,
  flag: bool,
  a: bool,
  b: bool,
  c: bool,
  xs: Vec<u8>,
  s: SpanBuf,
  opt: u64?,
  bopt: BoxVal??,
  fb: BoxVal?,
  n: u64,
) -> u64 ! Alloc {
  let r1 = (x == false) == flag
  let r2 = x == false == flag
  let r3 = (xs.len > 0) == flag
  let r4 = if a or b { true } else { false } and c
  let r5 = true == false
  let s_empty = s.len == 0
  let sum1 = match opt {
    Some(v) => v
    None => 0u64
  } +% 1u64
  let opt_b: bool? = None
  let br = match opt_b {
    Some(v) => v
    None => a or b
  }
  let chained = match bopt {
    Some(v) => v
    None => fb
  }?.val
  let early = match opt {
    Some(v) => v
    None => return 99
  }
  let impure_m = match opt {
    Some(v) => Some(impure_inc(v))
    None => None
  }
  var lit_hit: u64 = 0
  match n {
    0 => { lit_hit = 1 }
    _ => ()
  }
  let m_v = impure_m ?: 0
  if r1 or r2 or r3 or r4 or r5 or s_empty or br {
    sum1 +% early +% m_v +% lit_hit +% (chained ?: 0)
  } else {
    sum1 +% early +% m_v +% lit_hit
  }
}

test "edge cases compile and pass" {
  let xs = Vec.new().push(1u8)
  let sb: SpanBuf = { ptr: 0, len: 0 }
  let fb: BoxVal? = Some({ val: 5 })
  let got = check_edges(false, true, true, false, true, xs, sb, Some(10), None, fb, 0)
  assert_eq(got, 38)
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_edge)])
    assert_true(rc == 0, f"pre-fix edge_cases test failed:\n{out}\n{err}")

    # Verify lint does NOT falsely flag SpanBuf.len == 0, true == false, None => return, impure map, PkLit
    rc, _, err = lint_only(godel, "idiom.len-zero", [f_edge])
    assert_true("s.len == 0" not in err, f"SpanBuf s.len == 0 should NOT be flagged:\n{err}")

    rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(f_edge)])
    assert_true(rc == 0, f"fix --only=all-safe on edge_cases failed:\n{out}\n{err}")
    fixed = f_edge.read_text(encoding="utf-8")
    assert_true("(not x) == flag" in fixed, f"not prec fix missing:\n{fixed}")
    assert_true("(a or b) and c" in fixed, f"if-bool-cond prec fix missing:\n{fixed}")
    assert_true("s.len == 0" in fixed, f"SpanBuf s.len == 0 must NOT be rewritten:\n{fixed}")
    assert_true("true == false" in fixed, f"true == false must NOT be rewritten:\n{fixed}")
    assert_true("(opt ?: 0u64) +% 1u64" in fixed, f"elvis subexpr parens missing:\n{fixed}")
    assert_true("opt_b ?: (a or b)" in fixed, f"elvis rhs parens missing:\n{fixed}")
    assert_true(
        "let Some(early) = opt else { return 99 }" in fixed and "?: return 99" not in fixed,
        f"None => return should become let..else (not ?:):\n{fixed}",
    )
    assert_true("Some(impure_inc(v))" in fixed, f"impure map body must NOT be rewritten to .map:\n{fixed}")
    assert_true("0 => { lit_hit = 1 }" in fixed, f"PkLit match must NOT be rewritten to if let:\n{fixed}")

    # Post-fix MUST compile & pass godel test with exact same result!
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_edge)])
    assert_true(rc == 0, f"post-fix edge_cases test failed:\n{out}\n{err}\n--- fixed ---\n{fixed}")
    print("  [PASS] R1/R2/R3/R6b: not/elvis/bool prec, SpanBuf len-zero, pure-only map, PkCtor if-let")

    # R4 & R5b: impl Foo { pub fn bar }, KFormat refs, export_c / macro exemptions
    i_dir = tmp / "impl_pub_ws" / "godelc" / "cli"
    ip_a = write_gl(
        i_dir / "impl_a.gl",
        """//! Impl pub provider.
module godelc.cli.impl_a

/// Public struct.
pub struct Widget {
  v: u64
}

impl Widget {
  /// Called via dot-syntax inside f-string in sibling file.
  pub fn fmt_used(self) -> u64 = self.v
  /// Called via dot-syntax in sibling file.
  pub fn dot_used(self) -> u64 = self.v +% 1
  /// Never referenced externally.
  pub fn dead_method(self) -> u64 = 0
}

/// Exported C ABI symbol (must be exempt).
@[export_c]
pub fn c_exported_entry() -> u64 = 42
""",
    )
    ip_b = write_gl(
        i_dir / "impl_b.gl",
        """//! Impl pub consumer.
module godelc.cli.impl_b
import std.format.{format}
import godelc.cli.impl_a.{Widget}

fn use_widget(w: Widget) -> Vec<u8> ! Alloc {
  let _ = w.dot_used()
  format(f"{w.fmt_used()}")
}
""",
    )
    rc, _, err = lint_only(godel, "hygiene.unused-pub", [ip_a, ip_b])
    assert_true(
        rc == 1 and err.count("hygiene.unused-pub") == 1 and "dead_method" in err,
        f"impl unused-pub failed:\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--prune-pub", str(ip_a), str(ip_b)])
    assert_true(rc == 0, f"impl prune-pub failed:\n{out}\n{err}")
    ip_a_txt = ip_a.read_text(encoding="utf-8")
    assert_true("pub struct Widget" in ip_a_txt, f"pub struct Widget lost pub:\n{ip_a_txt}")
    assert_true("pub fn fmt_used" in ip_a_txt, f"f-string referenced method lost pub:\n{ip_a_txt}")
    assert_true("pub fn dot_used" in ip_a_txt, f"dot referenced method lost pub:\n{ip_a_txt}")
    assert_true("pub fn c_exported_entry" in ip_a_txt, f"@[export_c] fn lost pub:\n{ip_a_txt}")
    assert_true("  fn dead_method" in ip_a_txt and "pub fn dead_method" not in ip_a_txt, f"dead_method did not lose pub:\n{ip_a_txt}")
    print("  [PASS] R4/R5b: impl methods, KFormat refs, and @[export_c] exemptions")

    # R6a & R6c: real-repo std/ref.gl stale-allow == 0 warnings & godelc/cli/fix.gl all-safe compiles
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [REPO_ROOT / "std" / "ref.gl"])
    assert_true(rc == 0, f"std/ref.gl stale-allow should be 0 warnings:\n{err}")

    rc, _, err = lint_only(godel, "hygiene.stage-dag", [REPO_ROOT / "godelc"])
    assert_true(rc == 0, f"godelc/ hygiene.stage-dag should be 0 warnings:\n{err}")

    fix_copy = tmp / "fix_copy.gl"
    fix_copy.write_text((REPO_ROOT / "godelc" / "cli" / "fix.gl").read_text(encoding="utf-8"), encoding="utf-8")
    rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(fix_copy)])
    assert_true(rc == 0, f"fix --only=all-safe on copy of fix.gl failed:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "check", "--root", str(REPO_ROOT), "--path", str(REPO_ROOT), str(fix_copy)])
    assert_true(rc == 0, f"fixed copy of godelc/cli/fix.gl failed godel check:\n{out}\n{err}")
    print("  [PASS] R6: std/ref.gl stale-allow clean, godelc/ stage-dag clean, all-safe on fix.gl compiles")

    # Final 5 surgical regressions: else-if bool, match h: o, parenless .clone in map,
    # Bytes.eq without import std.slice, lexical statement-order & shadowing
    f_five = write_gl(
        tmp / "five_surgical.gl",
        """//! Final 5 surgical regressions.
module five_surgical
import std.classes
import std.result
import std.string.*
import std.vec.*

/// Raw packet header with `.len` and NO `.is_empty`.
pub struct PktHdr {
  len: usize
}

/// Custom non-Result outcome with `.is_ok()`.
pub enum LocalRes {
  LOk
  LErr
}

impl LocalRes {
  /// Non-Result predicate.
  pub fn is_ok(self) -> bool = self is LOk
}

/// 1. `else if` returning bools must not become `else not ...`.
pub fn check_else_if(a: bool, b: bool) -> bool {
  if a {
    true
  } else if b {
    false
  } else {
    true
  }
}

/// 2. Dependent hypothesis `match h: o` must not be rewritten.
pub fn check_dep_match(o: u64?) -> u64 {
  match h: o {
    Some(x) => x
    None => 0
  }
}

/// 3. Parenless `.clone` allocates (! Alloc) and must not become pure `.map`.
pub fn check_parenless_clone(o: Vec<u8>?) -> Vec<u8>? ! Alloc {
  match o {
    Some(v) => Some(v.clone)
    None => None
  }
}

/// 5. Lexical statement order + shadowing in `AstTypeEnv`.
pub fn check_shadowing(hdr: PktHdr) -> bool ! Alloc {
  let x = hdr
  let a = x.len == 0
  let x: Vec<u8> = Vec.new()
  let b = x.len == 0
  a and b
}

test "five surgical regressions compile and pass" {
  assert_eq(check_else_if(false, true), false)
  assert_eq(check_dep_match(Some(7)), 7)
  assert_eq(check_shadowing({ len: 0 }), true)
  let out: Result<u64, u64> = Ok(1)
  assert_eq(out.is_ok, true)
  let out = LOk
  assert_eq(out.is_ok(), true)
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_five)])
    assert_true(rc == 0, f"pre-fix five_surgical test failed:\n{out}\n{err}")

    rc, _, err = lint_only(
        godel,
        "idiom.bool-simplifiable,idiom.match-simplifiable,idiom.static-method-call",
        [f_five],
    )
    assert_true(rc == 0, f"five_surgical should emit 0 false lint warnings:\n{err}")

    rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(f_five)])
    assert_true(rc == 0, f"fix --only=all-safe on five_surgical failed:\n{out}\n{err}")
    fixed5 = f_five.read_text(encoding="utf-8")
    assert_true("else if b {" in fixed5, f"else-if bool was corrupted:\n{fixed5}")
    assert_true("match h: o {" in fixed5, f"dependent match h: o was corrupted:\n{fixed5}")
    assert_true("Some(v.clone)" in fixed5, f"parenless .clone map was corrupted:\n{fixed5}")
    assert_true("let a = x.len == 0" in fixed5, f"earlier PktHdr x.len == 0 was wrongly rewritten:\n{fixed5}")
    assert_true("let b = x.is_empty" in fixed5, f"later Vec x.len == 0 was not rewritten:\n{fixed5}")
    assert_true("assert_ok(out)" in fixed5, f"earlier Result out.is_ok was not rewritten:\n{fixed5}")
    assert_true("assert_eq(out.is_ok(), true)" in fixed5, f"shadowed LocalRes out.is_ok() was wrongly rewritten:\n{fixed5}")

    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_five)])
    assert_true(rc == 0, f"post-fix five_surgical test failed:\n{out}\n{err}\n--- fixed ---\n{fixed5}")

    # 4. Bytes.eq without import std.slice must NOT be flagged or rewritten
    f_no_slice = write_gl(
        tmp / "no_slice.gl",
        """//! No std.slice import.
module no_slice
import std.bytes.{Bytes}
fn eq_wrap(a: Slice<u8>, b: Slice<u8>) -> bool = Bytes.eq(a, b)
""",
    )
    rc, _, err = lint_only(godel, "idiom.static-method-call", [f_no_slice])
    assert_true(rc == 0, f"Bytes.eq without import std.slice should not be flagged:\n{err}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=static-call", str(f_no_slice)])
    assert_true(rc == 0, f"Bytes.eq without import std.slice should not be rewritten:\n{out}\n{err}")

    # Real-repo all-safe compile checks on the 4 remaining files flagged by Rev-W4A-3
    for rel in [
        "std/path.gl",
        "std/option.gl",
        "std/bytes.gl",
        "godelc/codegen/ptx_autolift.gl",
    ]:
        src_p = REPO_ROOT / rel
        dst_p = tmp / "real_copies" / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        dst_p.write_text(src_p.read_text(encoding="utf-8"), encoding="utf-8")
        rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(dst_p)])
        assert_true(rc == 0, f"fix --only=all-safe failed on {rel}:\n{out}\n{err}")
        rc, out, err = run_cmd(
            [godel, "check", "--root", str(REPO_ROOT), "--path", str(REPO_ROOT), str(dst_p)]
        )
        assert_true(rc == 0, f"godel check failed on fixed copy of {rel}:\n{out}\n{err}")
    print("  [PASS] Final 5 surgical regressions + 5 real-repo all-safe compile checks")


def test_wave5_lint_and_fix(godel: str, tmp: Path) -> None:
    print("\n== 4. Wave-5 Strict Lint Rules + Codemods (Positive, Negative, Allow, Idempotence) ==")

    # 4.1 hygiene.unused-private
    p_up = write_gl(
        tmp / "w5_unused_priv.gl",
        """//! Unused private test.
module w5_unused_priv
import std.format.{format}

fn dead_fn() -> u64 = 1
const DEAD_CONST: u64 = 2
struct DeadStruct { x: u64 }
type DeadAlias = u64
enum DeadEnum { DOne, DTwo }

fn live_helper() -> u64 = 3
struct LiveStruct { v: u64 }
enum LiveEnum { LUsed, LOther }
fn fmt_used() -> u64 = 4
@[allow(unused_private)]
fn allowed_dead() -> u64 = 5

/// Public entry referencing live items.
pub fn main_entry() -> Vec<u8> ! Alloc {
  let _a = live_helper()
  let _s = LiveStruct { v: 1 }
  let _e = LUsed
  format(f"{fmt_used()}")
}
""",
    )
    rc, _, err = lint_only(godel, "hygiene.unused-private", [p_up])
    assert_true(
        rc == 1 and err.count("hygiene.unused-private") == 5,
        f"expected 5 unused-private warnings:\n{err}",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_up])
    assert_true(rc == 0, f"allowed_dead should not trigger stale-allow:\n{err}")

    # 4.2 idiom.fragmented-impl
    p_fi = write_gl(
        tmp / "w5_frag_impl.gl",
        """//! Fragmented impl test.
module w5_frag_impl

/// Sample point.
pub struct Pt { x: u64 }

impl Pt {
  fn a(self) -> u64 = self.x
}

impl Pt {
  fn b(self) -> u64 = self.x +% 1
}

@[allow(fragmented_impl)]
impl Pt {
  fn c(self) -> u64 = self.x +% 2
}

/// Generic box.
pub struct Boxed<T> { v: T }
impl <T> Boxed<T> {
  fn get(self) -> T = self.v
}
impl <T> Boxed<T> {
  fn get2(self) -> T = self.v
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.fragmented-impl", [p_fi])
    assert_true(
        rc == 1 and err.count("idiom.fragmented-impl") == 2,
        f"expected 2 fragmented-impl warnings:\n{err}",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_fi])
    assert_true(rc == 0, f"allowed fragmented_impl should not trigger stale-allow:\n{err}")

    # 4.3 idiom.explicit-self
    p_es = write_gl(
        tmp / "w5_explicit_self.gl",
        """//! Explicit self test.
module w5_explicit_self

/// Point type.
pub struct Pt { x: u64 }

impl Pt {
  fn bad_get(p: Pt) -> u64 = p.x
  fn ok_self(self) -> u64 = self.x
  fn ok_binary(a: Pt, b: Pt) -> u64 = a.x +% b.x
  @[allow(explicit_self)]
  fn allowed_get(p: Pt) -> u64 = p.x
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.explicit-self", [p_es])
    assert_true(
        rc == 1 and err.count("idiom.explicit-self") == 1 and "bad_get" in err,
        f"expected 1 explicit-self warning on bad_get:\n{err}",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_es])
    assert_true(rc == 0, f"allowed explicit_self should not trigger stale-allow:\n{err}")

    # 4.4 idiom.namespace-struct
    p_ns = write_gl(
        tmp / "w5_ns_struct.gl",
        """//! Namespace struct test.
module w5_ns_struct

struct BadNs {}
impl BadNs {
  fn helper() -> u64 = 1
}

/// Public namespace structs (like std Fs/Path) must NOT be flagged.
pub struct PubNs {}
impl PubNs {
  /// Public static helper.
  pub fn helper() -> u64 = 2
}

struct Marker {}
impl Marker {
  fn id() -> u64 = 3
}
fn make_marker() -> Marker = Marker {}

struct HasSelf {}
impl HasSelf {
  fn m(self) -> u64 = 4
}

@[allow(namespace_struct)]
struct AllowedNs {}
impl AllowedNs {
  fn helper() -> u64 = 5
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.namespace-struct", [p_ns])
    assert_true(
        rc == 1 and err.count("idiom.namespace-struct") == 1 and "BadNs" in err,
        f"expected 1 namespace-struct warning on BadNs:\n{err}",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_ns])
    assert_true(rc == 0, f"allowed namespace_struct should not trigger stale-allow:\n{err}")

    # 4.5 perf.str-lit-roundtrip, prove.literal-truncating-cast, prove.wrapping-index,
    #     idiom.else-after-return, idiom.collapsible-if, idiom.let-else, doc.tautological-doc
    p_exec = write_gl(
        tmp / "w5_exec_rules.gl",
        """//! Wave-5 exec and doc lint rules.
module w5_exec_rules
import std.string.*
import std.vec.*

/// Helper function `taut_fn`.
fn taut_fn() -> u64 = 1
/// Perform `push` on `Vec`.
fn taut_perf() -> u64 = 2
/// Field arithmetic operation `add` for `Fp`.
fn taut_field() -> u64 = 3
/// Method alias on `Vec` for `len`.
fn taut_alias() -> u64 = 4
/// Record `name` on the flat local stack.
fn prose_record_ok() -> u64 = 5
/// Constant `0` represents the empty list.
fn prose_const_ok() -> u64 = 6
/// Struct `AllowedDoc`.
@[allow(tautological_doc)]
pub struct AllowedDoc { x: u64 }

/// Exercise positive and negative cases for Wave-5 exec rules.
pub fn run(xs: Vec<u8>, i: usize, mask: usize, opt: u64?, res: Result<u64, u64>, a: bool, b: bool) -> u64 ! Alloc {
  let _s1 = "abc".to_string().into_bytes()
  let _s2 = Vec.from_slice("def".as_bytes())
  let _s3 = Vec.from_slice(b"ghi")
  let _s_ok = b"ok".to_vec()

  let _c1 = 0 as% u8
  let _c2 = 1_000 as% u32
  let _c3 = 0xff as% u8
  let _c_lossy = 256 as% u8
  let _c_signed = 128 as% i8
  let _c_typed = 0u8 as% u8

  let _w1 = xs[i +% 1]
  let _w2 = xs[i -% 1]
  let _w_ok1 = xs[(i +% 1) & mask]
  let _w_ok2 = xs[(i +% 1) % 8]

  let x = match opt {
    Some(v) => v
    None => return 0
  }
  let y = match res {
    Err(_) => return 1
    Ok(v) => v
  }
  let _ok_err_used = match res {
    Ok(v) => v
    Err(e) => return e
  }

  if a {
    if b {
      return x +% y
    }
  }
  if a {
    if b {
      return 10
    } else {
      return 11
    }
  }
  if a {
    return 12
  } else {
    let _k = taut_fn() +% taut_perf() +% taut_field() +% taut_alias() +% prose_record_ok() +% prose_const_ok()
  }
  if a {
    return 13
  } else if b {
    return 14
  } else {
    15
  }
}

fn non_unit_tail_ok(a: bool) -> u64 {
  if a {
    return 1
  } else {
    2
  }
}
""",
    )
    for rule, want_n in [
        ("perf.str-lit-roundtrip", 3),
        ("prove.literal-truncating-cast", 3),
        ("prove.wrapping-index", 2),
        ("idiom.let-else", 2),
        ("idiom.collapsible-if", 1),
        ("idiom.else-after-return", 2),
        ("doc.tautological-doc", 4),
    ]:
        rc, _, err = lint_only(godel, rule, [p_exec])
        assert_true(
            rc == 1 and err.count(rule) == want_n,
            f"expected {want_n} warnings for {rule}, got rc={rc}:\n{err}",
        )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_exec])
    assert_true(rc == 0, f"allowed tautological_doc should not trigger stale-allow:\n{err}")
    print("  [PASS] All 11 Wave-5 lint rules (positive, negative, @[allow], stale-allow)")

    # 4.6 Refined idiom.len-zero (container + array + proof-clause skipping)
    p_lz5 = write_gl(
        tmp / "w5_len_zero.gl",
        """//! Refined len-zero test.
module w5_len_zero
import std.slice.*
import std.string.*
import std.vec.*

/// Raw custom struct with `.len` field and no `.is_empty`.
pub struct RawSpan { len: usize }

/// Proved function with requires/ensures must be skipped by len-zero.
pub fn proved_len(xs: Vec<u8>) -> bool
  ensures ok: result == (xs.len == 0)
{
  xs.len == 0
}

/// Loop with invariant must skip len-zero inside loop.
pub fn loop_inv_len(xs: Vec<u8>) -> usize {
  var i: usize = 0
  while i < xs.len
      invariant xs.len >= 0 and i <= xs.len
      decreases xs.len - i {
    if xs.len == 0 { break }
    i += 1
  }
  i
}

/// Plain container and fixed-array len-zero checks should be flagged and fixed.
pub fn plain_len(xs: Vec<u8>, s: String, a: [u8; 4], raw: RawSpan) -> bool {
  xs.len == 0 or s.as_bytes().len > 0 or a.len == 0 or raw.len == 0
}

test "refined len-zero compiles and runs" {
  let a: [u8; 4] = [1u8, 2u8, 3u8, 4u8]
  assert_eq(plain_len(Vec.new(), "".to_string(), a, { len: 0 }), true)
  assert_eq(proved_len(Vec.new()), true)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.len-zero", [p_lz5])
    assert_true(
        rc == 1 and err.count("idiom.len-zero") == 3,
        f"expected 3 refined len-zero warnings (Vec, as_bytes, [u8;4]):\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=len-zero", str(p_lz5)])
    assert_true(rc == 0, f"fix --only=len-zero failed:\n{out}\n{err}")
    rc, _, err = lint_only(godel, "idiom.len-zero", [p_lz5])
    assert_true(rc == 0, f"post-fix refined len-zero should have 0 warnings:\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(p_lz5)])
    assert_true(rc == 0, f"post-fix refined len-zero test failed:\n{out}\n{err}")
    print("  [PASS] Refined idiom.len-zero (1-to-1 parity, arrays, proof-clause skip)")

    # 4.7 Fixed wildcard-imports with inherent impl methods + extension-only impl module
    wi_dir = tmp / "w5_wild_impl"
    wi_lib = write_gl(
        wi_dir / "wlib" / "core.gl",
        """//! Core type with inherent methods.
module wlib.core

/// Counter struct.
pub struct Counter {
  n: u64
}

impl Counter {
  /// Construct a counter.
  pub fn new(n: u64) -> Counter = Counter { n }
  /// Increment counter.
  pub fn inc(self) -> u64 = self.n +% 1
}

/// Free helper function.
pub fn double_u64(x: u64) -> u64 = x *% 2
""",
    )
    wi_ext = write_gl(
        wi_dir / "wlib" / "ext.gl",
        """//! Extension impl module only defining inherent methods on Counter.
module wlib.ext
import wlib.core.{Counter}

impl Counter {
  /// Extension method.
  pub fn dec(self) -> u64 = self.n -% 1
}
""",
    )
    wi_app = write_gl(
        wi_dir / "wlib" / "app.gl",
        """//! Consumer using wildcard imports on impl-bearing modules.
module wlib.app
import wlib.core.*
import wlib.ext.* // keep comment

fn run() -> u64 {
  let c = Counter.new(10)
  double_u64(c.inc()) +% c.dec()
}

test "wildcard impl migration compiles and runs" {
  assert_eq(run(), 31)
}
""",
    )
    rc, out, err = run_cmd(
        [godel, "fix", "--only=wildcard-imports", str(wi_lib), str(wi_ext), str(wi_app)]
    )
    assert_true(rc == 0, f"fix --only=wildcard-imports on impl modules failed:\n{out}\n{err}")
    app_txt = wi_app.read_text(encoding="utf-8")
    assert_true(
        "import wlib.core.{Counter, double_u64}" in app_txt,
        f"expected selective import for wlib.core:\n{app_txt}",
    )
    assert_true(
        "import wlib.ext // keep comment" in app_txt,
        f"expected plain import for extension-only wlib.ext:\n{app_txt}",
    )
    rc, _, err = lint_only(godel, "hygiene.wildcard-import", [wi_app])
    assert_true(rc == 0, f"post-fix hygiene.wildcard-import should be 0:\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), "--path", str(wi_dir), str(wi_app)])
    assert_true(rc == 0, f"post-fix wildcard impl test failed:\n{out}\n{err}")
    rc, out, err = run_cmd(
        [godel, "fix", "--check", "--only=wildcard-imports", str(wi_lib), str(wi_ext), str(wi_app)]
    )
    assert_true(rc == 0, f"wildcard-imports not idempotent:\n{out}\n{err}")
    print("  [PASS] Fixed wildcard-imports (inherent impl + extension-only impl + idempotent)")

    # 4.8 All 7 Wave-5 codemods end-to-end (compile + test + 0 lint warnings + idempotence)
    f_w5 = write_gl(
        tmp / "w5_codemods.gl",
        """//! Wave-5 codemods E2E test.
module w5_codemods
import std.string.*
import std.vec.*

/// Dead leaf.
fn dead_leaf() -> u64 = 1

/// Dead caller.
fn dead_caller() -> u64 = dead_leaf() +% 1

/// Sample struct for merge-impl.
pub struct Acc {
  v: u64
}

impl Acc {
  /// Add one.
  pub fn inc(self) -> u64 = self.v +% 1
}

impl Acc {
  /// Add two.
  pub fn inc2(self) -> u64 = self.v +% 2
}

/// Exercise str-lit, lit-cast, else-return, collapsible-if, let-else.
pub fn compute(opt: u64?, res: Result<u64, u64>, a: bool, b: bool) -> u64 ! Alloc {
  let b1 = "hello\\n".to_string().into_bytes()
  let b2 = Vec.from_slice("world".as_bytes())
  let b3 = Vec.from_slice(b"!")
  let b4 = "hé".to_string().into_bytes()
  let c1 = 0 as% u8
  let c2 = 1_000 as% u32
  let x = match opt {
    Some(v) => v
    None => return 100
  }
  let y = match res {
    Err(_) => return 200
    Ok(v) => v
  }
  if a {
    if b {
      return x +% y +% (c1 as u64) +% (c2 as u64)
    }
  }
  var total: u64 = (b1.len +% b2.len +% b3.len +% b4.len) as u64
  if a {
    return total +% x
  } else {
    total = total +% y
  }
  let acc = Acc { v: total }
  acc.inc() +% acc.inc2()
}

test "w5 codemods preserve exact runtime behavior" {
  assert_eq(compute(Some(5), Ok(7), true, true), 1012)
  assert_eq(compute(Some(5), Ok(7), true, false), 20)
  assert_eq(compute(Some(5), Ok(7), false, true), 47)
  assert_eq(compute(None, Ok(7), false, false), 100)
  assert_eq(compute(Some(5), Err(1), false, false), 200)
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_w5)])
    assert_true(rc == 0, f"pre-fix w5_codemods test failed:\n{out}\n{err}")

    rc, out, err = run_cmd([godel, "fix", "--only=all-safe,dead-code,merge-impl", str(f_w5)])
    assert_true(rc == 0, f"fix wave5 passes failed:\n{out}\n{err}")
    fixed5 = f_w5.read_text(encoding="utf-8")
    assert_true("dead_leaf" not in fixed5 and "dead_caller" not in fixed5, f"dead-code failed:\n{fixed5}")
    assert_true(fixed5.count("impl Acc {") == 1, f"merge-impl failed:\n{fixed5}")
    assert_true('b"hello\\n".to_vec()' in fixed5, f"str-lit ASCII rewrite missing:\n{fixed5}")
    assert_true('"hé".as_bytes().to_vec()' in fixed5, f"str-lit non-ASCII rewrite missing:\n{fixed5}")
    assert_true("0u8" in fixed5 and "1_000u32" in fixed5, f"lit-cast rewrite missing:\n{fixed5}")
    assert_true("let Some(x) = opt else { return 100 }" in fixed5, f"let-else Some missing:\n{fixed5}")
    assert_true("let Ok(y) = res else { return 200 }" in fixed5, f"let-else Ok missing:\n{fixed5}")
    assert_true("if a and b {" in fixed5, f"collapsible-if missing:\n{fixed5}")
    assert_true("} else {" not in fixed5, f"else-return missing:\n{fixed5}")

    # Idempotence check
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=all-safe,dead-code,merge-impl", str(f_w5)])
    assert_true(rc == 0, f"wave5 codemods not idempotent:\n{out}\n{err}\n--- fixed ---\n{fixed5}")

    # Post-fix compile & test
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_w5)])
    assert_true(rc == 0, f"post-fix w5_codemods test failed:\n{out}\n{err}\n--- fixed ---\n{fixed5}")

    # Post-fix 0 warnings on all fixed Wave-5 rules
    rc, _, err = lint_only(
        godel,
        "hygiene.unused-private,idiom.fragmented-impl,perf.str-lit-roundtrip,prove.literal-truncating-cast,idiom.else-after-return,idiom.collapsible-if,idiom.let-else",
        [f_w5],
    )
    assert_true(rc == 0, f"post-fix w5_codemods should have 0 Wave-5 warnings:\n{err}\n--- fixed ---\n{fixed5}")
    print("  [PASS] All 7 Wave-5 codemods (dead-code, merge-impl, str-lit, lit-cast, else-return, collapsible-if, let-else)")


def test_rev_w5a1_regressions(godel: str, tmp: Path) -> None:
    print("\n== 5. Rev-W5A-1 Soundness & Parity Regressions ==")

    # R1: else-return destructuring patterns (`let (x, y)`), `let..else`, `defer`, comment gap
    f_er = write_gl(
        tmp / "w5_r1_else_return.gl",
        """//! Else-return destructuring, let-else, defer, and comment-gap soundness.
module w5_r1_else_return

/// Tuple pattern in else must not shadow tail variable.
pub fn shadow_tuple(flag: bool) -> u64 {
  let x: u64 = 10
  if flag {
    return 1
  } else {
    let (x, _y) = (99u64, 2u64)
    let _ = x
  }
  x
}

/// let..else binding in else must not shadow tail variable.
pub fn shadow_let_else(flag: bool, opt: u64?) -> u64 {
  let x: u64 = 20
  if flag {
    return 1
  } else {
    let Some(x) = opt else {
      return 2
    }
    let _ = x
  }
  x
}

/// defer in else must not widen across tail statements.
pub fn scoped_defer(flag: bool) -> u64 {
  var out: u64 = 1
  if flag {
    return 0
  } else {
    defer out = out *% 10
    out = out +% 2
  }
  out +% 5
}

/// Comment between `}` and `else` must neither warn nor rewrite.
pub fn commented_else(flag: bool) -> u64 {
  var v: u64 = 0
  if flag {
    return 1
  } /* keep comment */ else {
    v = 2
  }
  v
}

test "else-return soundness repros preserve exact semantics" {
  assert_eq(shadow_tuple(false), 10)
  assert_eq(shadow_let_else(false, Some(77)), 20)
  assert_eq(scoped_defer(false), 35)
  assert_eq(commented_else(false), 2)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.else-after-return", [f_er])
    assert_true(rc == 0, f"R1 unsafe else-return cases must NOT warn:\n{err}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=else-return", str(f_er)])
    assert_true(rc == 0, f"R1 unsafe else-return cases must NOT rewrite:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_er)])
    assert_true(rc == 0, f"R1 else-return test failed:\n{out}\n{err}")
    print("  [PASS] R1: else-return tuple/let-else shadowing, defer lifetime, comment-gap parity")

    # R2: nested `{}` in f-string, escaped `{{...}}`, extended skip attrs, trailing `where { ... }`
    f_dead = write_gl(
        tmp / "w5_r2_dead_code.gl",
        """//! Unused-private and dead-code soundness repros.
module w5_r2_dead_code
import std.format.{format}

struct Pt { x: u64 }

fn fmt_nested_helper() -> u64 = 7

fn escaped_only_dead() -> u64 = 8

@[no_mangle]
fn keep_no_mangle() -> u64 = 9

@[bench]
fn keep_bench() -> u64 = 10

fn with_where(n: u64) -> u64 = go(n)
where {
  fn go(k: u64) -> u64 = k +% 1
}

/// Calls nested-brace f-string helper and literal escaped braces.
pub fn entry() -> Vec<u8> ! Alloc {
  let _ = format(f"{{escaped_only_dead}}")
  format(f"{Pt { x: 1 }.x +% fmt_nested_helper()}")
}

test "R2 f-string nested braces and where-block survive dead-code" {
  let s = entry()
  assert_eq(s.len > 0, true)
  assert_eq(with_where(4), 5)
}
""",
    )
    rc, _, err = lint_only(godel, "hygiene.unused-private", [f_dead])
    assert_true(
        rc == 1 and err.count("hygiene.unused-private") == 1 and "escaped_only_dead" in err,
        f"R2 expected only escaped_only_dead flagged:\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=dead-code", str(f_dead)])
    assert_true(rc == 0, f"R2 fix --only=dead-code failed:\n{out}\n{err}")
    dead_fixed = f_dead.read_text(encoding="utf-8")
    assert_true("escaped_only_dead()" not in dead_fixed, f"R2 escaped_only_dead not deleted:\n{dead_fixed}")
    assert_true("fn fmt_nested_helper()" in dead_fixed, f"R2 fmt_nested_helper wrongly deleted:\n{dead_fixed}")
    assert_true("fn keep_no_mangle()" in dead_fixed, f"R2 @[no_mangle] wrongly deleted:\n{dead_fixed}")
    assert_true("fn keep_bench()" in dead_fixed, f"R2 @[bench] wrongly deleted:\n{dead_fixed}")
    assert_true("fn with_where(" in dead_fixed and "where {" in dead_fixed, f"R2 where block corrupted:\n{dead_fixed}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_dead)])
    assert_true(rc == 0, f"R2 post-dead-code test failed:\n{out}\n{err}")
    print("  [PASS] R2: f-string brace_depth + {{}} escape, extended skip_attrs, where-block safety")

    # R3: proof-safe perf.str-lit-roundtrip & --only=str-lit
    f_str = write_gl(
        tmp / "w5_r3_str_lit_proof.gl",
        """//! Proof-safe str-lit skip in contracted decls and invariant loops.
module w5_r3_str_lit_proof
import std.vec.*

/// Proved function relying on Vec.from_slice's length postcondition.
pub fn proved_bytes() -> Vec<u8> ! Alloc
  ensures len_ok: result.len == b"abc".len
{
  Vec.from_slice(b"abc")
}

/// Loop with invariant/decreases must skip str-lit.
pub fn loop_bytes() -> usize ! Alloc {
  var i: usize = 0
  var n: usize = 0
  while i < 2
      invariant i <= 2
      decreases 2 - i {
    let v = Vec.from_slice(b"abc")
    n = v.len
    i += 1
  }
  n
}
""",
    )
    rc, _, err = lint_only(godel, "perf.str-lit-roundtrip", [f_str])
    assert_true(rc == 0, f"R3 contracted/invariant Vec.from_slice must NOT warn:\n{err}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=str-lit", str(f_str)])
    assert_true(rc == 0, f"R3 contracted/invariant Vec.from_slice must NOT rewrite:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "prove", "--root", str(REPO_ROOT), str(f_str)])
    assert_true(rc == 0, f"R3 proved_bytes failed godel prove:\n{out}\n{err}")
    print("  [PASS] R3: proof-safe str-lit skip on contracts and invariant loops")

    # R4: nested generic `>>` token in fragmented-impl & merge-impl
    f_gen = write_gl(
        tmp / "w5_r4_nested_gen_impl.gl",
        """//! Nested generic `>>` inherent impl blocks.
module w5_r4_nested_gen_impl

/// Generic wrapper.
pub struct Wrap<T> {
  v: T
}

impl Wrap<Wrap<u64>> {
  /// Read inner value.
  pub fn inner(self) -> u64 = self.v.v
}

impl Wrap<Wrap<u64>> {
  /// Read inner value plus one.
  pub fn inner_inc(self) -> u64 = self.v.v +% 1
}

test "nested generic impl merges cleanly" {
  let w = Wrap { v: Wrap { v: 41u64 } }
  assert_eq(w.inner(), 41u64)
  assert_eq(w.inner_inc(), 42u64)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.fragmented-impl", [f_gen])
    assert_true(
        rc == 1 and err.count("idiom.fragmented-impl") == 1,
        f"R4 nested generic >> fragmented-impl should warn once:\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=merge-impl", str(f_gen)])
    assert_true(rc == 0, f"R4 fix --only=merge-impl failed:\n{out}\n{err}")
    gen_fixed = f_gen.read_text(encoding="utf-8")
    assert_true(gen_fixed.count("impl Wrap<Wrap<u64>> {") == 1, f"R4 merge-impl did not merge:\n{gen_fixed}")
    rc, _, err = lint_only(godel, "idiom.fragmented-impl", [f_gen])
    assert_true(rc == 0, f"R4 post-merge fragmented-impl should be 0:\n{err}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=merge-impl", str(f_gen)])
    assert_true(rc == 0, f"R4 merge-impl not idempotent:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_gen)])
    assert_true(rc == 0, f"R4 post-merge test failed:\n{out}\n{err}")
    print("  [PASS] R4: nested generic `>>` fragmented-impl detection + merge-impl")

    # R5: commented collapsible-if 1-to-1 parity + @[allow(...)] preservation in fix --only=all-safe
    f_r5 = write_gl(
        tmp / "w5_r5_parity_allow.gl",
        """//! Commented collapsible-if parity and @[allow(...)] preservation in fix.
module w5_r5_parity_allow
import std.string.*
import std.vec.*

/// Comment inside outer if must neither warn nor rewrite.
pub fn commented_if(a: bool, b: bool) -> u64 {
  var out: u64 = 0
  if a {
    // keep this explanation
    if b {
      out = 1
    }
  }
  out
}

/// Allowed len-zero must not be rewritten by fix.
@[allow(len_zero)]
pub fn allow_lz(xs: Vec<u8>) -> bool = xs.len == 0

/// Allowed str-lit and lit-cast must not be rewritten by fix.
@[allow(str_lit_roundtrip, literal_trunc_cast)]
pub fn allow_str_cast() -> u8 ! Alloc {
  let _ = "hi".to_string().into_bytes()
  0 as% u8
}

/// Allowed collapsible-if, else-after-return, and let-else must not be rewritten by fix.
@[allow(collapsible_if, else_after_return, let_else)]
pub fn allow_ctrl(opt: u64?, a: bool, b: bool) -> u64 {
  let x = match opt {
    Some(v) => v
    None => return 0
  }
  if a {
    if b {
      return x
    }
  }
  if a {
    return 1
  } else {
    let _ = x
  }
  2
}
""",
    )
    rc, _, err = lint_only(
        godel,
        "idiom.collapsible-if,idiom.len-zero,perf.str-lit-roundtrip,prove.literal-truncating-cast,idiom.else-after-return,idiom.let-else,hygiene.stale-allow",
        [f_r5],
    )
    assert_true(rc == 0, f"R5 commented collapsible-if + @[allow] should emit 0 warnings:\n{err}")
    before_r5 = f_r5.read_text(encoding="utf-8")
    rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(f_r5)])
    assert_true(rc == 0, f"R5 fix --only=all-safe failed:\n{out}\n{err}")
    after_r5 = f_r5.read_text(encoding="utf-8")
    assert_true(
        before_r5 == after_r5,
        f"R5 commented collapsible-if or @[allow] decls were wrongly modified:\n--- before ---\n{before_r5}\n--- after ---\n{after_r5}",
    )
    print("  [PASS] R5: commented collapsible-if 1-to-1 parity + @[allow(...)] preservation in fix")

    # R6: non-zero hex/bin/octal literals (`0xffffffff`, `0b10`, `0o7`) in len-zero + declaration-order-safe merge-impl
    f_r6 = write_gl(
        tmp / "w5_r6_hex_len_and_const_impl.gl",
        """//! Regression tests for radix literals in len-zero and declaration-order-safe merge-impl.
module w5_r6_hex_len_and_const_impl
import std.slice.*

/// Non-zero hex/binary/octal bounds must never be mistaken for `0` by `len-zero`.
pub fn check_bounds(bs: Slice<u8>) -> bool {
  not (bs.len > 0xffffffff or bs.len == 0x10 or bs.len == 0b10 or bs.len == 0x10usize)
}

fn jvp_rule(x: f64, dx: f64) -> (f64, f64) = (x, dx)

/// Function referencing private `jvp_rule` via `@[custom_jvp("...")]` string attribute.
@[custom_jvp("jvp_rule")]
pub fn primal_id(x: f64) -> f64 = x

/// Struct for testing merge-impl across an intervening declaration vs contiguous impls.
pub struct Bias {
  v: u64
}

impl Bias {
  /// Base value.
  pub fn base(self) -> u64 = self.v
}

impl Bias {
  /// Doubled base value (adjacent — merged into first `impl Bias`).
  pub fn doubled(self) -> u64 = self.v +% self.v
}

const BIAS_BASE: Bias = { v: 100 }

impl Bias {
  /// Offset by `BIAS_BASE` (separated by `const BIAS_BASE` — intentionally kept below `BIAS_BASE`).
  pub fn shifted(self) -> u64 = self.v +% BIAS_BASE.v
}

test "hex len bounds and order-safe merge-impl preserve runtime semantics" {
  let xs: [u8; 3] = [1, 2, 3]
  assert_eq(check_bounds(xs), true)
  let b = Bias { v: 7 }
  assert_eq(b.base(), 7)
  assert_eq(b.doubled(), 14)
  assert_eq(b.shifted(), 107)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.len-zero,hygiene.unused-private", [f_r6])
    assert_true(rc == 0, f"R6 hex/bin len comparisons and custom_jvp rule must emit 0 warnings:\n{err}")
    rc, _, err = lint_only(godel, "idiom.fragmented-impl", [f_r6])
    assert_true(
        rc == 1 and err.count("idiom.fragmented-impl") == 1,
        f"R6 expected 1 adjacent fragmented-impl warning:\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=len-zero,merge-impl,dead-code", str(f_r6)])
    assert_true(rc == 0, f"R6 fix --only=len-zero,merge-impl,dead-code failed:\n{out}\n{err}")
    r6_after = f_r6.read_text(encoding="utf-8")
    assert_true("fn jvp_rule" in r6_after, f"R6 custom_jvp target deleted by dead-code:\n{r6_after}")
    assert_true("0xffffffff" in r6_after and "0x10" in r6_after, f"R6 hex len literal corrupted:\n{r6_after}")
    assert_true(r6_after.count("impl Bias {") == 2, f"R6 merge-impl should merge adjacent pair and preserve post-const impl:\n{r6_after}")
    rc, _, err = lint_only(godel, "idiom.fragmented-impl", [f_r6])
    assert_true(rc == 0, f"R6 post-merge fragmented-impl should be 0:\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_r6)])
    assert_true(rc == 0, f"R6 runtime test after merge-impl failed:\n{out}\n{err}")
    print("  [PASS] R6: non-zero radix literals in len-zero + order-safe contiguous merge-impl")


def test_wave5b_lint_and_fix(godel: str, tmp: Path) -> None:
    print("\n== 6. Wave-5B Scope-Sound Wildcard Imports, 6 Lint Rules, & 3 Codemods ==")

    # 6.1 Scope-sound wildcard-imports: Ordering (std.order) + UInt.digit_count (std.digits) + Slots.full (std.slots)
    w5b_wild = write_gl(
        tmp / "w5b_wild_std.gl",
        """//! Consumer exercising std.order, std.digits, and std.slots wildcard rewrites.
module w5b_wild_std
import std.digits.*
import std.order.*
import std.slots.*

/// Compare two u64 values using Ordering constructors from std.order.
pub fn cmp_u64(a: u64, b: u64) -> Ordering {
  if a < b {
    Less
  } else if a > b {
    Greater
  } else {
    Equal
  }
}

/// Static inherent extension method call UInt.digit_count from std.digits.
pub fn dec_digits(x: u64) -> usize = UInt.digit_count(x, 10u8)

/// Specification referencing Slots.full from std.slots.
pub spec fn slot_is_full(w: Nat) -> Prop = Slots.full(w)

test "wildcard std rewrite compiles and runs" {
  assert_eq(cmp_u64(1, 2), Less)
  assert_eq(cmp_u64(2, 2), Equal)
  assert_eq(cmp_u64(3, 2), Greater)
  assert_eq(dec_digits(12345), 5)
}
""",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=wildcard-imports", str(w5b_wild)])
    assert_true(rc == 0, f"fix --only=wildcard-imports failed on w5b_wild_std:\n{out}\n{err}")
    wild_txt = w5b_wild.read_text(encoding="utf-8")
    assert_true(
        "import std.order.{Equal, Greater, Less, Ordering}" in wild_txt,
        f"expected Ordering + variants in selective std.order import:\n{wild_txt}",
    )
    assert_true(
        "import std.digits.{UInt.digit_count}" in wild_txt,
        f"expected UInt.digit_count in selective std.digits import:\n{wild_txt}",
    )
    assert_true(
        "import std.slots.{Slots.full}" in wild_txt,
        f"expected Slots.full in selective std.slots import:\n{wild_txt}",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(w5b_wild)])
    assert_true(rc == 0, f"post-fix w5b_wild_std test failed:\n{out}\n{err}\n--- src ---\n{wild_txt}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=wildcard-imports", str(w5b_wild)])
    assert_true(rc == 0, f"w5b_wild_std wildcard-imports not idempotent:\n{out}\n{err}")
    print("  [PASS] Scope-sound wildcard-imports (Ordering + UInt.digit_count + Slots.full)")

    # 6.2 All 6 new Wave-5B lint rules (positive, negative, @[allow], stale-allow, --prove)
    p_lib = write_gl(
        tmp / "std" / "w5b_lib_rules.gl",
        """//! Wave-5B lint rule positive, negative, and @[allow] coverage.
module std.w5b_lib_rules
import std.format.{format}
import std.vec.*

/// Domain error type (must NOT trigger stringly-error).
pub enum ParseErr {
  Empty
  BadByte
}

/// Positive c-index-loop.
pub fn sum_bad(items: Vec<u64>) -> u64 {
  var s: u64 = 0
  for i in 0..items.len {
    s = s +% items[i]
  }
  s
}

/// Negative c-index-loop cases: bare index, mutation, format, inclusive range, proof clause, allow.
pub fn sum_negatives(mut xs: Vec<u64>) -> u64 ! Alloc {
  var s: u64 = 0
  for i in 0..xs.len {
    s = s +% xs[i] +% (i as u64)
  }
  for i in 0..xs.len {
    xs[i] = xs[i] +% 1
  }
  for i in 0..xs.len {
    let _ = format(f"{xs[i]}")
  }
  for i in 0..xs.len {
    let v = xs[i]
    s = s +% v
  }
  s
}

/// Allowed c-index-loop.
@[allow(c_index_loop)]
pub fn sum_allowed(items: Vec<u64>) -> u64 {
  var s: u64 = 0
  for i in 0..items.len {
    s = s +% items[i]
  }
  s
}

/// Positive unreserved-vec-push.
pub fn push_bad(xs: Vec<u64>) -> Vec<u64> ! Alloc {
  var out: Vec<u64> = Vec.new()
  for x in xs {
    out.push(x +% 1)
  }
  out
}

/// Negative unreserved-vec-push: conditional push must NOT be flagged.
pub fn push_filtered_ok(xs: Vec<u64>) -> Vec<u64> ! Alloc {
  var out: Vec<u64> = Vec.new()
  for x in xs {
    if x > 0 {
      out.push(x)
    }
  }
  out
}

/// Allowed unreserved-vec-push.
@[allow(unreserved_vec_push)]
pub fn push_allowed(xs: Vec<u64>) -> Vec<u64> ! Alloc {
  var out: Vec<u64> = Vec.new()
  for x in xs {
    out.push(x)
  }
  out
}

/// Positive bool-param-trap (3 bools).
pub fn flags_bad(a: bool, b: bool, c: bool) -> bool = a and b and c

/// Negative bool-param-trap: private fn with 3 bools, pub fn with 2 bools.
fn priv_flags_ok(a: bool, b: bool, c: bool) -> bool = a or b or c
pub fn two_flags_ok(a: bool, b: bool) -> bool = a and b

/// Allowed bool-param-trap.
@[allow(bool_param_trap)]
pub fn flags_allowed(a: bool, b: bool, c: bool) -> bool = priv_flags_ok(a, b, c)

/// Positive tuple-return-arity (4-tuple, Result<4-tuple, _>, 4-tuple?).
pub fn quad_bad(x: u64) -> (u64, u64, u64, u64) = (x, x, x, x)
pub fn res_quad_bad(x: u64) -> Result<(u64, u64, u64, u64), ParseErr> = Ok((x, x, x, x))
pub fn opt_quad_bad(x: u64) -> (u64, u64, u64, u64)? = Some((x, x, x, x))

/// Negative tuple-return-arity (3-tuple).
pub fn triple_ok(x: u64) -> (u64, u64, u64) = (x, x, x)

/// Allowed tuple-return-arity.
@[allow(tuple_return_arity)]
pub fn quad_allowed(x: u64) -> (u64, u64, u64, u64) = (x, x, x, x)

/// Positive stringly-error (String, str, Vec<u8>, Slice<u8> in std/).
pub fn err_string_bad() -> Result<u64, String> = Ok(1)
pub fn err_str_bad() -> Result<u64, str> = Ok(2)
pub fn err_vec_bad() -> Result<u64, Vec<u8>> = Ok(3)
pub fn err_slice_bad() -> Result<u64, Slice<u8>> = Ok(4)

/// Negative stringly-error (domain enum, private fn).
pub fn err_domain_ok() -> Result<u64, ParseErr> = Ok(5)
fn err_priv_ok() -> Result<u64, String> = Ok(6)

/// Allowed stringly-error.
@[allow(stringly_error)]
pub fn err_allowed() -> Result<u64, String> = err_priv_ok()

/// Positive vacuous-requires (unsigned >= 0, 0 <= unsigned, true) and negative (signed i64 >= 0).
pub fn vac_bad(n: usize, m: u64, s: i64) -> usize
  requires n >= 0 and 0 <= m and s >= 0 and true
{ n }

/// Allowed vacuous-requires.
@[allow(vacuous_requires)]
pub fn vac_allowed(n: usize) -> usize
  requires n >= 0
{ n }
""",
    )
    for rule, want_n in [
        ("idiom.c-index-loop", 1),
        ("perf.unreserved-vec-push", 1),
        ("idiom.bool-param-trap", 1),
        ("idiom.tuple-return-arity", 3),
        ("idiom.stringly-error", 4),
        ("prove.vacuous-requires", 3),
    ]:
        rc, _, err = lint_only(godel, rule, [p_lib])
        assert_true(
            rc == 1 and err.count(rule) == want_n,
            f"expected {want_n} warnings for {rule}, got rc={rc}:\n{err}",
        )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_lib])
    assert_true(rc == 0, f"Wave-5B @[allow(...)] attributes must not trigger stale-allow:\n{err}")

    # Verify --prove flag triggers prove.vacuous-requires directly
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--prove", str(p_lib)])
    assert_true(
        rc == 1 and err.count("prove.vacuous-requires") == 3,
        f"expected --prove to flag 3 vacuous-requires:\n{err}",
    )

    # Verify idiom.stringly-error does NOT fire outside std/ and pkg/ or under tests/
    p_nonlib = write_gl(
        tmp / "app" / "nonlib_err.gl",
        """//! Non-library file must not trigger idiom.stringly-error.
module app.nonlib_err
/// App helper returning String error.
pub fn run() -> Result<u64, String> = Ok(1)
""",
    )
    p_tests_std = write_gl(
        tmp / "tests" / "std" / "test_err.gl",
        """//! Test file under tests/std/ must not trigger idiom.stringly-error.
module tests.std.test_err
/// Test helper returning String error.
pub fn run() -> Result<u64, String> = Ok(1)
""",
    )
    rc, _, err = lint_only(godel, "idiom.stringly-error", [p_nonlib, p_tests_std])
    assert_true(rc == 0, f"idiom.stringly-error should skip non-lib and tests/ paths:\n{err}")
    print("  [PASS] All 6 Wave-5B lint rules (positive, negative, @[allow], stale-allow, --prove)")

    # 6.3 Codemods: index-loop & vec-reserve (individually + composed in all-safe)
    f_loops = write_gl(
        tmp / "w5b_loops_fix.gl",
        """//! Wave-5B index-loop and vec-reserve codemod E2E test.
module w5b_loops_fix
import std.vec.*

/// Copy and increment elements (index-loop + vec-reserve compose in all-safe).
pub fn map_inc(items: Vec<u64>) -> Vec<u64> ! Alloc {
  var out: Vec<u64> = Vec.new()
  for i in 0..items.len {
    out.push(items[i] +% 1)
  }
  out
}

/// Collision avoidance: existing `item` in body forces fallback binder name.
pub fn sum_collide(items: Vec<u64>) -> u64 {
  var acc: u64 = 0
  for i in 0..items.len {
    let item = items[i] +% 10
    acc = acc +% item
  }
  acc
}

/// Allowed index-loop must stay untouched.
@[allow(c_index_loop)]
pub fn sum_kept(xs: Vec<u64>) -> u64 {
  var acc: u64 = 0
  for i in 0..xs.len {
    acc = acc +% xs[i]
  }
  acc
}

test "w5b index-loop and vec-reserve preserve runtime semantics" {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  v.push(2)
  v.push(3)
  let m = map_inc(v)
  assert_eq(m.len, 3usize)
  assert_eq(m[0], 2)
  assert_eq(m[1], 3)
  assert_eq(m[2], 4)
  assert_eq(sum_collide(v), 36)
  assert_eq(sum_kept(v), 6)
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_loops)])
    assert_true(rc == 0, f"pre-fix w5b_loops_fix test failed:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(f_loops)])
    assert_true(rc == 0, f"fix --only=all-safe failed on w5b_loops_fix:\n{out}\n{err}")
    loops_txt = f_loops.read_text(encoding="utf-8")
    assert_true("Vec.with_capacity(items.len)" in loops_txt, f"vec-reserve missing:\n{loops_txt}")
    assert_true("for item in items {" in loops_txt, f"index-loop singularization missing:\n{loops_txt}")
    assert_true("for elem in items {" in loops_txt, f"index-loop collision fallback missing:\n{loops_txt}")
    assert_true("for i in 0..xs.len {" in loops_txt, f"@[allow(c_index_loop)] was rewritten:\n{loops_txt}")
    rc, _, err = lint_only(godel, "idiom.c-index-loop,perf.unreserved-vec-push", [f_loops])
    assert_true(rc == 0, f"post-fix w5b_loops_fix still has lint warnings:\n{err}\n{loops_txt}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=all-safe", str(f_loops)])
    assert_true(rc == 0, f"w5b_loops_fix all-safe not idempotent:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_loops)])
    assert_true(rc == 0, f"post-fix w5b_loops_fix test failed:\n{out}\n{err}\n{loops_txt}")
    print("  [PASS] Wave-5B index-loop & vec-reserve codemods (composition, collision avoidance, idempotence)")

    # 6.4 Standalone opt-in codemod: explicit-self (NOT in all-safe, safety guards)
    f_self = write_gl(
        tmp / "w5b_explicit_self.gl",
        """//! Wave-5B standalone explicit-self codemod E2E test.
module w5b_explicit_self
import std.format.{format}

/// Helper record with field `p` to verify dot-member preservation and record-field safety.
pub struct Wrap {
  p: u64
}

/// Helper record with `Pt` field `p` to verify record shorthand `{ p }` safety.
pub struct Holder {
  p: Pt
}

/// Point struct exercising safe and unsafe explicit-self receiver cases.
pub struct Pt {
  x: u64
  y: u64
}

impl Pt {
  /// Safe shared receiver + dot-member `.p` on another struct stays `.p`.
  pub fn get_sum(p: Pt, w: Wrap) -> u64 = p.x +% p.y +% w.p

  /// Safe mut receiver.
  pub fn bump(mut p: Pt, dx: u64) {
    p.x = p.x +% dx
  }

  /// Safe own receiver.
  pub fn into_x(own p: Pt) -> u64 = p.x

  /// Symmetric binary helper must NOT be rewritten.
  pub fn dist(a: Pt, b: Pt) -> u64 = a.x +% b.x

  /// Inner shadowing must NOT be rewritten.
  pub fn shadowed(p: Pt) -> u64 {
    let p = p.x +% 1
    p
  }

  /// Record field label `{ p: ... }` must NOT be rewritten.
  pub fn make_wrap(p: Pt) -> Wrap = Wrap { p: p.x }

  /// Record shorthand `{ p }` must NOT be rewritten.
  pub fn make_holder(own p: Pt) -> Holder = Holder { p }

  /// Format string mentioning `p` must NOT be rewritten.
  pub fn with_format(p: Pt) -> u64 ! Alloc {
    let p_val = p.x
    let _ = format(f"{p.x}")
    p_val
  }

  /// Proved contract method must NOT be rewritten.
  pub fn proved_x(p: Pt) -> u64
    ensures ok: result == p.x
  { p.x }

  /// Explicitly allowed method must NOT be rewritten.
  @[allow(explicit_self)]
  pub fn allowed_y(p: Pt) -> u64 = p.y
}

test "w5b explicit-self preserves exact runtime semantics" {
  var pt = Pt { x: 10, y: 20 }
  let w = Wrap { p: 5 }
  assert_eq(pt.get_sum(w), 35)
  pt.bump(7)
  assert_eq(pt.x, 17)
  assert_eq(Pt.dist(pt, Pt { x: 3, y: 0 }), 20)
  assert_eq(pt.shadowed(), 18)
  assert_eq(pt.make_wrap().p, 17)
  assert_eq(pt.with_format(), 17)
  assert_eq(pt.proved_x(), 17)
  assert_eq(pt.allowed_y(), 20)
  assert_eq(Pt.make_holder(Pt { x: 4, y: 5 }).p.x, 4)
  assert_eq(pt.into_x(), 17)
}
""",
    )
    # Verify explicit-self is NOT included in all-safe
    orig_self = f_self.read_text(encoding="utf-8")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=all-safe", str(f_self)])
    assert_true(
        "fn get_sum(p: Pt" in f_self.read_text(encoding="utf-8") and rc == 0,
        f"explicit-self must NOT run under --only=all-safe (rc={rc}):\n{out}\n{err}",
    )
    # Run standalone --only=explicit-self
    rc, out, err = run_cmd([godel, "fix", "--only=explicit-self", str(f_self)])
    assert_true(rc == 0, f"fix --only=explicit-self failed:\n{out}\n{err}")
    self_txt = f_self.read_text(encoding="utf-8")
    assert_true("pub fn get_sum(self, w: Wrap) -> u64 = self.x +% self.y +% w.p" in self_txt, f"get_sum rewrite wrong:\n{self_txt}")
    assert_true("pub fn bump(mut self, dx: u64)" in self_txt and "self.x = self.x +% dx" in self_txt, f"bump rewrite wrong:\n{self_txt}")
    assert_true("pub fn into_x(own self) -> u64 = self.x" in self_txt, f"into_x rewrite wrong:\n{self_txt}")
    assert_true("pub fn dist(a: Pt, b: Pt)" in self_txt, f"symmetric dist was rewritten:\n{self_txt}")
    assert_true("pub fn shadowed(p: Pt)" in self_txt, f"shadowed was rewritten:\n{self_txt}")
    assert_true("pub fn make_wrap(p: Pt)" in self_txt, f"record-field make_wrap was rewritten:\n{self_txt}")
    assert_true("pub fn make_holder(own p: Pt)" in self_txt, f"record-shorthand make_holder was rewritten:\n{self_txt}")
    assert_true("pub fn with_format(p: Pt)" in self_txt, f"KFormat with_format was rewritten:\n{self_txt}")
    assert_true("pub fn proved_x(p: Pt)" in self_txt, f"proved_x was rewritten:\n{self_txt}")
    assert_true("pub fn allowed_y(p: Pt)" in self_txt, f"allowed_y was rewritten:\n{self_txt}")
    assert_true(self_txt != orig_self, "expected explicit-self to modify file")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=explicit-self", str(f_self)])
    assert_true(rc == 0, f"explicit-self not idempotent:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_self)])
    assert_true(rc == 0, f"post-fix w5b_explicit_self test failed:\n{out}\n{err}\n{self_txt}")
    print("  [PASS] Wave-5B standalone explicit-self codemod (mut/own/dot-member/shadow/record/f-str/proof safety)")

    # 6.5 Rev-W5B-1 soundness & parity regressions
    # (a) explicit-self: `?.` optional chain, newline-separated record field label,
    #     generic `impl<T> Boxed<T>` 1:1 lint/fix parity, hypothesis label collision
    f_r5b = write_gl(
        tmp / "w5b_rev_explicit_self.gl",
        """//! Rev-W5B-1 explicit-self soundness & generic impl parity regressions.
module w5b_rev_explicit_self

/// Record with two fields for newline-separated field-label test.
pub struct Wrap2 {
  a: u64
  p: u64
}

/// Optional-chain target with field `p`.
pub struct OptWrap {
  p: u64
}

/// Generic wrapper struct for `impl<T> Boxed<T>` parity.
pub struct Boxed<T> {
  val: T
}

impl<T> Boxed<T> {
  /// Generic receiver matches `Boxed<T>` — should both warn and rewrite to `self`.
  pub fn get(b: Boxed<T>) -> T = b.val

  /// Non-matching concrete parameter inside `impl<T> Boxed<T>` must neither warn nor rewrite.
  pub fn unwrap_u64(b: Boxed<u64>) -> u64 = b.val
}

/// Point struct exercising `?.` member access and newline-separated record field label.
pub struct Pt2 {
  x: u64
}

impl Pt2 {
  /// Optional-chain `ow?.p` must stay `ow?.p` while `p.x` rewrites to `self.x`.
  pub fn opt_sum(p: Pt2, ow: OptWrap?) -> u64 = p.x +% (ow?.p ?: 0u64)

  /// Newline-separated record field label `p:` must NOT rewrite `p:` to `self:`.
  pub fn make_wrap2(p: Pt2) -> Wrap2 {
    Wrap2 {
      a: 1
      p: p.x
    }
  }
}

test "Rev-W5B-1 explicit-self regressions preserve semantics" {
  let b = Boxed { val: 42u64 }
  assert_eq(b.get(), 42u64)
  assert_eq(Boxed.unwrap_u64(b), 42u64)
  let pt = Pt2 { x: 10 }
  assert_eq(pt.opt_sum(Some(OptWrap { p: 5 })), 15)
  assert_eq(pt.opt_sum(None), 10)
  assert_eq(pt.make_wrap2().p, 10)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.explicit-self", [f_r5b])
    assert_true(
        rc == 1 and err.count("idiom.explicit-self") == 3 and "unwrap_u64" not in err,
        f"expected 3 explicit-self warnings (Boxed.get, Pt2.opt_sum, Pt2.make_wrap2; NOT unwrap_u64):\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=explicit-self", str(f_r5b)])
    assert_true(rc == 0, f"fix --only=explicit-self failed on f_r5b:\n{out}\n{err}")
    r5b_txt = f_r5b.read_text(encoding="utf-8")
    assert_true("pub fn get(self) -> T = self.val" in r5b_txt, f"generic impl<T> Boxed<T> get not rewritten:\n{r5b_txt}")
    assert_true("pub fn unwrap_u64(b: Boxed<u64>)" in r5b_txt, f"non-matching unwrap_u64 should not rewrite:\n{r5b_txt}")
    assert_true("pub fn opt_sum(self, ow: OptWrap?) -> u64 = self.x +% (ow?.p ?: 0u64)" in r5b_txt, f"optional chain ?.p corrupted:\n{r5b_txt}")
    assert_true("pub fn make_wrap2(p: Pt2)" in r5b_txt and "self: self.x" not in r5b_txt, f"newline record field label corrupted:\n{r5b_txt}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_r5b)])
    assert_true(rc == 0, f"post-fix f_r5b test failed:\n{out}\n{err}\n{r5b_txt}")

    # (b) c-index-loop: `s: str` and `cs[i].bump()` (`mut self`) must NOT be flagged or rewritten
    f_cidx = write_gl(
        tmp / "w5b_rev_c_index.gl",
        """//! Rev-W5B-1 c-index-loop soundness: str indexing & custom mut-self method calls.
module w5b_rev_c_index
import std.vec.*

/// Mutable counter struct with a `mut self` method.
pub struct Counter {
  n: u64
}

impl Counter {
  /// Increment counter in place (`mut self`).
  pub fn bump(mut self) {
    self.n = self.n +% 1
  }
}

/// Looping over `str` bytes via `0..s.len` must NOT rewrite to `for x in s`.
pub fn count_a(s: str) -> u64 {
  var c: u64 = 0
  for i in 0..s.len {
    if s[i] == b'a' {
      c = c +% 1
    }
  }
  c
}

/// Calling custom `mut self` method `cs[i].bump()` must NOT rewrite to immutable `for c in cs`.
pub fn bump_all(mut cs: Vec<Counter>) {
  for i in 0..cs.len {
    cs[i].bump()
  }
}

/// Reading a struct field `cs[i].n` on `Vec<Counter>` SHOULD still be flagged and rewritten.
pub fn sum_all(cs: Vec<Counter>) -> u64 {
  var total: u64 = 0
  for i in 0..cs.len {
    total = total +% cs[i].n
  }
  total
}

test "Rev-W5B-1 c-index-loop soundness compiles and runs" {
  assert_eq(count_a("banana"), 3)
  var cs: Vec<Counter> = Vec.new()
  cs.push(Counter { n: 1 })
  cs.push(Counter { n: 2 })
  bump_all(&cs)
  assert_eq(sum_all(cs), 5)
}
""",
    )
    rc, _, err = lint_only(godel, "idiom.c-index-loop", [f_cidx])
    assert_true(
        rc == 1 and err.count("idiom.c-index-loop") == 1 and "0..cs.len" in err,
        f"expected exactly 1 c-index-loop warning (sum_all only; NOT count_a/bump_all):\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=index-loop", str(f_cidx)])
    assert_true(rc == 0, f"fix --only=index-loop failed on f_cidx:\n{out}\n{err}")
    cidx_txt = f_cidx.read_text(encoding="utf-8")
    assert_true("for i in 0..s.len" in cidx_txt, f"str loop should not be rewritten:\n{cidx_txt}")
    assert_true("cs[i].bump()" in cidx_txt, f"mut-self bump loop should not be rewritten:\n{cidx_txt}")
    assert_true("for elem in cs {" in cidx_txt or "for c in cs {" in cidx_txt, f"sum_all should rewrite:\n{cidx_txt}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_cidx)])
    assert_true(rc == 0, f"post-fix f_cidx test failed:\n{out}\n{err}\n{cidx_txt}")

    # (c) wildcard-imports: private `fn common()` in `a.gl` vs `pub fn common()` in `b.gl`
    priv_dir = tmp / "w5b_priv_wild"
    p_a = write_gl(
        priv_dir / "pw" / "a.gl",
        """//! Module with private helper `common` and pub `alpha`.
module pw.a

fn common() -> u64 = 1

/// Public helper.
pub fn alpha() -> u64 = common() +% 10
""",
    )
    p_b = write_gl(
        priv_dir / "pw" / "b.gl",
        """//! Module exporting `pub fn common`.
module pw.b

/// Public `common` exported from `pw.b`.
pub fn common() -> u64 = 100
""",
    )
    p_use = write_gl(
        priv_dir / "pw" / "app.gl",
        """//! Consumer importing both `pw.a.*` and `pw.b.*`.
module pw.app
import pw.a.*
import pw.b.*

/// Uses `alpha` from `pw.a` and `pub fn common` from `pw.b`.
pub fn run() -> u64 = alpha() +% common()

test "wildcard-imports skips private collision" {
  assert_eq(run(), 111)
}
""",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=wildcard-imports", str(p_a), str(p_b), str(p_use)])
    assert_true(rc == 0, f"fix --only=wildcard-imports on priv collision failed:\n{out}\n{err}")
    use_txt = p_use.read_text(encoding="utf-8")
    assert_true("import pw.a.{alpha}" in use_txt and "import pw.b.{common}" in use_txt, f"private fn leaked into selective import:\n{use_txt}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), "--path", str(priv_dir), str(p_use)])
    assert_true(rc == 0, f"post-fix priv collision test failed:\n{out}\n{err}\n{use_txt}")

    # (d) `--idiom --doc --prove` composition: keeps unused-import + line-width + vacuous-requires,
    #     and does NOT turn on extended `idiom.c-index-loop`
    f_comp = write_gl(
        tmp / "w5b_prove_compose.gl",
        """//! Test --idiom --doc --prove flag composition.
module w5b_prove_compose
import std.order.{Ordering}

/// Uses vacuous requires and a c-index-loop (only prove.* + standard idiom/doc should fire).
pub fn work(xs: Vec<u64>, n: usize) -> u64
  requires n >= 0
{
  var s: u64 = 0
  for i in 0..xs.len {
    s = s +% xs[i]
  }
  s
}

test "dummy" {
  assert_eq(work(Vec.new(), 0), 0)
}
""",
    )
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--idiom", "--doc", "--prove", str(f_comp)])
    assert_true(
        rc == 1
        and "hygiene.unused-import" in err
        and "prove.vacuous-requires" in err
        and "idiom.c-index-loop" not in err,
        f"--idiom --doc --prove composition mismatch:\n{err}",
    )
    print("  [PASS] Rev-W5B-1 soundness & parity regressions (?.p, newline fields, impl<T>, str/mut-self c-index, pub-gated wildcard, --prove compose)")


def test_wave5c_wildcard_clone_optmap(godel: str, tmp: Path) -> None:
    print("\n== 7. Wave-5C Wildcard-Import Parity, perf.redundant-clone, & idiom.option-map ==")

    # 7.1 Multi-line selective import & block-comment header + macro def vs macro call + @[allow(wildcard_import)] + Zone<T>
    w5c_dir = tmp / "w5c_wild"
    p_a = write_gl(
        w5c_dir / "w5c" / "a.gl",
        """//! Module exporting two helpers for multi-line selective import test.
module w5c.a

/// First helper.
pub fn alpha() -> u64 = 10

/// Second helper.
pub fn beta() -> u64 = 20
""",
    )
    p_b = write_gl(
        w5c_dir / "w5c" / "b.gl",
        """//! Module exporting an ordinary macro definition and a pub function.
module w5c.b

/// Ordinary exported macro definition (selectively importable).
pub macro add_one(x) = x +% 1

/// Public function.
pub fn gamma() -> u64 = 30
""",
    )
    p_gen = write_gl(
        w5c_dir / "w5c" / "gen.gl",
        """//! Generative macro-call module synthesizing pub functions via ident_concat!.
module w5c.gen

macro def_vals(entries) {
  for (nm, v) in entries {
    /// Generated constant accessor.
    pub fn ident_concat!(get_, nm)() -> u64 = v
  }
}

def_vals!([(one, 1), (two, 2)])
""",
    )
    p_app = write_gl(
        w5c_dir / "w5c" / "app.gl",
        """//! App exercising multi-line selective imports, block-comment header, and Zone<T>.
module w5c.app
/*
 * Multi-line block comment inside import header.
 */
import std.ref.*
import w5c.a.{
  alpha,
  beta,
}
import w5c.b.*

/// Arena-backed cell verifying Zone<T> desugaring adds ArenaStore, ArenaStore.new, ArenaView.
pub struct Cell {
  v: u64
}

/// Entry using multi-line selective imports, macro module, and Zone<T>.
pub fn run() -> u64 ! Alloc {
  var z: Zone<Cell> = Zone.new()
  let r = z.new(Cell { v: alpha() +% beta() +% gamma() })
  let _ = r
  alpha() +% beta() +% gamma()
}

test "w5c wildcard-imports header + Zone<T> compiles and runs" {
  assert_eq(run(), 60)
}
""",
    )
    p_allow = write_gl(
        w5c_dir / "w5c" / "allowed_wild.gl",
        """//! Module suppressing hygiene.wildcard-import via @[allow(wildcard_import)] on decl 0.
module w5c.allowed_wild
import w5c.gen.*

/// Explicitly allowed wildcard import of generative macro-table module.
@[allow(wildcard_import)]
pub fn run_gen() -> u64 = get_one() +% get_two()

test "w5c allowed generative wildcard compiles and runs" {
  assert_eq(run_gen(), 3)
}
""",
    )
    rc, out, err = run_cmd(
        [godel, "fix", "--only=wildcard-imports", str(p_a), str(p_b), str(p_gen), str(p_app), str(p_allow)]
    )
    assert_true(rc == 0, f"fix --only=wildcard-imports failed on w5c_wild:\n{out}\n{err}")
    app_txt = p_app.read_text(encoding="utf-8")
    assert_true(
        "import w5c.b.{gamma}" in app_txt,
        f"multi-line import or decl_is_macro blocked w5c.b wildcard rewrite:\n{app_txt}",
    )
    assert_true(
        "import std.ref.{ArenaStore, ArenaStore.new, ArenaView, Zone}" in app_txt,
        f"Zone<T> desugaring items missing from std.ref selective import:\n{app_txt}",
    )
    allow_txt = p_allow.read_text(encoding="utf-8")
    assert_true(
        "import w5c.gen.*" in allow_txt,
        f"generative macro-call or @[allow(wildcard_import)] wildcard was wrongly rewritten:\n{allow_txt}",
    )
    rc, _, err = lint_only(godel, "hygiene.wildcard-import,hygiene.stale-allow", [p_app, p_allow])
    assert_true(rc == 0, f"post-fix wildcard-import or stale-allow warnings remained:\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), "--path", str(w5c_dir), str(p_app), str(p_allow)])
    assert_true(rc == 0, f"post-fix w5c_wild tests failed:\n{out}\n{err}\n--- app ---\n{app_txt}")
    rc, out, err = run_cmd(
        [godel, "fix", "--check", "--only=wildcard-imports", str(p_a), str(p_b), str(p_gen), str(p_app), str(p_allow)]
    )
    assert_true(rc == 0, f"w5c_wild wildcard-imports not idempotent:\n{out}\n{err}")
    print("  [PASS] 7.1 Multi-line header + block comment + decl_is_macro_call + Zone<T> + @[allow(wildcard_import)]")

    # 7.2 perf.redundant-clone & --only=redundant-clone (Cases A & B + negatives + --perf + all-safe)
    f_rc = write_gl(
        tmp / "w5c_redundant_clone.gl",
        """//! Test perf.redundant-clone and --only=redundant-clone.
module w5c_redundant_clone
import std.format.{format}
import std.indexmap.{IndexMap}
import std.string.*
import std.vec.*

/// Non-generic Copy struct (Case B positive).
pub struct SmallPt {
  x: u64
} deriving(Copy, Eq, Clone)

/// Non-Copy struct (Case B negative).
pub struct Bag {
  xs: Vec<u8>
} deriving(Eq, Clone)

/// Generic Copy struct (Case B negative because generic param may be non-Copy).
pub struct GenBox<T> {
  v: T
} deriving(Copy, Eq, Clone)

/// Positive Cases A (fresh rvalues) and B (primitive & local Copy identifiers).
pub fn redundant_cases(n: u64, flag: bool, pt: SmallPt, s: str, bs: Slice<u8>, bag: Bag) -> Vec<u8> ! Alloc {
  let a = n.clone()
  let b = flag.clone()
  let c = pt.clone()
  let d = s.to_string().clone()
  let e = bs.to_vec().clone()
  let f: Vec<u8> = Vec.new().clone()
  let g: Vec<u8> = Vec.with_capacity(4).clone()
  let h = Vec.from_slice(bs).clone()
  let k = Vec.filled(2, 0u8).clone()
  let m = String.new().clone()
  let p = String.from("hi").clone()
  let q = String.from_bytes(bs).clone()
  let dbl = bag.clone().clone()
  let fm = format(f"{a}-{b}-{c.x}-{d}-{e.len}-{f.len}-{g.len}-{h.len}-{k.len}-{m}-{p}-{q}-{dbl.xs.len}").clone()
  fm
}

/// Negative cases: non-Copy Bag, generic GenBox, comment in suffix, proof clause, and @[allow].
pub fn negative_cases(bag: Bag, gb: GenBox<u64>, n: u64) -> (Bag, GenBox<u64>, u64) ! Alloc {
  let b2 = bag.clone()
  let g2 = gb.clone()
  let c2 = n /* keep comment */ .clone()
  (b2, g2, c2)
}

/// Proof-contracted function must be skipped.
pub fn proved_clone(n: u64) -> u64
  ensures eq_n: result == n
{
  n.clone()
}

/// Allowed redundant clone must stay untouched and not trigger stale-allow.
@[allow(redundant_clone)]
pub fn allowed_clone(n: u64) -> u64 = n.clone()

test "redundant-clone preserves runtime semantics" {
  let bag = Bag { xs: b"ab".to_vec() }
  let out = redundant_cases(7, true, SmallPt { x: 3 }, "ok", b"xy", bag.clone())
  assert_eq(out.len > 0, true)
  let (b2, g2, c2) = negative_cases(bag, GenBox { v: 9 }, 5)
  assert_eq(b2.xs.len, 2usize)
  assert_eq(g2.v, 9)
  assert_eq(c2, 5)
  assert_eq(proved_clone(4), 4)
  assert_eq(allowed_clone(8), 8)
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_rc)])
    assert_true(rc == 0, f"pre-fix w5c_redundant_clone test failed:\n{out}\n{err}")
    rc, _, err = lint_only(godel, "perf.redundant-clone", [f_rc])
    assert_true(
        rc == 1 and err.count("perf.redundant-clone") == 14,
        f"expected 14 perf.redundant-clone warnings, got rc={rc}:\n{err}",
    )
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--perf", str(f_rc)])
    assert_true(
        rc == 1 and err.count("perf.redundant-clone") == 14,
        f"expected --perf to report 14 perf.redundant-clone warnings:\n{err}",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [f_rc])
    assert_true(rc == 0, f"allowed_clone must not trigger stale-allow:\n{err}")

    rc, out, err = run_cmd([godel, "fix", "--only=redundant-clone", str(f_rc)])
    assert_true(rc == 0, f"fix --only=redundant-clone failed:\n{out}\n{err}")
    rc_txt = f_rc.read_text(encoding="utf-8")
    assert_true("let a = n\n" in rc_txt and "let b = flag\n" in rc_txt and "let c = pt\n" in rc_txt, f"Case B rewrite failed:\n{rc_txt}")
    assert_true("let d = s.to_string()\n" in rc_txt and "let f: Vec<u8> = Vec.new()\n" in rc_txt, f"Case A rewrite failed:\n{rc_txt}")
    assert_true("let dbl = bag.clone()\n" in rc_txt, f"double clone rewrite failed:\n{rc_txt}")
    assert_true("let b2 = bag.clone()" in rc_txt, f"non-Copy bag.clone() was wrongly stripped:\n{rc_txt}")
    assert_true("let g2 = gb.clone()" in rc_txt, f"generic GenBox gb.clone() was wrongly stripped:\n{rc_txt}")
    assert_true("n /* keep comment */ .clone()" in rc_txt, f"commented .clone() was wrongly stripped:\n{rc_txt}")
    assert_true("pub fn allowed_clone(n: u64) -> u64 = n.clone()" in rc_txt, f"@[allow] was wrongly stripped:\n{rc_txt}")
    rc, _, err = lint_only(godel, "perf.redundant-clone", [f_rc])
    assert_true(rc == 0, f"post-fix perf.redundant-clone should be 0:\n{err}\n{rc_txt}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=redundant-clone", str(f_rc)])
    assert_true(rc == 0, f"redundant-clone not idempotent:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_rc)])
    assert_true(rc == 0, f"post-fix w5c_redundant_clone test failed:\n{out}\n{err}\n{rc_txt}")
    print("  [PASS] 7.2 perf.redundant-clone + --only=redundant-clone (Cases A & B, negatives, --perf, idempotent)")

    # 7.3 idiom.option-map & --only=opt-map (pure fn, ! Alloc negative, mut negative, Option.Some, --idiom, all-safe)
    f_om = write_gl(
        tmp / "w5c_option_map.gl",
        """//! Test idiom.option-map and --only=opt-map including ! Alloc and mut soundness gates.
module w5c_option_map
import std.vec.*

/// Counter with a mut-self method (cannot be mutated inside pure Option.map closure).
pub struct Counter {
  n: u64
}

impl Counter {
  /// Increment and return value.
  pub fn bump(mut self, x: u64) -> u64 {
    self.n = self.n +% x
    self.n
  }
}

fn pure_double(x: u64) -> u64 = x *% 2

/// Positive 1: pure fn calling another pure fn.
pub fn map_pure_call(o: u64?) -> u64? {
  match o {
    Some(x) => Some(pure_double(x))
    None => None
  }
}

/// Positive 2: reversed arms + qualified Option.Some/Option.None + non-atomic scrutinee wrapping.
pub fn map_qualified_expr(cond: bool, a: u64?, b: u64?) -> u64? {
  match if cond { a } else { b } {
    Option.None => Option.None
    Option.Some(v) => Option.Some(v +% 10)
  }
}

/// Positive 3: effect-free arithmetic inside an ! Alloc fn (still 100% pure).
pub fn map_pure_in_alloc(o: u64?) -> u64? ! Alloc {
  let _tmp: Vec<u8> = Vec.new()
  match o {
    Some(x) => Some(x +% 1)
    None => None
  }
}

/// Negative 1: ! Alloc effectful call inside Some arm MUST NOT be flagged or rewritten.
pub fn map_alloc_negative(o: u64?) -> Vec<u64>? ! Alloc {
  match o {
    Some(x) => Some(Vec.filled(1, x))
    None => None
  }
}

/// Negative 2: parenless .clone inside ! Alloc fn MUST NOT be flagged or rewritten.
pub fn map_clone_negative(o: Vec<u8>?) -> Vec<u8>? ! Alloc {
  match o {
    Some(v) => Some(v.clone())
    None => None
  }
}

/// Negative 3: mut receiver capture in pure fn MUST NOT be flagged or rewritten.
pub fn map_mut_negative(mut c: Counter, o: u64?) -> u64? {
  match o {
    Some(x) => Some(c.bump(x))
    None => None
  }
}

/// Negative 4: identity Some(x) => Some(x) MUST NOT become .map(x => x).
pub fn map_identity_negative(o: u64?) -> u64? {
  match o {
    Some(x) => Some(x)
    None => None
  }
}

/// Negative 5: comment inside match MUST NOT be flagged or rewritten.
pub fn map_comment_negative(o: u64?) -> u64? {
  match o {
    // preserve comment
    Some(x) => Some(x +% 1)
    None => None
  }
}

/// Negative 6: @[allow(option_map)] suppresses warning and codemod without stale-allow.
@[allow(option_map)]
pub fn map_allowed(o: u64?) -> u64? {
  match o {
    Some(x) => Some(pure_double(x))
    None => None
  }
}

test "option-map preserves runtime semantics" {
  assert_eq(map_pure_call(Some(5)), Some(10))
  assert_eq(map_pure_call(None), None)
  assert_eq(map_qualified_expr(true, Some(3), Some(9)), Some(13))
  assert_eq(map_qualified_expr(false, Some(3), None), None)
  assert_eq(map_pure_in_alloc(Some(4)), Some(5))
  let mv = map_alloc_negative(Some(7))
  assert_eq(mv is Some(_), true)
  let mc = map_clone_negative(Some(b"hi".to_vec()))
  assert_eq(mc is Some(_), true)
  var c = Counter { n: 1 }
  assert_eq(map_mut_negative(&c, Some(4)), Some(5))
  assert_eq(c.n, 5)
  assert_eq(map_identity_negative(Some(2)), Some(2))
  assert_eq(map_comment_negative(Some(2)), Some(3))
  assert_eq(map_allowed(Some(6)), Some(12))
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_om)])
    assert_true(rc == 0, f"pre-fix w5c_option_map test failed:\n{out}\n{err}")
    rc, _, err = lint_only(godel, "idiom.option-map", [f_om])
    assert_true(
        rc == 1 and err.count("idiom.option-map") == 3,
        f"expected 3 idiom.option-map warnings, got rc={rc}:\n{err}",
    )
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--idiom", str(f_om)])
    assert_true(
        rc == 1 and err.count("idiom.option-map") == 3,
        f"expected --idiom to report 3 idiom.option-map warnings:\n{err}",
    )
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [f_om])
    assert_true(rc == 0, f"map_allowed must not trigger stale-allow:\n{err}")

    rc, out, err = run_cmd([godel, "fix", "--only=opt-map", str(f_om)])
    assert_true(rc == 0, f"fix --only=opt-map failed:\n{out}\n{err}")
    om_txt = f_om.read_text(encoding="utf-8")
    assert_true("o.map(x => pure_double(x))" in om_txt, f"pure call opt-map rewrite missing:\n{om_txt}")
    assert_true("(if cond { a } else { b }).map(v => v +% 10)" in om_txt, f"wrapped scrutinee opt-map rewrite missing:\n{om_txt}")
    assert_true("o.map(x => x +% 1)" in om_txt, f"pure-in-alloc opt-map rewrite missing:\n{om_txt}")
    assert_true("Some(Vec.filled(1, x))" in om_txt, f"! Alloc Vec.filled match was wrongly rewritten:\n{om_txt}")
    assert_true("Some(v.clone())" in om_txt, f"! Alloc v.clone() match was wrongly rewritten:\n{om_txt}")
    assert_true("Some(c.bump(x))" in om_txt, f"mut receiver c.bump match was wrongly rewritten:\n{om_txt}")
    assert_true("Some(x) => Some(x)" in om_txt, f"identity match was wrongly rewritten:\n{om_txt}")
    assert_true("// preserve comment" in om_txt, f"commented match was wrongly rewritten:\n{om_txt}")
    rc, _, err = lint_only(godel, "idiom.option-map", [f_om])
    assert_true(rc == 0, f"post-fix idiom.option-map should be 0:\n{err}\n{om_txt}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=opt-map", str(f_om)])
    assert_true(rc == 0, f"opt-map not idempotent:\n{out}\n{err}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_om)])
    assert_true(rc == 0, f"post-fix w5c_option_map test failed:\n{out}\n{err}\n{om_txt}")

    # 7.4 Verify redundant-clone & opt-map both compose under --only=all-safe
    f_both = write_gl(
        tmp / "w5c_all_safe.gl",
        """//! Verify redundant-clone and opt-map both run inside --only=all-safe.
module w5c_all_safe

fn inc(x: u64) -> u64 = x +% 1

/// Uses both redundant .clone() on u64 and pure option-map match.
pub fn combo(o: u64?, n: u64) -> u64? {
  match o {
    Some(x) => Some(inc(x +% n.clone()))
    None => None
  }
}

test "all-safe combo compiles and runs" {
  assert_eq(combo(Some(4), 10), Some(15))
  assert_eq(combo(None, 10), None)
}
""",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=all-safe", str(f_both)])
    assert_true(rc == 0, f"fix --only=all-safe failed on w5c_all_safe:\n{out}\n{err}")
    both_txt = f_both.read_text(encoding="utf-8")
    assert_true("o.map(x => inc(x +% n))" in both_txt, f"all-safe did not compose redundant-clone + opt-map:\n{both_txt}")
    rc, _, err = lint_only(godel, "perf.redundant-clone,idiom.option-map", [f_both])
    assert_true(rc == 0, f"post-all-safe combo still has warnings:\n{err}\n{both_txt}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_both)])
    assert_true(rc == 0, f"post-all-safe combo test failed:\n{out}\n{err}\n{both_txt}")
    print("  [PASS] 7.3 idiom.option-map + --only=opt-map & 7.4 --only=all-safe composition")

    # 7.5 Rev-W5C-1 soundness & lint-gate regressions (all 6 findings)
    # (1) Zone<T> + Weak<T> / downgrade / delete -> SlotStore + 0 hygiene.unused-import
    r5c_dir = tmp / "w5c_rev_zone"
    p_zone = write_gl(
        r5c_dir / "rz" / "zone_weak.gl",
        """//! Zone<T> + Weak<T> wildcard rewrite + hygiene.unused-import compatibility.
module rz.zone_weak
import std.ref.*

/// Arena node exercising Zone<T> + Weak<T> (SlotStore lowering).
pub struct Node {
  v: u64
}

/// Allocate, downgrade to Weak, upgrade, and delete.
pub fn run_zone_weak() -> u64 ! Alloc {
  var z: Zone<Node> = Zone.new()
  let r: Ref<Node> = z.new(Node { v: 42 })
  let w: Weak<Node> = z.downgrade(r)
  let got = if let Some(u) = z.upgrade(w) { u.v } else { 0u64 }
  let _ = z.delete(r)
  got
}

test "Zone<T> + Weak<T> compiles, runs, and stays unused-import clean" {
  assert_eq(run_zone_weak(), 42)
}
""",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=wildcard-imports", str(p_zone)])
    assert_true(rc == 0, f"7.5.1 wildcard-imports failed on zone_weak:\n{out}\n{err}")
    zw_txt = p_zone.read_text(encoding="utf-8")
    for sym in ["ArenaStore", "ArenaStore.new", "ArenaView", "SlotStore", "SlotStore.new", "SlotView", "Zone", "Weak"]:
        assert_true(sym in zw_txt, f"7.5.1 missing {sym} in rewritten std.ref import:\n{zw_txt}")
    rc, _, err = lint_only(godel, "hygiene.wildcard-import,hygiene.unused-import", [p_zone])
    assert_true(rc == 0, f"7.5.1 rewritten Zone<T> + Weak<T> triggered unused-import/wildcard:\n{err}\n{zw_txt}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), "--path", str(r5c_dir), str(p_zone)])
    assert_true(rc == 0, f"7.5.1 post-fix Zone<T> + Weak<T> test failed:\n{out}\n{err}\n{zw_txt}")

    # (2, 3, 4) option-map: bare EkRecord { v }, parenless ! Alloc / mut self, EkFun, arrow effect, unary *h / ~h
    f_om2 = write_gl(
        tmp / "w5c_rev_optmap.gl",
        """//! Rev-W5C-1 option-map regressions: bare record, parenless methods, closures, unary scrutinee.
module w5c_rev_optmap
import std.text.*
import std.vec.*

/// Box holding a u64.
pub struct Wrap {
  v: u64
} deriving(Eq, Show)

/// Holder with a deref-like unary `~` (`bit_not`) or `get` test via Boxed.
pub struct OptHolder {
  inner: u64?
}

impl OptHolder {
  /// Deref operator `*h` returns `u64?`.
  pub fn get(self) -> u64? = self.inner
}

/// Struct with both a field, a parenless mut-self method, and a parenless ! Alloc method.
pub struct State {
  bias: u64
}

impl State {
  /// Parenless mut-self method.
  pub fn step(mut self) -> u64 {
    self.bias = self.bias +% 1
    self.bias
  }

  /// Parenless ! Alloc method.
  pub fn alloc_pair(self) -> Vec<u64> ! Alloc = Vec.filled(2, self.bias)
}

/// Positive (2): bare record `{ v }` MUST be parenthesized as `o.map(v => ({ v }))`.
pub fn wrap_record(o: u64?) -> Wrap? {
  match o {
    Some(v) => Some({ v })
    None => None
  }
}

/// Positive (3): declared struct field `st.bias` in ! Alloc fn IS pure.
pub fn field_in_alloc(st: State, o: u64?) -> u64? ! Alloc {
  let _tmp: Vec<u8> = Vec.new()
  match o {
    Some(x) => Some(x +% st.bias)
    None => None
  }
}

/// Negative (3a): parenless ! Alloc method `st.alloc_pair` MUST NOT be rewritten.
pub fn parenless_alloc_neg(st: State, o: u64?) -> Vec<u64>? ! Alloc {
  match o {
    Some(_x) => Some(st.alloc_pair)
    None => None
  }
}

/// Negative (3b): parenless mut-self method `st.step` in pure fn MUST NOT be rewritten.
pub fn parenless_mut_neg(mut st: State, o: u64?) -> u64? {
  match o {
    Some(x) => Some(st.step +% x)
    None => None
  }
}

/// Negative (3c): EkFun closure inside pure fn with ! Alloc call MUST NOT be rewritten.
pub fn closure_alloc_neg() -> (u64? -> Vec<u64>? ! Alloc) {
  (o: u64?) => {
    match o {
      Some(x) => Some(Vec.filled(1, x))
      None => None
    }
  }
}

/// Positive (4): unary `*h` (`EkDot(h, get)` with h.span.start > scrut.span.start) MUST wrap as `(*h).map(...)`.
pub fn deref_scrut(h: OptHolder) -> u64? {
  match *h {
    Some(x) => Some(x +% 1)
    None => None
  }
}

test "Rev-W5C-1 option-map regressions compile and preserve semantics" {
  assert_eq(wrap_record(Some(7)), Some(Wrap { v: 7 }))
  assert_eq(wrap_record(None), None)
  let st = State { bias: 10 }
  assert_eq(field_in_alloc(st, Some(5)), Some(15))
  assert_eq(parenless_alloc_neg(st, Some(1)) is Some(_), true)
  var st2 = State { bias: 3 }
  assert_eq(parenless_mut_neg(&st2, Some(2)), Some(6))
  assert_eq(st2.bias, 4)
  let f = closure_alloc_neg()
  assert_eq(f(Some(9)) is Some(_), true)
  assert_eq(deref_scrut(OptHolder { inner: Some(20) }), Some(21))
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_om2)])
    assert_true(rc == 0, f"7.5.2-4 pre-fix w5c_rev_optmap test failed:\n{out}\n{err}")
    rc, _, err = lint_only(godel, "idiom.option-map", [f_om2])
    assert_true(
        rc == 1 and err.count("idiom.option-map") == 3,
        f"7.5.2-4 expected 3 idiom.option-map warnings (wrap_record, field_in_alloc, deref_scrut):\n{err}",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=opt-map", str(f_om2)])
    assert_true(rc == 0, f"7.5.2-4 fix --only=opt-map failed:\n{out}\n{err}")
    om2_txt = f_om2.read_text(encoding="utf-8")
    assert_true("o.map(v => ({ v }))" in om2_txt, f"7.5.2 bare record not parenthesized:\n{om2_txt}")
    assert_true("(*h).map(x => x +% 1)" in om2_txt, f"7.5.4 unary *h scrutinee not wrapped:\n{om2_txt}")
    assert_true("Some(st.alloc_pair)" in om2_txt, f"7.5.3a parenless alloc method wrongly rewritten:\n{om2_txt}")
    assert_true("Some(st.step +% x)" in om2_txt, f"7.5.3b parenless mut method wrongly rewritten:\n{om2_txt}")
    assert_true("Some(Vec.filled(1, x))" in om2_txt, f"7.5.3c EkFun closure alloc wrongly rewritten:\n{om2_txt}")
    rc, _, err = lint_only(godel, "idiom.option-map", [f_om2])
    assert_true(rc == 0, f"7.5.2-4 post-fix option-map warnings remained:\n{err}\n{om2_txt}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_om2)])
    assert_true(rc == 0, f"7.5.2-4 post-fix w5c_rev_optmap test failed:\n{out}\n{err}\n{om2_txt}")

    # (5) redundant-clone: functionalized rvalue mut self (`pt.clone().reset()`), PkAs shadowing, local non-Copy Id
    f_rc2 = write_gl(
        tmp / "w5c_rev_redclone.gl",
        """//! Rev-W5C-1 redundant-clone regressions: functionalized rvalue mut self, PkAs, local Id.
module w5c_rev_redclone
import std.string.*

/// Copy struct with a `mut self` method that functionalizes on rvalues.
pub struct SmallPt {
  x: u64
} deriving(Copy, Eq, Clone)

impl SmallPt {
  /// Reset `x` to 0 in place (`mut self` -> functionalized on rvalue receivers).
  pub fn reset(mut self) {
    self.x = 0
  }
}

/// Local non-Copy `Id` type shadowing the primitive `Id` name.
pub struct Id {
  tag: String
} deriving(Eq, Clone)

/// Functionalized `pt.clone().reset()`, PkAs inner shadow `a`, and local non-Copy `Id` MUST NOT warn.
pub fn safe_clones(a: u64, id: Id) -> (SmallPt, SmallPt, String, Id) ! Alloc {
  var pt = SmallPt { x: 10 }
  let pt2 = pt.clone().reset()
  let pair = ("hi".to_string(), a)
  let _whole @ (a, _) = pair
  let s2 = a.clone()
  let id2 = id.clone()
  (pt, pt2, s2, id2)
}

test "Rev-W5C-1 redundant-clone regressions preserve exact semantics" {
  let (pt, pt2, s2, id2) = safe_clones(7, Id { tag: "k".to_string() })
  assert_eq(pt.x, 10)
  assert_eq(pt2.x, 0)
  assert_eq(s2, "hi".to_string())
  assert_eq(id2.tag, "k".to_string())
}
""",
    )
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), str(f_rc2)])
    assert_true(rc == 0, f"7.5.5 pre-fix w5c_rev_redclone test failed:\n{out}\n{err}")
    rc, _, err = lint_only(godel, "perf.redundant-clone", [f_rc2])
    assert_true(rc == 0, f"7.5.5 safe redundant-clone negatives wrongly flagged:\n{err}")
    rc, out, err = run_cmd([godel, "fix", "--check", "--only=redundant-clone", str(f_rc2)])
    assert_true(rc == 0, f"7.5.5 safe redundant-clone negatives wrongly rewritten:\n{out}\n{err}")

    # (6) Nested /* /* ... */ */ block comments & header strings in wildcard-imports
    nest_dir = tmp / "w5c_rev_nested"
    p_na = write_gl(
        nest_dir / "rn" / "a.gl",
        """//! Helper module.
module rn.a

/// Constant helper.
pub fn val() -> u64 = 99
""",
    )
    p_napp = write_gl(
        nest_dir / "rn" / "app.gl",
        """//! App with nested block comments and header string before wildcard import.
module rn.app
/* outer /* inner */ still outer comment
 * not yet closed
 */
import rn.a.*

/// Entry using `val`.
pub fn run() -> u64 = val()

test "nested header block comment wildcard rewrite compiles" {
  assert_eq(run(), 99)
}
""",
    )
    rc, out, err = run_cmd([godel, "fix", "--only=wildcard-imports", str(p_na), str(p_napp)])
    assert_true(rc == 0, f"7.5.6 nested block comment wildcard-imports failed:\n{out}\n{err}")
    napp_txt = p_napp.read_text(encoding="utf-8")
    assert_true("import rn.a.{val}" in napp_txt, f"7.5.6 nested block comment broke wildcard rewrite:\n{napp_txt}")
    rc, out, err = run_cmd([godel, "test", "--root", str(REPO_ROOT), "--path", str(nest_dir), str(p_napp)])
    assert_true(rc == 0, f"7.5.6 post-fix nested header test failed:\n{out}\n{err}\n{napp_txt}")
    print("  [PASS] 7.5 Rev-W5C-1 regressions (Zone+Weak/unused-import, bare EkRecord, parenless/EkFun, *h, mut-self rvalue/PkAs/Id, nested /* */)")


def test_wave6b_prefer_zone(godel: str, tmp: Path) -> None:
    print("\n== 8. Wave-6B perf.prefer-zone (Pattern A, Pattern B, Negatives, Allow, Stale-Allow, Flags) ==")

    # 8.1 Pattern A (self-recursion, mutual recursion) + Pattern B (ad-hoc arenas/graphs)
    #     + at-most-1-warning-per-decl + negatives
    p_mix = write_gl(
        tmp / "w6b_prefer_zone_mix.gl",
        """//! Wave-6B perf.prefer-zone positive and negative coverage.
module w6b_prefer_zone_mix
import std.ref.{
  ArenaStore,
  ByteSlab,
  InternStore,
  Ref,
  RefSlice,
  SlotStore,
  Weak,
  ZRef,
  ZSlice,
  Zone,
}
import std.vec.*

/// Plain leaf struct (must NOT warn).
pub struct Leaf {
  v: u64
}

/// Pattern A positive 1: self-recursive enum (direct, Box, Option, ?, Result, Vec, tuple, array).
pub enum Expr {
  ELit(u64)
  ENeg(Expr)
  EBox(Box<Expr>)
  EOpt(Expr?)
  ERes(Result<Expr, u64>)
  ECall(Vec<Expr>)
  EPair((Expr, u64))
  EArr([Expr; 2])
}

/// Pattern A positive 2: self-recursive struct via Vec.
pub struct TreeNode {
  val: u64
  kids: Vec<TreeNode>
}

/// Pattern A positive 3 & 4: mutually recursive Expr <-> Stmt cycle.
pub enum MutExpr {
  MNum(u64)
  MBlock(MutStmt)
}

/// Mutually recursive companion struct.
pub struct MutStmt {
  body: Option<MutExpr>
}

/// Pattern A negative: non-recursive wrapper over recursive type.
pub struct RootWrapper {
  root: Expr
}

/// Pattern A negative: flat handles, views, Zone<Self>, and phantom-keyed tables.
pub struct FlatNode {
  z: Zone<FlatNode>
  parent: Ref<FlatNode>
  kids: RefSlice<FlatNode>
  back: Weak<FlatNode>
  zref: ZRef<Ast, FlatNode>
  zsl: ZSlice<Ast, FlatNode>
  zb: ZBytes<FlatNode>
  av: ArenaView<FlatNode>
  sv: SlotView<FlatNode>
  sr: SpanRef<FlatNode>
  view: Slice<FlatNode>
  dist: RefMap<FlatNode, u32>
  idxv: IndexVec<FlatNode, u64>
  idm: IdMap<FlatNode, bool>
}

/// Pattern A positive 9: RefMap value type V IS owned (recursive through args[1]).
pub struct RecValMap {
  children: RefMap<u32, RecValMap>
}

/// Pattern A negative: existential BkImplicit binder shadows enum name.
pub enum ExistentialBox {
  EWrap<ExistentialBox>(x: ExistentialBox)
}

/// Pattern A negative: generic recursive ADT is skipped.
pub enum GenTree<T> {
  GLeaf(T)
  GNode(Vec<GenTree<T>>)
}

/// Pattern A negative: ghost recursive enum is skipped.
ghost enum GhostTree {
  GEmpty
  GStep(GhostTree)
}

/// Pattern A negative: struct with only ghost self-reference is skipped.
pub struct GhostLinked {
  val: u64
  ghost prev: GhostLinked?
}

/// Pattern A negative: already inside a zone.
@[__in_zone(Ast)]
pub enum ZonedExpr {
  ZLit(u64)
  ZNeg(ZonedExpr)
}

/// Pattern A negative: @[zone(...)] attribute.
@[zone(Ast)]
pub struct ZoneTaggedNode {
  kids: Vec<ZoneTaggedNode>
}

/// Pattern B positive 5: *Arena struct with >= 2 Vecs including non-scalar Vec<Leaf>.
pub struct NodeArena {
  nodes: Vec<Leaf>
  tags: Vec<u32>
}

/// Pattern B positive 6: *Graph struct with >= 3 parallel scalar Vec tables (SoA).
pub struct EdgeGraph {
  heads: Vec<u32>
  nexts: Vec<u32>
  flags: Vec<bool>
}

/// Pattern B positive 7: Pool* prefix with 2 Vecs (1 non-scalar).
pub struct PoolTable {
  entries: Vec<Leaf>
  free_ids: Vec<usize>
}

/// Pattern A + B overlap (positive 8): must emit AT MOST 1 warning for this decl.
pub struct RecursiveArena {
  kids: Vec<RecursiveArena>
  tags: Vec<u32>
}

/// Pattern B negative: ordinary config struct name with 3 Vec fields.
pub struct CompilerConfig {
  a: Vec<Leaf>
  b: Vec<Leaf>
  c: Vec<u32>
}

/// Pattern B negative: only 2 scalar Vec fields (Vec<bool> normalized to Bool, Vec<u8>).
pub struct SmallPool {
  flags: Vec<bool>
  bytes: Vec<u8>
}

/// Pattern B negative: already backed by qualified std.ref.ByteSlab.
pub struct QualSlab {
  slab: std.ref.ByteSlab
  extra: Vec<Leaf>
  tags: Vec<u32>
}

/// Pattern B negative: already backed by ArenaStore.
pub struct GoodArena {
  store: ArenaStore<Leaf>
  extra: Vec<Leaf>
  tags: Vec<u32>
}

/// Pattern B negative: already backed by SlotStore.
pub struct GoodPool {
  slots: SlotStore<Leaf>
  extra: Vec<Leaf>
  tags: Vec<u32>
}

/// Pattern B negative: already backed by ByteSlab.
pub struct GoodSlab {
  slab: ByteSlab
  extra: Vec<Leaf>
  tags: Vec<u32>
}

/// Pattern B negative: already backed by InternStore.
pub struct GoodGraph {
  intern: InternStore<Leaf>
  extra: Vec<Leaf>
  tags: Vec<u32>
}

/// Pattern B negative: already backed by self-tagged Zone<GoodZone>.
pub struct GoodZone {
  z: Zone<GoodZone>
  extra: Vec<Leaf>
  tags: Vec<u32>
}

/// Pattern B negative: @[__zone_def(...)] struct.
@[__zone_def(MyZone)]
pub struct GeneratedZone {
  a: Vec<Leaf>
  b: Vec<Leaf>
}

test "dummy" {
  assert_eq(1u64, 1u64)
}
""",
    )
    rc, _, err = lint_only(godel, "perf.prefer-graph", [p_mix])
    assert_true(
        rc == 1 and err.count("perf.prefer-graph") == 9,
        f"expected exactly 9 perf.prefer-graph warnings, got rc={rc}:\n{err}",
    )
    assert_true("graph" in err and "std.graph" in err, f"expected graph/std.graph recommendation in:\n{err}")
    for expected in [
        "recursive type `Expr`",
        "recursive type `TreeNode`",
        "recursive type `MutExpr`",
        "recursive type `MutStmt`",
        "recursive type `RecValMap`",
        "ad-hoc arena/graph struct `NodeArena` manages 2 manual `Vec` tables",
        "ad-hoc arena/graph struct `EdgeGraph` manages 3 manual `Vec` tables",
        "ad-hoc arena/graph struct `PoolTable` manages 2 manual `Vec` tables",
        "recursive type `RecursiveArena`",
    ]:
        assert_true(expected in err, f"missing expected diagnostic `{expected}` in:\n{err}")

    # Verify backwards-compatible --only=perf.prefer-zone alias activates perf.prefer-graph
    rc, _, err = lint_only(godel, "perf.prefer-zone", [p_mix])
    assert_true(
        rc == 1 and err.count("perf.prefer-graph") == 9,
        f"expected --only=perf.prefer-zone alias to report 9 perf.prefer-graph warnings:\n{err}",
    )

    # Verify comma-separated --only containing legacy perf.prefer-zone activates perf.prefer-graph
    rc, _, err = lint_only(godel, "idiom.len-zero,perf.prefer-zone,doc.meta-chatter", [p_mix])
    assert_true(
        rc == 1 and err.count("perf.prefer-graph") == 9,
        f"expected CSV --only=idiom.len-zero,perf.prefer-zone,doc.meta-chatter to report 9 perf.prefer-graph warnings:\n{err}",
    )

    # Verify --only=perf. prefix matches perf.prefer-graph
    rc, _, err = lint_only(godel, "perf.", [p_mix])
    assert_true(
        rc == 1 and err.count("perf.prefer-graph") == 9,
        f"expected --only=perf. to report 9 perf.prefer-graph warnings:\n{err}",
    )

    # Verify --perf enables perf.prefer-graph
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--perf", str(p_mix)])
    assert_true(
        rc == 1 and err.count("perf.prefer-graph") == 9,
        f"expected --perf to report 9 perf.prefer-graph warnings:\n{err}",
    )

    # Verify --strict-all enables perf.prefer-graph
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict-all", str(p_mix)])
    assert_true(
        rc == 1 and err.count("perf.prefer-graph") == 9,
        f"expected --strict-all to report 9 perf.prefer-graph warnings:\n{err}",
    )

    # Verify default `godel lint --strict --doc` does NOT enable perf.prefer-graph
    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--doc", str(p_mix)])
    assert_true(
        rc == 0 and "perf.prefer-graph" not in err and "perf.prefer-zone" not in err,
        f"default `lint --strict --doc` must NOT fire perf.prefer-graph, got rc={rc}:\n{err}",
    )

    # Verify real-repo tests/run/ref_auto_arenas.gl (`struct Cfg { z: Zone<Cfg>, ... }`) is clean
    rc, _, err = lint_only(
        godel, "perf.prefer-graph", [REPO_ROOT / "tests" / "run" / "ref_auto_arenas.gl"]
    )
    assert_true(rc == 0, f"tests/run/ref_auto_arenas.gl must have 0 perf.prefer-graph warnings:\n{err}")

    # 8.2 Foundational storage primitive module skip (module std.ref)
    p_std_skip = write_gl(
        tmp / "w6b_std_ref_skip.gl",
        """//! Storage primitive skip test.
module std.ref
import std.vec.*

/// Recursive type inside foundational storage module must be skipped.
pub enum InternalTree {
  ILeaf(u64)
  INode(Vec<InternalTree>)
}

/// Multi-Vec arena inside foundational storage module must be skipped.
pub struct InternalArena {
  a: Vec<InternalTree>
  b: Vec<u32>
}
""",
    )
    rc, _, err = lint_only(godel, "perf.prefer-graph", [p_std_skip])
    assert_true(rc == 0, f"module std.ref must be skipped by perf.prefer-graph:\n{err}")

    # 8.3 @[allow(prefer_graph / perf.prefer_graph / prefer_zone / perf.prefer_zone)] + hygiene.stale-allow 1:1 tracking
    p_allow = write_gl(
        tmp / "w6b_prefer_zone_allow.gl",
        """//! Wave-6B/8C @[allow(prefer_graph/prefer_zone)] and qualified perf.* stale-allow coverage.
module w6b_prefer_zone_allow
import std.vec.*

/// Valid underscore allow on recursive enum (legacy prefer_zone).
@[allow(prefer_zone)]
pub enum AllowedExpr {
  ALit(u64)
  ANeg(AllowedExpr)
}

/// Valid hyphen allow on ad-hoc arena struct (legacy prefer-zone).
@[allow(prefer-zone)]
pub struct AllowedPool {
  a: Vec<u32>
  b: Vec<u32>
  c: Vec<u32>
}

/// Valid canonical prefer_graph allow.
@[allow(prefer_graph)]
pub enum AllowedGraphExpr {
  GLit(u64)
  GNeg(AllowedGraphExpr)
}

/// Valid qualified perf.prefer_graph allow.
@[allow(perf.prefer_graph)]
pub enum AllowedQualGraphExpr {
  QGLit(u64)
  QGNeg(AllowedQualGraphExpr)
}

/// Valid qualified perf.prefer_zone allow.
@[allow(perf.prefer_zone)]
pub struct AllowedQualZonePool {
  a: Vec<u32>
  b: Vec<u32>
  c: Vec<u32>
}

/// Stale underscore allow on non-violating struct.
@[allow(prefer_zone)]
pub struct StaleUnder {
  x: u64
}

/// Stale hyphen allow on non-violating struct.
@[allow(prefer-zone)]
pub struct StaleHyphen {
  y: u64
}

/// Stale canonical allow on non-violating struct.
@[allow(prefer_graph)]
pub struct StaleGraph {
  z: u64
}

/// Stale qualified allow on non-violating struct.
@[allow(perf.prefer_graph)]
pub struct StaleQualGraph {
  w: u64
}
""",
    )
    rc, _, err = lint_only(godel, "perf.prefer-graph,perf.prefer-zone", [p_allow])
    assert_true(rc == 0, f"expected @[allow(prefer_graph/prefer_zone)] variants to suppress all warnings:\n{err}")
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_allow])
    assert_true(
        rc == 1
        and err.count("hygiene.stale-allow") == 4
        and "@[allow(prefer_zone)]" in err
        and "@[allow(prefer-zone)]" in err
        and "@[allow(prefer_graph)]" in err
        and "@[allow(perf.prefer_graph)]" in err,
        f"expected exactly 4 hygiene.stale-allow warnings (StaleUnder, StaleHyphen, StaleGraph, StaleQualGraph):\n{err}",
    )
    print("  [PASS] Wave-6B/8C perf.prefer-graph (back-compat perf.prefer-zone alias, allow/stale-allow, CLI flags)")


def test_wave8c_alloc_in_lookup(godel: str, tmp: Path) -> None:
    print("\n== 9. Wave-8C perf.alloc-in-lookup (Positive, Tuples, Negatives, Allow, Stale-Allow, Flags) ==")

    p_bad = write_gl(
        tmp / "w8c_alloc_lookup_bad.gl",
        """//! Positive cases for perf.alloc-in-lookup.
module w8c_alloc_lookup_bad
import std.hashmap.{HashMap}
import std.indexmap.{IndexMap}
import std.string.*
import std.vec.*

/// Exercise every avoidable allocation pattern across dot-method, UFCS, and nested tuple keys.
pub fn bad_lookups(
  ms: IndexMap<String, u64>,
  mut hm: HashMap<String, u64>,
  mv: IndexMap<Vec<u8>, u64>,
  mt2: IndexMap<(u64, Vec<u8>), u64>,
  mt3: IndexMap<((u64, String), Vec<u8>), u64>,
  sl: Slice<u8>,
  k: String,
) -> bool ! Alloc {
  let _ = ms.get("a".to_string())
  let _ = ms.get_clone(String.from_str("b"))
  let _ = ms.contains(String.from_bytes(sl))
  let _ = ms.contains_key(k.clone())
  let _ = mv.index_of(b"foo".to_vec())
  let _ = mv.remove(Vec.from_slice(sl))
  let _ = mv.swap_remove(sl.to_vec)
  let _ = ms.update("c".to_string(), v => v +% 1)
  let _ = ms.get_mut(k.clone(), v => (v, v))
  let _ = mt2.get((1u64, sl.to_vec()))
  let _ = mt3.contains(((2u64, "x".to_string()), b"y".to_vec()))
  let _ = IndexMap.get(ms, "ufcs".to_string())
  let _ = HashMap.update(&hm, "ufcs2".to_string(), v => v +% 1)
  true
}
""",
    )
    rc, _, err = lint_only(godel, "perf.alloc-in-lookup", [p_bad])
    assert_true(
        rc == 1 and err.count("perf.alloc-in-lookup") == 14,
        f"expected 14 perf.alloc-in-lookup warnings (incl. nested tuple + UFCS), got rc={rc}:\n{err}",
    )

    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--perf", str(p_bad)])
    assert_true(
        rc == 1 and err.count("perf.alloc-in-lookup") == 14,
        f"expected --perf to report 14 perf.alloc-in-lookup warnings:\n{err}",
    )

    rc, _, err = run_cmd([godel, "lint", "--color=never", "--strict", "--doc", str(p_bad)])
    assert_true(
        rc == 0 and "perf.alloc-in-lookup" not in err,
        f"default `lint --strict --doc` must NOT fire perf.alloc-in-lookup:\n{err}",
    )

    p_ok = write_gl(
        tmp / "w8c_alloc_lookup_ok.gl",
        """//! Negative and @[allow(alloc_in_lookup)] cases for perf.alloc-in-lookup.
module w8c_alloc_lookup_ok
import std.btreemap.{BTreeMap}
import std.indexmap.{IndexMap}
import std.seq
import std.string.*
import std.vec.*

/// Semantic version whose `.to_string()` is a conversion, not a redundant `str` wrap.
pub struct SemVer {
  maj: u64
}

/// Bitset whose `.to_vec()` materializes set indices, not a redundant slice copy.
pub struct BitSet {
  bits: u64
}

/// User container whose `.get(own k)` takes ownership of its argument.
pub struct OwnBox {
  n: u64
}

impl OwnBox {
  /// Take an owned key.
  pub fn get(mut self, own k: String) -> usize = self.n as usize +% k.len
}

/// Clean borrowed lookups, non-map containers (`Vec`, `Slice`, `Option`, `BTreeMap`, `OwnBox`),
/// non-str `.to_string()`, non-slice `.to_vec()`, and iterator materialization.
pub fn ok_lookups(
  ms: IndexMap<String, u64>,
  mv: IndexMap<Vec<u8>, u64>,
  vs: Vec<String>,
  svs: Slice<Vec<u8>>,
  opt: String?,
  bm: BTreeMap<Vec<u8>, u64>,
  mut ob: OwnBox,
  sv: SemVer,
  bs: BitSet,
  mut xs: Vec<u8>,
  s: str,
  sl: Slice<u8>,
  k: String,
) -> bool ! Alloc {
  let _ = ms.get("a")
  let _ = ms.get_clone(sl)
  let _ = ms.contains(k)
  let _ = mv.contains(b"foo")
  let _ = mv.index_of(sl)
  let _ = s.contains("sub")
  let _ = xs.remove(0usize)
  let _ = mv.contains(xs.map(b => b +% 1).to_vec())
  let _ = mv.contains(xs.drop(1).to_vec())
  let _ = mv.contains((0..4).to_vec())
  let _ = vs.contains("foo".to_string())
  let _ = svs.index_of(b"x".to_vec())
  let _ = opt.contains("foo".to_string())
  let _ = bm.get(sl.to_vec())
  let _ = ob.get(k.clone())
  let _ = ms.get(sv.to_string())
  let _ = mv.get(bs.to_vec())
  true
}

/// Allowed via short underscore name.
@[allow(alloc_in_lookup)]
pub fn allowed_short(ms: IndexMap<String, u64>, k: String) -> u64? ! Alloc = ms.get(k.clone())

/// Allowed via qualified name.
@[allow(perf.alloc_in_lookup)]
pub fn allowed_qual(ms: IndexMap<String, u64>) -> bool ! Alloc = ms.contains("x".to_string())

/// Stale allow on clean function.
@[allow(alloc_in_lookup)]
pub fn stale_short(ms: IndexMap<String, u64>) -> bool = ms.contains("x")

/// Stale qualified allow on clean function.
@[allow(perf.alloc_in_lookup)]
pub fn stale_qual(ms: IndexMap<String, u64>) -> bool = ms.contains("x")
""",
    )
    rc, _, err = lint_only(godel, "perf.alloc-in-lookup", [p_ok])
    assert_true(rc == 0, f"expected 0 perf.alloc-in-lookup warnings on clean/allowed file:\n{err}")
    rc, _, err = lint_only(godel, "hygiene.stale-allow", [p_ok])
    assert_true(
        rc == 1
        and err.count("hygiene.stale-allow") == 2
        and "@[allow(alloc_in_lookup)]" in err
        and "@[allow(perf.alloc_in_lookup)]" in err,
        f"expected exactly 2 stale-allow warnings on stale_short/stale_qual:\n{err}",
    )
    print("  [PASS] Wave-8C perf.alloc-in-lookup (all 6 patterns, 2/3-tuples, negatives, allow/stale-allow, CLI flags)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=os.environ.get("GODEL", str(REPO_ROOT / "bin" / "godel")))
    args = ap.parse_args()
    godel = str(Path(args.godel).resolve())
    with tempfile.TemporaryDirectory(prefix="godel-strict-lint-fix-") as td:
        tmp = Path(td)
        test_lint_rules(godel, tmp)
        test_fix_rewrites(godel, tmp)
        test_rev_w4a3_regressions(godel, tmp)
        test_wave5_lint_and_fix(godel, tmp)
        test_rev_w5a1_regressions(godel, tmp)
        test_wave5b_lint_and_fix(godel, tmp)
        test_wave5c_wildcard_clone_optmap(godel, tmp)
        test_wave6b_prefer_zone(godel, tmp)
        test_wave8c_alloc_in_lookup(godel, tmp)
    print("\nALL STRICT LINT & FIX E2E TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
