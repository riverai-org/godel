#!/usr/bin/env python3
"""End-to-end test suite for Cost-Bounded Copy, `@[zero_clone]`, Dead-`.clone`
-> `RMove` Erasure, and `perf.loop-clone` / `perf.large-implicit-copy` lints."""

import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]


def run_cmd(cmd, cwd=ROOT, check=False):
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def assert_contains(haystack: str, needle: str, label: str) -> None:
    if needle not in haystack:
        raise AssertionError(
            f"[{label}] Expected substring {needle!r} not found in:\n{haystack}"
        )


def assert_not_contains(haystack: str, needle: str, label: str) -> None:
    if needle in haystack:
        raise AssertionError(
            f"[{label}] Unexpected substring {needle!r} found in:\n{haystack}"
        )


def test_zero_clone_rejects_live_clones(godel: str, td: pathlib.Path) -> None:
    # 1a. Straight-line live `.clone`
    f1 = td / "zc_live_clone.gl"
    f1.write_text(
        """module zc_live_clone
import std.classes
import std.vec

fn consume(own v: Vec<u64>) -> usize = v.len

@[zero_clone]
fn bad_live_clone() -> usize ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  let n = consume(v.clone)
  n + v.len
}

fn main() ! Alloc {
  let _ = bad_live_clone()
}
""",
        encoding="utf-8",
    )
    r1 = run_cmd([godel, "check", "--no-cache", str(f1)])
    assert r1.returncode != 0, f"Expected failure on live .clone, got rc=0:\n{r1.stderr}"
    assert_contains(r1.stderr, "error[cost.zero-clone]", "1a error code")
    assert_contains(r1.stderr, "`v`", "1a var name")
    assert_contains(r1.stderr, "note:", "1a secondary span note")
    assert_contains(r1.stderr, "zc_live_clone.gl:11:", "1a exact primary line span")
    assert_not_contains(r1.stderr, "zc_live_clone.gl:10:", "1a not preceding statement")
    assert_not_contains(r1.stderr, "std/classes.gl", "1a no std/classes.gl span leak")
    print("  [PASS] 1a. @[zero_clone] rejects straight-line live .clone with exact primary span & multi-span note")

    # 1b. Loop live `.clone`
    f2 = td / "zc_loop_clone.gl"
    f2.write_text(
        """module zc_loop_clone
import std.classes
import std.vec

fn consume(own v: Vec<u64>) -> usize = v.len

@[zero_clone]
fn bad_loop_clone() -> usize ! Alloc {
  var outer_v: Vec<u64> = Vec.new()
  outer_v.push(10)
  var acc: usize = 0
  for i in 0..3 {
    acc = acc + consume(outer_v.clone)
  }
  acc
}

fn main() ! Alloc {
  let _ = bad_loop_clone()
}
""",
        encoding="utf-8",
    )
    r2 = run_cmd([godel, "check", "--no-cache", str(f2)])
    assert r2.returncode != 0, f"Expected failure on loop .clone, got rc=0:\n{r2.stderr}"
    assert_contains(r2.stderr, "error[cost.zero-clone]", "1b error code")
    assert_contains(r2.stderr, "inside a loop", "1b loop message")
    assert_contains(r2.stderr, "`outer_v`", "1b var name")
    assert_contains(r2.stderr, "zc_loop_clone.gl:13:", "1b exact primary line span")
    print("  [PASS] 1b. @[zero_clone] rejects live loop .clone with exact primary span")

    # 1c. Borrowed parameter `.clone`
    f3 = td / "zc_borrow_clone.gl"
    f3.write_text(
        """module zc_borrow_clone
import std.classes
import std.vec

fn consume(own v: Vec<u64>) -> usize = v.len

@[zero_clone]
fn bad_param_clone(xs: Vec<u64>) -> usize ! Alloc {
  consume(xs.clone)
}

fn main() ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  let _ = bad_param_clone(v)
}
""",
        encoding="utf-8",
    )
    r3 = run_cmd([godel, "check", "--no-cache", str(f3)])
    assert r3.returncode != 0, f"Expected failure on borrowed param .clone, got rc=0:\n{r3.stderr}"
    assert_contains(r3.stderr, "error[cost.zero-clone]", "1c error code")
    assert_contains(r3.stderr, "borrowed parameter", "1c borrowed param msg")
    assert_contains(r3.stderr, "zc_borrow_clone.gl:9:", "1c exact primary line span")
    assert_not_contains(r3.stderr, "zc_borrow_clone.gl:8:", "1c not fn header")
    assert_not_contains(r3.stderr, "std/classes.gl", "1c no std/classes.gl span leak")
    print("  [PASS] 1c. @[zero_clone] rejects borrowed-parameter .clone with exact primary span")

    # 1d. Module-level `@[zero_clone]`
    f4 = td / "zc_mod_attr.gl"
    f4.write_text(
        """@[zero_clone]
module zc_mod_attr
import std.classes
import std.vec

fn consume(own v: Vec<u64>) -> usize = v.len

fn mod_bad() -> usize ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  let n = consume(v.clone)
  n + v.len
}

fn main() ! Alloc {
  let _ = mod_bad()
}
""",
        encoding="utf-8",
    )
    r4 = run_cmd([godel, "check", "--no-cache", str(f4)])
    assert r4.returncode != 0, f"Expected failure on module-level @[zero_clone], got rc=0:\n{r4.stderr}"
    assert_contains(r4.stderr, "error[cost.zero-clone]", "1d error code")
    assert_contains(r4.stderr, "zc_mod_attr.gl:11:", "1d exact primary line span")
    print("  [PASS] 1d. module-level @[zero_clone] enforces all module functions")


def test_zero_clone_rejects_large_copies(godel: str, td: pathlib.Path) -> None:
    # 2a. 128 B struct copy forced by later mutation
    f1 = td / "zc_large_128.gl"
    f1.write_text(
        """module zc_large_128

struct Big128: Data {
  xs: [u64; 16]
}

@[zero_clone]
fn bad_128() -> u64 {
  var b: Big128 = { xs: [1; 16] }
  let snap = b
  b.xs[0] = 42
  snap.xs[0] + b.xs[0]
}

fn main() {
  let _ = bad_128()
}
""",
        encoding="utf-8",
    )
    r1 = run_cmd([godel, "check", "--no-cache", str(f1)])
    assert r1.returncode != 0, f"Expected failure on 128 B mutation-forced copy:\n{r1.stderr}"
    assert_contains(r1.stderr, "error[cost.large-copy]", "2a error code")
    assert_contains(r1.stderr, "128 B", "2a exact byte size")
    assert_contains(r1.stderr, "note:", "2a mutation secondary span")
    assert_contains(r1.stderr, "std.trail", "2a trail suggestion")
    assert_contains(r1.stderr, "@[large_copy]", "2a opt-in suggestion")
    print("  [PASS] 2a. @[zero_clone] rejects 128 B mutation-forced struct copy with multi-span diag")

    # 2b. 18,880 B struct copy (exact comma-formatted byte size!)
    f2 = td / "zc_large_18880.gl"
    f2.write_text(
        """module zc_large_18880

struct SolverState: Data {
  slots: [u64; 2360]
}

fn touch(mut s: SolverState) {
  s.slots[0] = 7
}

@[zero_clone]
fn bad_18880() -> u64 {
  var st: SolverState = { slots: [0; 2360] }
  let snap = st
  touch(&st)
  snap.slots[0] + st.slots[0]
}

fn main() {
  let _ = bad_18880()
}
""",
        encoding="utf-8",
    )
    r2 = run_cmd([godel, "check", "--no-cache", str(f2)])
    assert r2.returncode != 0, f"Expected failure on 18,880 B copy:\n{r2.stderr}"
    assert_contains(r2.stderr, "error[cost.large-copy]", "2b error code")
    assert_contains(r2.stderr, "18,880 B", "2b exact 18,880 B size")
    assert_contains(r2.stderr, "note:", "2b &mut secondary span")
    print("  [PASS] 2b. @[zero_clone] rejects 18,880 B &mut-forced copy with exact size")

    # 2c. Fixed array [u64; 16] (128 B) copy forced by mutation
    f3 = td / "zc_large_arr.gl"
    f3.write_text(
        """module zc_large_arr

@[zero_clone]
fn bad_arr() -> u64 {
  var arr: [u64; 16] = [1; 16]
  let snap = arr
  arr[0] = 99
  snap[0] + arr[0]
}

fn main() {
  let _ = bad_arr()
}
""",
        encoding="utf-8",
    )
    r3 = run_cmd([godel, "check", "--no-cache", str(f3)])
    assert r3.returncode != 0, f"Expected failure on 128 B array copy:\n{r3.stderr}"
    assert_contains(r3.stderr, "error[cost.large-copy]", "2c error code")
    assert_contains(r3.stderr, "128 B", "2c exact byte size")
    print("  [PASS] 2c. @[zero_clone] rejects 128 B fixed-array mutation-forced copy")


def test_zero_clone_accepts_zero_copy_and_erased_clones(godel: str, td: pathlib.Path) -> None:
    f = td / "zc_positive.gl"
    f.write_text(
        """module zc_positive
import std.classes
import std.vec
import std.io

struct Big128: Data {
  xs: [u64; 16]
}

struct Exact64: Data {
  xs: [u64; 8]
}

@[large_copy]
struct OptInBig: Data {
  xs: [u64; 16]
}

fn consume_sum(own v: Vec<u64>) -> u64 {
  var s: u64 = 0
  for i in 0..v.len { s = s + v[i] }
  s
}

@[zero_clone]
fn read_only_big(b: Big128) -> u64 {
  let view = b
  view.xs[0] + view.xs[15]
}

@[zero_clone]
fn read_before_mutate() -> u64 {
  var b: Big128 = { xs: [5; 16] }
  let view = b
  let before = view.xs[0]
  b.xs[0] = 40
  before + b.xs[0]
}

@[zero_clone]
fn small_64_mut() -> u64 {
  var s: Exact64 = { xs: [3; 8] }
  let snap = s
  s.xs[0] = 10
  snap.xs[0] + s.xs[0]
}

@[zero_clone]
fn optin_large_mut() -> u64 {
  var b: OptInBig = { xs: [2; 16] }
  let snap = b
  b.xs[0] = 20
  snap.xs[0] + b.xs[0]
}

@[zero_clone]
fn dead_var_clone() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(10)
  v.push(20)
  consume_sum(v.clone)
}

@[zero_clone]
fn dead_own_param_clone(own v: Vec<u64>) -> u64 ! Alloc {
  consume_sum(v.clone)
}

@[zero_clone]
fn dead_loop_local_clone() -> u64 ! Alloc {
  var total: u64 = 0
  for i in 0..4 {
    var lv: Vec<u64> = Vec.new()
    lv.push(i as u64)
    lv.push(10)
    total = total + consume_sum(lv.clone)
  }
  total
}

@[zero_clone]
fn dead_clone_then_reassign() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(7)
  let a = v.clone
  v = Vec.new()
  v.push(8)
  consume_sum(a) + v[0]
}

fn main() ! {IO, Alloc} {
  let b: Big128 = { xs: [11; 16] }
  let r1 = read_only_big(b)
  let r2 = read_before_mutate()
  let r3 = small_64_mut()
  let r4 = optin_large_mut()
  let r5 = dead_var_clone()
  var p: Vec<u64> = Vec.new()
  p.push(100)
  let r6 = dead_own_param_clone(p)
  let r7 = dead_loop_local_clone()
  let r8 = dead_clone_then_reassign()
  let sum = r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8
  let msg = format(f"sum={sum}\\n")
  print_bytes(msg[..])
}
""",
        encoding="utf-8",
    )
    res = run_cmd([godel, "run", str(f)], check=True)
    # r1=22, r2=45, r3=13, r4=22, r5=30, r6=100, r7=0+10+1+10+2+10+3+10=46, r8=15 => total=293
    assert_contains(res.stdout, "sum=293", "3 positive sum")
    print("  [PASS] 3. @[zero_clone] accepts read-only >64B, read-before-mut, <=64B, @[large_copy], and dead-erased clones (sum=293)")


def test_loop_backedge_and_alias_soundness(godel: str, td: pathlib.Path) -> None:
    f = td / "loop_soundness.gl"
    f.write_text(
        """module loop_soundness
import std.classes
import std.vec
import std.io

fn consume_sum(own v: Vec<u64>) -> u64 {
  var s: u64 = 0
  for i in 0..v.len { s = s + v[i] }
  s
}

fn loop_outer_clone() -> u64 ! Alloc {
  var outer_v: Vec<u64> = Vec.new()
  outer_v.push(10)
  outer_v.push(20)
  outer_v.push(30)
  var total: u64 = 0
  for _ in 0..3 {
    total = total + consume_sum(outer_v.clone)
  }
  total + (outer_v.len as u64)
}

fn loop_cond_overwrite() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(5)
  var total: u64 = 0
  for i in 0..4 {
    if i % 2 == 0 {
      v = Vec.new()
      v.push(i as u64 + 1)
      total = total + consume_sum(v.clone)
    }
  }
  total
}

fn slice_view_keeps_live() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(42)
  let s: Slice<u64> = v[..]
  let c = v.clone
  let r = s[0] + c[0]
  r
}

fn seq_double_clone() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(9)
  let a = v.clone
  let b = v.clone
  consume_sum(a) + consume_sum(b)
}

fn main() ! {IO, Alloc} {
  let a = loop_outer_clone()
  let b = loop_cond_overwrite()
  let c = slice_view_keeps_live()
  let d = seq_double_clone()
  let msg = format(f"a={a} b={b} c={c} d={d}\\n")
  print_bytes(msg[..])
}
""",
        encoding="utf-8",
    )
    res = run_cmd([godel, "run", str(f)], check=True)
    # a = 3*60 + 3 = 183, b = 1 + 3 = 4, c = 84, d = 18
    assert_contains(res.stdout, "a=183 b=4 c=84 d=18", "4 soundness checksum")
    print("  [PASS] 4. Loop-backedge, cond-overwrite, slice-view, and double-clone soundness verified (a=183 b=4 c=84 d=18)")


def test_asm_dead_clone_zero_alloc(godel: str, td: pathlib.Path) -> None:
    f = td / "asm_dead_clone.gl"
    f.write_text(
        """module asm_dead_clone
import std.classes
import std.vec

fn sink(own v: Vec<u64>) -> usize = v.len

fn dead_param_clone(own v: Vec<u64>) -> usize ! Alloc {
  sink(v.clone)
}

fn dead_local_clone() -> usize ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  v.push(2)
  sink(v.clone)
}

fn main() ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  let _ = dead_param_clone(v)
  let _ = dead_local_clone()
}
""",
        encoding="utf-8",
    )
    r_param = run_cmd([godel, "asm", str(f), "--fn", "dead_param_clone"], check=True)
    assert_not_contains(r_param.stdout, "rt.alloc", "5a zero rt.alloc in dead_param_clone")
    assert_not_contains(r_param.stdout, "Clone_vec", "5a zero Clone_vec in dead_param_clone")
    assert_not_contains(r_param.stdout, "rt.vec_grow", "5a zero rt.vec_grow in dead_param_clone")

    r_local = run_cmd([godel, "asm", str(f), "--fn", "dead_local_clone"], check=True)
    assert_not_contains(r_local.stdout, "rt.alloc", "5b zero rt.alloc in dead_local_clone")
    assert_not_contains(r_local.stdout, "Clone_vec", "5b zero Clone_vec in dead_local_clone")
    free_count = len(re.findall(r"<rt\.free>", r_local.stdout))
    assert free_count <= 1, f"Expected <=1 rt.free in dead_local_clone (got {free_count}):\n{r_local.stdout}"
    print(f"  [PASS] 5. Assembly verified: 0 <rt.alloc>, 0 Clone_vec, and {free_count} <rt.free> in dead_local_clone")


def test_lint_perf_rules(godel: str, td: pathlib.Path) -> None:
    # 6a. `godel lint --perf` flags loop-clone and large-implicit-copy
    f_bad = td / "lint_perf_bad.gl"
    f_bad.write_text(
        """module lint_perf_bad
import std.classes
import std.vec

struct HugeStruct: Data {
  xs: [u64; 16]
}

fn consume(own v: Vec<u64>) -> usize = v.len

fn bad_loops(outer_v: Vec<u64>, mut h: HugeStruct) -> u64 ! Alloc {
  var acc: u64 = 0
  for i in 0..3 {
    acc = acc + (consume(outer_v.clone) as u64)
    let snap = h
    h.xs[0] = i as u64
    acc = acc + snap.xs[0]
  }
  acc
}
""",
        encoding="utf-8",
    )
    r_bad = run_cmd([godel, "lint", "--perf", "--strict", str(f_bad)])
    assert r_bad.returncode != 0, f"Expected lint --perf --strict failure:\n{r_bad.stderr}"
    assert_contains(r_bad.stderr, "warning[perf.large-implicit-copy]", "6a large-copy lint")
    assert_contains(r_bad.stderr, "128 B", "6a 128 B size")
    assert_contains(r_bad.stderr, "warning[perf.loop-clone]", "6a loop-clone lint")
    print("  [PASS] 6a. godel lint --perf flags perf.loop-clone and perf.large-implicit-copy")

    # 6b. Clean code (dead loop-local clone, @[large_copy], @[allow(loop_clone)]) passes `lint --perf --strict`
    f_ok = td / "lint_perf_ok.gl"
    f_ok.write_text(
        """module lint_perf_ok
import std.classes
import std.vec

@[large_copy]
struct OptInHuge: Data {
  xs: [u64; 16]
}

struct Small64: Data {
  xs: [u64; 8]
}

fn consume(own v: Vec<u64>) -> usize = v.len

fn dead_local_ok() -> usize ! Alloc {
  var total: usize = 0
  for i in 0..3 {
    var lv: Vec<u64> = Vec.new()
    lv.push(i as u64)
    total = total + consume(lv.clone)
  }
  total
}

@[allow(loop_clone)]
fn suppressed_ok(outer_v: Vec<u64>) -> usize ! Alloc {
  var total: usize = 0
  for _ in 0..3 {
    total = total + consume(outer_v.clone)
  }
  total
}
""",
        encoding="utf-8",
    )
    r_ok = run_cmd([godel, "lint", "--perf", "--strict", str(f_ok)], check=True)
    assert r_ok.returncode == 0, f"Expected clean lint --perf --strict:\n{r_ok.stderr}"
    print("  [PASS] 6b. godel lint --perf --strict accepts dead loop-local clone, <=64B, @[large_copy], @[allow(loop_clone)]")

    # 6c. Bare `godel lint --strict` automatically checks `@[zero_clone]` functions
    f_zc = td / "lint_zc_auto.gl"
    f_zc.write_text(
        """module lint_zc_auto
import std.classes
import std.vec

fn consume(own v: Vec<u64>) -> usize = v.len

@[zero_clone]
fn zc_bad(outer_v: Vec<u64>) -> usize ! Alloc {
  var acc: usize = 0
  for _ in 0..3 {
    acc = acc + consume(outer_v.clone)
  }
  acc
}
""",
        encoding="utf-8",
    )
    r_zc = run_cmd([godel, "lint", "--strict", str(f_zc)])
    assert r_zc.returncode != 0, f"Expected bare lint --strict to flag @[zero_clone] loop-clone:\n{r_zc.stderr}"
    assert_contains(r_zc.stderr, "warning[perf.loop-clone]", "6c auto zero_clone lint")
    print("  [PASS] 6c. bare godel lint --strict automatically flags perf.loop-clone in @[zero_clone] functions")

    # 6d. Top-level & nested `while` condition block-local dead `.clone` (`lgen == 0` regression)
    f_wc_ok = td / "lint_while_cond_ok.gl"
    f_wc_ok.write_text(
        """module lint_while_cond_ok
import std.classes
import std.vec

fn top_while_cond_dead_local() -> usize ! {Alloc, Div} {
  var n: usize = 0
  while ({
    let xs: Vec<u64> = Vec.new()
    xs.clone.len > 0
  }) {
    n = n + 1
  }
  n
}

fn nested_while_cond_dead_local() -> usize ! {Alloc, Div} {
  var n: usize = 0
  for _ in 0..3 {
    let outer_local: Vec<u64> = Vec.new()
    while ({
      let xs: Vec<u64> = Vec.new()
      xs.clone.len > 0
    }) {
      n = n + 1
    }
    n = n + outer_local.clone.len
  }
  n
}
""",
        encoding="utf-8",
    )
    run_cmd([godel, "check", "--no-cache", str(f_wc_ok)], check=True)
    r_wc_ok = run_cmd([godel, "lint", "--perf", "--strict", str(f_wc_ok)], check=True)
    assert r_wc_ok.returncode == 0, f"Expected clean lint --perf --strict for while-cond dead local:\n{r_wc_ok.stderr}"

    f_wc_bad = td / "lint_while_cond_bad.gl"
    f_wc_bad.write_text(
        """module lint_while_cond_bad
import std.classes
import std.vec

fn top_while_cond_outer_clone(outer_v: Vec<u64>) -> usize ! {Alloc, Div} {
  var n: usize = 0
  while ({
    let xs: Vec<u64> = Vec.new()
    outer_v.clone.len + xs.len > 0
  }) {
    n = n + 1
  }
  n
}

fn top_while_cond_live_local_clone() -> usize ! {Alloc, Div} {
  var n: usize = 0
  while ({
    let xs: Vec<u64> = Vec.new()
    let k = xs.clone.len
    k + xs.len > 0
  }) {
    n = n + 1
  }
  n
}
""",
        encoding="utf-8",
    )
    run_cmd([godel, "check", "--no-cache", str(f_wc_bad)], check=True)
    r_wc_bad = run_cmd([godel, "lint", "--perf", "--strict", str(f_wc_bad)])
    assert r_wc_bad.returncode != 0, f"Expected lint --perf --strict to flag live clones in while cond:\n{r_wc_bad.stderr}"
    assert_contains(r_wc_bad.stderr, "live `.clone` of `outer_v`", "6d while-cond outer clone flagged")
    assert_contains(r_wc_bad.stderr, "live `.clone` of `xs`", "6d while-cond live local clone flagged")
    print("  [PASS] 6d. while-condition block-local dead `.clone` accepted at top-level & nested; live/outer `.clone` still flagged")


def test_r2_regressions(godel: str, td: pathlib.Path) -> None:
    # 7a. P0 #1: Slice view + mutation/reallocation UAF regression (`slice_view_uaf == 819`)
    f_slice = td / "r2_slice_view_uaf.gl"
    f_slice.write_text(
        """module r2_slice_view_uaf
import std.classes
import std.vec
import std.io

fn slice_view_uaf() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(42)
  v.push(100)
  let s = v[0..2]
  var w = v.clone
  w[0] = 777
  for i in 0..32 { w.push(i as u64) }
  s[0] + w[0]
}

fn slice_in_option_uaf() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(42)
  v.push(100)
  let opt: Slice<u64>? = Some(v[0..2])
  var w = v.clone
  w[0] = 777
  let s0 = match opt {
    Some(s) => s[0]
    None => 0
  }
  s0 + w[0]
}

fn drop_vec(own _v: Vec<u64>) -> u64 = 0

fn views_push_gmut_escape() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(42)
  v.push(100)
  var views: Vec<Slice<u64>> = Vec.new()
  views.push(v[..])
  var w = v.clone
  w[0] = 777
  for i in 0..32 { w.push(i as u64) }
  let _ = drop_vec(w)
  views[0][0]
}

fn main() ! {IO, Alloc} {
  let r1 = slice_view_uaf()
  let r2 = slice_in_option_uaf()
  let r3 = views_push_gmut_escape()
  let msg = format(f"r1={r1} r2={r2} r3={r3}\\n")
  print_bytes(msg[..])
}
""",
        encoding="utf-8",
    )
    res_slice = run_cmd([godel, "run", str(f_slice)], check=True)
    assert_contains(res_slice.stdout, "r1=819 r2=819 r3=42", "7a slice_view_uaf == 819 & views.push == 42")
    print("  [PASS] 7a. P0 #1 regression: slice_view_uaf == 819, Option<Slice> == 819, & views.push(v[..]) == 42 (no UAF)")

    # 7b. P0 #2: Custom user `impl Clone<Ticket>` (direct, inline, Vec<Ticket>, derived Wrapper) == 1
    f_ticket = td / "r2_custom_clone_ticket.gl"
    f_ticket.write_text(
        """module r2_custom_clone_ticket
import std.classes
import std.vec
import std.io

struct Ticket: Data {
  id: u64
  gen: u64
  buf: Vec<u64>
}

fn Ticket.clone(t: Ticket) -> Ticket ! Alloc = { id: t.id, gen: t.gen + 1, buf: t.buf.clone }

impl Clone<Ticket> {
  fn clone(x) = Ticket.clone(x)
  fn clone_id(x) = by auto
}

struct InlineTicket: Data {
  id: u64
  gen: u64
  buf: Vec<u64>
}

impl Clone<InlineTicket> {
  fn clone(t) = { id: t.id, gen: t.gen + 1, buf: t.buf.clone }
  fn clone_id(x) = by auto
}

struct Wrapper: Data {
  t: Ticket
} deriving(Clone)

struct DerivedOk: Data {
  xs: Vec<u64>
  tag: u64
} deriving(Clone)

fn consume_derived(own d: DerivedOk) -> u64 = d.tag + (d.xs.len as u64)

@[zero_clone]
fn derived_dead_clone_erased() -> u64 ! Alloc {
  var xs: Vec<u64> = Vec.new()
  xs.push(5)
  let d: DerivedOk = { xs, tag: 9 }
  consume_derived(d.clone)
}

fn test_ticket_method() -> u64 ! Alloc {
  var b: Vec<u64> = Vec.new()
  b.push(1)
  let t0: Ticket = { id: 7, gen: 0, buf: b }
  let t1 = t0.clone
  t1.gen
}

fn test_ticket_inline() -> u64 ! Alloc {
  var b: Vec<u64> = Vec.new()
  b.push(1)
  let t0: InlineTicket = { id: 7, gen: 0, buf: b }
  let t1 = t0.clone
  t1.gen
}

fn test_vec_ticket() -> u64 ! Alloc {
  var vs: Vec<Ticket> = Vec.new()
  vs.push({ id: 7, gen: 0, buf: Vec.new() })
  let vs1 = vs.clone
  vs1[0].gen
}

fn test_vec_inline_ticket() -> u64 ! Alloc {
  var vs: Vec<InlineTicket> = Vec.new()
  vs.push({ id: 7, gen: 0, buf: Vec.new() })
  let vs1 = vs.clone
  vs1[0].gen
}

fn test_wrapper_derived() -> u64 ! Alloc {
  let w0: Wrapper = { t: { id: 7, gen: 0, buf: Vec.new() } }
  let w1 = w0.clone
  w1.t.gen
}

fn main() ! {IO, Alloc} {
  let a = test_ticket_method()
  let b = test_ticket_inline()
  let c = test_vec_ticket()
  let d = test_vec_inline_ticket()
  let e = test_wrapper_derived()
  let f = derived_dead_clone_erased()
  let msg = format(f"a={a} b={b} c={c} d={d} e={e} f={f}\\n")
  print_bytes(msg[..])
}
""",
        encoding="utf-8",
    )
    res_ticket = run_cmd([godel, "run", str(f_ticket)], check=True)
    assert_contains(res_ticket.stdout, "a=1 b=1 c=1 d=1 e=1 f=10", "7b custom clone Ticket == 1")
    print("  [PASS] 7b. P0 #2 regression: custom impl Clone<Ticket> (direct/inline/Vec/Wrapper) == 1 & derived dead clone erased")

    # 7c. P1 #3 + P1 #4: read_big(snap), mutate_big(&b), Option<[i64; 8]> (72 B), Pair80 (80 B), var snap = param
    f_zc_read = td / "r2_missed_read_big.gl"
    f_zc_read.write_text(
        """module r2_missed_read_big

struct Big128: Data {
  a0: i64
  a1: i64
  a2: i64
  a3: i64
  a4: i64
  a5: i64
  a6: i64
  a7: i64
  a8: i64
  a9: i64
  a10: i64
  a11: i64
  a12: i64
  a13: i64
  a14: i64
  a15: i64
}

fn read_big(b: Big128) -> i64 = b.a0

@[zero_clone]
fn missed_copy() -> i64 {
  var b: Big128 = { a0: 1, a1: 0, a2: 0, a3: 0, a4: 0, a5: 0, a6: 0, a7: 0, a8: 0, a9: 0, a10: 0, a11: 0, a12: 0, a13: 0, a14: 0, a15: 0 }
  let snap = b
  b.a0 = 99
  read_big(snap)
}

fn main() {
  let _ = missed_copy()
}
""",
        encoding="utf-8",
    )
    r_read = run_cmd([godel, "check", "--no-cache", str(f_zc_read)])
    assert r_read.returncode != 0, f"Expected failure on read_big(snap):\n{r_read.stderr}"
    assert_contains(r_read.stderr, "error[cost.large-copy]", "7c1 error code")
    assert_contains(r_read.stderr, "128 B", "7c1 128 B")

    f_zc_mut = td / "r2_missed_mutate_big.gl"
    f_zc_mut.write_text(
        """module r2_missed_mutate_big

struct Big128: Data {
  a0: i64
  a1: i64
  a2: i64
  a3: i64
  a4: i64
  a5: i64
  a6: i64
  a7: i64
  a8: i64
  a9: i64
  a10: i64
  a11: i64
  a12: i64
  a13: i64
  a14: i64
  a15: i64
}

fn mutate_big(mut b: Big128) {
  b.a0 = 99
}

@[zero_clone]
fn missed_mut_copy() -> i64 {
  var b: Big128 = { a0: 1, a1: 0, a2: 0, a3: 0, a4: 0, a5: 0, a6: 0, a7: 0, a8: 0, a9: 0, a10: 0, a11: 0, a12: 0, a13: 0, a14: 0, a15: 0 }
  let snap = b
  mutate_big(&b)
  snap.a0
}

fn main() {
  let _ = missed_mut_copy()
}
""",
        encoding="utf-8",
    )
    r_mut = run_cmd([godel, "check", "--no-cache", str(f_zc_mut)])
    assert r_mut.returncode != 0, f"Expected failure on mutate_big(&b):\n{r_mut.stderr}"
    assert_contains(r_mut.stderr, "error[cost.large-copy]", "7c2 error code")
    assert_contains(r_mut.stderr, "128 B", "7c2 128 B")

    # 7c3: Option<[i64; 8]> exact 72 B layout & Pair80 { Half40, Half40 } exact 80 B layout
    f_layout = td / "r2_layout_exact.gl"
    f_layout.write_text(
        """module r2_layout_exact

struct Half40: Data {
  xs: [u64; 5]
}

struct Pair80: Data {
  left: Half40
  right: Half40
}

@[zero_clone]
fn bad_opt72() -> i64 {
  var o: [i64; 8]? = Some([1; 8])
  let snap = o
  o = None
  match snap {
    Some(xs) => xs[0]
    None => 0
  }
}

@[zero_clone]
fn bad_pair80() -> u64 {
  var p: Pair80 = { left: { xs: [1; 5] }, right: { xs: [2; 5] } }
  let snap = p
  p.left.xs[0] = 99
  snap.left.xs[0] + p.left.xs[0]
}

fn main() {
  let _ = bad_opt72()
  let _ = bad_pair80()
}
""",
        encoding="utf-8",
    )
    r_lay = run_cmd([godel, "check", "--no-cache", str(f_layout)])
    assert r_lay.returncode != 0, f"Expected failure on Option<[i64; 8]> (72 B) & Pair80 (80 B):\n{r_lay.stderr}"
    assert_contains(r_lay.stderr, "72 B", "7c3 Option<[i64; 8]> == 72 B")
    assert_contains(r_lay.stderr, "80 B", "7c3 Pair80 == 80 B")

    # 7c4: var snap = b from param (b live => rejected) vs dead b (accepted)
    f_var_ok = td / "r2_var_snap_dead_ok.gl"
    f_var_ok.write_text(
        """module r2_var_snap_dead_ok

struct Big128: Data {
  xs: [u64; 16]
}

@[zero_clone]
fn ok_dead_src() -> u64 {
  var b: Big128 = { xs: [1; 16] }
  var snap = b
  snap.xs[0] = 42
  snap.xs[0]
}

fn main() {
  let _ = ok_dead_src()
}
""",
        encoding="utf-8",
    )
    run_cmd([godel, "check", "--no-cache", str(f_var_ok)], check=True)

    f_var_bad = td / "r2_var_snap_param_bad.gl"
    f_var_bad.write_text(
        """module r2_var_snap_param_bad

struct Big128: Data {
  xs: [u64; 16]
}

@[zero_clone]
fn bad_var_param(b: Big128) -> u64 {
  var snap = b
  snap.xs[0] = 42
  snap.xs[0] + b.xs[0]
}

fn main() {
  let b: Big128 = { xs: [1; 16] }
  let _ = bad_var_param(b)
}
""",
        encoding="utf-8",
    )
    r_vbad = run_cmd([godel, "check", "--no-cache", str(f_var_bad)])
    assert r_vbad.returncode != 0, f"Expected failure on var snap = param:\n{r_vbad.stderr}"
    assert_contains(r_vbad.stderr, "error[cost.large-copy]", "7c4 error code")

    # 7c5: SmallHdr 16 B Copy sub-struct read before mutating pkt.payload[0] => ACCEPTED (no false positive!)
    f_small_hdr = td / "r2_small_hdr_ok.gl"
    f_small_hdr.write_text(
        """module r2_small_hdr_ok

struct SmallHdr: Data {
  a: u64
  b: u64
}

struct Packet: Data {
  hdr: SmallHdr
  payload: [u64; 16]
}

@[zero_clone]
fn ok_small_substruct() -> u64 {
  var pkt: Packet = { hdr: { a: 1, b: 2 }, payload: [0; 16] }
  let snap = pkt
  let h = snap.hdr
  pkt.payload[0] = 99
  h.a + pkt.payload[0]
}

fn main() {
  let _ = ok_small_substruct()
}
""",
        encoding="utf-8",
    )
    run_cmd([godel, "check", "--no-cache", str(f_small_hdr)], check=True)

    # 7c6: AeAssign `var snap: Big128; snap = b; b.xs[0] = 42` & PjIndex `let snap = arr[i]; arr[i].xs[0] = 77` => REJECTED
    f_assign_idx = td / "r2_assign_and_index_bad.gl"
    f_assign_idx.write_text(
        """module r2_assign_and_index_bad

struct Big128: Data {
  xs: [u64; 16]
}

@[zero_clone]
fn bad_assign_copy() -> u64 {
  var b: Big128 = { xs: [1; 16] }
  var snap: Big128 = { xs: [0; 16] }
  snap = b
  b.xs[0] = 42
  snap.xs[0] + b.xs[0]
}

@[zero_clone]
fn bad_index_copy(i: usize) -> u64
  requires hi: i < 2
{
  var arr: [Big128; 2] = [{ xs: [1; 16] }, { xs: [2; 16] }]
  let snap = arr[i]
  arr[i].xs[0] = 77
  snap.xs[0] + arr[i].xs[0]
}

fn main() {
  let _ = bad_assign_copy()
  let _ = bad_index_copy(0)
}
""",
        encoding="utf-8",
    )
    r_ai = run_cmd([godel, "check", "--no-cache", str(f_assign_idx)])
    assert r_ai.returncode != 0, f"Expected failure on AeAssign + PjIndex large copies:\n{r_ai.stderr}"
    assert_contains(r_ai.stderr, "bad_assign_copy", "7c6 AeAssign detected")
    assert_contains(r_ai.stderr, "bad_index_copy", "7c6 PjIndex detected")
    print("  [PASS] 7c. P1 #3/#4/#5 regressions: read_big(snap), mutate_big(&b), 72B/80B layout, SmallHdr ok, AeAssign & PjIndex caught")

    # 7d. P1 #5: Parallel multi-file shard serialization of `AdtDef.large_copy` (>= 70 functions!)
    par_dir = td / "par_lc"
    par_dir.mkdir(parents=True, exist_ok=True)
    helpers_src = "\n".join(f"fn h_{i}(x: u64) -> u64 = x + {i}" for i in range(72))
    calls_src = " + ".join(f"h_{i}(1)" for i in range(72))
    (par_dir / "par_defs.gl").write_text(
        f"""module par_defs

@[large_copy]
struct SharedOptIn: Data {{
  xs: [u64; 16]
}}

struct SharedNoOptIn: Data {{
  xs: [u64; 16]
}}

{helpers_src}
""",
        encoding="utf-8",
    )
    (par_dir / "par_ok.gl").write_text(
        f"""module par_ok
import par_defs
import std.io

@[zero_clone]
fn use_optin() -> u64 {{
  var b: SharedOptIn = {{ xs: [3; 16] }}
  let snap = b
  b.xs[0] = 40
  snap.xs[0] + b.xs[0]
}}

fn main() ! {{IO, Alloc}} {{
  let s = use_optin() + ({calls_src})
  let msg = format(f"par_ok={{s}}\\n")
  print_bytes(msg[..])
}}
""",
        encoding="utf-8",
    )
    (par_dir / "par_bad.gl").write_text(
        f"""module par_bad
import par_defs

@[zero_clone]
fn use_no_optin() -> u64 {{
  var b: SharedNoOptIn = {{ xs: [3; 16] }}
  let snap = b
  b.xs[0] = 40
  snap.xs[0] + b.xs[0]
}}

fn main() {{
  let _ = use_no_optin() + ({calls_src})
}}
""",
        encoding="utf-8",
    )
    res_par_ok = run_cmd([godel, "run", str(par_dir / "par_ok.gl")], check=True)
    assert_contains(res_par_ok.stdout, "par_ok=", "7d parallel @[large_copy] accepted")
    res_par_bad = run_cmd([godel, "check", "--no-cache", str(par_dir / "par_bad.gl")])
    assert res_par_bad.returncode != 0, f"Expected parallel non-optin failure:\n{res_par_bad.stderr}"
    assert_contains(res_par_bad.stderr, "error[cost.large-copy]", "7d parallel non-optin rejected")
    print("  [PASS] 7d. P1 #5 regression: parallel multi-file (>70 fns) preserves AdtDef.large_copy across shards")


def test_r3_regressions(godel: str, td: pathlib.Path) -> None:
    # 8a. R3 P0 #1: View-holding `.clone` (`Holder.clone`) must keep borrowed `v` live
    f_holder = td / "r3_holder_clone.gl"
    f_holder.write_text(
        """module r3_holder_clone
import std.classes
import std.vec
import std.io

view struct Holder: Data {
  s: Slice<u64>
  buf: Vec<u64>
}

fn Holder.clone(h: Holder) -> Holder ! Alloc = { s: h.s, buf: h.buf.clone }

fn holder_clone_uaf() -> u64 ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(42)
  v.push(100)
  var b: Vec<u64> = Vec.new()
  b.push(7)
  let h: Holder = { s: v[0..2], buf: b }
  let h2 = h.clone
  var w = v.clone
  w[0] = 777
  h2.s[0] + w[0] + h2.buf[0]
}

fn main() ! {IO, Alloc} {
  let r = holder_clone_uaf()
  let msg = format(f"r={r}\\n")
  print_bytes(msg[..])
}
""",
        encoding="utf-8",
    )
    res_holder = run_cmd([godel, "run", str(f_holder)], check=True)
    assert_contains(res_holder.stdout, "r=826", "8a Holder.clone keeps v live (42 + 777 + 7 == 826)")
    print("  [PASS] 8a. R3 P0 #1 regression: view-holding Holder.clone preserves v borrow (r=826, no UAF/aliasing)")

    # 8b. R3 P0 #2: Type alias `impl Clone<TicketAlias>` & blanket `impl[t: Tickable<a>] Clone<a>`
    f_alias = td / "r3_alias_clone.gl"
    f_alias.write_text(
        """module r3_alias_clone
import std.classes
import std.vec
import std.io

struct Ticket: Data {
  id: u64
  gen: u64
  buf: Vec<u64>
}

type TicketAlias = Ticket

impl Clone<TicketAlias> {
  fn clone(t) = { id: t.id, gen: t.gen + 1, buf: t.buf.clone }
  fn clone_id(x) = by auto
}

fn consume(own v: Vec<u64>) -> usize = v.len

@[zero_clone]
fn dead_vec_u64_ok() -> usize ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  consume(v.clone)
}

fn test_vec_ticket() -> u64 ! Alloc {
  var vs: Vec<Ticket> = Vec.new()
  vs.push({ id: 7, gen: 0, buf: Vec.new() })
  let vs1 = vs.clone
  vs1[0].gen
}

fn test_vec_alias() -> u64 ! Alloc {
  var vs: Vec<TicketAlias> = Vec.new()
  vs.push({ id: 7, gen: 0, buf: Vec.new() })
  let vs1 = vs.clone
  vs1[0].gen
}

fn main() ! {IO, Alloc} {
  let g1 = test_vec_ticket()
  let g2 = test_vec_alias()
  let n = dead_vec_u64_ok()
  let msg = format(f"g1={g1} g2={g2} n={n}\\n")
  print_bytes(msg[..])
}
""",
        encoding="utf-8",
    )
    res_alias = run_cmd([godel, "run", str(f_alias)], check=True)
    assert_contains(res_alias.stdout, "g1=1 g2=1 n=1", "8b type alias Clone preserved & unrelated Vec<u64> erased")

    f_blanket = td / "r3_blanket_clone.gl"
    f_blanket.write_text(
        """module r3_blanket_clone
import std.vec
import std.io

trait Tickable<a: Data> {
  fn bump -> a -> a ! Alloc
}

struct Item: Data {
  gen: u64
  buf: Vec<u64>
}

impl Tickable<Item> {
  fn bump(x) = { gen: x.gen + 1, buf: Vec.new() }
}

impl[t: Tickable<a>] Clone<a> {
  fn clone(x) = Tickable.bump(x)
  fn clone_id(x) = by auto
}

struct Wrap: Data {
  it: Item
} deriving(Clone)

fn test_blanket() -> u64 ! Alloc {
  let w0: Wrap = { it: { gen: 0, buf: Vec.new() } }
  let w1 = w0.clone
  w1.it.gen
}

fn main() ! {IO, Alloc} {
  let g = test_blanket()
  let msg = format(f"g={g}\\n")
  print_bytes(msg[..])
}
""",
        encoding="utf-8",
    )
    res_blanket = run_cmd([godel, "run", str(f_blanket)], check=True)
    assert_contains(res_blanket.stdout, "g=1", "8b blanket impl Clone<a> preserved")
    print("  [PASS] 8b. R3 P0 #2 regression: type-alias impl Clone<TicketAlias> & blanket impl Clone<a> preserved (g1=1 g2=1 g=1)")

    # 8c. R3 P1 #4a: Exact `:line:col` primary diagnostic span on inlined `Clone.vec`
    f_span = td / "r3_exact_clone_span.gl"
    f_span.write_text(
        """module r3_exact_clone_span
import std.classes
import std.vec

fn consume(own v: Vec<u64>) -> usize = v.len

@[zero_clone]
fn span_after_stmts() -> usize ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  v.push(2)
  let n = consume(v.clone)
  n + v.len
}

@[zero_clone]
fn span_first_stmt(xs: Vec<u64>) -> usize ! Alloc {
  consume(xs.clone)
}

fn main() ! Alloc {
  var v: Vec<u64> = Vec.new()
  v.push(1)
  let _ = span_after_stmts()
  let _ = span_first_stmt(v)
}
""",
        encoding="utf-8",
    )
    r_span = run_cmd([godel, "check", "--no-cache", str(f_span)])
    assert r_span.returncode != 0, f"Expected failure on r3_exact_clone_span:\n{r_span.stderr}"
    assert_contains(r_span.stderr, "r3_exact_clone_span.gl:12:21", "8c exact :12:21 on v.clone")
    assert_not_contains(r_span.stderr, "r3_exact_clone_span.gl:11:", "8c not preceding v.push(2)")
    assert_contains(r_span.stderr, "r3_exact_clone_span.gl:18:14", "8c exact :18:14 on xs.clone")
    assert_not_contains(r_span.stderr, "r3_exact_clone_span.gl:17:", "8c not fn header")
    assert_not_contains(r_span.stderr, "std/classes.gl", "8c no std/classes.gl leak")
    print("  [PASS] 8c. R3 P1 #4a regression: exact :line:col primary spans (:12:21, :18:14) on inlined Clone.vec")

    # 8d. R3 P1 #4b: Sub-struct >64B projection through whole-struct alias & 2-level alias + disjoint sibling ok
    f_sub = td / "r3_sub_alias_bad.gl"
    f_sub.write_text(
        """module r3_sub_alias_bad

struct Sub128: Data {
  xs: [u64; 16]
}

struct Outer: Data {
  sub: Sub128
  tag: u64
}

struct Mid: Data {
  sub: Sub128
  k: u64
}

struct Outer2: Data {
  mid: Mid
  tag: u64
}

@[zero_clone]
fn bad_sub_via_alias() -> u64 {
  var o: Outer = { sub: { xs: [1; 16] }, tag: 0 }
  let snap = o
  let s: Sub128 = snap.sub
  o.sub.xs[0] = 99
  s.xs[0] + o.sub.xs[0]
}

@[zero_clone]
fn bad_sub_via_two_level() -> u64 {
  var o2: Outer2 = { mid: { sub: { xs: [1; 16] }, k: 0 }, tag: 0 }
  let m = o2.mid
  let s: Sub128 = m.sub
  o2.mid.sub.xs[0] = 99
  s.xs[0] + o2.mid.sub.xs[0]
}

fn main() {
  let _ = bad_sub_via_alias()
  let _ = bad_sub_via_two_level()
}
""",
        encoding="utf-8",
    )
    r_sub = run_cmd([godel, "check", "--no-cache", str(f_sub)])
    assert r_sub.returncode != 0, f"Expected failure on sub-struct via alias:\n{r_sub.stderr}"
    assert_contains(r_sub.stderr, "bad_sub_via_alias", "8d whole-struct alias sub-struct caught")
    assert_contains(r_sub.stderr, "bad_sub_via_two_level", "8d 2-level alias sub-struct caught")
    assert_contains(r_sub.stderr, "128 B", "8d exact 128 B size")

    f_sub_ok = td / "r3_sub_alias_disjoint_ok.gl"
    f_sub_ok.write_text(
        """module r3_sub_alias_disjoint_ok

struct Sub128: Data {
  xs: [u64; 16]
}

struct Outer: Data {
  sub: Sub128
  tag: u64
}

@[zero_clone]
fn ok_disjoint_sibling() -> u64 {
  var o: Outer = { sub: { xs: [1; 16] }, tag: 0 }
  let snap = o
  let s: Sub128 = snap.sub
  o.tag = 99
  s.xs[0] + o.tag
}

fn main() {
  let _ = ok_disjoint_sibling()
}
""",
        encoding="utf-8",
    )
    run_cmd([godel, "check", "--no-cache", str(f_sub_ok)], check=True)
    print("  [PASS] 8d. R3 P1 #4b regression: >64B sub-struct via alias & 2-level alias caught; disjoint sibling accepted")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=str(ROOT / "bin" / "godel"))
    args = ap.parse_args()
    godel = args.godel

    print(f"Running Cost-Honest Copy & @[zero_clone] test suite with {godel}...")
    with tempfile.TemporaryDirectory(prefix="cost_honest_copy_") as tmp:
        td = pathlib.Path(tmp)
        test_zero_clone_rejects_live_clones(godel, td)
        test_zero_clone_rejects_large_copies(godel, td)
        test_zero_clone_accepts_zero_copy_and_erased_clones(godel, td)
        test_loop_backedge_and_alias_soundness(godel, td)
        test_asm_dead_clone_zero_alloc(godel, td)
        test_lint_perf_rules(godel, td)
        test_r2_regressions(godel, td)
        test_r3_regressions(godel, td)
    print("ALL cost_honest_copy tests PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
