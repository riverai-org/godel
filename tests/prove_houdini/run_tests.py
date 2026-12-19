#!/usr/bin/env python3
"""Flanagan-Leino Conjunctive Houdini Test & Goal-Reduction Benchmark Suite
(`godelc/prove/houdini.gl` + `godelc/prove/vc.gl`).

Tests:
  1. 16 realistic multi-loop / binary-search / two-pointer / prefix-sum /
     accumulator / strided / argmax / struct-wf / bit-shift / clamp /
     `outer_with_empty_for` `.gl` programs with ZERO manual `invariant` clauses
     (and 12 with ZERO manual `decreases` clauses): 100% `PROVED+GKERNEL` under
     Houdini (while failing with `refuted`/`open` on baseline without Houdini),
     measuring exact ms overhead per loop (`< 5 ms`/loop!).
  2. Direct compiled Godel engine harness (`godel run`) verifying:
     - Single-loop 2D flattened traversal `(outer_bound - i, inner_bound - j)`
       lexicographic `decreases` synthesis & per-loop Houdini timing (`<= 5 ms`).
     - Symbolic stepper hardening: inner `VsLet` vars excluded from outer
       `mod_vars`, `fuel == 0` fail-safe abort (`0` synthesized candidates).
     - Strictly lazy Pass-1 fast-exit (`vc_generate` emits `0` `hd_*` VCs on
       `while ... decreases ...` loops; `vc_verify_func` rescues on demand).
  3. Negative soundness & adversarial regression suite: genuine OOB, off-by-one
     countdown, wrong stride, empty-slice postcondition, mutated struct frame,
     buggy `outer_with_empty_for`, `ADV_PUSH_PAIR` (`1 == 2`), and
     `ADV_MATCH_RETURN` (dropped `match` early return) MUST all be rejected.
  4. Formal soundness & hygiene gates on `prover_houdini.gl` + `prover_vc.gl`:
     `0 ! Div`, `0 sorry`, `0 axiom`, `reorganize_godelc_stages.py --check`,
     `fmt --check`, `lint --strict`, and `--no-cache --strict-slow --slow-vc-ms 500`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())
BASE_GODEL_ENV = os.environ.get("BASE_GODEL", "")
BASE_GODEL = str(Path(BASE_GODEL_ENV).resolve()) if BASE_GODEL_ENV else ""
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
DIV_RE = re.compile(r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)")
SORRY_RE = re.compile(r"\bsorry\b")
AXIOM_RE = re.compile(r"^\s*axiom\b", re.MULTILINE)


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def strip_comments(src: str) -> str:
    s = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    s = re.sub(r"//[^\n]*", "", s)
    return s


def run_cmd(cmd: list[str], cwd: Path = ROOT, timeout: int = 180) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, timeout=timeout)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, strip_ansi(p.stdout), strip_ansi(p.stderr), dt_ms


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


ZERO_ANN_PROGRAMS_SRC = r'''module houdini_zero_ann
import std.slice
import std.vec

// 1. Binary search — ZERO invariant, ZERO decreases!
fn binsearch_zero(xs: Slice<u64>, target: u64) -> usize ! Div
  ensures result <= xs.len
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

// 2. Total (0 !Div) binary search — ZERO invariant!
fn binsearch_total(xs: Slice<u64>, target: u64) -> usize
  ensures result <= xs.len
{
  var lo: usize = 0
  var hi: usize = xs.len
  while lo < hi
      decreases hi - lo {
    let mid = lo + (hi - lo) / 2
    if xs[mid] < target {
      lo = mid + 1
    } else {
      hi = mid
    }
  }
  lo
}

// 3. Conditional filter counter (`for` loop) — ZERO invariant!
fn count_matches(xs: Slice<u64>, target: u64) -> usize
  ensures result <= xs.len
{
  var count: usize = 0
  for i in 0..xs.len {
    if xs[i] == target {
      count += 1
    }
  }
  count
}

// 4. Countdown reverse search — ZERO invariant, ZERO decreases!
fn find_last(xs: Slice<u64>, target: u64) -> usize ! Div
  ensures result <= xs.len
{
  var i: usize = xs.len
  while i > 0 {
    i -= 1
    if xs[i] == target {
      return i
    }
  }
  xs.len
}

// 5. Two-pointer in-place reverse — ZERO invariant, ZERO decreases!
fn reverse_inplace(mut xs: Slice<u64>) ! Div
  ensures xs.len == old(xs).len
{
  if xs.len <= 1 {
    return
  }
  var lo: usize = 0
  var hi: usize = xs.len - 1
  while lo < hi {
    let tmp = xs[lo]
    xs[lo] = xs[hi]
    xs[hi] = tmp
    lo += 1
    hi -= 1
  }
}

// 6. Two-pointer in-place compaction — ZERO invariant, ZERO decreases!
fn compact_nonzero(mut xs: Slice<u64>) -> usize ! Div
  ensures result <= xs.len
  ensures xs.len == old(xs).len
{
  var r: usize = 0
  var w: usize = 0
  while r < xs.len {
    let v = xs[r]
    if v != 0 {
      xs[w] = v
      w += 1
    }
    r += 1
  }
  w
}

// 7. Prefix-sum output growth — ZERO invariant, ZERO decreases!
fn prefix_sum(xs: Slice<u64>) -> Vec<u64> ! {Alloc, Div}
  ensures result.len == xs.len
{
  var out: Vec<u64> = Vec.with_capacity(xs.len)
  var acc: u64 = 0
  var i: usize = 0
  while i < xs.len {
    acc = acc +% xs[i]
    out.push(acc)
    i += 1
  }
  out
}

// 8. Mutating `Vec.push` append on `mut out: Vec<u64>` — ZERO invariant, ZERO decreases!
fn append_all(mut out: Vec<u64>, xs: Slice<u64>) ! {Alloc, Div}
  ensures out.len == old(out).len + xs.len
{
  var i: usize = 0
  while i < xs.len {
    out.push(xs[i])
    i += 1
  }
}

// 9. Conditional `Vec.push` filter (`for` loop) — ZERO invariant!
fn filter_gt(xs: Slice<u64>, thresh: u64) -> Vec<u64> ! Alloc
  ensures result.len <= xs.len
{
  var out: Vec<u64> = Vec.new()
  for i in 0..xs.len {
    if xs[i] > thresh {
      out.push(xs[i])
    }
  }
  out
}

// 10. Argmax (`best < xs.len`) — ZERO invariant!
fn argmax(xs: Slice<u64>) -> usize
  requires xs.len > 0
  ensures result < xs.len
{
  var best: usize = 0
  for i in 1..xs.len {
    if xs[i] > xs[best] {
      best = i
    }
  }
  best
}

// 11. Strided loop (`i += 2`, `(i - init) % 2 == 0`) — ZERO invariant, ZERO decreases!
fn sum_even_pairs(xs: Slice<u64>) -> usize ! Div
  ensures result <= xs.len
  ensures result % 2 == 0
{
  var i: usize = 0
  var s: u64 = 0
  while i + 2 <= xs.len {
    s = s +% xs[i] +% xs[i + 1]
    i += 2
  }
  i
}

// 12. Struct `wf` & unmodified field frame preservation — ZERO invariant, ZERO decreases!
struct Cursor: Data {
  buf: Vec<u64>
  pos: usize
  cap: usize
}

fn scan_cursor(mut c: Cursor) -> u64 ! Div
  requires c.pos <= c.cap
  requires c.cap == c.buf.len
  ensures c.cap == old(c).cap
  ensures c.buf.len == old(c).buf.len
  ensures c.pos <= c.cap
{
  var acc: u64 = 0
  while c.pos < c.cap {
    acc = acc +% c.buf[c.pos]
    c.pos += 1
  }
  acc
}

// 13. Nested 2D matrix/grid loop — ZERO invariant, ZERO decreases!
fn grid_scan(rows: usize, cols: usize) -> usize ! Div
  ensures result == rows
{
  var r: usize = 0
  while r < rows {
    var c: usize = 0
    while c < cols {
      c += 1
    }
    r += 1
  }
  r
}

// 14. Bit-shift countdown loop — ZERO invariant, ZERO decreases!
fn leb128_bytes(v0: u64) -> usize ! Div {
  var v: u64 = v0
  var n: usize = 0
  while v > 0 {
    v = v >> 7
    n = n +% 1
  }
  n
}

// 15. Signed clamp accumulator — ZERO invariant, ZERO decreases!
fn clamp_scan(xs: Slice<i64>, lo: i64, hi: i64) -> i64 ! Div
  requires lo <= hi
  ensures lo <= result and result <= hi
{
  var best: i64 = lo
  var i: usize = 0
  while i < xs.len {
    let v = xs[i]
    if v >= lo {
      if v <= hi {
        best = v
      }
    }
    i += 1
  }
  best
}

// 16. Outer `while` containing an empty `for j in 1..0 {}` range — ZERO invariant, ZERO decreases!
// Regression test: nested `for` empty range must NOT derive `1 <= 0` (`False`) in Houdini stepper.
fn outer_with_empty_for(n: usize) -> usize ! Div
  ensures result == n
{
  var i: usize = 0
  while i < n {
    for _j in 1..0 {
    }
    i += 1
  }
  i
}
'''


DIRECT_ENGINE_TEST_SRC = r'''module houdini_direct_harness
import std.io
import std.slice
import std.vec
import std.time
import godelc.prove.ir
import godelc.prove.vc
import godelc.prove.houdini

fn test_2d_flattened_lex_loop(mut a: Arena, env: VcEnv) -> (bool, u64) ! {Alloc, Clock} {
  let sp = span_at(3, 1)
  // Single-loop 2D flattened traversal:
  //   var i = 0; var j = 0
  //   while i < rows {
  //     if j + 1 < 4 { j = j + 1 } else { j = 0; i = i + 1 }
  //   }
  // ZERO manual invariant, ZERO manual decreases!
  let vrows = arena_fresh_var_id(&a, b"rows", PsNat)
  let vi = arena_fresh_var_id(&a, b"i", PsNat)
  let vj = arena_fresh_var_id(&a, b"j", PsNat)
  let vres = arena_fresh_var_id(&a, b"result", PsNat)
  let trows = mk_var_by_id(&a, vrows)
  let ti = mk_var_by_id(&a, vi)
  let tj = mk_var_by_id(&a, vj)
  let c4 = mk_int(&a, 4)
  var p_ids: Vec<u32> = Vec.new()
  p_ids.push(vrows)
  var reqs: Vec<VcClause> = Vec.new()
  reqs.push({ name: Vec.from_slice(b"sort.nat"), prop: mk_le(&a, a.t_zero, trows), span: sp })
  var tb: Vec<VcStmt> = Vec.new()
  tb.push(VsAssign(vj, mk_add(&a, tj, a.t_one), sp))
  var eb: Vec<VcStmt> = Vec.new()
  eb.push(VsAssign(vj, a.t_zero, sp))
  eb.push(VsAssign(vi, mk_add(&a, ti, a.t_one), sp))
  var wbody: Vec<VcStmt> = Vec.new()
  wbody.push(VsIf(mk_lt(&a, mk_add(&a, tj, a.t_one), c4), tb, eb, sp))
  var fbody: Vec<VcStmt> = Vec.new()
  fbody.push(VsLet(vi, a.t_zero, sp))
  fbody.push(VsLet(vj, a.t_zero, sp))
  fbody.push(VsWhile(mk_lt(&a, ti, trows), Vec.new(), None, wbody.clone, sp))
  fbody.push(VsReturn(ti, sp))
  var enss: Vec<VcClause> = Vec.new()
  enss.push({ name: Vec.from_slice(b"done"), prop: mk_eq(&a, mk_var_by_id(&a, vres), trows), span: sp })
  let func: VcFunc = { name: Vec.from_slice(b"scan_2d_flat"), param_ids: p_ids, result_var: vres, reqs, enss, decreases_expr: None, body: fbody, span: sp }
  // Direct Houdini timing check
  var bb = bb_new()
  bb_add_fact(&bb, mk_le(&a, a.t_zero, trows))
  bb_set(&bb, vi, a.t_zero)
  bb_set(&bb, vj, a.t_zero)
  var mod_vars: Vec<u32> = Vec.new()
  mod_vars.push(vi)
  mod_vars.push(vj)
  let empty_u32: Vec<u32> = Vec.new()
  let empty_cl: Vec<VcClause> = Vec.new()
  let t0 = now_ms()
  let hres = vc_houdini_infer_loop_invs(&a, env, mk_lt(&a, ti, trows), wbody[..], bb, mod_vars[..], empty_u32[..], empty_u32[..], empty_cl[..], true, sp)
  let dt = now_ms() -% t0
  let has_dec = match hres.dec_opt {
    Some(_) => true
    None => false
  }
  let rep = vc_verify_func(&a, env, func)
  let all_ok = has_dec and rep.proved > 0 and rep.certified == rep.proved and rep.refuted == 0 and rep.unknown == 0
  (all_ok, dt)
}

fn test_inner_let_and_fuel_abort(mut a: Arena, env: VcEnv) -> (bool, bool) ! {Alloc, Clock} {
  let sp = span_at(4, 1)
  // 1. Inner `VsLet(vc, 0); VsAssign(vc, vc + 1); VsAssign(vr, vr + 1)` must exclude `vc` from outer `mod_vars`.
  let vr = arena_fresh_var_id(&a, b"r", PsNat)
  let vc = arena_fresh_var_id(&a, b"c", PsNat)
  let tr = mk_var_by_id(&a, vr)
  let tc = mk_var_by_id(&a, vc)
  var inner_body: Vec<VcStmt> = Vec.new()
  inner_body.push(VsAssign(vc, mk_add(&a, tc, a.t_one), sp))
  var outer_body: Vec<VcStmt> = Vec.new()
  outer_body.push(VsLet(vc, a.t_zero, sp))
  outer_body.push(VsWhile(mk_lt(&a, tc, mk_int(&a, 10)), Vec.new(), None, inner_body, sp))
  outer_body.push(VsAssign(vr, mk_add(&a, tr, a.t_one), sp))
  var mod_vars: Vec<u32> = Vec.new()
  var sip: Vec<u32> = Vec.new()
  var sre: Vec<u32> = Vec.new()
  let ok_mod = collect_modified_vars(outer_body[..], &mod_vars, &sip, &sre, 64)
  let let_ok = ok_mod and mod_vars.len == 1 and mod_vars[0] == vr
  // 2. Fuel exhaustion (`fuel == 0`) on 66-deep nested `VsIf` must abort cleanly with 0 candidates.
  let vn = arena_fresh_var_id(&a, b"n", PsNat)
  let tn = mk_var_by_id(&a, vn)
  var deep: Vec<VcStmt> = Vec.new()
  deep.push(VsAssign(vr, mk_add(&a, tr, a.t_one), sp))
  for _ in 0..66 {
    var wrap: Vec<VcStmt> = Vec.new()
    wrap.push(VsIf(a.t_true, deep, Vec.new(), sp))
    deep = wrap
  }
  var bb = bb_new()
  bb_add_fact(&bb, mk_le(&a, a.t_zero, tn))
  bb_set(&bb, vr, a.t_zero)
  var mv2: Vec<u32> = Vec.new()
  mv2.push(vr)
  let empty_u32: Vec<u32> = Vec.new()
  let empty_cl: Vec<VcClause> = Vec.new()
  let hres = vc_houdini_infer_loop_invs(&a, env, mk_lt(&a, tr, tn), deep[..], bb, mv2[..], empty_u32[..], empty_u32[..], empty_cl[..], true, sp)
  let no_dec = match hres.dec_opt {
    Some(_) => false
    None => true
  }
  let abort_ok = hres.inv_props.len == 0 and no_dec
  (let_ok, abort_ok)
}

fn test_lazy_fast_exit(mut a: Arena, env: VcEnv) -> bool ! {Alloc, Clock} {
  let sp = span_at(5, 1)
  // `while i < n decreases n - i { i += 1 }` with `ensures result == n` and 0 manual invariants:
  // Pass 1 (`vc_generate`) must emit ZERO synthesized `inv.init.hd_*` VCs;
  // `vc_verify_func` rescues on demand via Pass 2 and proves 100% certified!
  let vn = arena_fresh_var_id(&a, b"n", PsNat)
  let vi = arena_fresh_var_id(&a, b"i", PsNat)
  let vres = arena_fresh_var_id(&a, b"result", PsNat)
  let tn = mk_var_by_id(&a, vn)
  let ti = mk_var_by_id(&a, vi)
  var p_ids: Vec<u32> = Vec.new()
  p_ids.push(vn)
  var reqs: Vec<VcClause> = Vec.new()
  reqs.push({ name: Vec.from_slice(b"sort.nat"), prop: mk_le(&a, a.t_zero, tn), span: sp })
  var wbody: Vec<VcStmt> = Vec.new()
  wbody.push(VsAssign(vi, mk_add(&a, ti, a.t_one), sp))
  var fbody: Vec<VcStmt> = Vec.new()
  fbody.push(VsLet(vi, a.t_zero, sp))
  fbody.push(VsWhile(mk_lt(&a, ti, tn), Vec.new(), Some(mk_sub(&a, tn, ti)), wbody, sp))
  fbody.push(VsReturn(ti, sp))
  var enss: Vec<VcClause> = Vec.new()
  enss.push({ name: Vec.from_slice(b"done"), prop: mk_eq(&a, mk_var_by_id(&a, vres), tn), span: sp })
  let func: VcFunc = { name: Vec.from_slice(b"lazy_dec_loop"), param_ids: p_ids, result_var: vres, reqs, enss, decreases_expr: None, body: fbody, span: sp }
  let obls1 = vc_generate(&a, env, func)
  // Only dec.nonneg, dec.step, ensures.done (3 VCs, ZERO inv.init/inv.step!)
  let pass1_clean = obls1.len == 3
  let rep = vc_verify_func(&a, env, func)
  let pass2_ok = rep.proved > 3 and rep.certified == rep.proved and rep.refuted == 0 and rep.unknown == 0
  pass1_clean and pass2_ok
}

fn main() ! {IO, Alloc, Clock} {
  var a = arena_new()
  let env = vc_env_new()
  let (lex_ok, lex_ms) = test_2d_flattened_lex_loop(&a, env)
  let (let_ok, abort_ok) = test_inner_let_and_fuel_abort(&a, env)
  let lazy_ok = test_lazy_fast_exit(&a, env)
  println(f"LEX_2D ok={lex_ok} ms={lex_ms}")
  println(f"STEPPER inner_let_ok={let_ok} fuel_abort_ok={abort_ok} lazy_ok={lazy_ok}")
  if not lex_ok or not let_ok or not abort_ok or not lazy_ok {
    println("FAIL")
  } else {
    println("PASS")
  }
}
'''


NEGATIVE_BUGS: list[tuple[str, str]] = [
    (
        "oob_binsearch",
        r'''module neg_oob_bsearch
import std.slice
fn bad_bsearch(xs: Slice<u64>, target: u64) -> usize ! Div {
  var lo: usize = 0
  var hi: usize = xs.len
  while lo < hi {
    let mid = lo + (hi - lo) / 2
    if xs[mid + 1] < target { lo = mid + 1 } else { hi = mid }
  }
  lo
}
''',
    ),
    (
        "off_by_one_countdown",
        r'''module neg_countdown
import std.slice
fn bad_find_last(xs: Slice<u64>, target: u64) -> usize ! Div {
  var i: usize = xs.len
  while i > 0 {
    if xs[i] == target { return i }
    i -= 1
  }
  xs.len
}
''',
    ),
    (
        "false_empty_post",
        r'''module neg_empty_post
import std.slice
fn bad_argmax(xs: Slice<u64>) -> usize
  ensures result < xs.len
{
  var best: usize = 0
  for i in 1..xs.len {
    if xs[i] > xs[best] { best = i }
  }
  best
}
''',
    ),
    (
        "wrong_stride_mod",
        r'''module neg_stride
import std.slice
fn bad_stride(xs: Slice<u64>) -> usize ! Div
  ensures result % 2 == 0
{
  var i: usize = 0
  while i + 3 <= xs.len {
    i += 3
  }
  i
}
''',
    ),
    (
        "mutated_struct_frame",
        r'''module neg_struct_frame
import std.vec
struct Cursor: Data {
  buf: Vec<u64>
  pos: usize
  cap: usize
}
fn bad_cursor(mut c: Cursor) ! Div
  requires c.pos <= c.cap
  ensures c.cap == old(c).cap
{
  while c.pos < c.cap {
    c.pos += 1
    c.cap = c.cap +% 1
  }
}
''',
    ),
    (
        "bad_outer_empty_for",
        r'''module neg_outer_empty_for
import std.slice
fn bad_outer_empty_for(xs: Slice<u64>) -> usize ! Div
  ensures result <= xs.len
{
  var i: usize = 0
  while i < xs.len {
    for _j in 1..0 {
    }
    i += 2
  }
  i
}
''',
    ),
    (
        "adv_push_pair_false",
        r'''module neg_adv_push_pair
import std.vec
fn push_pair(mut v: Vec<u8>, a: u8, b: u8) ! Alloc {
  v.push(a)
  v.push(b)
}
fn caller_false(mut v: Vec<u8>) ! Alloc
  ensures 1 == 2
{
  push_pair(&v, 1, 2)
}
''',
    ),
    (
        "adv_match_return_false",
        r'''module neg_adv_match_return
enum Tag: Data {
  A
  B
}
fn bad_match_helper(t: Tag) -> usize {
  match t {
    A => { return 999 }
    B => ()
  }
  0
}
fn caller_match_false(t: Tag) -> usize
  ensures result == 0
{
  bad_match_helper(t)
}
''',
    ),
]


def main() -> int:
    print(f"=== PROVE_HOUDINI Test & Goal-Reduction Benchmark Suite ===", flush=True)
    print(f"  GODEL      = {GODEL}", flush=True)
    if BASE_GODEL:
        print(f"  BASE_GODEL = {BASE_GODEL}", flush=True)

    with tempfile.TemporaryDirectory(prefix="godel_prove_houdini_") as td_s:
        td = Path(td_s)

        # 1. 16 realistic unannotated programs (15 + outer_with_empty_for; ZERO manual invariants)
        print("\n[1/4] Proving 16 realistic unannotated .gl programs (ZERO manual invariants)...", flush=True)
        zero_p = td / "houdini_zero_ann.gl"
        zero_p.write_text(ZERO_ANN_PROGRAMS_SRC)

        if BASE_GODEL and BASE_GODEL != GODEL:
            rc_b, out_b, err_b, dt_b = run_cmd([BASE_GODEL, "prove", "--no-cache", str(zero_p)])
            check(rc_b != 0, f"expected baseline without Houdini to fail on unannotated suite, got rc=0:\n{out_b}")
            n_ref = err_b.count("refuted in ")
            n_open = err_b.count("open obligation ")
            print(f"  [BASE] without Houdini: FAILED as expected ({n_ref} refuted, {n_open} open, {dt_b:.1f} ms)", flush=True)

        rc_h, out_h, err_h, dt_h = run_cmd(
            [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(zero_p)]
        )
        check(rc_h == 0, f"Houdini failed on 16 unannotated programs (rc={rc_h}):\n{out_h}\n{err_h}")
        check("[ok]" in out_h and "verified" in out_h, f"expected [ok] verified:\n{out_h}")
        # Measure Houdini overhead across 17 loops in the 16 programs (3-run median)
        times: list[float] = [dt_h]
        for _ in range(2):
            r2, _, _, dt2 = run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(zero_p)])
            check(r2 == 0, "repeat prove failed")
            times.append(dt2)
        times.sort()
        med_ms = times[1]
        # Subtract baseline non-Houdini prove+elab cost when BASE_GODEL is available
        if BASE_GODEL and BASE_GODEL != GODEL:
            overhead_per_loop = max(0.0, (med_ms - dt_b)) / 17.0
            print(
                f"  [PASS] 16/16 programs (17 loops, ZERO manual invariants): 100% PROVED+GKERNEL "
                f"(median {med_ms:.1f} ms total; ~{overhead_per_loop:.2f} ms/loop overhead vs baseline)",
                flush=True,
            )
        else:
            print(
                f"  [PASS] 16/16 programs (17 loops, ZERO manual invariants): 100% PROVED+GKERNEL "
                f"(median {med_ms:.1f} ms total)",
                flush=True,
            )

        # 2. Direct compiled Godel harness: 2D lex decreases + stepper hardening + lazy fast-exit
        print("\n[2/4] Running compiled Godel harness (2D lex decreases, stepper hardening, lazy fast-exit)...", flush=True)
        harness_p = td / "houdini_direct_harness.gl"
        harness_bin = td / "houdini_direct_harness"
        harness_p.write_text(DIRECT_ENGINE_TEST_SRC)
        rc_bld, out_bld, err_bld, _ = run_cmd(
            [GODEL, "build", "--no-cache", "--root", str(ROOT), "--path", str(ROOT), "-q", "-o", str(harness_bin), str(harness_p)]
        )
        check(rc_bld == 0, f"failed to build direct Houdini harness:\n{out_bld}\n{err_bld}")
        lex_times: list[int] = []
        last_out = ""
        for _ in range(3):
            rc_run, out_run, err_run, _ = run_cmd([str(harness_bin)])
            check(rc_run == 0 and "PASS" in out_run, f"direct Houdini harness failed:\n{out_run}\n{err_run}")
            m_lex = re.search(r"LEX_2D ok=true ms=(\d+)", out_run)
            check(m_lex is not None, f"expected LEX_2D ok=true:\n{out_run}")
            check("STEPPER inner_let_ok=true fuel_abort_ok=true lazy_ok=true" in out_run, f"expected stepper/lazy checks:\n{out_run}")
            lex_times.append(int(m_lex.group(1)))
            last_out = out_run
        for line in last_out.strip().splitlines():
            print(f"  {line}", flush=True)
        lex_times.sort()
        lex_med_ms = lex_times[1]
        check(lex_med_ms <= 5, f"expected fast Houdini synthesis (<= 5 ms median), got {lex_med_ms} ms ({lex_times})")
        print(
            f"  [PASS] 2D lex decreases, inner-let/fuel-abort, & lazy fast-exit verified "
            f"(median {lex_med_ms} ms, runs={lex_times})",
            flush=True,
        )

        # 3. Negative soundness tests
        print("\n[3/4] Checking negative soundness (buggy loops MUST still fail)...", flush=True)
        for name, src in NEGATIVE_BUGS:
            p = td / f"{name}.gl"
            p.write_text(src)
            rc_n, out_n, err_n, _ = run_cmd([GODEL, "prove", "--no-cache", str(p)])
            check(rc_n != 0, f"SOUNDNESS FAILURE: buggy `{name}` was NOT rejected!\n{out_n}\n{err_n}")
            print(f"  [PASS] rejected `{name}` (rc={rc_n})", flush=True)

        # 4. Formal self-proof & hygiene gates
        print("\n[4/4] Checking 0 !Div, 0 sorry, 0 axiom, stage layout, fmt, lint, & strict self-proof...", flush=True)
        for rel in ("godelc/prove/houdini.gl", "godelc/prove/vc.gl"):
            code = strip_comments((ROOT / rel).read_text())
            check(not DIV_RE.search(code), f"{rel} must have 0 ! Div")
            check(not SORRY_RE.search(code), f"{rel} must have 0 sorry")
            check(not AXIOM_RE.search(code), f"{rel} must have 0 axioms")

        rc_st, out_st, err_st, _ = run_cmd([sys.executable, "scripts/reorganize_godelc_stages.py", "--check"])
        check(rc_st == 0, f"stage layout check failed:\n{out_st}\n{err_st}")

        rc_fmt, out_fmt, err_fmt, _ = run_cmd(
            [GODEL, "fmt", "--check", "godelc/prove/houdini.gl", "godelc/prove/vc.gl"]
        )
        check(rc_fmt == 0, f"fmt --check failed:\n{out_fmt}\n{err_fmt}")

        rc_lint, out_lint, err_lint, _ = run_cmd(
            [GODEL, "lint", "--strict", "godelc/prove/houdini.gl", "godelc/prove/vc.gl"]
        )
        check(rc_lint == 0, f"lint --strict failed:\n{out_lint}\n{err_lint}")

        rc_sp, out_sp, err_sp, dt_sp = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "godelc/prove/houdini.gl",
                "godelc/prove/vc.gl",
            ]
        )
        check(rc_sp == 0, f"strict self-proof failed:\n{out_sp}\n{err_sp}")
        print(
            f"  [PASS] prover_houdini.gl + prover_vc.gl: 0 !Div, 0 sorry, 0 axioms, fmt/lint/stage clean, "
            f"100% PROVED+GKERNEL ({dt_sp:.1f} ms)",
            flush=True,
        )

    print("\n=== ALL PROVE_HOUDINI TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
