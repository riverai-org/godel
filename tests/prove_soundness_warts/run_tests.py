#!/usr/bin/env python3
"""End-to-end positive & negative regression suite for W14-C prover soundness warts:
  1. Wart #347: `struct invariant` lowering (entry assume, callee return assume,
     literal construction check, struct update check, `mut` param exit check,
     dirty mutated-struct call/return check, disjunction invariants, history invariants).
  2. Signed `MIN_INT / -1` and `MIN_INT % -1` (`div.overflow`) across `i8`, `i32`, `i64`, `/=`, `%=`.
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


def expect_prove_ok(
    godel: str, tdir: Path, name: str, src: str, failures: list[str]
) -> None:
    p_file = tdir / f"{name}.gl"
    p_file.write_text(src, encoding="utf-8")
    p = run_cmd([godel, "prove", "--no-cache", str(p_file)])
    out = p.stdout + p.stderr
    if p.returncode != 0 or "[ok]" not in out:
        failures.append(f"{name}: expected prove [ok], got rc={p.returncode}:\n{out}")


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
    with tempfile.TemporaryDirectory(prefix="prove-soundness-warts-") as td:
        tdir = Path(td)

        # 1. Positive struct invariant tests
        expect_prove_ok(
            godel,
            tdir,
            "good_struct_inv",
            """module good_struct_inv

pub struct Pos {
  x: i64
  invariant pos: x > 0
}

pub struct PortRange {
  lo: u16
  hi: u16
  invariant ordered: lo <= hi
}

pub struct SignedPair {
  a: i64
  b: i64
  invariant sign_ok: a >= 0 and b >= 0 or a <= 0 and b <= 0
}

pub struct MonoCur {
  pos: usize
  invariant grows: pos >= old(pos)
}

pub fn make_pos(x: i64) -> Pos
  requires x > 0
{ { x } }

pub fn div_by_pos(p: Pos) -> i64 {
  100i64 / p.x
}

pub fn div_by_callee_pos() -> i64 {
  let p = make_pos(7)
  100i64 / p.x
}

pub fn inc_pos_upd(p: Pos) -> Pos
  requires p.x < 1000
{ { ...p, x: p.x + 1 } }

pub fn inc_pos_mut(mut p: Pos)
  requires p.x < 1000
{
  p.x = p.x + 1
}

pub fn shift_range_atomic(mut r: PortRange, d: u16)
  requires (r.hi as u32) + (d as u32) <= 65535
{
  r.lo = r.lo + d
  r.hi = r.hi + d
}

pub fn make_signed_pair(a: i64, b: i64) -> SignedPair
  requires a >= 0 and b >= 0
{ { a, b } }

pub fn neg_signed_pair(p: SignedPair) -> SignedPair
  requires p.a > i64.min and p.b > i64.min
{ { a: 0 - p.a, b: 0 - p.b } }

pub fn advance_cur(mut c: MonoCur)
  requires c.pos < 1000
{
  c.pos = c.pos + 1
}
""",
            failures,
        )

        # 2. Negative struct invariant tests
        expect_prove_fail(
            godel,
            tdir,
            "bad_inv_lit_const",
            """module bad_inv_lit_const

pub struct Pos {
  x: i64
  invariant pos: x > 0
}

pub fn bad_lit() -> Pos = { x: 0 }
""",
            ["assert.inv.Pos.pos", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_inv_lit_sym",
            """module bad_inv_lit_sym

pub struct Pos {
  x: i64
  invariant pos: x > 0
}

pub fn bad_lit(x: i64) -> Pos = { x }
""",
            ["assert.inv.Pos.pos", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_inv_update",
            """module bad_inv_update

pub struct Pos {
  x: i64
  invariant pos: x > 0
}

pub fn bad_upd(p: Pos) -> Pos = { ...p, x: 0 }
""",
            ["assert.inv.Pos.pos"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_inv_mut_exit",
            """module bad_inv_mut_exit

pub struct Pos {
  x: i64
  invariant pos: x > 0
}

pub fn bad_mut(mut p: Pos) {
  p.x = 0
}
""",
            ["ensures.inv.p.pos"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_inv_local_mut_return",
            """module bad_inv_local_mut_return

pub struct Pos {
  x: i64
  invariant pos: x > 0
}

pub fn bad_local_ret() -> Pos {
  var p: Pos = { x: 1 }
  p.x = 0
  p
}
""",
            ["assert.inv.Pos.pos"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_inv_dirty_call",
            """module bad_inv_dirty_call

struct Cur {
  pos: usize
  invariant small: pos < 8
}

fn get(t: [u8; 8], c: Cur) -> u8 = t[c.pos]

pub fn bad_pass(t: [u8; 8], mut c: Cur) -> u8 {
  c.pos = 100
  let r = get(t, c)
  c.pos = 0
  r
}
""",
            ["assert.inv.Cur.small"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_inv_history",
            """module bad_inv_history

pub struct MonoCur {
  pos: usize
  invariant grows: pos >= old(pos)
}

pub fn bad_dec(mut c: MonoCur)
  requires c.pos > 0
{
  c.pos = c.pos - 1
}
""",
            ["ensures.inv.c.grows"],
            failures,
        )

        # 3. Positive signed MIN_INT / -1 tests
        expect_prove_ok(
            godel,
            tdir,
            "good_sdiv",
            """module good_sdiv

pub fn safe_i64_div(a: i64, b: i64) -> i64
  requires b != 0
  requires not (a == i64.min and b == -1)
{ a / b }

pub fn safe_i64_mod(a: i64, b: i64) -> i64
  requires b != 0
  requires not (a == i64.min and b == -1)
{ a % b }

pub fn safe_i32_div(a: i32, b: i32) -> i32
  requires b != 0 and a > i32.min
{ a / b }

pub fn safe_i8_div(a: i8, b: i8) -> i8
  requires b != 0 and b != -1
{ a / b }

pub fn safe_const_div(a: i64) -> i64 = a / 10

pub fn safe_u64_div(a: u64, b: u64) -> u64
  requires b != 0
{ a / b }
""",
            failures,
        )

        # 4. Negative signed MIN_INT / -1 tests
        expect_prove_fail(
            godel,
            tdir,
            "bad_sdiv_i64",
            """module bad_sdiv_i64

pub fn bad_div(a: i64, b: i64) -> i64
  requires b != 0
{ a / b }
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_smod_i64",
            """module bad_smod_i64

pub fn bad_mod(a: i64, b: i64) -> i64
  requires b != 0
{ a % b }
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_sdiv_i32",
            """module bad_sdiv_i32

pub fn bad_div32(a: i32, b: i32) -> i32
  requires b != 0
{ a / b }
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_sdiv_i8",
            """module bad_sdiv_i8

pub fn bad_div8(a: i8, b: i8) -> i8
  requires b != 0
{ a / b }
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_sdiv_assign",
            """module bad_sdiv_assign

pub fn bad_div_assign(a0: i64, b: i64) -> i64
  requires b != 0
{
  var a = a0
  a /= b
  a
}
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        # 5. Adversarial P0 reproducers from Rev-W14C
        expect_prove_fail(
            godel,
            tdir,
            "prove_false_via_method",
            """module prove_false_via_method

pub struct Cur {
  pos: usize
  invariant small: pos < 8
}

impl Cur {
  pub fn read(self) -> usize = self.pos
  pub fn read_arg(self, k: usize) -> usize = self.pos +% k
}

pub fn exploit_zero_arg_method(mut c: Cur) -> usize {
  c.pos = 100
  let r = c.read
  c.pos = 0
  r
}

pub fn exploit_arg_method(mut c: Cur) -> usize {
  c.pos = 100
  let r = c.read_arg(1)
  c.pos = 0
  r
}
""",
            ["assert.inv.Cur.small", "exploit_zero_arg_method", "exploit_arg_method"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "method_no_false_inject",
            """module method_no_false_inject

pub struct Cur {
  pos: usize
  invariant small: pos < 8
}

impl Cur {
  pub fn read(self) -> usize = self.pos
}

pub fn no_false_inject(c: Cur) -> u64 {
  let _ = c.read
  1u64 / 0u64
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_ret_via_let",
            """module bad_ret_via_let

pub struct Pos {
  x: i64
  invariant pos: x > 0
}

pub fn bad_ret_via_let() -> Pos {
  var p: Pos = { x: 1 }
  p.x = 0
  let p2 = p
  p2
}
""",
            ["inv."],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_eta_record_bypass",
            """module bad_eta_record_bypass

pub struct Cur {
  pos: usize
  invariant small: pos < 8
}

pub fn bad_eta(mut c: Cur) -> Cur {
  c.pos = 100
  let bad: Cur = { pos: c.pos }
  c.pos = 0
  bad
}
""",
            ["assert.inv.Cur.small"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_nested_box_mut",
            """module bad_nested_box_mut

pub struct Cur {
  pos: usize
  invariant small: pos < 8
}

pub struct BoxCur {
  c: Cur
}

fn get(t: [u8; 8], c: Cur) -> u8 = t[c.pos]

pub fn bad_nested(t: [u8; 8], mut b: BoxCur) -> u8 {
  b.c.pos = 100
  let r = get(t, b.c)
  b.c.pos = 0
  r
}
""",
            ["assert.inv.Cur.small"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "prove_false_vec_filled_i8",
            """module prove_false_vec_filled_i8

pub fn exploit_vec_filled() -> u64 ! Alloc {
  let v: Vec<i8> = Vec.filled(1, -1i8)
  let _ = v[0]
  1u64 / 0u64
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "prove_false_vec_push_i8",
            """module prove_false_vec_push_i8

pub fn exploit_vec_push() -> u64 ! Alloc {
  var v: Vec<i8> = Vec.new()
  v.push(-1i8)
  let _ = v[0]
  1u64 / 0u64
}
""",
            ["div.nonzero"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_const_i64_min",
            """module bad_const_i64_min

pub fn bad_const_i64_min() -> i64 = i64.min / -1
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_const_i32_min",
            """module bad_const_i32_min

pub fn bad_const_i32_min() -> i32 = i32.min / -1i32
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bad_compound_i64",
            """module bad_compound_i64

pub fn bad_expr_div(a: i64, b: i64) -> i64
  requires a > i64.min and b < i64.max and b != -1
{ (a - 1) / (b + 1) }

pub fn bad_min_neg_div(a: i64) -> i64
  requires a != 0 and a > i64.min
{ i64.min / (0 - a) }
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "exploit_var_min_div_assign",
            """module exploit_var_min_div_assign

pub fn exploit_var_min_div_assign() -> i64 {
  var a = i64.min
  a /= -1
  a
}
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        # 6. Final P0 signed div/mod unannotated let/var & contextual width reproducers
        expect_prove_fail(
            godel,
            tdir,
            "bug_let_expr_div",
            """module bug_let_expr_div

pub fn bug_let_expr_div(a: i64, b: i64) -> i64
  requires a > i64.min and b < i64.max and b != -1
{
  let x = a - 1
  let y = b + 1
  x / y
}
""",
            ["assert.div.overflow"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_let_neg_lit_i8",
            """module bug_let_neg_lit_i8

pub fn bug_let_neg_lit_i8() -> i8 {
  let x = -128i8
  let y = -1i8
  x / y
}
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_var_neg_init_div_assign",
            """module bug_var_neg_init_div_assign

pub fn bug_var_neg_init_div_assign() -> i32 {
  var a = -2147483648i32
  a /= -1i32
  a
}
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_untyped_lit_div_ret",
            """module bug_untyped_lit_div_ret

pub fn bug_untyped_lit_div_ret() -> i8 = -128 / -1
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

        expect_prove_fail(
            godel,
            tdir,
            "bug_untyped_lit_div_let",
            """module bug_untyped_lit_div_let

pub fn bug_untyped_lit_div_let() -> i8 {
  let r: i8 = -128 / -1
  r
}
""",
            ["assert.div.overflow", "refuted"],
            failures,
        )

    if failures:
        for f in failures:
            print(f"FAIL: {f}", file=sys.stderr)
        return 1
    print("[ok] prove_soundness_warts: 30/30 positive & negative soundness tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
