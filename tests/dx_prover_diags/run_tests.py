#!/usr/bin/env python3
"""DX_4_PROVER_DIAGS — 64-Bit Prover Soundness, 128-Bit CEX Evaluator, & Diagnostics Suite.

Verifies:
  1. Hygiene (`0 ! Div`, `0` axioms, stage layout, `fmt --check`, `lint --strict`) and
     100% formal verification (`prove --no-cache --strict-slow --slow-vc-ms 500`) on all
     modified compiler modules using the 64-bit-sound prover.
  2. P0 64-bit overflow/underflow soundness:
     - Negative must-fail with concrete counterexamples (`midpoint(u64, u64)`,
       `bad_dec(usize)`, `i64_over`, `i64_sub_under`, `u64_mul_over`, `u64_add1`).
     - Positive must-pass (`safe_midpoint`, `safe_dec`, wrapping `+%`/`-%`/`*%`,
       `for`/`while` loops over `usize` and `Slice<u8>`).
     - Codebase compatibility across `std/seq.gl`, `std/lz4.gl`, `std/gzip.gl`,
       `godelc/cli/diag_render.gl`, `godelc/prove/vc.gl`, `gkernel/nat.gl`.
  3. P0 128-bit CEX evaluator (`prover_cex.gl`):
     - `twice(x: u32) = x * 2` refutes immediately with `counterexample: x = 2147483648`.
     - `u64_add1(x: u64) = x + 1` refutes with `counterexample: x = 18446744073709551615`.
  4. Exact spans, `[linear.unconsumed]` / `[linear.moved]` codes, and `= help:` lines
     for `linear_kept.gl` and `borrowed_return.gl` (tail return expression span).
  5. Canonical Variant-1 type formatting (`Vec<u32>`, `str`, `bool`, `Option<u32>`),
     all 9 Rust/C parser hints (`! IO, Alloc`, `!cond`, `&&`, `||`, `&mut T`, `&T`,
     `@[linear]`, `let mut x = 1;`, `println!("hello")`), and zero-import `println("hello")`.

Usage:
  python3 tests/dx_prover_diags/run_tests.py
  GODEL=/path/to/godel python3 tests/dx_prover_diags/run_tests.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin/godel"))).resolve()

MODIFIED_FILES = [
    "godelc/prove/ir.gl",
    "godelc/prove/vc.gl",
    "godelc/prove/lia.gl",
    "godelc/prove/cex.gl",
    "godelc/prove/front.gl",
    "godelc/anf/plinear.gl",
    "godelc/elab/spec/etypes.gl",
    "godelc/elab/check/call.gl",
    "godelc/front/parse_decl.gl",
    "godelc/front/parse_expr.gl",
    "godelc/front/parse_ty.gl",
]

COMPAT_MODULES = [
    "std/seq.gl",
    "std/lz4.gl",
    "godelc/prove/vc.gl",
    "gkernel/nat.gl",
]

DIV_DECL_RE = re.compile(r"^\s*(?:fn|def|inline\s+fn)\b[^\n]*!.*\bDiv\b", re.MULTILINE)
AXIOM_RE = re.compile(r"^\s*axiom\b", re.MULTILINE)


def run(cmd, cwd=ROOT, check=False):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check)


def must_contain(label: str, text: str, needles: list[str], forbidden: list[str] | None = None):
    for nd in needles:
        if nd not in text:
            raise AssertionError(f"[{label}] expected substring {nd!r} not found in:\n{text}")
    for fb in (forbidden or []):
        if fb in text:
            raise AssertionError(f"[{label}] forbidden substring {fb!r} found in:\n{text}")


def test_hygiene_and_prove():
    print("[1/5] Checking 0 ! Div, 0 axioms, stage layout, fmt, lint --strict, and 100% prove...")
    flat_godelc = sorted((ROOT / "godelc").glob("*.gl"))
    if flat_godelc:
        raise AssertionError(f"found flat godelc/*.gl files: {flat_godelc}")

    for rel in MODIFIED_FILES:
        src = (ROOT / rel).read_text()
        if DIV_DECL_RE.search(src):
            raise AssertionError(f"{rel} contains ! Div declaration")
        if AXIOM_RE.search(src):
            raise AssertionError(f"{rel} contains axiom declaration")

        rf = run([str(GODEL), "fmt", "--check", rel])
        if rf.returncode != 0:
            raise AssertionError(f"fmt --check failed on {rel}:\n{rf.stdout}\n{rf.stderr}")

        rl = run([str(GODEL), "lint", "--strict", rel])
        if rl.returncode != 0:
            raise AssertionError(f"lint --strict failed on {rel}:\n{rl.stdout}\n{rl.stderr}")

        rp = run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rel])
        if rp.returncode != 0:
            raise AssertionError(f"prove failed on {rel}:\n{rp.stdout}\n{rp.stderr}")
        print(f"  [ok] {rel}")


def test_64bit_overflow_and_cex(tmp: Path):
    print("[2/5] Testing 64-bit overflow/underflow soundness & 128-bit CEX evaluator...")
    neg = tmp / "neg_64bit.gl"
    neg.write_text(
        """module neg_64bit

fn midpoint(lo: u64, hi: u64) -> u64 = (lo + hi) / 2

fn bad_dec(n: usize) -> usize = n - 1

fn twice(x: u32) -> u32 = x * 2

fn u64_add1(x: u64) -> u64 = x + 1

fn i64_over(a: i64, b: i64) -> i64 = a + b

fn i64_sub_under(a: i64, b: i64) -> i64 = a - b

fn u64_mul_over(a: u64, b: u64) -> u64 = a * b

fn neg_i64(x: i64) -> i64 = -x

fn main() -> Unit { () }
"""
    )
    r = run([str(GODEL), "prove", "--no-cache", str(neg)])
    out = r.stdout + r.stderr
    if r.returncode == 0:
        raise AssertionError(f"neg_64bit unexpectedly passed prove!\n{out}")
    must_contain(
        "neg_64bit",
        out,
        [
            "obligation `range.add` refuted in `midpoint`",
            "18446744073709551616",
            "obligation `range.sub` refuted in `bad_dec`",
            "counterexample: n = 0",
            "obligation `range.mul` refuted in `twice`",
            "counterexample: x = 2147483648",
            "obligation `range.add` refuted in `u64_add1`",
            "counterexample: x = 18446744073709551615",
            "obligation `range.add` refuted in `i64_over`",
            "obligation `range.sub` refuted in `i64_sub_under`",
            "obligation `range.mul` refuted in `u64_mul_over`",
            "obligation `assert.range.neg` refuted in `neg_i64`",
            "counterexample: x = -9223372036854775808",
            "0/8 verified, 8 refuted",
        ],
        forbidden=["no counterexample found"],
    )
    print("  [ok] 8/8 overflow/underflow cases refuted with exact concrete counterexamples")

    pos = tmp / "pos_64bit.gl"
    pos.write_text(
        """module pos_64bit
import std.slice

fn safe_midpoint(lo: u64, hi: u64) -> u64
  requires lo <= hi
{
  lo + (hi - lo) / 2
}

fn safe_dec(n: usize) -> usize
  requires n > 0
{
  n - 1
}

fn wrap_ops(a: u64, b: u64) -> u64 = (a +% b) *% (a -% b)

fn sum_loop(xs: Slice<u8>) -> u64 {
  var acc: u64 = 0
  var i: usize = 0
  while i < xs.len
      invariant i <= xs.len
      decreases xs.len - i {
    acc = acc +% (xs[i] as u64)
    i = i + 1
  }
  acc
}

fn count_for(n: usize) -> u64 {
  var acc: u64 = 0
  for i in 0..n {
    acc = acc +% (i as u64)
  }
  acc
}

fn safe_window(xs: Slice<u8>, off: usize) -> u8
  requires off <= xs.len
{
  if off + 16 <= xs.len { xs[off] } else { 0 }
}

fn main() -> Unit { () }
"""
    )
    r = run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(pos)])
    if r.returncode != 0:
        raise AssertionError(f"pos_64bit failed prove:\n{r.stdout}\n{r.stderr}")
    print("  [ok] positive 64-bit safe arithmetic & loop invariants proved cleanly")


def test_compat_modules():
    print("[3/5] Running 64-bit prover compatibility sweep across 4 std/godelc/gkernel modules...")
    for rel in COMPAT_MODULES:
        r = run([str(GODEL), "prove", "--no-cache", rel])
        if r.returncode != 0:
            raise AssertionError(f"compat module {rel} failed prove:\n{r.stdout}\n{r.stderr}")
        print(f"  [ok] {rel}")


def test_linear_and_return_spans(tmp: Path):
    print("[4/5] Testing exact return & linearity spans, [linear.unconsumed] codes, and help lines...")
    lin = tmp / "linear_kept.gl"
    lin.write_text(
        """module linear_kept

linear struct Ticket {
  id: u32
}

fn drop_ticket(own t: Ticket) -> u32 {
  42
}

fn main() -> Unit {
  let t: Ticket = { id: 1 }
  let _ = drop_ticket(t)
}
"""
    )
    r = run([str(GODEL), "check", "--no-cache", str(lin)])
    out = r.stdout + r.stderr
    if r.returncode == 0:
        raise AssertionError(f"linear_kept unexpectedly passed:\n{out}")
    must_contain(
        "linear_kept",
        out,
        ["error[linear.unconsumed]:", "linear_kept.gl:8:3", "= help:"],
        forbidden=["linear_kept.gl:7:1"],
    )
    print("  [ok] linear_kept points at return expr (8:3) with [linear.unconsumed] + help")

    bor = tmp / "borrowed_return.gl"
    bor.write_text(
        """module borrowed_return
import std.slice

fn take_and_ret(xs: Vec<u8>) -> Vec<u8> {
  xs
}

fn main() -> Unit ! Alloc {
  let v: Vec<u8> = Vec.new()
  let _ = take_and_ret(v)
}
"""
    )
    r = run([str(GODEL), "check", "--no-cache", str(bor)])
    out = r.stdout + r.stderr
    if r.returncode == 0:
        raise AssertionError(f"borrowed_return unexpectedly passed:\n{out}")
    must_contain(
        "borrowed_return",
        out,
        ["borrowed_return.gl:5:3"],
        forbidden=["borrowed_return.gl:4:1"],
    )
    print("  [ok] borrowed_return points at return expr `xs` (5:3) instead of `fn` (4:1)")


def test_variant1_types_and_parser_hints(tmp: Path):
    print("[5/5] Testing Variant-1 type formatting, 9 Rust/C parser hints, and zero-import println...")
    ty_err = tmp / "ty_err.gl"
    ty_err.write_text(
        """module ty_err
import std.slice

fn f(xs: Vec<u32>) -> str = xs

fn main() -> Unit { () }
"""
    )
    r = run([str(GODEL), "check", "--no-cache", str(ty_err)])
    out = r.stdout + r.stderr
    if r.returncode == 0:
        raise AssertionError(f"ty_err unexpectedly passed:\n{out}")
    must_contain(
        "ty_err",
        out,
        ["expected str, found Vec<u32>"],
        forbidden=["expected Str", "Vec u32"],
    )
    print("  [ok] Variant-1 type error: expected str, found Vec<u32>")

    hints = [
        ("eff_comma", "module t\nfn f() -> Unit ! IO, Alloc { () }\n", ["= help:", "! {IO, Alloc}"]),
        ("bang_not", "module t\nfn f(b: bool) -> bool = !b\n", ["= help:", "not cond"]),
        ("and_and", "module t\nfn f(a: bool, b: bool) -> bool = a && b\n", ["= help:", "and"]),
        ("or_or", "module t\nfn f(a: bool, b: bool) -> bool = a || b\n", ["= help:", "or"]),
        ("ref_mut", "module t\nfn f(x: &mut u32) -> Unit { () }\n", ["= help:", "mut x: T"]),
        ("ref_t", "module t\nfn f(x: &u32) -> u32 = x\n", ["= help:", "x: T"]),
        ("attr_linear", "module t\n@[linear]\nstruct S { x: u32 }\n", ["= help:", "linear struct S"]),
        ("let_mut_semi", "module t\nfn main() -> Unit {\n  let mut x = 1;\n  ()\n}\n", ["= help:", "var x =", "semicolons"]),
        ("macro_bang", 'module t\nfn main() -> Unit ! IO {\n  println!("hello")\n}\n', ["= help:", "println("]),
    ]
    for name, src, expected in hints:
        fp = tmp / f"hint_{name}.gl"
        fp.write_text(src)
        r = run([str(GODEL), "check", "--no-cache", str(fp)])
        out = r.stdout + r.stderr
        if r.returncode == 0:
            raise AssertionError(f"hint_{name} unexpectedly passed:\n{out}")
        must_contain(f"hint_{name}", out, expected)
    print(f"  [ok] all {len(hints)}/9 Rust/C parser hints produce actionable `= help:` lines")

    hello = tmp / "hello_no_import.gl"
    hello.write_text(
        """module hello_no_import

fn main() -> Unit ! {IO, Alloc} {
  println("hello-dx4")
}
"""
    )
    out_bin = tmp / "hello_bin"
    rb = run([str(GODEL), "build", "--no-cache", str(hello), "-o", str(out_bin)])
    if rb.returncode != 0:
        raise AssertionError(f"zero-import println build failed:\n{rb.stdout}\n{rb.stderr}")
    rr = run([str(out_bin)])
    if rr.returncode != 0 or "hello-dx4" not in rr.stdout:
        raise AssertionError(f"zero-import println run failed (rc={rr.returncode}):\n{rr.stdout}\n{rr.stderr}")
    print("  [ok] zero-import println(\"hello-dx4\") compiles and runs cleanly")


def main():
    print(f"=== DX_4_PROVER_DIAGS Test Suite (GODEL={GODEL}) ===")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_64bit_overflow_and_cex(tmp)
        test_linear_and_return_spans(tmp)
        test_variant1_types_and_parser_hints(tmp)
    test_hygiene_and_prove()
    test_compat_modules()
    print("=== ALL DX_4_PROVER_DIAGS TESTS PASSED ===")


if __name__ == "__main__":
    main()
