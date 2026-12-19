#!/usr/bin/env python3
"""End-to-end regression suite for W14-A frontend/parser wart fixes:
  1. Wart #266: `@[derive(...)]` rejected with trailing `deriving(...)` help.
  2. Wart #133: `<T: CustomTrait>` (and module-qualified `<T: mod.CustomTrait>`)
     compiles, runs, and passes `godel prove` without a hardcoded trait whitelist.
  3. Universe, kind, and const-generic binders (`<T: Type>`, `<T: Data>`,
     `<P: Prop>`, `<e: Row>`, `<N: usize>`) remain valid.
  4. Warts #277/#301/#325/#326/#241: `@[assumption]`, `@[partial]`,
     user-written `@[__inherent_impl]`, and invalid `@[max_levels]` fail closed,
     while valid `@[max_levels(N)]`, inherent `impl`, and `graph` attrs pass.
  5. Wart #4: UTF-8 BOM (`0xEF 0xBB 0xBF`) source files with `module` / `graph`
     parse, check, run, and format cleanly.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GODEL = ROOT / "bin" / "godel"


def run_cmd(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def expect_check_err(godel: Path, td: Path, cache_dir: Path, name: str, src: str, needles: list[str]) -> None:
    p = td / f"{name}.gl"
    p.write_text(src, encoding="utf-8")
    r = run_cmd([str(godel), "check", "--cache-dir", str(cache_dir), str(p)], cwd=ROOT)
    combined = r.stdout + "\n" + r.stderr
    if r.returncode == 0:
        fail(f"{name}: expected check failure, got rc=0\n{combined}")
    for needle in needles:
        if needle not in combined:
            fail(f"{name}: expected {needle!r} in diagnostic:\n{combined}")
    print(f"  [ok] {name}")


def expect_check_ok(godel: Path, td: Path, cache_dir: Path, name: str, src: str | bytes) -> Path:
    p = td / f"{name}.gl"
    if isinstance(src, bytes):
        p.write_bytes(src)
    else:
        p.write_text(src, encoding="utf-8")
    r = run_cmd([str(godel), "check", "--cache-dir", str(cache_dir), str(p)], cwd=ROOT)
    if r.returncode != 0:
        fail(f"{name}: expected check ok, got rc={r.returncode}\n{r.stdout}\n{r.stderr}")
    return p


def expect_run_and_prove(
    godel: Path,
    td: Path,
    cache_dir: Path,
    name: str,
    src: str | bytes,
    expected_stdout: str,
    also_prove: bool = True,
) -> Path:
    p = expect_check_ok(godel, td, cache_dir, name, src)
    bin_path = td / f"{name}.bin"
    rb = run_cmd(
        [str(godel), "build", "--cache-dir", str(cache_dir), "-o", str(bin_path), str(p)],
        cwd=ROOT,
    )
    if rb.returncode != 0:
        fail(f"{name}: build failed rc={rb.returncode}\n{rb.stdout}\n{rb.stderr}")
    rr = run_cmd([str(bin_path)], cwd=td)
    if rr.returncode != 0 or rr.stdout.strip() != expected_stdout:
        fail(
            f"{name}: run mismatch rc={rr.returncode} stdout={rr.stdout!r} "
            f"(expected {expected_stdout!r}) stderr={rr.stderr!r}"
        )
    if also_prove:
        rp = run_cmd(
            [str(godel), "prove", "--cache-dir", str(cache_dir), str(p)],
            cwd=ROOT,
        )
        if rp.returncode != 0:
            fail(f"{name}: prove failed rc={rp.returncode}\n{rp.stdout}\n{rp.stderr}")
    print(f"  [ok] {name}")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", type=Path, default=DEFAULT_GODEL)
    args = ap.parse_args()
    godel = args.godel.resolve()
    if not godel.exists():
        fail(f"godel binary not found: {godel}")

    with tempfile.TemporaryDirectory(prefix="godel-parser-warts-") as tmp:
        td = Path(tmp)
        cache_dir = td / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        print("1. Wart #266: @[derive(...)] rejected with deriving(...) help")
        expect_check_err(
            godel,
            td,
            cache_dir,
            "derive_struct",
            """module derive_struct

@[derive(Eq, Clone)]
struct Point {
  x: u64
  y: u64
}

fn main() {}
""",
            ["@[derive(...)]", "deriving(Eq, Clone)", "after the closing '}'"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "derive_enum",
            """module derive_enum

@[derive(Show)]
enum Color {
  Red
  Blue
}

fn main() {}
""",
            ["@[derive(...)]", "deriving(Show)"],
        )

        print("2. Wart #133: <T: CustomTrait>, <T: Into<u64>>, <T: Into<u64> + Copy>, where T: Into<u64>")
        expect_run_and_prove(
            godel,
            td,
            cache_dir,
            "custom_trait_bound",
            """module custom_trait_bound
import std.io.{IO, print_u64}

trait Metric<T> {
  fn score(self: T) -> u64
}

trait Bonus<T> {
  fn extra(self: T) -> u64
}

trait Into<Src, Dst> {
  fn into -> Src -> Dst
}

struct Item {
  w: u64
} deriving(Copy, Eq)

impl Metric for Item {
  fn score(x) = x.w
}

impl Bonus for Item {
  fn extra(x) = 10
}

impl Into<Item, u64> {
  fn into(x) = x.w
}

fn total<T: Metric>(x: T) -> u64
  ensures eq: result == x.score()
= x.score()

fn total_with_bonus<T: Metric + Bonus>(x: T) -> u64
  requires safe: x.score() <= 1000 and x.extra() <= 1000
  ensures exact: result == x.score() + x.extra()
= x.score() + x.extra()

fn conv_single<T: Into<u64>>(x: T) -> u64 = x.into()

fn conv_plus<T: Into<u64> + Copy>(x: T) -> u64 = x.into()

fn conv_where<T>(x: T) -> u64 where T: Into<u64> = x.into()

fn main() ! IO {
  let it = Item { w: 32 }
  let a = total(it)
  let b = total_with_bonus(it)
  let c = conv_single(it)
  let d = conv_plus(it)
  let e = conv_where(it)
  print_u64(a + b + c + d + e)
}
""",
            "170",
            also_prove=True,
        )
        # Verify `godel fmt` + `godel check` round-trip on parameterized trait bounds.
        p_fmt = td / "custom_trait_bound.gl"
        rf_ct = run_cmd([str(godel), "fmt", "-w", str(p_fmt)], cwd=ROOT)
        if rf_ct.returncode != 0:
            fail(f"custom_trait_bound: godel fmt -w failed rc={rf_ct.returncode}\n{rf_ct.stdout}\n{rf_ct.stderr}")
        rc_ct = run_cmd([str(godel), "check", "--cache-dir", str(cache_dir), str(p_fmt)], cwd=ROOT)
        if rc_ct.returncode != 0:
            fail(f"custom_trait_bound: godel check after fmt failed rc={rc_ct.returncode}\n{rc_ct.stdout}\n{rc_ct.stderr}")
        print("  [ok] custom_trait_bound fmt + check roundtrip")

        print("3. Universe, kind, const-generic, and lowercase implicit value binders still work")
        expect_run_and_prove(
            godel,
            td,
            cache_dir,
            "universe_const_binders",
            """module universe_const_binders
import std.io.{IO, print_u64}

fn id_type<T: Type>(own x: T) -> T = x

fn id_data<T: Data>(own x: T) -> T = x

spec fn prop_id<P: Prop>(p: P) -> Prop = p

struct MyState {
  val: u64
}

theorem my_thm<s: MyState>(): s.val == s.val = by auto

struct FixedBox<T, N: usize> {
  v: T
  len: usize
}

fn run_row<e: Row>(f: Unit -> u64 ! e) -> u64 ! e = f()

fn main() ! IO {
  let a = id_type(10u64)
  let b = id_data(20u64)
  let bx: FixedBox<u64, 4> = { v: 12u64, len: 4 }
  let c = run_row(() => bx.v)
  print_u64(a + b + c)
}
""",
            "42",
            also_prove=True,
        )

        print("4. Warts #277/#301/#325/#326/#241: KnownAttr hygiene")
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_assumption",
            """module reject_assumption

@[assumption "fairness"]
spec fn p(x: u64) -> Prop = x == x

fn main() {}
""",
            ["@[assumption]", "requires"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_partial",
            """module reject_partial

@[partial]
fn f(x: u64) -> u64 = x

fn main() {}
""",
            ["@[partial]", "! Div"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_forged_inherent_impl",
            """module reject_forged_inherent_impl

@[__inherent_impl]
fn forged() -> u64 = 1

fn main() {}
""",
            ["@[__inherent_impl]", "internal compiler attribute"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_forged_empty_inherent_impl",
            """module reject_forged_empty_inherent_impl

struct Foo {
  n: u64
}

@[__inherent_impl]
impl Foo {}

fn main() {}
""",
            ["@[__inherent_impl]", "internal compiler attribute"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_derive_on_inherent_impl",
            """module reject_derive_on_inherent_impl

struct Foo {
  n: u64
}

@[derive(Eq)]
impl Foo {
  fn get(self) -> u64 = self.n
}

fn main() {}
""",
            ["@[derive(...)]", "deriving(Eq)"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_max_levels_empty",
            """module reject_max_levels_empty

@[rtl_comb]
@[max_levels]
fn alu(x: u8) -> u8 = x

fn main() {}
""",
            ["@[max_levels(N)]", "N >= 1"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_max_levels_zero",
            """module reject_max_levels_zero

@[rtl_comb]
@[max_levels(0)]
fn alu(x: u8) -> u8 = x

fn main() {}
""",
            ["@[max_levels(N)]", "N >= 1"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_max_levels_non_int",
            """module reject_max_levels_non_int

@[rtl_comb]
@[max_levels(fast)]
fn alu(x: u8) -> u8 = x

fn main() {}
""",
            ["@[max_levels(N)]", "N >= 1"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_max_levels_unparens",
            """module reject_max_levels_unparens

@[rtl_comb]
@[max_levels 16]
fn alu(x: u8) -> u8 = x

fn main() {}
""",
            ["@[max_levels(N)]", "N >= 1"],
        )
        expect_check_err(
            godel,
            td,
            cache_dir,
            "reject_max_levels_overflow_u32",
            """module reject_max_levels_overflow_u32

@[rtl_comb]
@[max_levels(4294967296)]
fn alu(x: u8) -> u8 = x

fn main() {}
""",
            ["@[max_levels(N)]", "N >= 1"],
        )
        expect_run_and_prove(
            godel,
            td,
            cache_dir,
            "valid_inherent_and_max_levels",
            """module valid_inherent_and_max_levels
import std.io.{IO, print_u64}

struct Counter {
  n: u64
}

impl Counter {
  fn get(self) -> u64 = self.n
}

@[rtl_comb]
@[max_levels(16)]
fn comb_inc(x: u8) -> u8 = x +% 1u8

fn main() ! IO {
  let c = Counter { n: 41 }
  let r = c.get() + (comb_inc(0u8) as u64)
  print_u64(r)
}
""",
            "42",
            also_prove=True,
        )

        print("5. Wart #4: UTF-8 BOM source file with module and graph")
        bom_src = (
            b"\xef\xbb\xbf"
            b"//! BOM module doc.\n"
            b"module bom_graph_demo\n"
            b"import std.io.{IO, print_u64}\n\n"
            b"graph BomGraph {\n"
            b"  @[unique]\n"
            b"  struct Node {\n"
            b"    val: u64\n"
            b"  }\n"
            b"}\n\n"
            b"fn main() ! {IO, Alloc} {\n"
            b"  var g = BomGraph.new()\n"
            b"  let a = g.add(Node { val: 42 })\n"
            b"  let b = g.add(Node { val: 42 })\n"
            b"  if a == b {\n"
            b"    print_u64(g[a].val)\n"
            b"  } else {\n"
            b"    print_u64(0)\n"
            b"  }\n"
            b"}\n"
        )
        bom_path = expect_run_and_prove(
            godel,
            td,
            cache_dir,
            "bom_graph_demo",
            bom_src,
            "42",
            also_prove=False,
        )
        rf = run_cmd([str(godel), "fmt", "--check", str(bom_path)], cwd=ROOT)
        # fmt strips BOM; formatting it should succeed with rc=0
        rf2 = run_cmd([str(godel), "fmt", "-w", str(bom_path)], cwd=ROOT)
        if rf2.returncode != 0:
            fail(f"bom_graph_demo: godel fmt -w failed rc={rf2.returncode}\n{rf2.stdout}\n{rf2.stderr}")
        rf3 = run_cmd([str(godel), "fmt", "--check", str(bom_path)], cwd=ROOT)
        if rf3.returncode != 0:
            fail(f"bom_graph_demo: godel fmt --check not idempotent\n{rf3.stdout}\n{rf3.stderr}")
        print("  [ok] bom_graph_demo fmt roundtrip")

        # BOM + `block mydsl` on line 1 (`block_words_v2` skips leading U+FEFF).
        bom_block_src = (
            b"\xef\xbb\xbf"
            b"block mydsl\n\n"
            b"mydsl demo {\n"
            b"  fn answer() -> u64 = 42\n"
            b"}\n\n"
            b"fn main() {}\n"
        )
        expect_check_ok(godel, td, cache_dir, "bom_block_mydsl", bom_block_src)
        print("  [ok] bom_block_mydsl")

        # BOM + line-1 error: snippet line must strip BOM and caret must align at column 1.
        bom_err_path = td / "bom_line1_err.gl"
        bom_err_path.write_bytes(b"\xef\xbb\xbf@[partial] fn bad() -> u64 = 1\n")
        re_bom = run_cmd(
            [str(godel), "check", "--cache-dir", str(cache_dir), str(bom_err_path)],
            cwd=ROOT,
        )
        comb_bom = re_bom.stdout + "\n" + re_bom.stderr
        if re_bom.returncode == 0 or "@[partial]" not in comb_bom:
            fail(f"bom_line1_err: expected @[partial] error, got rc={re_bom.returncode}\n{comb_bom}")
        if "\ufeff" in comb_bom:
            fail(f"bom_line1_err: diagnostic snippet leaked raw BOM U+FEFF:\n{comb_bom}")
        if ":1:3" not in comb_bom:
            fail(f"bom_line1_err: expected column 3 (right after '@[' on line 1 without BOM shift):\n{comb_bom}")
        print("  [ok] bom_line1_err caret alignment")

    print("ALL W14-A PARSER WARTS TESTS PASSED")


if __name__ == "__main__":
    main()
