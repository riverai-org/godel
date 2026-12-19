#!/usr/bin/env python3
"""E2E test suite for strict canonical formatter rules F1-F7 + zero truncation.

Usage:
  python3 tests/strict_fmt/run_tests.py [--godel PATH]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_fmt(godel: str, src: str, filename: str = "sample.gl") -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory(prefix="strict_fmt_") as td:
        p = Path(td) / filename
        p.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [godel, "fmt", str(p)],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            timeout=60,
        )
        return res.returncode, res.stdout, res.stderr


def fmt_idempotent(godel: str, src: str, filename: str = "sample.gl") -> str:
    rc1, out1, err1 = run_fmt(godel, src, filename)
    if rc1 != 0:
        raise AssertionError(f"pass 1 failed (rc={rc1}) on {filename}:\n{err1}\n--- src ---\n{src}")
    rc2, out2, err2 = run_fmt(godel, out1, filename)
    if rc2 != 0:
        raise AssertionError(f"pass 2 failed (rc={rc2}) on {filename}:\n{err2}\n--- pass1 ---\n{out1}")
    if out1 != out2:
        raise AssertionError(
            f"non-idempotent on {filename}:\n--- pass1 ---\n{out1}\n--- pass2 ---\n{out2}"
        )
    with tempfile.TemporaryDirectory(prefix="strict_fmt_chk_") as td:
        p = Path(td) / filename
        p.write_text(out1, encoding="utf-8")
        chk = subprocess.run(
            [godel, "fmt", "--check", str(p)],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            timeout=60,
        )
        if chk.returncode != 0:
            raise AssertionError(f"fmt --check failed after formatting {filename}:\n{chk.stderr}")
    return out1


def expect_eq(got: str, expected: str, label: str) -> None:
    if got != expected:
        raise AssertionError(f"[{label}] mismatch:\n--- got ---\n{got}\n--- expected ---\n{expected}")


def expect_in(needle: str, haystack: str, label: str) -> None:
    if needle not in haystack:
        raise AssertionError(f"[{label}] expected substring:\n{needle!r}\nin:\n{haystack}")


def expect_not_in(needle: str, haystack: str, label: str) -> None:
    if needle in haystack:
        raise AssertionError(f"[{label}] unexpected substring:\n{needle!r}\nin:\n{haystack}")


def test_f1_mod_doc_hoisting(godel: str) -> None:
    src_after = (
        "module demo.mod\n"
        "import std.seq\n"
        "\n"
        "//! Module overview.\n"
        "//!\n"
        "//! Second paragraph.\n"
        "/// Function doc.\n"
        "pub fn f() -> u64 = 1\n"
    )
    exp_after = (
        "//! Module overview.\n"
        "//!\n"
        "//! Second paragraph.\n"
        "module demo.mod\n"
        "import std.seq\n"
        "\n"
        "/// Function doc.\n"
        "pub fn f() -> u64 = 1\n"
    )
    expect_eq(fmt_idempotent(godel, src_after), exp_after, "F1 hoist after imports")

    src_merge = (
        "//! Top summary line.\n"
        "module demo.merge\n"
        "import std.seq\n"
        "\n"
        "//!\n"
        "//! Hoisted paragraph.\n"
        "//!\n"
        "/// Item doc.\n"
        "pub fn g() -> u64 = 2\n"
    )
    exp_merge = (
        "//! Top summary line.\n"
        "//!\n"
        "//! Hoisted paragraph.\n"
        "module demo.merge\n"
        "import std.seq\n"
        "\n"
        "/// Item doc.\n"
        "pub fn g() -> u64 = 2\n"
    )
    expect_eq(fmt_idempotent(godel, src_merge), exp_merge, "F1 merge top + hoisted")

    src_copyright = (
        "// Copyright 2026\n"
        "module demo.copy\n"
        "\n"
        "//! Hoisted doc.\n"
        "pub fn h() -> u64 = 3\n"
    )
    exp_copyright = (
        "// Copyright 2026\n"
        "//! Hoisted doc.\n"
        "module demo.copy\n"
        "\n"
        "pub fn h() -> u64 = 3\n"
    )
    expect_eq(fmt_idempotent(godel, src_copyright), exp_copyright, "F1 preserve leading comment")


def test_f2_import_canonicalization(godel: str) -> None:
    src = (
        "module demo.imps\n"
        "import godelc.front.syn.{Expr, Decl}\n"
        "import local.mod\n"
        "import pkg.beta.{Z, A}\n"
        "import std.vec\n"
        "import godelc.front.syn.{Decl, Attr}\n"
        "import std.classes\n"
        "import pkg.alpha as PA\n"
        "import godelc.front.syn as Syn\n"
        "import gkernel.core\n"
        "\n"
        "pub fn f() -> u64 = 0\n"
    )
    exp = (
        "module demo.imps\n"
        "import std.classes\n"
        "import std.vec\n"
        "import pkg.alpha as PA\n"
        "import pkg.beta.{A, Z}\n"
        "import gkernel.core\n"
        "import godelc.front.syn as Syn\n"
        "import godelc.front.syn.{Attr, Decl, Expr}\n"
        "import local.mod\n"
        "\n"
        "pub fn f() -> u64 = 0\n"
    )
    expect_eq(fmt_idempotent(godel, src), exp, "F2 grouping + merging + sorting")

    src_comments = (
        "module demo.imp_comments\n"
        "import pkg.b // needed for b\n"
        "import pkg.a.{\n"
        "  // second group\n"
        "  Beta,\n"
        "  // first group\n"
        "  Alpha,\n"
        "}\n"
        "\n"
        "pub fn f() -> u64 = 0\n"
    )
    out_c = fmt_idempotent(godel, src_comments)
    expect_in("// needed for b\n", out_c, "F2 inline import comment preserved")
    expect_in("  // first group\n  Alpha,\n  // second group\n  Beta,\n", out_c, "F2 inner selective comments sorted with items")


def test_f2_manifest_preservation(godel: str) -> None:
    manifest = (
        "// Workspace build manifest.\n"
        "import std.gbuild.*\n"
        "\n"
        "package(name: \"demo\", version: \"0.1.0\")\n"
    )
    out = fmt_idempotent(godel, manifest, filename="build.gl")
    expect_in("package(name: \"demo\", version: \"0.1.0\")", out, "F2 build.gl preserved")


def test_f3_f4_parens_punning_generics_tail_return(godel: str) -> None:
    src = (
        "module demo.f34\n"
        "\n"
        "pub struct Point<T: Data, U: Type> {\n"
        "  x: T\n"
        "  y: T\n"
        "}\n"
        "\n"
        "pub fn f<T: Data, P: Prop>(a: u64, b: u64, xs: Slice<u64>) -> u64 {\n"
        "  if (a == 0) {\n"
        "    return 1\n"
        "  }\n"
        "  if ((a & 1) == 0) {\n"
        "    return 2\n"
        "  }\n"
        "  let bits = (a | b) ^ (a + b)\n"
        "  let cast_feed = ((a + b) as usize) * 32\n"
        "  var s: u64 = 0\n"
        "  while (s < a) {\n"
        "    s = s + 1\n"
        "  }\n"
        "  for i in (0..xs.len) {\n"
        "    s = s + xs[i]\n"
        "  }\n"
        "  let p1 = Point { x: a, y: a }\n"
        "  let x = a\n"
        "  let p2 = Point { x: x, y: (b) }\n"
        "  let u1 = { x: x }\n"
        "  let lam = x => { x: x }\n"
        "  let m1 = match (a) {\n"
        "    0 => 1\n"
        "    _ => 2\n"
        "  }\n"
        "  let m2 = match (a, b) {\n"
        "    (0, _) => 1\n"
        "    _ => 2\n"
        "  }\n"
        "  let _ = (bits, cast_feed, p1, p2, u1, lam, m1, m2)\n"
        "  return s\n"
        "}\n"
    )
    out = fmt_idempotent(godel, src)
    expect_in("pub struct Point<T, U: Type>", out, "F4 strip : Data keep : Type")
    expect_in("pub fn f<T, P: Prop>", out, "F4 strip : Data keep : Prop")
    expect_in("if a == 0 {", out, "F3 strip redundant if parens")
    expect_in("if (a & 1) == 0 {", out, "F3 preserve prec_lint bitwise-cmp parens")
    expect_in("let bits = (a | b) ^ (a + b)", out, "F3 preserve prec_lint mixed bitwise-arith parens")
    expect_in("((a + b) as usize) * 32", out, "F3 preserve prec_lint cast-feed parens")
    expect_in("while s < a {", out, "F3 strip while parens")
    expect_in("for i in 0..xs.len {", out, "F3 strip for iter parens")
    expect_in("let p2 = Point { x, y: b }", out, "F3 named record field punning")
    expect_in("let u1 = { x }", out, "F3 single-field unnamed record punning")
    expect_in("let lam = x => { x: x }", out, "F3 preserve body2 unnamed 1-field record")
    expect_in("match a {", out, "F3 strip single-scrutinee match parens")
    expect_in("match (a, b) {", out, "F3 preserve tuple match scrutinee")
    expect_not_in("  return s\n", out, "F4 strip tail return")
    expect_in("  s\n}\n", out, "F4 tail expression kept")
    expect_in("    return 1\n", out, "F4 early return kept")


def test_f5_f6_f7_comments_reflow_blanks_hex(godel: str) -> None:
    long_url = "https://example.com/" + "segment/" * 14 + "end"
    src = (
        "module demo.f567\n"
        "\n"
        "\n"
        "\n"
        "//tight regular comment\n"
        "//123 numeric start\n"
        "//---\n"
        "//\n"
        "//https://example.com/no-space\n"
        "/// Plain prose doc comment that is deliberately much longer than one hundred columns so the strict formatter wraps it cleanly at word boundaries.\n"
        "///\n"
        "/// # Heading that is deliberately longer than one hundred columns and must never be wrapped by the formatter even though it exceeds 100 cols\n"
        "/// - Bullet list item that is deliberately longer than one hundred columns and must never be wrapped by the conservative prose reflow pass\n"
        "/// 1. Numbered list item that is deliberately longer than one hundred columns and must never be wrapped by the conservative prose reflow pass\n"
        "/// | col1 | col2 | table row that is deliberately longer than one hundred columns and must never be wrapped |\n"
        f"/// See {long_url}\n"
        "/// ```godel\n"
        "/// let inside_fence = \"this code line inside a fenced block is over one hundred columns and must NEVER be wrapped at all\"\n"
        "/// ```\n"
        "///     indented_code_block_line_that_exceeds_one_hundred_columns_and_must_never_be_wrapped_by_prose_reflow()\n"
        "pub fn hex_and_str(x: u64) -> str {\n"
        "  let a: u64 = 0xDEAD_BEEFu64\n"
        "  let b: u32 = 0XAbCd_1234u32\n"
        "  let c = match x {\n"
        "    0xFF => a\n"
        "    _ => b as u64\n"
        "  }\n"
        "  let _ = c\n"
        "  \"\"\"\n"
        "line1\n"
        "\n"
        "\n"
        "line2\n"
        "\"\"\"\n"
        "}\n"
    )
    out = fmt_idempotent(godel, src)
    expect_in("// tight regular comment\n", out, "F5 space after //letter")
    expect_in("// 123 numeric start\n", out, "F5 space after //digit")
    expect_in("//---\n", out, "F5 preserve divider //---")
    expect_in("//\n", out, "F5 preserve empty //")
    expect_in("//https://example.com/no-space\n", out, "F5 preserve //https:// URL")
    expect_in("/// Plain prose doc comment", out, "F5 prose present")
    for line in out.splitlines():
        if line.startswith("/// Plain prose") or line.startswith("/// formatter wraps"):
            if len(line) > 100:
                raise AssertionError(f"F5 prose line still > 100 cols ({len(line)}): {line}")
    expect_in("/// # Heading that is deliberately longer than one hundred columns", out, "F5 heading preserved")
    expect_in("/// - Bullet list item that is deliberately longer than one hundred columns", out, "F5 bullet preserved")
    expect_in("/// 1. Numbered list item that is deliberately longer than one hundred columns", out, "F5 numbered list preserved")
    expect_in("/// | col1 | col2 | table row", out, "F5 table preserved")
    expect_in(f"/// See {long_url}\n", out, "F5 unbreakable URL line preserved")
    expect_in("/// let inside_fence = \"this code line inside a fenced block is over one hundred columns and must NEVER be wrapped at all\"\n", out, "F5 fenced block preserved")
    expect_in("///     indented_code_block_line_that_exceeds_one_hundred_columns_and_must_never_be_wrapped_by_prose_reflow()\n", out, "F5 4-space code preserved")
    expect_not_in("\n\n\n// tight", out, "F6 collapse 3 blank lines outside string")
    expect_in("line1\n\n\nline2\n", out, "F6 preserve blank lines inside multiline string")
    expect_in("0xdead_beefu64", out, "F7 lowercase hex u64")
    expect_in("0xabcd_1234u32", out, "F7 lowercase 0X hex u32")
    expect_in("0xff => a", out, "F7 lowercase hex in match pattern")


def test_zero_fuel_truncation(godel: str) -> None:
    depth = 300
    # Left-nested binary additions (> 256 levels) + deeply nested parens (> 64 levels)
    expr = " + ".join(["x"] * depth)
    parens = "(" * 80 + "x" + ")" * 80
    src = (
        "module demo.deep\n"
        "\n"
        "pub fn deep_sum(x: u64) -> u64 {\n"
        f"  let a = {expr}\n"
        f"  let b = {parens}\n"
        "  a + b\n"
        "}\n"
    )
    out = fmt_idempotent(godel, src)
    expect_eq(out.count("x"), depth + 2, "zero truncation on 300-deep binary chain")
    expect_in("let b = x\n", out, "deep nested parens stripped cleanly without truncation")


def test_review_regressions(godel: str) -> None:
    # 1. Tail return must NOT be stripped on Unit functions (implicit, -> (), -> Unit, ! IO)
    src_void = (
        "module demo.void_ret\n"
        "\n"
        "fn side() -> u64 = 42\n"
        "\n"
        "pub fn void_implicit() {\n"
        "  return side()\n"
        "}\n"
        "\n"
        "pub fn void_unit() -> () {\n"
        "  return side()\n"
        "}\n"
        "\n"
        "pub fn void_named_unit() -> Unit {\n"
        "  return side()\n"
        "}\n"
        "\n"
        "pub fn non_unit() -> u64 {\n"
        "  return side()\n"
        "}\n"
    )
    out_void = fmt_idempotent(godel, src_void)
    expect_in("pub fn void_implicit() {\n  return side()\n}", out_void, "keep tail return on implicit Unit fn")
    expect_in("pub fn void_unit() -> () {\n  return side()\n}", out_void, "keep tail return on -> () fn")
    expect_in("pub fn void_named_unit() -> Unit {\n  return side()\n}", out_void, "keep tail return on -> Unit fn")
    expect_in("pub fn non_unit() -> u64 = side()", out_void, "strip tail return on non-Unit fn")

    src_void_ok = (
        "module demo.void_ret_ok\n"
        "\n"
        "fn side() -> u64 = 42\n"
        "\n"
        "pub fn void_ok() {\n"
        "  let _ = side()\n"
        "  return ()\n"
        "}\n"
        "\n"
        "pub fn val_ok() -> u64 {\n"
        "  return side()\n"
        "}\n"
    )
    out_void_ok = fmt_idempotent(godel, src_void_ok)
    expect_in("  return ()\n", out_void_ok, "keep tail return () on Unit fn")
    expect_in("pub fn val_ok() -> u64 = side()", out_void_ok, "strip tail return on non-Unit fn")
    with tempfile.TemporaryDirectory(prefix="strict_fmt_void_") as td:
        p = Path(td) / "void_ret_ok.gl"
        p.write_text(out_void_ok, encoding="utf-8")
        chk = subprocess.run([godel, "check", str(p)], cwd=str(ROOT), text=True, capture_output=True, timeout=60)
        if chk.returncode != 0:
            raise AssertionError(f"godel check failed on formatted void_ret_ok.gl:\n{chk.stderr}")

    # 2. Comments inside duplicate merged selective imports must never be dropped
    src_dup_imp = (
        "module demo.dup_imp_cmt\n"
        "import std.io.{IO}\n"
        "import std.io.{\n"
        "  // important note on println\n"
        "  println,\n"
        "}\n"
        "\n"
        "pub fn f() -> u64 = 1\n"
    )
    exp_dup_imp = (
        "module demo.dup_imp_cmt\n"
        "import std.io.{\n"
        "  IO,\n"
        "  // important note on println\n"
        "  println,\n"
        "}\n"
        "\n"
        "pub fn f() -> u64 = 1\n"
    )
    expect_eq(fmt_idempotent(godel, src_dup_imp), exp_dup_imp, "preserve comments inside merged duplicate imports")

    # 3. Multi-bound <T: Clone + Data> / <T: Data + Clone> / <T: Data + Data> / <T: Clone + Eq + Data>
    src_multi = (
        "module demo.multi_bound\n"
        "\n"
        "pub struct Box<T: Data> {\n"
        "  v: T\n"
        "}\n"
        "\n"
        "impl<T: Clone + Data> Box<T> {\n"
        "  pub fn dup(self) -> T = self.v\n"
        "}\n"
        "\n"
        "pub fn f1<T: Clone + Data>(x: T) -> T = x\n"
        "pub fn f2<T: Data + Clone>(x: T) -> T = x\n"
        "pub fn f3<T: Data + Data>(x: T) -> T = x\n"
        "pub fn f4<T: Clone + Eq + Data>(x: T) -> T = x\n"
    )
    out_multi = fmt_idempotent(godel, src_multi)
    expect_in("pub struct Box<T>", out_multi, "strip : Data on struct")
    expect_in("impl<T>[Clone<T>] Box<T>", out_multi, "strip Data from impl <T: Clone + Data>")
    expect_in("pub fn f1<T>[Clone<T>](x: T) -> T = x", out_multi, "strip Data from fn <T: Clone + Data>")
    expect_in("pub fn f2<T>[Clone<T>](x: T) -> T = x", out_multi, "strip Data from fn <T: Data + Clone>")
    expect_in("pub fn f3<T>(x: T) -> T = x", out_multi, "strip all Data from fn <T: Data + Data>")
    expect_in("pub fn f4<T>[Clone<T>][Eq<T>](x: T) -> T = x", out_multi, "strip Data from fn <T: Clone + Eq + Data>")


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict canonical formatter E2E suite (F1-F7)")
    ap.add_argument("--godel", default=os.environ.get("GODEL", str(ROOT / "bin" / "godel")))
    args = ap.parse_args()
    godel = args.godel

    tests = [
        ("F1 module doc hoisting & merging", test_f1_mod_doc_hoisting),
        ("F2 import grouping, merging, sorting & comments", test_f2_import_canonicalization),
        ("F2 manifest (build.gl) preservation", test_f2_manifest_preservation),
        ("F3/F4 parens, prec_lint, punning, <T: Data>, tail return", test_f3_f4_parens_punning_generics_tail_return),
        ("F5/F6/F7 comment spacing, prose reflow, blank lines, hex", test_f5_f6_f7_comments_reflow_blanks_hex),
        ("Zero artificial fuel truncation", test_zero_fuel_truncation),
        ("Review regressions (void return, merged import comments, multi-bound Data)", test_review_regressions),
    ]
    for name, fn in tests:
        fn(godel)
        print(f"[ok] {name}")
    print(f"All {len(tests)} strict_fmt test suites passed ({godel}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
