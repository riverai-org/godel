#!/usr/bin/env python3
"""End-to-end verification suite for Task P5:
  - Part A: Zig-Style Mixed Bitwise/Arithmetic/Comparison Precedence Lint
    (`godel check --lint` & `godel lint [--strict]`)
  - Part B: Pinpointed Failing-Conjunct Slicing & Fast Concrete Counterexample
    Synthesis (`godel prove`)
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
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_godel(args: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [GODEL, *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=60,
    )


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_part_a_precedence_lint(tmp: Path) -> None:
    print("[Part A] Testing Zig-style precedence safety lint...")

    # 1. Category 1: Unparenthesized mixed bitwise & arithmetic
    cat1 = tmp / "cat1_bit_arith.gl"
    cat1.write_text(
        """module cat1_bit_arith

fn f_add_shr(a: u32, b: u32) -> u32 = a + b >> 4
fn f_mul_and(a: u32, b: u32, mask: u32) -> u32 = a * b & mask
fn f_wrap_add_shl(a: u32, b: u32) -> u32 = a +% b << 2
fn f_wrap_sub_or(a: u32, b: u32, c: u32) -> u32 = a -% b | c
fn f_wrap_mul_xor(a: u32, b: u32, c: u32) -> u32 = a *% b ^ c
fn f_sub_and(a: u32, b: u32) -> u32 = a - b & 0xff
""",
        encoding="utf-8",
    )
    r1 = run_godel(["check", "--lint", str(cat1)])
    check(r1.returncode == 0, f"check --lint should be non-breaking (rc={r1.returncode}):\n{r1.stderr}")
    check(r1.stdout == "", f"expected silent stdout on check ok:\n{r1.stdout}")
    for expected in [
        "warning[precedence]:",
        "add parentheses to make precedence explicit: 'a + (b >> 4)'",
        "add parentheses to make precedence explicit: '(a * b) & mask'",
        "add parentheses to make precedence explicit: 'a +% (b << 2)'",
        "add parentheses to make precedence explicit: '(a -% b) | c'",
        "add parentheses to make precedence explicit: '(a *% b) ^ c'",
        "add parentheses to make precedence explicit: 'a - (b & 0xff)'",
    ]:
        check(expected in r1.stderr, f"missing Cat 1 diagnostic {expected!r} in:\n{r1.stderr}")
    print("  [PASS] Cat 1: unparenthesized mixed bitwise & arithmetic (+, -, +%, -%, *, *%)")

    # Plain `godel check` without `--lint` must stay quiet (non-breaking default)
    r1_plain = run_godel(["check", "--no-cache", str(cat1)])
    check(r1_plain.returncode == 0, f"plain check failed:\n{r1_plain.stderr}")
    check("warning[precedence]" not in r1_plain.stderr, f"plain check must not emit lint:\n{r1_plain.stderr}")
    print("  [PASS] Plain `godel check` without `--lint` stays warning-free")

    # 2. Category 2: Unparenthesized mixed distinct bitwise operators
    cat2 = tmp / "cat2_bit_mixed.gl"
    cat2.write_text(
        """module cat2_bit_mixed

fn f_shr_and(x: u32, k: u32) -> u32 = x >> k & 1
fn f_and_or(a: u32, b: u32, c: u32) -> u32 = a & b | c
fn f_xor_and(a: u32, b: u32, c: u32) -> u32 = a ^ b & c
fn f_shl_and(a: u32, b: u32, c: u32) -> u32 = a << b & c
fn f_bitpack_bug(a: u32, b: u32, mask: u32) -> u32 = a + b >> 4 & mask
""",
        encoding="utf-8",
    )
    r2 = run_godel(["lint", "--strict", str(cat2)])
    check(r2.returncode == 1, f"lint --strict must exit 1 on warnings:\n{r2.stdout}\n{r2.stderr}")
    for expected in [
        "add parentheses to make precedence explicit: '(x >> k) & 1'",
        "add parentheses to make precedence explicit: '(a & b) | c'",
        "add parentheses to make precedence explicit: 'a ^ (b & c)'",
        "add parentheses to make precedence explicit: '(a << b) & c'",
        "add parentheses to make precedence explicit: 'a + ((b >> 4) & mask)'",
        "add parentheses to make precedence explicit: '(b >> 4) & mask'",
    ]:
        check(expected in r2.stderr, f"missing Cat 2 diagnostic {expected!r} in:\n{r2.stderr}")
    print("  [PASS] Cat 2: unparenthesized mixed distinct bitwise operators + compound bit-packing trap")

    # 3. Category 3: Unparenthesized bitwise inside comparison
    cat3 = tmp / "cat3_bit_cmp.gl"
    cat3.write_text(
        """module cat3_bit_cmp

fn f_and_eq(x: u32, mask: u32) -> bool = x & mask == 0
fn f_or_ne(x: u32, y: u32) -> bool = 0 != x | y
fn f_xor_lt(a: u32, b: u32) -> bool = a ^ b < 16
fn f_shr_ge(x: u32) -> bool = x >> 4 >= 1
""",
        encoding="utf-8",
    )
    r3 = run_godel(["check", "--lint", "--color", "always", str(cat3)])
    check(r3.returncode == 0, f"check --lint cat3 failed:\n{r3.stderr}")
    check("\x1b[" in r3.stderr, f"expected ANSI color codes with --color always:\n{r3.stderr!r}")
    plain3 = strip_ansi(r3.stderr)
    for expected in [
        "warning[precedence]: unparenthesized bitwise operator ('&') inside comparison ('==')",
        "add parentheses to make precedence explicit: '(x & mask) == 0'",
        "add parentheses to make precedence explicit: '0 != (x | y)'",
        "add parentheses to make precedence explicit: '(a ^ b) < 16'",
        "add parentheses to make precedence explicit: '(x >> 4) >= 1'",
    ]:
        check(expected in plain3, f"missing Cat 3 diagnostic {expected!r} in:\n{plain3}")
    print("  [PASS] Cat 3: unparenthesized bitwise inside comparison + ANSI bold/yellow rendering")

    # 4. Parenthesized suppression & homogeneous bitwise chains (0 false positives)
    clean = tmp / "clean_paren.gl"
    clean.write_text(
        """module clean_paren

fn ok1(a: u32, b: u32, mask: u32) -> u32 = ((a + b) >> 4) & mask
fn ok2(a: u32, b: u32) -> u32 = a + (b >> 4)
fn ok3(x: u32, k: u32) -> u32 = (x >> k) & 1
fn ok4(a: u32, b: u32, c: u32) -> u32 = (a & b) | c
fn ok5(a: u32, b: u32, c: u32) -> u32 = a ^ (b & c)
fn ok6(a: u32, b: u32, c: u32) -> u32 = (a << b) & c
fn ok7(x: u32, mask: u32) -> bool = (x & mask) == 0
fn ok8(a: u32, b: u32, c: u32) -> u32 = a | b | c
fn ok9(a: u32, b: u32, c: u32) -> u32 = a & b & c
fn ok10(a: u32, b: u32, c: u32) -> u32 = a ^ b ^ c
fn ok11(a: u32, b: u32, c: u32) -> u32 = a + b * c
""",
        encoding="utf-8",
    )
    rc_clean = run_godel(["lint", "--strict", str(clean)])
    check(
        rc_clean.returncode == 0 and rc_clean.stdout == "" and rc_clean.stderr == "",
        f"clean parenthesized file must emit 0 warnings silently:\nstdout={rc_clean.stdout}\nstderr={rc_clean.stderr}",
    )
    rc_chk_clean = run_godel(["check", "--lint", str(clean)])
    check(
        rc_chk_clean.returncode == 0 and rc_chk_clean.stderr == "",
        f"check --lint on clean file must emit 0 warnings:\n{rc_chk_clean.stderr}",
    )
    print("  [PASS] Explicit parentheses & homogeneous bitwise chains suppress 100% of warnings")

    # 4b. Category 4: a cast of an unparenthesized arithmetic/bitwise operand whose
    # result feeds a tighter operator (#128). Godel's `as` casts everything folded on
    # its left at operator level >= 11, so `a + t as usize * 32` means
    # `((a + t) as usize) * 32`, not the tight-`as` reading `a + (t as usize) * 32`.
    cat4 = tmp / "as_prec.gl"
    cat4.write_text(
        """module as_prec

/// Intended: block e's thread t starts at key 256 e + 32 t.
fn first_key32(e: u32, t: u32) -> usize
  requires e < 8 and t < 8
  ensures in_range: result + 32 <= 2048
{ e as usize * 256 + t as usize * 32 }

/// GPU-kernel index shape: `base + tid as usize * stride`.
fn load_key(keys: Slice<u32>, base: usize, tid: u32, stride: usize) -> u32 = keys[base + tid as usize * stride]
fn in_block(i: usize, base: usize, t: u32) -> bool
  requires i < base + t as usize * 4
{ true }
fn f_range(n: u32, t: u32) -> u64 {
  var s: u64 = 0
  for i in 0..n + t as u32 * 2 { s = s + 1 }
  s
}
fn f_sub_shl(a: u32, b: u32) -> u64 = a - b as u64 << 4
fn f_or_and(x: u32, y: u32, m: u64) -> u64 = x | y as u64 & m
fn f_wrap(a: u32, b: u32) -> u8 = a +% b as% u8 *% 3
fn f_pow(a: u32, b: u32) -> u64 = a * b as u64 ** 2
fn f_chain(a: u32, t: u32) -> usize = a + t as u32 as usize * 32
""",
        encoding="utf-8",
    )
    r4 = run_godel(["lint", "--strict", str(cat4)])
    check(r4.returncode == 1, f"lint --strict must exit 1 on cast-feed warnings:\n{r4.stdout}\n{r4.stderr}")
    for expected in [
        "warning[precedence]: 'as' applies to 'e as usize * 256 + t', not just 't', so '*' applies to the cast result",
        "add parentheses to make precedence explicit: '((e as usize * 256 + t) as usize) * 32'",
        "or, to cast only the last operand: 'e as usize * 256 + (t as usize) * 32'",
        "warning[precedence]: 'as' applies to 'base + tid', not just 'tid', so '*' applies to the cast result",
        "add parentheses to make precedence explicit: '((base + tid) as usize) * stride'",
        "or, to cast only the last operand: 'base + (tid as usize) * stride'",
        "add parentheses to make precedence explicit: '((base + t) as usize) * 4'",
        "add parentheses to make precedence explicit: '((a - b) as u64) << 4'",
        "or, to cast only the last operand: 'a - ((b as u64) << 4)'",
        "add parentheses to make precedence explicit: '((x | y) as u64) & m'",
        "or, to cast only the last operand: 'x | ((y as u64) & m)'",
        "add parentheses to make precedence explicit: '((n + t) as u32) * 2'",
        "warning[precedence]: 'as%' applies to 'a +% b', not just 'b', so '*%' applies to the cast result",
        "add parentheses to make precedence explicit: '((a +% b) as% u8) *% 3'",
        "or, to cast only the last operand: 'a +% (b as% u8) *% 3'",
        "add parentheses to make precedence explicit: '((a * b) as u64) ** 2'",
        "add parentheses to make precedence explicit: '((a + t) as u32 as usize) * 32'",
        "or, to cast only the last operand: 'a + (t as u32 as usize) * 32'",
    ]:
        check(expected in r4.stderr, f"missing Cat 4 diagnostic {expected!r} in:\n{r4.stderr}")
    n4 = r4.stderr.count("warning[precedence]")
    check(n4 == 9, f"expected exactly 9 cast-feed warnings, got {n4}:\n{r4.stderr}")
    # Round trip: every suggested rewrite and alternative is itself lint-clean.
    sugg = re.findall(r"(?:add parentheses to make precedence explicit|or, to cast only the last operand): '(.*)'", r4.stderr)
    check(len(sugg) == 18, f"expected 9 rewrites + 9 alternatives, got {len(sugg)}:\n{r4.stderr}")
    rt = tmp / "as_prec_roundtrip.gl"
    rt.write_text("module as_prec_roundtrip\n\n" + "".join(f"fn rt{i}() -> u64 = {x}\n" for i, x in enumerate(sugg)), encoding="utf-8")
    r_rt = run_godel(["lint", "--strict", str(rt)])
    check(r_rt.returncode == 0 and r_rt.stderr == "", f"suggested rewrites must be lint-clean:\n{r_rt.stderr}")
    # `godel fmt` prints the trap with explicit parentheses (idempotently), so the
    # formatted file shows the real parse and is lint-clean.
    r4_fmt = run_godel(["fmt", str(cat4)])
    check(r4_fmt.returncode == 0, f"fmt failed on as_prec.gl:\n{r4_fmt.stderr}")
    for shown in [
        "{ (((e as usize) * 256 + t) as usize) * 32 }",
        "keys[((base + tid) as usize) * stride]",
        "requires i < ((base + t) as usize) * 4",
        "= ((a - b) as u64) << 4",
        "= ((a +% b) as% u8) *% 3",
        "= ((a + t) as u32 as usize) * 32",
    ]:
        check(shown in r4_fmt.stdout, f"fmt must print the explicit parse {shown!r}:\n{r4_fmt.stdout}")
    cat4_fmt = tmp / "as_prec_fmt.gl"
    cat4_fmt.write_text(r4_fmt.stdout, encoding="utf-8")
    r4_fmt2 = run_godel(["fmt", str(cat4_fmt)])
    check(r4_fmt2.stdout == r4_fmt.stdout, f"fmt must be idempotent on the explicit parse:\n{r4_fmt2.stdout}")
    r4_fmt_lint = run_godel(["lint", "--strict", str(cat4_fmt)])
    check(r4_fmt_lint.returncode == 0 and r4_fmt_lint.stderr == "", f"formatted trap must be lint-clean:\n{r4_fmt_lint.stderr}")
    # Long operands fall back to a generic message and help line.
    long = tmp / "as_prec_long.gl"
    long.write_text(
        "module as_prec_long\n\nfn f(alpha_offset_in_bytes: u32, beta_offset_in_bytes: u32, gamma_offset_in_bytes: u32, delta_offset_in_bytes: u32, epsilon_offset_in_bytes: u32, t: u32) -> usize = alpha_offset_in_bytes + beta_offset_in_bytes + gamma_offset_in_bytes + delta_offset_in_bytes + epsilon_offset_in_bytes + t as usize * 4\n",
        encoding="utf-8",
    )
    r_long = run_godel(["lint", "--strict", str(long)])
    check(r_long.returncode == 1, f"long cast-feed must fail --strict:\n{r_long.stderr}")
    check("'as' applies to the whole unparenthesized '+' expression on its left, so '*' applies to the cast result" in r_long.stderr, f"missing long-operand message:\n{r_long.stderr}")
    check("add parentheses around the cast and its operand" in r_long.stderr and "or, to cast only" not in r_long.stderr, f"missing long-rewrite help:\n{r_long.stderr}")
    # Rewrites render `**` (internal `^`) as `**`, not as XOR `^`.
    pw = tmp / "pow_render.gl"
    pw.write_text("module pow_render\n\nfn f(a: u32, b: u32, m: u32) -> u32 = a + b ** 2 & m\n", encoding="utf-8")
    r_pw = run_godel(["lint", "--strict", str(pw)])
    check("add parentheses to make precedence explicit: 'a + (b ** 2 & m)'" in r_pw.stderr, f"`**` must render as `**`:\n{r_pw.stderr}")
    # #128's reproducer verbatim: it type-checks, so `check --lint` stays non-breaking
    # while still reporting the trap.
    issue = tmp / "as_prec_issue.gl"
    issue.write_text(
        """module as_prec_issue

/// Intended: block e's thread t starts at key 256 e + 32 t.
fn first_key32(e: u32, t: u32) -> usize
  requires e < 8 and t < 8
  ensures in_range: result + 32 <= 2048
{ e as usize * 256 + t as usize * 32 }
""",
        encoding="utf-8",
    )
    r4_chk = run_godel(["check", "--lint", str(issue)])
    check(r4_chk.returncode == 0, f"check --lint must stay non-breaking on #128's reproducer:\n{r4_chk.stderr}")
    check("'as' applies to 'e as usize * 256 + t'" in r4_chk.stderr, f"check --lint must report #128's trap:\n{r4_chk.stderr}")
    print("  [PASS] Cat 4: cast of an unparenthesized operand feeding a tighter operator (#128, GPU index, contract, range, chain); lint-clean suggestions; explicit fmt")

    # 4c. No false positives: atoms, calls, fields, indexing, unary, nested casts,
    # parenthesized casts or operands, the mask/shift-then-cast idiom, a bare cast of
    # a folded operand (same tree under both readings), and parents that bind no
    # tighter never fire; `godel fmt` keeps the explicit parentheses.
    clean_as = tmp / "clean_as.gl"
    clean_as.write_text(
        """module clean_as

fn sq(x: u32) -> u32 = x * x
fn ok_atom(t: u32) -> usize = t as usize
fn ok_lit() -> u64 = 3 as u64
fn ok_call(x: u32) -> u64 = sq(x) as u64
fn ok_field(xs: Slice<u32>) -> u64 = xs.len as u64
fn ok_index(xs: Slice<u32>, i: usize) -> u64 = xs[i] as u64
fn ok_unary(x: i32) -> i64 = -x as i64
fn ok_chain(x: u8) -> u64 = x as u32 as u64
fn ok_lead_cast(e: u32) -> usize = e as usize * 256
fn ok_cmp(i: usize, n: u32) -> bool = i < n as usize
fn ok_shift_idiom(w: u32) -> u8 = w >> 8 as% u8
fn ok_mask_idiom(w: u32) -> u8 = w & 0xff as u8
fn ok_bare(a: u32, t: u32) -> usize = a + t as usize
fn ok_same_level(a: u32, b: u32) -> u64 = a + b as u64 + 1
fn ok_looser(a: u32, b: u32) -> u64 = a * b as u64 + 1
fn ok_mask_cmp(x: u32, m: u32) -> bool = x & m as u64 == 0
fn ok_paren(a: u32, t: u32) -> usize = (a + t) as usize
fn ok_paren_operand_feed(a: u32, t: u32) -> usize = (a + t) as usize * 32
fn ok_paren_cast_feed(a: u32, t: u32) -> usize = ((a + t) as usize) * 32
fn ok_paren_rust(base: usize, tid: u32, stride: usize) -> usize = base + (tid as usize) * stride
fn ok_paren_wrap(a: u32, b: u32) -> u8 = (a +% b) as% u8
fn ok_paren_bit(x: u32, mask: u32) -> u64 = ((x & mask) as u64) << 4
fn ok_chain_paren(a: u32, t: u32) -> usize = (a + t) as u32 as usize * 32
fn ok_chain_looser(a: u32, t: u8) -> usize = a + t as u32 as usize + 1
""",
        encoding="utf-8",
    )
    rc_as = run_godel(["lint", "--strict", str(clean_as)])
    check(
        rc_as.returncode == 0 and rc_as.stdout == "" and rc_as.stderr == "",
        f"clean `as` operands must emit 0 warnings:\nstdout={rc_as.stdout}\nstderr={rc_as.stderr}",
    )
    r_fmt = run_godel(["fmt", str(clean_as)])
    check(r_fmt.returncode == 0, f"fmt failed on clean_as.gl:\n{r_fmt.stderr}")
    for kept in [
        "fn ok_paren(a: u32, t: u32) -> usize = (a + t) as usize\n",
        "fn ok_paren_wrap(a: u32, b: u32) -> u8 = (a +% b) as% u8\n",
        "fn ok_paren_bit(x: u32, mask: u32) -> u64 = ((x & mask) as u64) << 4\n",
        "fn ok_paren_rust(base: usize, tid: u32, stride: usize) -> usize = base + (tid as usize) * stride\n",
        "fn ok_paren_cast_feed(a: u32, t: u32) -> usize = ((a + t) as usize) * 32\n",
    ]:
        check(kept in r_fmt.stdout, f"fmt must keep the explicit parentheses in {kept!r}:\n{r_fmt.stdout}")
    clean_as_fmt = tmp / "clean_as_fmt.gl"
    clean_as_fmt.write_text(r_fmt.stdout, encoding="utf-8")
    rc_as_fmt = run_godel(["lint", "--strict", str(clean_as_fmt)])
    check(
        rc_as_fmt.returncode == 0 and rc_as_fmt.stderr == "",
        f"formatted clean `as` operands must stay lint-clean:\n{rc_as_fmt.stderr}\n{r_fmt.stdout}",
    )
    redundant = tmp / "redundant_as.gl"
    redundant.write_text(
        "module redundant_as\n\nfn f(a: u32, t: u32) -> usize = ((a + t)) as usize\n\nfn g(t: u32) -> usize = (t) as usize\n",
        encoding="utf-8",
    )
    r_fmt2 = run_godel(["fmt", str(redundant)])
    check(r_fmt2.returncode == 0, f"fmt failed on redundant_as.gl:\n{r_fmt2.stderr}")
    check("= (a + t) as usize" in r_fmt2.stdout, f"fmt must keep exactly one pair around a folded `as` operand:\n{r_fmt2.stdout}")
    check("= t as usize" in r_fmt2.stdout, f"fmt must still drop parentheses around an atom `as` operand:\n{r_fmt2.stdout}")
    print("  [PASS] `as` on atoms/calls/fields/index/unary/casts/parens/mask-shift idiom/bare casts: 0 warnings; fmt keeps `(a + t) as usize`")

    # 5. Real codebase scan (std/chacha20.gl & godelc/codegen/a64_enc.gl)
    r_real = run_godel(["lint", "--json", "std/chacha20.gl", "godelc/codegen/a64_enc.gl"])
    check(r_real.returncode == 0, f"non-strict lint on real files should exit 0:\n{r_real.stderr}")
    check('"files":2' in r_real.stdout, f"unexpected lint json summary:\n{r_real.stdout}")
    print(f"  [PASS] Real codebase sample scan: {r_real.stdout.strip()[:120]}")


def test_part_b_conjunct_and_cex(tmp: Path) -> None:
    print("[Part B] Testing failing-conjunct pinpointing & fast concrete CEX synthesis...")

    # 1. Compound 3-conjunct `ensures` where conjunct 2 of 3 fails (with concrete CEX)
    f_ens3 = tmp / "conj_ensures_3.gl"
    f_ens3.write_text(
        """module conj_ensures_3
import std.slice

fn bad_ensures_3(xs: Slice<u32>, a: u32, b: u32) -> u32
  requires a <= 100
  requires b <= 100
  ensures ok: result >= a and a < xs.len and result <= 200
{
  a + b
}
""",
        encoding="utf-8",
    )
    r = run_godel(["prove", "--no-cache", str(f_ens3)])
    check(r.returncode == 1, f"expected prove failure:\n{r.stdout}\n{r.stderr}")
    check("refuted in `bad_ensures_3`" in r.stderr, f"expected refuted in bad_ensures_3:\n{r.stderr}")
    check("2 of 3 conjuncts proved" in r.stderr, f"expected '2 of 3 conjuncts proved':\n{r.stderr}")
    check("failing conjunct 2 of 3:" in r.stderr, f"expected 'failing conjunct 2 of 3:':\n{r.stderr}")
    check("evaluates to false" in r.stderr, f"expected 'evaluates to false':\n{r.stderr}")
    print("  [PASS] Compound 3-conjunct `ensures`: pinpointed failing conjunct 2 of 3 + CEX")

    # 2. Compound 3-conjunct loop `invariant` where conjunct 2 of 3 fails on `inv.step`
    f_inv3 = tmp / "conj_inv_3.gl"
    f_inv3.write_text(
        """module conj_inv_3
import std.slice

fn bad_inv_3(xs: Slice<u32>) -> usize
  requires xs.len >= 2
  requires xs.len <= 1000
  ensures ok: result <= xs.len
{
  var lo: usize = 0
  var hi: usize = 1
  while lo < hi
      invariant all3: lo <= hi and hi < xs.len and lo <= xs.len
      decreases xs.len - lo {
    lo = lo + 1
    hi = hi + 1
  }
  lo
}
""",
        encoding="utf-8",
    )
    r_inv = run_godel(["prove", "--no-cache", str(f_inv3)])
    check(r_inv.returncode == 1, f"expected inv prove failure:\n{r_inv.stderr}")
    check("refuted in `bad_inv_3`" in r_inv.stderr, f"expected refuted on bad_inv_3:\n{r_inv.stderr}")
    check("2 of 3 conjuncts proved" in r_inv.stderr, f"expected '2 of 3 conjuncts proved' on inv:\n{r_inv.stderr}")
    check("failing conjunct 2 of 3:" in r_inv.stderr, f"expected 'failing conjunct 2 of 3:' on inv:\n{r_inv.stderr}")
    print("  [PASS] Compound 3-conjunct `invariant`: pinpointed failing conjunct 2 of 3 on loop step")

    # 3. Compound 3-conjunct `ensures` where conjunct 2 is `[OPEN]` (unproved, no CEX)
    f_open3 = tmp / "conj_open_3.gl"
    f_open3.write_text(
        """module conj_open_3

fn bad_open_3(a: u32, b: u32) -> u32
  requires a <= 100
  requires b <= 100
  ensures all3: result >= a and (forall (k: u32) => k > 1000 ==> a + b == a + b + 1) and result <= 200
{
  a + b
}
""",
        encoding="utf-8",
    )
    r_open = run_godel(["prove", "--no-cache", str(f_open3)])
    check(r_open.returncode == 1, f"expected open prove failure:\n{r_open.stderr}")
    check("2 of 3 conjuncts proved" in r_open.stderr, f"expected '2 of 3 conjuncts proved' on open:\n{r_open.stderr}")
    check("failing conjunct 2 of 3:" in r_open.stderr, f"expected 'failing conjunct 2 of 3:' on open:\n{r_open.stderr}")
    print("  [PASS] Compound 3-conjunct `[OPEN]` clause: pinpointed failing conjunct 2 of 3 in note")

    # 4. Buggy binary search (`while lo <= hi` off-by-one)
    f_bs = tmp / "bug_bsearch.gl"
    f_bs.write_text(
        """module bug_bsearch
import std.slice

fn bsearch_bug(xs: Slice<u32>, key: u32) -> usize
  requires xs.len <= 1000000
  ensures in_range: result <= xs.len
{
  var lo: usize = 0
  var hi: usize = xs.len
  while lo <= hi
      invariant inv: lo <= hi and hi <= xs.len
      decreases hi - lo + 1 {
    let mid: usize = lo + (hi - lo) / 2
    let v: u32 = xs[mid]
    if v < key {
      lo = mid + 1
    } else {
      hi = mid
    }
  }
  lo
}
""",
        encoding="utf-8",
    )
    r_bs = run_godel(["prove", "--no-cache", str(f_bs)])
    check(r_bs.returncode == 1, f"expected buggy bsearch failure:\n{r_bs.stderr}")
    check("refuted in `bsearch_bug`" in r_bs.stderr, f"expected refuted on bsearch_bug:\n{r_bs.stderr}")
    check("xs.len = 0" in r_bs.stderr, f"expected xs.len = 0 in bsearch CEX:\n{r_bs.stderr}")
    check("evaluates to false" in r_bs.stderr, f"expected 'evaluates to false' in bsearch CEX:\n{r_bs.stderr}")
    print("  [PASS] Buggy binary search: instant [REFUTED] with xs.len = 0 & evaluates to false")

    # 5. Off-by-one slice bounds with relational preconditions (`lo >= 50, hi >= lo, hi <= xs.len`)
    #    Previously fell through to `[OPEN] unproved (no counterexample found)`!
    f_rel = tmp / "bug_rel_slice.gl"
    f_rel.write_text(
        """module bug_rel_slice
import std.slice

fn slice_off_by_one(xs: Slice<u8>, lo: usize, hi: usize) -> u8
  requires lo >= 50
  requires hi >= lo
  requires hi <= xs.len
  requires xs.len >= 50
  ensures ok: result >= 0
{
  xs[hi]
}
""",
        encoding="utf-8",
    )
    r_rel = run_godel(["prove", "--no-cache", str(f_rel)])
    check(r_rel.returncode == 1, f"expected relational slice failure:\n{r_rel.stderr}")
    check("refuted in `slice_off_by_one`" in r_rel.stderr, f"expected refuted (not open) on relational slice:\n{r_rel.stderr}")
    check("xs.len = 50" in r_rel.stderr and "hi = 50" in r_rel.stderr, f"expected minimal xs.len = 50, hi = 50:\n{r_rel.stderr}")
    check("hi < xs.len evaluates to false" in r_rel.stderr, f"expected 'hi < xs.len evaluates to false':\n{r_rel.stderr}")
    print("  [PASS] Relational off-by-one slice bounds (`lo >= 50, hi <= xs.len`): [REFUTED] { xs.len = 50, lo = 50, hi = 50 }")

    # 6. Integer overflow VCs (`u8`, `u32` with lower bounds, `u16` multiplication)
    f_ovf = tmp / "bug_overflows.gl"
    f_ovf.write_text(
        """module bug_overflows

fn add_u8_ovf(a: u8, b: u8) -> u8 = a + b

fn add_u32_ovf(a: u32, b: u32) -> u32
  requires a >= 100
  requires b >= 100
  ensures ok: result >= a
{
  a + b
}

fn mul_u16_ovf(a: u16, b: u16) -> u16
  requires a >= 200
  requires b >= 200
  ensures ok: result >= a
{
  a * b
}
""",
        encoding="utf-8",
    )
    t0 = time.monotonic()
    r_ovf = run_godel(["prove", "--no-cache", str(f_ovf)])
    dt_ms = (time.monotonic() - t0) * 1000.0
    check(r_ovf.returncode == 1, f"expected overflow failures:\n{r_ovf.stderr}")
    for fn_nm in ["add_u8_ovf", "add_u32_ovf", "mul_u16_ovf"]:
        check(f"refuted in `{fn_nm}`" in r_ovf.stderr, f"expected refuted for {fn_nm}:\n{r_ovf.stderr}")
    check("3 refuted" in r_ovf.stderr.splitlines()[-1], f"all 3 overflow VCs must be refuted:\n{r_ovf.stderr}")
    check("evaluates to false" in r_ovf.stderr, f"expected 'evaluates to false':\n{r_ovf.stderr}")
    print(f"  [PASS] Integer overflow VCs (u8 add, u32 add >=100, u16 mul >=200): 3/3 [REFUTED] ({dt_ms:.0f} ms total)")

    # 7. Bitvector / bit-packing bug VC
    f_bv = tmp / "bug_bitpack.gl"
    f_bv.write_text(
        """module bug_bitpack

fn extract_nibble_bug(x: u32, k: u32) -> u32
  requires k < 32
  ensures ok: result < 16
{
  (x >> k) & 31
}
""",
        encoding="utf-8",
    )
    r_bv = run_godel(["prove", "--no-cache", str(f_bv)])
    check(r_bv.returncode == 1, f"expected bitpack failure:\n{r_bv.stderr}")
    check("refuted in `extract_nibble_bug`" in r_bv.stderr, f"expected refuted on extract_nibble_bug:\n{r_bv.stderr}")
    check("evaluates to false" in r_bv.stderr, f"expected 'evaluates to false':\n{r_bv.stderr}")
    print("  [PASS] Bitvector / bit-packing bug VC: instant [REFUTED] with concrete witness")


def main() -> int:
    print(f"=== Task P5 Test Suite (GODEL={GODEL}) ===")
    with tempfile.TemporaryDirectory(prefix="p5_prec_lint_cex_") as td:
        tmp = Path(td)
        test_part_a_precedence_lint(tmp)
        test_part_b_conjunct_and_cex(tmp)
    print("=== ALL P5 PRECEDENCE LINT & CONJUNCT/CEX TESTS PASSED (100%) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
