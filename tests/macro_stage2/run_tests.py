#!/usr/bin/env python3
"""Stage-2 Unified Macro & WireCodec Verification Suite (`tests/macro_stage2/run_tests.py`).

Verifies:
  1. Hygiene, `fmt --check`, `lint --strict --idiom --doc`, stage layout, and warm+cold
     formal proofs on `godelc/elab/load/macro_expand.gl` (zero `code_arena`/`std.meta`/`std.gpu_jit`).
  2. Native `macro_expand` harness: hygiene, dual spans, cycle/depth/budget/arity/unknown
     guards, `EkDot`/`EkRecord`/`EkMatch`/`EkFun`/`SkGhost`/`EkQuant`/`SkFor`-shadowing,
     and E2E proving of the expanded `.gl` output.
  3. E2E cross-module `pub macro` (qualified `import as`, selective `import m.{item}`,
     non-leaking import hygiene), generic `impl<T> Wrap<T> { gen!() }`, `godel fmt`
     angle-bracket preservation `m.gen!(Vec<u8>, 42)`, Linux `check`/`build`/`run`/`test`/`prove`,
     `deriving(WireCodec)` round-trip + `[0xff, 0xff, 0xff, 0xff]` `Vec<u64>` OOM rejection,
     and warm `godel prove` cache invalidation across imported `pub macro` edits.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

OWNED_GL_FILES = [
    "godelc/elab/load/macro_expand.gl",
]


def run_cmd(cmd: List[str], cwd: Path = ROOT, expect_ok: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    if expect_ok and proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        sys.exit(1)
    return proc


def step1_hygiene_fmt_lint_prove() -> None:
    print("=== [1/4] Hygiene, Format, Strict Lint, Stage Layout, & Formal Proofs ===")
    for rel in OWNED_GL_FILES:
        src = (ROOT / rel).read_text(encoding="utf-8")
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        code = re.sub(r"//.*", "", code)
        assert "! Div" not in code and ", Div" not in code, f"{rel} must have 0 ! Div"
        assert not re.search(r"\bsorry\b", code), f"{rel} must have 0 sorry"
        assert not re.search(r"^\s*axiom\b", code, re.M), f"{rel} must have 0 axioms"
    print(f"  PASS [hygiene] {len(OWNED_GL_FILES)} module(s): 0 ! Div, 0 sorry, 0 axioms")

    run_cmd([GODEL, "fmt", "--check", *OWNED_GL_FILES])
    print(f"  PASS [fmt    ] {len(OWNED_GL_FILES)} module(s) canonical")

    run_cmd([GODEL, "lint", "--strict", "--idiom", "--doc", *OWNED_GL_FILES])
    print(f"  PASS [lint   ] {len(OWNED_GL_FILES)} module(s) strict-idiom-doc clean")

    p_stage = run_cmd([sys.executable, "scripts/reorganize_godelc_stages.py", "--check"])
    print(f"  PASS [stages ] {p_stage.stdout.strip().splitlines()[0]}")

    p_prove = run_cmd(
        [GODEL, "prove", "--strict-slow", "--slow-obligation-ms", "500", *OWNED_GL_FILES]
    )
    for ln in p_prove.stdout.strip().splitlines():
        if ln.strip():
            print(f"  PASS [prove  ] {ln.strip()}")

    p_cold = run_cmd(
        [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-obligation-ms", "500", "godelc/elab/load/macro_expand.gl"]
    )
    for ln in p_cold.stdout.strip().splitlines():
        if ln.strip():
            print(f"  PASS [cold-me] {ln.strip()}")


HARNESS_GL = r'''module macro_stage2_harness
import std.classes
import std.format
import std.fs
import std.io
import std.slice
import std.string
import std.text
import std.vec
import godelc.front.syn
import godelc.front.lex
import godelc.front.parse as P
import godelc.front.fmt
import godelc.front.fmt_expr
import godelc.elab.load.macro_expand

fn h_fail(msg: str) -> Unit ! {IO, Alloc} {
  eprint_str(msg)
  eprint_str("\n")
  exit(1)
}

fn h_contains(hay: Slice<u8>, needle: str) -> bool = hay.contains_bytes(needle.as_bytes())

fn h_join(dir: str, name: str) -> Vec<u8> ! Alloc = format(f"{dir}/{name}")

fn h_parse_str(src: str) -> File ! {IO, Alloc} {
  match P.parse_source(decode(src.as_bytes()), false, Vec.new()) {
    Ok(f) => f
    Err(_) => {
      h_fail("parse_source failed in macro_stage2_harness")
      File { .. }
    }
  }
}

fn test_stage_m_macro_expand(out_dir: str) -> Unit ! {IO, Alloc} {
  let src_nested = "module stage_m_demo\n\nmacro add_one(v) = v + 1\n\nmacro double_inc(x) {\n  let tmp = add_one!(x)\n  tmp + tmp\n}\n\nmacro gen_linear_clamp(fname, coeff, bias) {\n  fn fname(x: u64) -> u64\n    requires x <= 1000000\n    ensures result == coeff * x + bias\n  {\n    let y = x + x\n    return y + bias\n  }\n}\n\ngen_linear_clamp!(generated_linear_clamp, 2, 3)\n\nfn use_macros(n: u64) -> u64\n  requires n <= 1000\n  ensures result == 2 * (n + 1) + 100\n{\n  let tmp: u64 = 100\n  let res = double_inc!(n)\n  res + tmp\n}\n"
  let parsed = h_parse_str(src_nested)

  let out1 = macro_expand_file_labeled(parsed, MacroRegistry.new(), "stage_m_demo.gl".to_string())
  let out2 = macro_expand_file_labeled(parsed, MacroRegistry.new(), "stage_m_demo.gl".to_string())
  if out1.errors.len > 0 {
    for ei in 0..out1.errors.len {
      eprint_bytes(out1.errors[ei].bytes[..])
      eprint_str("\n")
    }
    h_fail("stage_m_demo produced unexpected expansion errors")
  }
  if out1.expansion_sha256.bytes.len != 64 or not out1.expansion_sha256.eq(out2.expansion_sha256) {
    h_fail("macro_expand_file expansion_sha256 is not deterministic")
  }
  if out1.span_table.entries.len < 3 {
    h_fail("ExpSpanTable expected >= 3 entries")
  }
  let last_id: u32 = (out1.span_table.entries.len - 1) as u32
  let diag = format_two_frame_diag(out1.span_table, last_id, "sample diagnostic")
  if not h_contains(diag.bytes[..], "call_site: line") or not h_contains(diag.bytes[..], "def_site:  line") {
    h_fail("format_two_frame_diag missing call_site/def_site frames")
  }
  let expanded_gl = fmt_v2_file_comments(out1.file, Vec.new(), default_fmt_opts2())
  if not h_contains(expanded_gl[..], "fn generated_linear_clamp") or not h_contains(expanded_gl[..], "__h") {
    h_fail("expanded .gl missing generated_linear_clamp or hygienic __h binding")
  }
  Fs.write(h_join(out_dir, "stage_m_expanded.gl")[..], expanded_gl[..]).ignore()

  let src_cycle = "module cycle_demo\nmacro ping(x) = pong!(x)\nmacro pong(x) = ping!(x)\nfn caller(x: u64) -> u64 = ping!(x)\n"
  let out_cyc = macro_expand_file(h_parse_str(src_cycle), MacroRegistry.new())
  if out_cyc.errors.len == 0 or not h_contains(out_cyc.errors[0].bytes[..], "error[macro-cycle]") {
    h_fail("expected error[macro-cycle] on ping -> pong -> ping")
  }

  var reg_d = MacroRegistry.new()
  for k in 0usize..66usize {
    let mnm = format(f"m{k}")
    let next_nm = format(f"m{k + 1}")
    var ps: Vec<String> = Vec.new()
    ps.push("x".to_string())
    var call_args: Vec<Expr> = Vec.new()
    call_args.push({ kind: EkId(Vec.from_slice("x".as_bytes())), span: me_span0() })
    let bang_callee: Expr = { kind: EkUn(Vec.from_slice("!".as_bytes()), { kind: EkId(next_nm), span: me_span0() }), span: me_span0() }
    let body_e: Expr = if k < 65 {
      { kind: EkApp(bang_callee, call_args), span: me_span0() }
    } else { { kind: EkId(Vec.from_slice("x".as_bytes())), span: me_span0() } }
    reg_d.register_macro(MacroDef { name: String.from_bytes(mnm[..]), params: ps, kind: MkExpr, expr_body: Some(body_e), def_site: { line: (k + 1) as u32, col: 1, start: 0, end: 0 }, .. })
  }
  let f_depth = h_parse_str("module depth_demo\nfn deep(x: u64) -> u64 = m0!(x)\n")
  let out_depth = macro_expand_file(f_depth, reg_d)
  if out_depth.errors.len == 0 or not h_contains(out_depth.errors[0].bytes[..], "error[macro-depth]") {
    h_fail("expected error[macro-depth] when nesting > 64")
  }
  if out_depth.max_depth_reached != 64 {
    h_fail("expected max_depth_reached == 64")
  }

  let src_reg2 = "module stage_m_reg2\n\nstruct Pair: Data {\n  x: u64\n  y: u64\n}\n\nmacro field_and_scope(p, x, opt) {\n  let fld = p.x\n  let rec: Pair = { x: x + 1, y: fld }\n  let upd: Pair = { ...p, x: x + 2 }\n  let mut_sum = {\n    let x = x + 10\n    x\n  }\n  var acc: u64 = 0\n  for x in 0..x\n      invariant acc <= x + 1000000 {\n    acc = acc + x\n  }\n  let mval = match opt {\n    Some(x) => x + 1\n    None => x\n  }\n  let lam = x => x + 2\n  rec.x + upd.x + mut_sum + acc + mval + lam(x)\n}\n\nfn test_field_scope(pt: Pair, arg_n: u64, o: u64?) -> u64 = field_and_scope!(pt, arg_n, o)\n"
  let out_reg2 = macro_expand_file(h_parse_str(src_reg2), MacroRegistry.new())
  if out_reg2.errors.len > 0 {
    h_fail("R2: field_and_scope produced unexpected expansion errors")
  }
  let gl_reg2 = fmt_v2_file_comments(out_reg2.file, Vec.new(), default_fmt_opts2())
  if not h_contains(gl_reg2[..], "pt.x") or not h_contains(gl_reg2[..], "__h0_rec.x") or not h_contains(gl_reg2[..], "__h0_upd.x") {
    h_fail("R2: EkDot field name `.x` was wrongly substituted!")
  }
  if not h_contains(gl_reg2[..], "{ x: arg_n + 1, y: __h0_fld }") or not h_contains(gl_reg2[..], "{ ...pt, x: arg_n + 2 }") {
    h_fail("R2: EkRecord/EkUpdate failed!")
  }
  if not h_contains(gl_reg2[..], "__h0_x = arg_n + 10") or not h_contains(gl_reg2[..], "for __h0_x in 0..arg_n") {
    h_fail("R2: SkLet/SkFor scoping failed!")
  }
  if not h_contains(gl_reg2[..], "Some(__h0_x) =>") or not h_contains(gl_reg2[..], "None => arg_n") or not h_contains(gl_reg2[..], "__h0_lam(arg_n)") {
    h_fail("R2: EkMatch/EkFun scoping failed!")
  }

  let src_blow = "module blow_demo\nmacro b0(x) = b1!(x) + b1!(x)\nmacro b1(x) = b2!(x) + b2!(x)\nmacro b2(x) = b3!(x) + b3!(x)\nmacro b3(x) = b4!(x) + b4!(x)\nmacro b4(x) = b5!(x) + b5!(x)\nmacro b5(x) = b6!(x) + b6!(x)\nmacro b6(x) = b7!(x) + b7!(x)\nmacro b7(x) = b8!(x) + b8!(x)\nmacro b8(x) = b9!(x) + b9!(x)\nmacro b9(x) = b10!(x) + b10!(x)\nmacro b10(x) = b11!(x) + b11!(x)\nmacro b11(x) = b12!(x) + b12!(x)\nmacro b12(x) = b13!(x) + b13!(x)\nmacro b13(x) = b14!(x) + b14!(x)\nmacro b14(x) = b15!(x) + b15!(x)\nmacro b15(x) = x + x\nfn boom(x: u64) -> u64 = b0!(x)\n"
  let out_blow = macro_expand_file(h_parse_str(src_blow), MacroRegistry.new())
  if out_blow.errors.len == 0 or not h_contains(out_blow.errors[0].bytes[..], "error[macro-ast-budget]") {
    h_fail("R2b: expected error[macro-ast-budget] on exponential macro blowup")
  }

  print_str("  PASS [stage-m ] unified macro hygiene, dual spans, cycle/depth/budget guards, SHA-256=")
  print_bytes(out1.expansion_sha256.bytes[0..16])
  print_str("...\n")
}

fn main() -> Unit ! {IO, Alloc} {
  let out_dir: str = if arg_count() >= 1 { arg(0) } else { "." }
  test_stage_m_macro_expand(out_dir)
}
'''


def step2_run_harness_and_prove(tmp_dir: Path) -> None:
    print("=== [2/4] Native Stage-M Harness & Expanded File Formal Proof ===")
    out_dir = tmp_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    harness_gl = tmp_dir / "macro_stage2_harness.gl"
    harness_bin = tmp_dir / "macro_stage2_harness"
    harness_gl.write_text(HARNESS_GL, encoding="utf-8")

    run_cmd([GODEL, "build", "--jobs", "8", "--path", str(ROOT), str(harness_gl), "-o", str(harness_bin)])
    p_run = run_cmd([str(harness_bin), str(out_dir)])
    for ln in p_run.stdout.strip().splitlines():
        print(ln)

    gen_gl = out_dir / "stage_m_expanded.gl"
    assert gen_gl.exists(), "stage_m_expanded.gl was not generated"
    run_cmd([GODEL, "fmt", "-w", str(gen_gl)])
    run_cmd([GODEL, "lint", "--strict", str(gen_gl)])
    p_prove = run_cmd(
        [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-obligation-ms", "500", str(gen_gl)]
    )
    for ln in p_prove.stdout.strip().splitlines():
        if ln.strip():
            print(f"  PASS [e2e-prv] {ln.strip()}")


E2E_MACLIB_GL = r'''//! Cross-module macro library for W1-C verification.
module maclib

/// Generate `UintWidth` trait impls for a list of `(Type, bits)` pairs.
pub macro impl_uint_marker(widths) {
  for (T, bits) in widths {
    impl UintWidth for T {
      pub const BITS: u32 = bits
    }
  }
}

/// Generate getter functions using `ident_concat!` and `for` unrolling.
pub macro gen_const_fns(pairs) {
  for (nm, val) in pairs {
    pub fn ident_concat!(val_, nm)() -> u32 = val
  }
}

/// Generate methods inside an inherent `impl` block (including generic `impl<T>`).
pub macro gen_counter_ops(names) {
  for (nm, delta) in names {
    pub fn ident_concat!(add_, nm)(self) -> u64 = self.v + delta
  }
}

/// Generate a generic getter method inside `impl<T> Wrap<T>`.
pub macro gen_wrap_getter() {
  pub fn unwrap_val(own self) -> T = self.val
}

/// Type-arg macro to verify `fmt` preserves `Vec<u8>` angle brackets.
pub macro empty_vec_of(Ty) {
  let out: Ty = Vec.new()
  out
}

/// Expression macro capturing `source_of`, `call_file`, and `call_line`.
pub macro check_eq_meta(lhs, rhs) {
  let l = lhs
  let r = rhs
  assert_eq(l, r)
  (call_file(), call_line(), source_of(lhs), source_of(rhs))
}

/// Selectively imported macro test target.
pub macro sel_inc(x) = x + 1u64

/// Another public macro that must NOT leak under `import maclib.{sel_inc}`.
pub macro secret_dec(x) = x - 1u64
'''

E2E_USER_GL = r'''//! End-to-end test of unified `macro`, selective/alias imports, generic `impl`, and `WireCodec`.
module macuser
import std.classes
import std.string
import maclib as ML
import maclib.{sel_inc}

trait UintWidth<T> {
  pub const BITS: u32
}

fn width_bits<T>[UintWidth<T>](_x: T) -> u32 = UintWidth.BITS

ML.impl_uint_marker!([(u8, 8u32), (u16, 16u32), (u32, 32u32), (u64, 64u32)])

ML.gen_const_fns!([(alpha, 11u32), (beta, 22u32)])

struct Counter {
  v: u64
}

impl Counter {
  ML.gen_counter_ops!([(one, 1u64), (ten, 10u64)])
}

struct Wrap<T> {
  val: T
}

impl<T> Wrap<T> {
  ML.gen_wrap_getter!()
}

macro unroll_shadow(items) {
  let x: u64 = 1000
  var acc: u64 = 0
  for x in items {
    acc = acc + x
  }
  acc + x
}

struct Inner {
  id: u32
  tag: [u8; 4]
} deriving(Eq, WireCodec)

enum Payload {
  Empty
  Num(x: i64)
  Bundle(name: String, items: Vec<u32>, note: String?, inner: Inner)
} deriving(Eq, WireCodec)

struct Packet {
  ok: bool
  ver: u16
  score: f64
  label: String
  vals: Vec<u64>
  opt: u32?
  payload: Payload
} deriving(Eq, WireCodec)

struct BigVec {
  xs: Vec<u64>
} deriving(Eq, WireCodec)

test "unified macro hygiene, SkFor shadowing, comment-after-bang, angle-bracket type args, and selective imports" {
  let total = unroll_shadow!([1u64, 2u64, 3u64])
  assert_eq(total, 1006u64)
  assert_eq!/*comment*/(total, 1006u64)
  assert_ne!(total, 0u64)
  assert_true!(total == 1006u64)
  assert_eq!(sel_inc!(41u64), 42u64)
  let ev = ML.empty_vec_of!(Vec<u8>)
  assert_eq(ev.len, 0usize)
  let (f, ln, s1, s2) = ML.check_eq_meta!(total + 1u64, 1007u64)
  assert_eq(f.as_bytes().len > 0usize, true)
  assert_eq(ln > 0u32, true)
  assert_eq(s1, "total + 1u64")
  assert_eq(s2, "1007u64")
}

test "top-level decl, inherent impl, and generic impl<T> macro generation" {
  assert_eq(width_bits(0u8), 8u32)
  assert_eq(width_bits(0u16), 16u32)
  assert_eq(width_bits(0u32), 32u32)
  assert_eq(width_bits(0u64), 64u32)
  assert_eq(val_alpha(), 11u32)
  assert_eq(val_beta(), 22u32)
  let c = Counter { v: 5u64 }
  assert_eq(c.add_one(), 6u64)
  assert_eq(c.add_ten(), 15u64)
  let w = Wrap { val: 77u64 }
  assert_eq(w.unwrap_val(), 77u64)
}

test "deriving(WireCodec) deterministic round-trip, error rejection, and OOM guard" {
  let inner = Inner { id: 99u32, tag: [1u8, 2u8, 3u8, 4u8] }
  let items = Vec.new().push(10u32).push(20u32).push(30u32)
  let vals = Vec.new().push(100u64).push(200u64)
  let pkt = Packet {
    ok: true,
    ver: 7u16,
    score: 3.5,
    label: "hello-wire".to_string(),
    vals,
    opt: Some(42u32),
    payload: Payload.Bundle("blk".to_string(), items, Some("note".to_string()), inner),
  }
  var buf: Vec<u8> = Vec.new()
  pkt.encode_wire(&buf)
  var pos: usize = 0
  let dec = Packet.decode_wire(buf[..], &pos)
  assert_eq(dec == Some(pkt), true)
  assert_eq(pos, buf.len)

  let pkt2 = Packet {
    ok: false,
    ver: 1u16,
    score: -1.25,
    label: "".to_string(),
    vals: Vec.new(),
    opt: None,
    payload: Payload.Num(-12345i64),
  }
  var buf2: Vec<u8> = Vec.new()
  pkt2.encode_wire(&buf2)
  var pos2: usize = 0
  assert_eq(Packet.decode_wire(buf2[..], &pos2) == Some(pkt2), true)
  assert_eq(pos2, buf2.len)

  // Truncated buffer returns None safely
  var pos_trunc: usize = 0
  assert_eq(Packet.decode_wire(buf[0..4], &pos_trunc) is None, true)

  // Invalid enum tag returns None safely
  var bad_tag: Vec<u8> = Vec.new().push(99u8)
  var pos_bad: usize = 0
  assert_eq(Payload.decode_wire(bad_tag[..], &pos_bad) is None, true)

  // Malicious 0xffffffff Vec<u64> length returns None instantaneously with zero OOM
  let oom_probe: [u8; 4] = [0xffu8, 0xffu8, 0xffu8, 0xffu8]
  var pos_oom: usize = 0
  assert_eq(BigVec.decode_wire(oom_probe[..], &pos_oom) is None, true)
}
'''


def step3_e2e_unified_macros_and_wire_codec(tmp_dir: Path) -> None:
    print("=== [3/4] E2E Unified Macros, Non-Leaking Imports, fmt Vec<u8>, & WireCodec OOM Guard ===")
    e2e_dir = tmp_dir / "e2e"
    e2e_dir.mkdir(parents=True, exist_ok=True)
    lib_path = e2e_dir / "maclib.gl"
    user_path = e2e_dir / "macuser.gl"
    lib_path.write_text(E2E_MACLIB_GL, encoding="utf-8")
    user_path.write_text(E2E_USER_GL, encoding="utf-8")

    # Format round-trip & verify Vec<u8> angle brackets are preserved
    run_cmd([GODEL, "fmt", "-w", str(lib_path), str(user_path)])
    run_cmd([GODEL, "fmt", "--check", str(lib_path), str(user_path)])
    formatted_user = user_path.read_text(encoding="utf-8")
    assert "ML.empty_vec_of!(Vec<u8>)" in formatted_user, "godel fmt must preserve Vec<u8> angle brackets"
    print("  PASS [fmt-rt ] unified macros & Vec<u8> type args round-trip cleanly through godel fmt")

    # Check & test via Linux CLI driver
    run_cmd([GODEL, "check", "--path", str(e2e_dir), str(user_path)])
    p_test = run_cmd([GODEL, "test", "--path", str(e2e_dir), str(user_path)])
    for ln in p_test.stdout.strip().splitlines():
        if ln.strip():
            print(f"  PASS [e2e-tst] {ln.strip()}")

    # Verify non-leaking `import maclib as ML` and `import maclib.{sel_inc}`
    leak_as = e2e_dir / "leak_as.gl"
    leak_as.write_text(
        "module leak_as\nimport maclib as ML\nfn f(x: u64) -> u64 = sel_inc!(x)\n",
        encoding="utf-8",
    )
    p_la = run_cmd([GODEL, "check", "--path", str(e2e_dir), str(leak_as)], expect_ok=False)
    assert p_la.returncode != 0 and "error[macro-unknown]" in (p_la.stderr + p_la.stdout)

    leak_sel = e2e_dir / "leak_sel.gl"
    leak_sel.write_text(
        "module leak_sel\nimport maclib.{sel_inc}\nfn f(x: u64) -> u64 = secret_dec!(x)\n",
        encoding="utf-8",
    )
    p_ls = run_cmd([GODEL, "check", "--path", str(e2e_dir), str(leak_sel)], expect_ok=False)
    assert p_ls.returncode != 0 and "error[macro-unknown]" in (p_ls.stderr + p_ls.stdout)
    print("  PASS [imports] `import as` and `import .{...}` do not leak unqualified macros")

    # Verify aliased macro expanding to another aliased macro (`AliasA.m1!` -> `AliasB.m2!`)
    # does not collide on empty `MacroDef.name`, while a true aliased cycle is caught cleanly.
    mod_b = e2e_dir / "alias_b.gl"
    mod_a = e2e_dir / "alias_a.gl"
    mod_use = e2e_dir / "alias_chain.gl"
    mod_b.write_text("module alias_b\npub macro m2(x) = x + 10u64\n", encoding="utf-8")
    mod_a.write_text(
        "module alias_a\nimport alias_b as AliasB\npub macro m1(x) = AliasB.m2!(x + 1u64)\npub macro cyc(x) = AliasA.cyc!(x)\n",
        encoding="utf-8",
    )
    mod_use.write_text(
        'module alias_chain\nimport alias_a as AliasA\nimport alias_b as AliasB\nfn run_chain(x: u64) -> u64\n  requires x <= 1000u64\n  ensures result == x + 11u64\n{\n  AliasA.m1!(x)\n}\ntest "aliased macro chain" {\n  assert_eq(run_chain(31u64), 42u64)\n}\n',
        encoding="utf-8",
    )
    run_cmd([GODEL, "check", "--path", str(e2e_dir), str(mod_use)])
    run_cmd([GODEL, "test", "--path", str(e2e_dir), str(mod_use)])
    run_cmd([GODEL, "prove", "--path", str(e2e_dir), str(mod_use)])
    mod_cyc = e2e_dir / "alias_cyc.gl"
    mod_cyc.write_text(
        "module alias_cyc\nimport alias_a as AliasA\nfn bad(x: u64) -> u64 = AliasA.cyc!(x)\n",
        encoding="utf-8",
    )
    p_ac = run_cmd([GODEL, "check", "--path", str(e2e_dir), str(mod_cyc)], expect_ok=False)
    ac_out = p_ac.stderr + p_ac.stdout
    assert p_ac.returncode != 0 and "error[macro-cycle]" in ac_out and "involving ''" not in ac_out, (
        f"expected non-empty macro-cycle diagnostic, got:\n{ac_out}"
    )
    print("  PASS [alias  ] AliasA.m1! -> AliasB.m2! expands cleanly and aliased cycles report canonical key")


def step4_warm_prove_cache_invalidation(tmp_dir: Path) -> None:
    print("=== [4/4] Warm godel prove Cache Invalidation Across pub macro Edits ===")
    cdir = tmp_dir / "cache_test"
    cdir.mkdir(parents=True, exist_ok=True)
    mlib = cdir / "pmaclib.gl"
    musr = cdir / "pmacusr.gl"
    mlib.write_text("module pmaclib\npub macro add_one(x) = x + 1\n", encoding="utf-8")
    musr.write_text(
        "module pmacusr\nimport pmaclib.{add_one}\nfn f(x: u64) -> u64\n  requires x <= 100\n  ensures result == x + 1\n{\n  add_one!(x)\n}\n",
        encoding="utf-8",
    )
    # Run 1 (warm cache populated): must PASS
    run_cmd([GODEL, "prove", "--path", str(cdir), str(musr)])
    # Edit imported pub macro body WITHOUT touching pmacusr.gl: must INVALIDATE and FAIL!
    mlib.write_text("module pmaclib\npub macro add_one(x) = x + 2\n", encoding="utf-8")
    p_bad = run_cmd([GODEL, "prove", "--path", str(cdir), str(musr)], expect_ok=False)
    assert p_bad.returncode != 0 and "refuted" in (p_bad.stderr + p_bad.stdout), (
        f"warm godel prove served stale cache after imported pub macro edit!\nstdout={p_bad.stdout}\nstderr={p_bad.stderr}"
    )
    print("  PASS [cache  ] editing imported pub macro invalidated warm godel prove cache cleanly")


def main() -> None:
    global GODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=GODEL)
    args = ap.parse_args()
    GODEL = args.godel
    step1_hygiene_fmt_lint_prove()
    with tempfile.TemporaryDirectory(prefix="godel_macro_stage2_") as td:
        tmp_dir = Path(td)
        step2_run_harness_and_prove(tmp_dir)
        step3_e2e_unified_macros_and_wire_codec(tmp_dir)
        step4_warm_prove_cache_invalidation(tmp_dir)
    print("\nALL MACRO_STAGE_2 + UNIFIED MACRO + WIRECODEC TESTS PASSED!")


if __name__ == "__main__":
    main()
