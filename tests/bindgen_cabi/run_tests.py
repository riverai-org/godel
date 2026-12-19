#!/usr/bin/env python3
"""End-to-End Integration Suite for `godel bindgen` Complete C-ABI Support.

Validates:
  1. `godel bindgen tests/bindgen_cabi/cabi_demo.h --module cabi_demo -o <tmp>/cabi_demo.gl`
     produces zero-manual-edit bindings that pass:
       - `godel fmt --check`
       - `godel check --no-cache`
       - `godel lint --strict`
  2. Generated bindings emit all Complete C-ABI features:
       - `@[extern_c_variadic("...")]` for variadic C functions (`my_sum_varargs`, `my_fmt_buf`)
       - By-value `@[repr(C)]` struct params & returns (`PairI32`, `BigRecord` sret,
         `Vec3f` & `Complex64` HFAs, nested `TaggedPair`)
       - `@[extern_c_global("...")] fn <name>_addr() -> u64 ! FFI` for `extern` C globals
         (mutable, `const`, visibility-macro-prefixed, and global function pointer)
       - Function-pointer parameters (inline, typedef, `qsort`-style) and function-pointer
         return types (`int64_t (*pick_unary_cb(int))(int64_t)`) mapped to `u64`
       - >8-argument stack-overflow C functions (`sum10_i64`)
       - Standard typedefs, enums, fixed arrays, opaque pointers, `const char*` strings
       - Clean skip comments for genuinely unsupported C constructs (`union` by value,
         `long double`, bitfield structs, array-containing struct by value, `f32` variadic)
  3. Compiles `cabi_demo.c` into `libcabi_demo.so`, compiles a Gödel driver importing the
     generated `cabi_demo` bindings via `godel build --dyn`, executes it against the real
     `.so`, and asserts exact runtime outputs for EVERY feature.
  4. Regression check on `tests/c_bindgen/{mini_kv.h,img_filter.h,kv_app.gl}`: generated
     bindings pass `fmt --check`, `check --no-cache`, `lint --strict`, and `kv_app.gl`
     proves (`godel prove`), links against `mini_kv.c` + `img_filter.c`, and executes cleanly.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel")))
TEST_DIR = ROOT / "tests" / "bindgen_cabi"
LEGACY_DIR = ROOT / "tests" / "c_bindgen"

DRIVER_GL = """\
module cabi_driver
import std.dynlib.*
import std.io.*
import std.sync.*
import std.text.*
import std.vec.*
import cabi_demo.*

@[extern_c_variadic("my_sum_varargs")]
fn my_sum_varargs_4(count: i32, a0: i64, a1: i64, a2: i64, a3: i64) -> i64 ! FFI

@[extern_c_variadic("my_fmt_buf")]
fn my_fmt_buf_sif(buf: u64, cap: usize, fmt: u64, s: u64, n: i32, x: f64) -> i32 ! FFI

fn bytes_match(buf: Vec<u8>, n: usize, expected: str) -> bool {
  let eb = expected.as_bytes
  if n != eb.len or n > buf.len {
    return false
  }
  for i in 0..n {
    if buf[i] != eb[i] {
      return false
    }
  }
  true
}

fn main() ! {IO, Alloc, FFI} {
  let consts_ok = CABI_MAGIC == 0xcafe1234 and
    CABI_ERR_BAD == -7 and CABI_FLAG_ALL == 5 and CABI_KIND_VECTOR == 2 and CABI_KIND_ERR == -1
  let p = pair_add({ a: -10, b: 1000 }, 25, 234)
  let pair_ok = p.a == 15 and p.b == 1234
  let br = big_transform({ tag: 5, id: 100, flags: 20, crc: 0x12345678, payload: -50 }, 9, 125)
  let big_ok =
    br.tag == 14 and br.id == 320 and br.flags == 25 and br.crc == 0x12cb5687 and br.payload == 75
  let v3 = vec3f_scale_add({ x: 1.5, y: -2.0, z: 4.0 }, 2.0, { x: 0.5, y: 1.0, z: -3.0 })
  let v3_ok = v3.x == 3.5 and v3.y == -3.0 and v3.z == 5.0
  let cm = complex_mul({ re: 3.0, im: 4.0 }, { re: 2.0, im: -5.0 })
  let cm_ok = cm.re == 26.0 and cm.im == -7.0
  let tp = tagged_pair_bump(
    { pair: { a: 7, b: 200 }, kind: CABI_KIND_SCALAR, flags: CABI_FLAG_A as u32 },
    13,
  )
  let tp_ok = tp.pair.a == 20 and tp.pair.b == 201 and tp.kind == CABI_KIND_VECTOR and tp.flags == 5
  let s10 = sum10_i64(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
  let s10_ok = s10 == 385
  let vsum0 = my_sum_varargs(0)
  let vsum4 = my_sum_varargs_4(4, 10, 20, -5, 100)
  var fbuf0: Vec<u8> = Vec.filled(64, 0)
  let fn0 = my_fmt_buf(slice_ptr(fbuf0[..]), 64, slice_ptr(b"fixed-varargs\\0"))
  var fbuf1: Vec<u8> = Vec.filled(64, 0)
  let fn1 = my_fmt_buf_sif(
    slice_ptr(fbuf1[..]),
    64,
    slice_ptr(b"%s:%d:%.2f\\0"),
    slice_ptr(b"cabi\\0"),
    77,
    2.5,
  )
  let var_ok = vsum0 == 0 and
    vsum4 == 125 and
      fn0 == 13 and
        bytes_match(fbuf0, 13, "fixed-varargs") and
          fn1 == 12 and bytes_match(fbuf1, 12, "cabi:77:2.50")
  let cnt_ptr = my_c_counter_addr()
  let g0 = ffi_read_u64(cnt_ptr)
  ffi_write_u64(cnt_ptr, 2500)
  let scale_ptr = my_c_scale_addr()
  let sc0 = ffi_read_u64(scale_ptr)
  ffi_write_u64(scale_ptr, 3)
  let g1 = counter_add(11)
  let g2 = ffi_read_u64(cnt_ptr)
  let magic_v = ffi_read_u64(my_c_magic_addr())
  let hook_fp = ffi_read_u64(my_c_hook_addr())
  let hook_res = apply_cb(42, hook_fp)
  let glob_ok = g0 == 1000 and
    sc0 == 7 and g1 == 2533 and g2 == 2533 and magic_v == 0xdeadbeefcafe0001 and hook_res == -42
  let cb_sq = pick_unary_cb(1)
  let cb_dbl = pick_typedef_cb(2)
  let r_sq = apply_cb(9, cb_sq)
  let r_dbl = apply_typedef_cb(20, cb_dbl)
  var arr: Vec<i64> = Vec.with_capacity(5)
  arr.push(30)
  arr.push(-5)
  arr.push(100)
  arr.push(7)
  arr.push(0)
  sort_i64_with_cmp(slice_ptr(arr[..]), 5, get_i64_cmp(0))
  let asc_ok = arr[0] == -5 and arr[1] == 0 and arr[2] == 7 and arr[3] == 30 and arr[4] == 100
  sort_i64_with_cmp(slice_ptr(arr[..]), 5, get_i64_cmp(1))
  let desc_ok = arr[0] == 100 and arr[1] == 30 and arr[2] == 7 and arr[3] == 0 and arr[4] == -5
  let cb_ok = r_sq == 81 and r_dbl == 41 and asc_ok and desc_ok
  let eng = engine_new(slice_ptr(b"godel-cabi\\0"))
  let elen = engine_name_len(eng)
  engine_free(eng)
  let sample_bytes = b"ABCD"
  let csum = checksum_fixed_arr(slice_ptr(sample_bytes), 4)
  let exp_csum: u32 = ((65 * 31 + 66) * 31 + 67) * 31 + 68
  let uptr = ptr_to_union_ok()
  let hdr: WireHeader = { magic: 0xcafe1234, label: [1, 2, 3, 4, 5, 6, 7, 8] }
  let misc_ok = eng != 0 and
    elen == 10 and csum == exp_csum and uptr != 0 and hdr.magic == 0xcafe1234 and hdr.label[7] == 8
  if consts_ok and
    pair_ok and
      big_ok and v3_ok and cm_ok and tp_ok and s10_ok and var_ok and glob_ok and cb_ok and misc_ok {
    print_str("BINDGEN_CABI_E2E_OK ")
    for i in 0..12 { print_byte(fbuf1[i]) }
    print_byte(10)
  } else {
    print_str("BINDGEN_CABI_E2E_FAIL\\n")
    exit(1)
  }
}
"""


def run(cmd: list[str], cwd: Path = ROOT, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(str(c) for c in cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


def assert_contains(text: str, needle: str, label: str) -> None:
    if needle not in text:
        raise AssertionError(
            f"Missing expected snippet ({label}): {needle!r}\n--- generated ---\n{text}"
        )


def main() -> None:
    assert GODEL.exists(), f"missing {GODEL}"
    cc = shutil.which("cc") or shutil.which("gcc") or "/usr/bin/gcc"

    base_tmp = os.environ.get("TMPDIR", "/tmp")
    tmp = Path(tempfile.mkdtemp(prefix="godel-bindgen-cabi.", dir=base_tmp))
    try:
        print("=== Complete C-ABI `godel bindgen` End-to-End Integration Suite ===")

        # 1. Compile C shared library
        print("[1/6] Compiling cabi_demo.c -> libcabi_demo.so...")
        so_path = tmp / "libcabi_demo.so"
        run([
            cc, "-O2", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-Wl,-soname,libcabi_demo.so",
            str(TEST_DIR / "cabi_demo.c"), "-o", str(so_path),
        ])

        # 2. Run `./bin/godel bindgen` on cabi_demo.h
        print("[2/6] Running `godel bindgen` on cabi_demo.h...")
        gen_gl = tmp / "cabi_demo.gl"
        run([str(GODEL), "bindgen", str(TEST_DIR / "cabi_demo.h"), "--module", "cabi_demo", "-o", str(gen_gl)])
        gen_text = gen_gl.read_text()

        # Verify generated declarations
        assert_contains(gen_text, "module cabi_demo\n", "module header")
        assert_contains(gen_text, "pub const CABI_MAGIC: u64 = 0xcafe1234\n", "hex #define")
        assert_contains(gen_text, "pub const CABI_ERR_BAD: i64 = -7\n", "neg #define")
        assert_contains(gen_text, "pub const CABI_FLAG_ALL: u64 = 5\n", "bitmask #define")
        assert_contains(gen_text, "pub type cabi_kind_t = i32\n", "enum typedef")
        assert_contains(gen_text, "pub const CABI_KIND_VECTOR: i32 = 2\n", "enum value")
        assert_contains(gen_text, "@[repr(C)]\npub struct PairI32 {\n", "PairI32 struct")
        assert_contains(gen_text, "@[repr(C)]\npub struct BigRecord {\n", "BigRecord struct")
        assert_contains(gen_text, "@[repr(C)]\npub struct Vec3f {\n", "Vec3f struct")
        assert_contains(gen_text, "@[repr(C)]\npub struct Complex64 {\n", "Complex64 struct")
        assert_contains(gen_text, "@[repr(C)]\npub struct TaggedPair {\n  pair: PairI32\n  kind: cabi_kind_t\n  flags: cabi_flags_t\n}\n", "Nested TaggedPair struct with enum/typedef fields")
        assert_contains(gen_text, "  label: [u8; 8]\n", "fixed array field")
        assert_contains(gen_text, "// C bitfield struct cabi_bitfield_s", "bitfield struct emitted with raw backing")
        assert_contains(gen_text, "pub type cabi_unary_fn = u64\n", "fn-ptr typedef")
        assert_contains(gen_text, "pub type cabi_engine_t = u64\n", "opaque struct typedef")

        # External C globals
        assert_contains(gen_text, '@[extern_c_global("my_c_counter")]\npub fn my_c_counter_addr() -> u64 ! FFI\n', "mutable extern global")
        assert_contains(gen_text, '@[extern_c_global("my_c_magic")]\npub fn my_c_magic_addr() -> u64 ! FFI\n', "const extern global")
        assert_contains(gen_text, '@[extern_c_global("my_c_scale")]\npub fn my_c_scale_addr() -> u64 ! FFI\n', "macro-prefixed extern global")
        assert_contains(gen_text, '@[extern_c_global("my_c_hook")]\npub fn my_c_hook_addr() -> u64 ! FFI\n', "fn-ptr extern global")

        # Variadics (with explicit fixed-param count for Apple Silicon ARM64 parity)
        assert_contains(gen_text, '@[extern_c_variadic("my_sum_varargs",1)]\npub fn my_sum_varargs(count: i32) -> i64 ! FFI\n', "variadic my_sum_varargs")
        assert_contains(gen_text, '@[extern_c_variadic("my_fmt_buf",3)]\npub fn my_fmt_buf(buf: u64, cap: usize, fmt: u64) -> i32 ! FFI\n', "variadic my_fmt_buf")

        # By-value structs, >8 args, fn pointers
        assert_contains(gen_text, '@[extern_c("pair_add")]\npub fn pair_add(p: PairI32, da: i32, db: i64) -> PairI32 ! FFI\n', "by-val PairI32")
        assert_contains(gen_text, '@[extern_c("big_transform")]\npub fn big_transform(r: BigRecord, dtag: u8, dpayload: i64) -> BigRecord ! FFI\n', "by-val BigRecord sret")
        assert_contains(gen_text, '@[extern_c("vec3f_scale_add")]\npub fn vec3f_scale_add(v: Vec3f, s: f32, bias: Vec3f) -> Vec3f ! FFI\n', "by-val Vec3f HFA")
        assert_contains(gen_text, '@[extern_c("complex_mul")]\npub fn complex_mul(a: Complex64, b: Complex64) -> Complex64 ! FFI\n', "by-val Complex64 HFA")
        assert_contains(gen_text, '@[extern_c("tagged_pair_bump")]\npub fn tagged_pair_bump(tp: TaggedPair, da: i32) -> TaggedPair ! FFI\n', "by-val nested TaggedPair")
        assert_contains(gen_text, '@[extern_c("sum10_i64")]\npub fn sum10_i64(\n  a0: i64,\n  a1: i64,\n  a2: i64,\n  a3: i64,\n  a4: i64,\n  a5: i64,\n  a6: i64,\n  a7: i64,\n  a8: i64,\n  a9: i64,\n) -> i64 ! FFI\n', "10-arg stack overflow")
        assert_contains(gen_text, '@[extern_c("apply_cb")]\npub fn apply_cb(x: i64, fn_: u64) -> i64 ! FFI\n', "inline fn-ptr param with escaped `fn` keyword")
        assert_contains(gen_text, '@[extern_c("apply_typedef_cb")]\npub fn apply_typedef_cb(x: i64, fn_: u64) -> i64 ! FFI\n', "typedef fn-ptr param")
        assert_contains(gen_text, '@[extern_c("pick_unary_cb")]\npub fn pick_unary_cb(kind: i32) -> u64 ! FFI\n', "fn-ptr return type")
        assert_contains(gen_text, '@[extern_c("pick_typedef_cb")]\npub fn pick_typedef_cb(kind: i32) -> u64 ! FFI\n', "typedef fn-ptr return type")
        assert_contains(gen_text, '@[extern_c("sort_i64_with_cmp")]\npub fn sort_i64_with_cmp(arr: u64, n: usize, cmp: u64) ! FFI\n', "qsort-style fn-ptr param")
        assert_contains(gen_text, '@[extern_c("get_i64_cmp")]\npub fn get_i64_cmp(descending: i32) -> u64 ! FFI\n', "qsort-style fn-ptr return")
        assert_contains(gen_text, '@[extern_c("ptr_to_union_ok")]\npub fn ptr_to_union_ok() -> u64 ! FFI\n', "pointer to union mapped to u64")
        assert_contains(gen_text, "// skipped function unsupported_union_ret: by-value union `cabi_raw_u` not supported by C ABI\n", "by-val union skipped")
        assert_contains(gen_text, "// skipped function unsupported_ldbl: C long double\n", "long double skipped")
        assert_contains(gen_text, "// skipped function unsupported_arr_struct_byval: by-value struct `WireHeader` has fields not supported by C ABI\n", "array-struct by-val skipped")
        assert_contains(gen_text, "// skipped function unsupported_var_f32: unpromoted f32 parameter not supported by @[extern_c_variadic]\n", "unpromoted f32 variadic skipped")

        # 3. Verify zero-manual-edit fmt --check, check, and lint --strict on generated cabi_demo.gl
        print("[3/6] Verifying generated cabi_demo.gl (`fmt --check`, `check --no-cache`, `lint --strict`)...")
        run([str(GODEL), "fmt", "--check", str(gen_gl)])
        run([str(GODEL), "check", "--no-cache", str(gen_gl)])
        run([str(GODEL), "lint", "--strict", str(gen_gl)])

        # 4. Build Gödel driver against generated bindings + libcabi_demo.so
        print("[4/6] Building Gödel driver against generated cabi_demo.gl + libcabi_demo.so...")
        driver_gl = tmp / "cabi_driver.gl"
        driver_gl.write_text(DRIVER_GL)
        run([str(GODEL), "fmt", "--check", str(driver_gl)])
        run([str(GODEL), "check", "--no-cache", "--path", str(tmp), str(driver_gl)])
        driver_bin = tmp / "cabi_driver"
        run([
            str(GODEL), "build", "--no-cache", "--dyn",
            "--path", str(tmp),
            "-L", str(tmp), "-l", "cabi_demo", "--rpath", str(tmp),
            str(driver_gl), "-o", str(driver_bin),
        ])

        # 5. Execute native binary and assert exact runtime outputs
        print("[5/6] Executing native binary against libcabi_demo.so...")
        out = run([str(driver_bin)]).stdout.strip()
        assert out == "BINDGEN_CABI_E2E_OK cabi:77:2.50", f"Unexpected output: {out!r}"
        print(f"  PASS: {out}")

        # 6. Regression test against tests/c_bindgen/{mini_kv.h,img_filter.h,kv_app.gl}
        print("[6/6] Regression-checking tests/c_bindgen/{mini_kv.h,img_filter.h,kv_app.gl}...")
        mini_kv_gl = tmp / "mini_kv.gl"
        img_filter_gl = tmp / "img_filter.gl"
        run([str(GODEL), "bindgen", str(LEGACY_DIR / "mini_kv.h"), "-o", str(mini_kv_gl)])
        run([str(GODEL), "bindgen", str(LEGACY_DIR / "img_filter.h"), "-o", str(img_filter_gl)])
        kv_gen_text = mini_kv_gl.read_text()
        assert_contains(kv_gen_text, '@[extern_c_variadic("kv_debug_log",1)]\npub fn kv_debug_log(fmt: u64) -> i32 ! FFI\n', "mini_kv variadic now emitted")
        run([str(GODEL), "fmt", "--check", str(mini_kv_gl), str(img_filter_gl)])
        run([str(GODEL), "check", "--no-cache", str(mini_kv_gl)])
        run([str(GODEL), "check", "--no-cache", str(img_filter_gl)])
        run([str(GODEL), "lint", "--strict", str(mini_kv_gl)])
        run([str(GODEL), "lint", "--strict", str(img_filter_gl)])
        run([str(GODEL), "check", "--no-cache", "--path", str(tmp), str(LEGACY_DIR / "kv_app.gl")])
        prove_res = run([str(GODEL), "prove", "--no-cache", "--path", str(tmp), str(LEGACY_DIR / "kv_app.gl")])
        assert "verified" in prove_res.stdout, prove_res.stdout

        kv_app_o = tmp / "kv_app.o"
        mini_kv_o = tmp / "mini_kv.o"
        img_filter_o = tmp / "img_filter.o"
        kv_bin = tmp / "kv_app_bin"
        run([str(GODEL), "build", "--no-cache", "--path", str(tmp), str(LEGACY_DIR / "kv_app.gl"), "--emit", "obj", "-o", str(kv_app_o)])
        run([cc, "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(LEGACY_DIR / "mini_kv.c"), "-o", str(mini_kv_o)])
        run([cc, "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(LEGACY_DIR / "img_filter.c"), "-o", str(img_filter_o)])
        run([cc, str(kv_app_o), str(mini_kv_o), str(img_filter_o), "-o", str(kv_bin)])
        kv_out = run([str(kv_bin)]).stdout.strip()
        assert "BINDGEN_E2E_PASS: kv_count=2 crc=0xcbf43926" in kv_out, f"Unexpected kv_app output: {kv_out!r}"
        print(f"  PASS: {kv_out}")

        # 7. Review regression tests: Findings #1, #2, #5, #6, #7
        print("[7/7] Review regressions (ptr-typedef tag shadow, TLS globals, global/fn collision, alias f32 variadic, qualified alias)...")
        reg_h = tmp / "rev_reg.h"
        reg_c = tmp / "rev_reg.c"
        reg_so = tmp / "librev_reg.so"
        reg_h.write_text(
            "#include <stdint.h>\n"
            "struct Handle { long a; long b; long c; };\n"
            "typedef struct Handle *Handle;\n"
            "typedef Handle H2;\n"
            "struct Box { Handle h; H2 h2; long tag; };\n"
            "struct Row { long value; };\n"
            "typedef struct Row Row[2];\n"
            "enum Mode { MODE_A = 10, MODE_B = 20 };\n"
            "typedef enum Mode mode_t;\n"
            "union ModeUnion { enum Mode mode; int other; };\n"
            "struct ModeFlags { enum Mode mode:2; unsigned rest:6; };\n"
            "struct Wrapper { mode_t mode; long data; };\n"
            "Handle get_handle(void);\n"
            "int read_handle(Handle h);\n"
            "struct Handle make_value(long seed);\n"
            "struct Box get_box(void);\n"
            "int read_box(struct Box b);\n"
            "long sum_rows(Row r);\n"
            "int use_mode(mode_t value);\n"
            "struct Wrapper get_wrapper(void);\n"
            "extern _Thread_local unsigned long tls_counter;\n"
            "extern unsigned long _Thread_local tls_mid;\n"
            "extern enum Mode _Thread_local tls_enum;\n"
            "extern unsigned long clash_sym;\n"
            "unsigned long clash_sym_addr(void);\n"
        )
        reg_c.write_text(
            "#include \"rev_reg.h\"\n"
            "static struct Handle g_h = { 77, 88, 99 };\n"
            "Handle get_handle(void) { return &g_h; }\n"
            "int read_handle(Handle h) { return h ? (int)h->a : -1; }\n"
            "struct Handle make_value(long seed) { struct Handle r = { seed, seed + 1, seed + 2 }; return r; }\n"
            "struct Box get_box(void) { struct Box b = { &g_h, &g_h, 500 }; return b; }\n"
            "int read_box(struct Box b) { return (b.h ? (int)b.h->a : -1) + (b.h2 ? (int)b.h2->b : -1) + (int)b.tag; }\n"
            "long sum_rows(Row r) { return r[0].value + r[1].value; }\n"
            "int use_mode(mode_t value) { return (int)value + 1; }\n"
            "struct Wrapper get_wrapper(void) { struct Wrapper w = { MODE_B, 42 }; return w; }\n"
            "_Thread_local unsigned long tls_counter = 99;\n"
            "_Thread_local unsigned long tls_mid = 101;\n"
            "_Thread_local enum Mode tls_enum = MODE_A;\n"
            "unsigned long clash_sym = 555;\n"
            "unsigned long clash_sym_addr(void) { return 123; }\n"
        )
        run([cc, "-O2", "-fPIC", "-shared", str(reg_c), "-o", str(reg_so)])
        reg_gl = tmp / "rev_reg.gl"
        run([str(GODEL), "bindgen", str(reg_h), "-o", str(reg_gl)])
        reg_txt = reg_gl.read_text()
        assert_contains(reg_txt, '@[extern_c("get_handle")]\npub fn get_handle() -> u64 ! FFI\n', "Finding #1: Handle ptr typedef stays u64")
        assert_contains(reg_txt, '@[extern_c("read_handle")]\npub fn read_handle(h: u64) -> i32 ! FFI\n', "Finding #1: Handle param stays u64")
        assert_contains(reg_txt, '@[extern_c("make_value")]\npub fn make_value(seed: i64) -> Handle ! FFI\n', "R2 P1 #1: explicit struct Handle tag stays by-value struct")
        assert_contains(reg_txt, "@[repr(C)]\npub struct Box {\n  h: u64\n  h2: H2\n  tag: i64\n}\n", "R2 P1 #2 / R3 P1 #1: Box fields")
        assert_contains(reg_txt, "pub type H2 = u64\n", "R3 P1 #1: chained typedef H2 -> Handle resolves to u64 pointer")
        assert_contains(reg_txt, '@[extern_c("sum_rows")]\npub fn sum_rows(r: u64) -> i64 ! FFI\n', "R3 P1 #2: same-name array typedef decays param to u64")
        assert_contains(reg_txt, '@[extern_c("use_mode")]\npub fn use_mode(value: i32) -> i32 ! FFI\n', "R3 P2 #3: separate enum typedef emitted")
        assert_contains(reg_txt, '@[extern_c("get_wrapper")]\npub fn get_wrapper() -> Wrapper ! FFI\n', "R3 P2 #3: struct containing enum typedef emitted")
        assert_contains(reg_txt, "pub fn ModeUnion.read_mode(u: ModeUnion) -> i32", "R4 P2: enum union accessor emitted")
        assert_contains(reg_txt, "pub fn ModeUnion.write_mode(mut u: ModeUnion, val: i32)", "R4 P2: enum union writer emitted")
        assert_contains(reg_txt, "pub struct ModeFlags {", "R4 P2: enum bitfield struct emitted")
        assert "tls_counter" not in reg_txt and "tls_mid" not in reg_txt and "tls_enum" not in reg_txt and "_Thread_local" not in reg_txt, f"Finding #2 / R2 P2 #3 / R3 P2 #4: TLS globals must not be emitted:\n{reg_txt}"
        assert_contains(reg_txt, '@[extern_c_global("clash_sym")]\npub fn clash_sym_global_addr() -> u64 ! FFI\n', "Finding #5: disambiguated global getter")
        assert_contains(reg_txt, '@[extern_c("clash_sym_addr")]\npub fn clash_sym_addr() -> u64 ! FFI\n', "Finding #5: real C fn preserved")
        run([str(GODEL), "fmt", "--check", str(reg_gl)])
        run([str(GODEL), "check", "--no-cache", str(reg_gl)])
        reg_drv = tmp / "rev_drv.gl"
        reg_drv.write_text(
            "module main\n"
            "import std.io.*\n"
            "import std.sync.*\n"
            "import std.dynlib.*\n"
            "import rev_reg.*\n"
            "fn main() ! {IO, FFI} {\n"
            "  let hv = read_handle(get_handle())\n"
            "  let mv = make_value(10)\n"
            "  let bv = read_box(get_box())\n"
            "  var rows: [i64; 2] = [7, 13]\n"
            "  let sr = sum_rows(slice_ptr(rows[..]))\n"
            "  let w = get_wrapper()\n"
            "  let um = use_mode(w.mode)\n"
            "  let fnv = clash_sym_addr()\n"
            "  let gv = ffi_read_u64(clash_sym_global_addr())\n"
            "  println(f\"REV_BINDGEN_OK h={hv} mv={mv.a + mv.b + mv.c} bv={bv} sr={sr} um={um} wd={w.data_} fn={fnv} g={gv}\")\n"
            "}\n"
        )
        reg_bin = tmp / "rev_drv_bin"
        run([str(GODEL), "build", "--no-cache", "--dyn", "--path", str(tmp), "-L", str(tmp), "-l", "rev_reg", "--rpath", str(tmp), str(reg_drv), "-o", str(reg_bin)])
        rout = run([str(reg_bin)]).stdout.strip()
        assert rout == "REV_BINDGEN_OK h=77 mv=33 bv=665 sr=20 um=21 wd=42 fn=123 g=555", f"Unexpected review regression output: {rout!r}"

        # R2 P2 #4: malformed / hex / out-of-range variadic fixed counts rejected at check time
        for bad_name, bad_attr in [
            ("hex_var", '@[extern_c_variadic("custom_two", 0x2)]'),
            ("oob_var", '@[extern_c_variadic("custom_two", 9)]'),
            ("alpha_var", '@[extern_c_variadic("custom_two", foo)]'),
        ]:
            bf = tmp / f"{bad_name}.gl"
            bf.write_text(f"module {bad_name}\n{bad_attr}\nfn f(a: u64, b: u64, c: u64) -> u64 ! FFI\n")
            rb = subprocess.run([str(GODEL), "check", "--no-cache", str(bf)], capture_output=True, text=True)
            assert rb.returncode != 0, f"R2 P2 #4: {bad_attr} must be rejected!"

        # Finding #6: type Small = f32 rejected in @[extern_c_variadic]
        f32_bad = tmp / "bad_var_alias.gl"
        f32_bad.write_text(
            "module bad_var_alias\n"
            "type Small = f32\n"
            '@[extern_c_variadic("snprintf", 3)]\n'
            "fn bad_sn(buf: u64, cap: usize, fmt: u64, x: Small) -> i32 ! FFI\n"
        )
        r_bad = subprocess.run([str(GODEL), "check", "--no-cache", str(f32_bad)], capture_output=True, text=True)
        assert r_bad.returncode != 0 and "f32" in (r_bad.stdout + r_bad.stderr), f"Finding #6 failed: {r_bad.stdout} {r_bad.stderr}"

        # Finding #7: qualified alias T.Handle resolves in module T, not local Handle
        (tmp / "mod_t.gl").write_text("module mod_t\npub type Handle = u64\npub type BadHandle = Vec<u64>\n")
        q_ok = tmp / "qual_ok.gl"
        q_ok.write_text(
            "module qual_ok\n"
            "import mod_t as T\n"
            "type Handle = Vec<u64>\n"
            '@[extern_c("take_h")]\n'
            "fn take_h(h: T.Handle) -> i32 ! FFI\n"
        )
        run([str(GODEL), "check", "--no-cache", "--path", str(tmp), str(q_ok)])
        q_bad = tmp / "qual_bad.gl"
        q_bad.write_text(
            "module qual_bad\n"
            "import mod_t as T\n"
            "type BadHandle = i64\n"
            '@[extern_c("take_bad")]\n'
            "fn take_bad(h: T.BadHandle) -> i32 ! FFI\n"
        )
        r_qbad = subprocess.run([str(GODEL), "check", "--no-cache", "--path", str(tmp), str(q_bad)], capture_output=True, text=True)
        assert r_qbad.returncode != 0, f"Finding #7 failed: T.BadHandle (Vec<u64>) should have been rejected!"
        print("  PASS: Findings #1, #2, #5, #6, #7 verified")

        # 8. Deep + declaration-order-independent union/bitfield transitive closure regression
        print("[8/8] Deep + order-independent union/bitfield transitive closure (top-down & bottom-up)...")
        def make_deep_topdown(deep_first: bool) -> str:
            lines = ["struct S32 { char a; double b; };"]
            for i in reversed(range(32)):
                lines.append(f"struct S{i} {{ struct S{i + 1} x; }};")
            if deep_first:
                lines.append("union Deep { struct S0 x; };")
                lines.append("union Shallow { struct S31 x; };")
            else:
                lines.append("union Shallow { struct S31 x; };")
                lines.append("union Deep { struct S0 x; };")
            lines.append("struct S32 use_leaf(struct S32 x);")
            return "\n".join(lines) + "\n"

        td_outs: dict[str, str] = {}
        for tag, df in [("deep_first", True), ("shallow_first", False)]:
            td_h = tmp / f"closure_{tag}.h"
            td_gl = tmp / f"closure_{tag}.gl"
            td_h.write_text(make_deep_topdown(df))
            run([str(GODEL), "bindgen", str(td_h), "--module", f"closure_{tag}", "-o", str(td_gl)])
            txt = td_gl.read_text()
            td_outs[tag] = txt
            assert_contains(txt, "// C struct S32 (size = 16, align = 8; exact C-layout raw backing)\n", f"{tag}: S32 raw backing")
            assert_contains(txt, "pub fn S32.read_a(s: S32) -> u8", f"{tag}: S32.read_a")
            assert_contains(txt, "pub fn S32.read_b(s: S32) -> f64", f"{tag}: S32.read_b")
            assert_contains(txt, "// skipped function use_leaf: by-value struct `S32` has fields not supported by C ABI\n", f"{tag}: use_leaf skipped")
            run([str(GODEL), "check", "--no-cache", str(td_gl)])
            run([str(GODEL), "lint", "--strict", str(td_gl)])

        s_df = td_outs["deep_first"].split("// Structs\n", 1)[1]
        s_sf = td_outs["shallow_first"].split("// Structs\n", 1)[1]
        assert s_df == s_sf, "Top-down closure output must be independent of (Deep, Shallow) vs (Shallow, Deep) order!"

        # Bottom-up depth-35 chain: Outer0 -> ... -> Outer35 -> LeafU + typedef sibling inside Outer0
        bu_h = tmp / "closure_bottom_up.h"
        bu_gl = tmp / "closure_bottom_up.gl"
        bu_lines = [
            "union LeafU { int a; double b; };",
            "typedef union LeafU LeafUAlias;",
            "struct Sibling { char tag; double payload; };",
            "typedef struct Sibling SibAlias;",
            "struct Outer35 { char pad; LeafUAlias u; };",
        ]
        for i in reversed(range(1, 35)):
            bu_lines.append(f"struct Outer{i} {{ char pad; struct Outer{i + 1} x; }};")
        bu_lines.append("struct Outer0 { SibAlias sib; struct Outer1 x; };")
        bu_lines.append("struct Sibling use_sibling(struct Sibling s);")
        bu_lines.append("struct Outer0 use_outer0(struct Outer0 x);")
        bu_lines.append("struct Outer35 use_outer35(struct Outer35 x);")
        bu_h.write_text("\n".join(bu_lines) + "\n")
        run([str(GODEL), "bindgen", str(bu_h), "--module", "closure_bottom_up", "-o", str(bu_gl)])
        bu_txt = bu_gl.read_text()
        assert_contains(bu_txt, "// C struct Sibling (size = 16, align = 8; exact C-layout raw backing)\n", "bottom-up: Sibling raw backing via Outer0->...->Outer35->LeafU")
        assert_contains(bu_txt, "// C struct Outer35 (size = 16, align = 8; exact C-layout raw backing)\n", "bottom-up: Outer35 raw backing")
        assert_contains(bu_txt, "pub struct Outer0 {", "bottom-up: Outer0 emitted with exact zero-fuel layout")
        assert_contains(bu_txt, "// skipped function use_sibling: by-value struct `Sibling` has fields not supported by C ABI\n", "bottom-up: use_sibling skipped")
        assert_contains(bu_txt, "// skipped function use_outer0:", "bottom-up: use_outer0 skipped")
        assert_contains(bu_txt, "// skipped function use_outer35:", "bottom-up: use_outer35 skipped")
        run([str(GODEL), "check", "--no-cache", str(bu_gl)])
        run([str(GODEL), "lint", "--strict", str(bu_gl)])
        print("  PASS: deep top-down (order-independent) & bottom-up (depth-35 + typedef) closure verified")

        print("=== ALL COMPLETE C-ABI BINDGEN E2E TESTS PASSED ===")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
