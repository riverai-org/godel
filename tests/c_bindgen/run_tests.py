#!/usr/bin/env python3
"""End-to-end validation suite for pure-Godel `godelc/cli/bindgen.gl`.

Tests:
  1. Builds a standalone pure-Godel bindgen runner in `$TMPDIR` importing `godelc.cli.bindgen`
     (without modifying `godelc/boot/godel.gdl`).
  2. Runs `run_cli_bindgen` on `mini_kv.h` and `img_filter.h` (both `-o FILE`, stdout,
     `--module NAME`, and missing-file error reporting).
  3. Verifies zero-manual-edit compliance:
       - `./bin/godel fmt --check` passes on all generated `.gdl` files.
       - `./bin/godel check --no-cache` passes on all generated `.gdl` files.
  4. Checks all generated declarations (constants, hex, negative i64, bitmask `#define`,
     enums, `@[repr(C)]`, `@[repr(C, packed)]`, fixed 1D/2D arrays, reserved keyword escaping,
     opaque handles, typedef chains, `@[extern_c("...")] ... ! FFI`, skipped variadic / inline).
  5. Verifies `tests/c_bindgen/kv_app.gdl` (which imports the generated bindings and provides
     safe refined wrappers over `! FFI`) with `./bin/godel check` AND `./bin/godel prove`!
  6. Compiles `kv_app.gdl` with `./bin/godel build --emit obj`, compiles `mini_kv.c` and
     `img_filter.c` with `/usr/bin/gcc -O2 -Wall -Wextra -Werror -c`, links them into a
     native AArch64 executable, and runs it end-to-end with verified output!
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel")))
GCC = Path("/usr/bin/gcc")
TEST_DIR = ROOT / "tests" / "c_bindgen"

RUNNER_GDL = r"""module bindgen_runner
import std.io.*
import std.slice.*
import std.text.*
import std.vec.*
import godelc.cli.bindgen.{run_cli_bindgen}

fn main() ! {IO, Alloc, Div} {
  let argc = arg_count()
  if argc < 1 {
    eprint_str("usage: bindgen_runner <header.h> [--module NAME] [-o OUT]\n")
    exit(2)
  }
  let hdr = Vec.from_slice(arg(0).as_bytes())
  var mod_opt: Vec<u8>? = None
  var out_opt: Vec<u8>? = None
  var i: usize = 1
  while i < argc {
    let a = arg(i)
    if a.as_bytes().eq("--module".as_bytes()) and i + 1 < argc {
      mod_opt = Some(Vec.from_slice(arg(i + 1).as_bytes()))
      i = i + 2
    } else if a.as_bytes().eq("-o".as_bytes()) and i + 1 < argc {
      out_opt = Some(Vec.from_slice(arg(i + 1).as_bytes()))
      i = i + 2
    } else {
      i = i + 1
    }
  }
  let rc = run_cli_bindgen(hdr, mod_opt, out_opt, false)
  if rc != 0 { exit(rc as u8) }
}
"""


def run_cmd(cmd, cwd=ROOT, expect_ok=True):
    res = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if expect_ok and res.returncode != 0:
        print(f"COMMAND FAILED ({res.returncode}): {' '.join(str(c) for c in cmd)}", file=sys.stderr)
        if res.stdout:
            print("--- stdout ---\n" + res.stdout, file=sys.stderr)
        if res.stderr:
            print("--- stderr ---\n" + res.stderr, file=sys.stderr)
        sys.exit(1)
    return res


def assert_contains(text, needle, label):
    if needle not in text:
        print(f"ASSERTION FAILED ({label}): expected substring not found:\n  {needle!r}", file=sys.stderr)
        print("--- generated text ---\n" + text, file=sys.stderr)
        sys.exit(1)


def assert_not_contains(text, needle, label):
    if needle in text:
        print(f"ASSERTION FAILED ({label}): unexpected substring found:\n  {needle!r}", file=sys.stderr)
        print("--- generated text ---\n" + text, file=sys.stderr)
        sys.exit(1)


EDGE_HEADER = r"""#pragma once
/* Edge-case C header stress test */
#if defined(__cplusplus)
extern "C" {
#endif

#define EDGE_DEC 100
#define EDGE_HEX 0xCAFEBABEULL
#define EDGE_OCT 0755
#define EDGE_BIN 0b10110
#define EDGE_CHAR 'A'
#define EDGE_NEG (-42)
#define EDGE_CAST ((uint32_t)7)
#define EDGE_EXPR \
    ((EDGE_DEC + 28) * 2)

struct fwd_rec;
struct fwd_rec {
    unsigned char uc;
    signed char sc;
    unsigned short us;
    short ss;
    unsigned int ui;
    int si;
    unsigned long ul;
    long sl;
    unsigned long long ull;
    long long sll;
    size_t sz;
    ssize_t ssz;
    uintptr_t uptr;
    intptr_t iptr;
    float flt;
    double dbl;
    _Bool flag;
    struct fwd_rec *next;
};

int match(int let, int var, int def, int end, int mod, int fn);
int reg_cb(void *ctx, int (*cb)(void *ctx, int code)) __attribute__((nonnull(1)));
const volatile char *get_banner(const char *__restrict__ prefix) __attribute__((deprecated));
int too_many_args(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7, int a8);
struct fwd_rec by_value_ret(struct fwd_rec r);

#if defined(__cplusplus)
}
#endif
"""


def main():
    assert GODEL.exists(), f"missing {GODEL}"
    assert GCC.exists(), f"missing {GCC}"

    base_tmp = os.environ.get("TMPDIR", "/tmp")
    tmpd = Path(tempfile.mkdtemp(prefix="godel-bindgen-test.", dir=base_tmp))
    try:
        print("=== Pure-Godel C Header Importer (`godelc/cli/bindgen.gl`) E2E Suite ===")

        # 1. Check & format-check cli_bindgen.gl itself
        print("[1/9] Checking & fmt-checking godelc/cli/bindgen.gl...")
        run_cmd([GODEL, "fmt", "--check", "godelc/cli/bindgen.gl"])
        run_cmd([GODEL, "check", "--no-cache", "godelc/cli/bindgen.gl"])

        # 2. Build standalone bindgen runner in $TMPDIR
        print("[2/9] Building pure-Godel bindgen test runner in $TMPDIR...")
        runner_src = tmpd / "bindgen_runner.gl"
        runner_bin = tmpd / "bindgen_runner"
        runner_src.write_text(RUNNER_GDL)
        run_cmd([GODEL, "build", "--no-cache", "--path", str(ROOT), str(runner_src), "-o", str(runner_bin)])
        os.chmod(runner_bin, 0o755)

        # 3. Verify error handling on missing header
        print("[3/9] Testing missing-header error path & stdout/--module modes...")
        bad = run_cmd([runner_bin, str(tmpd / "does_not_exist.h")], expect_ok=False)
        assert bad.returncode != 0, "expected non-zero exit code for missing header"
        assert "cannot read C header" in bad.stderr, f"unexpected stderr: {bad.stderr!r}"

        # Test stdout + --module override
        stdout_res = run_cmd([runner_bin, str(TEST_DIR / "img_filter.h"), "--module", "custom.img_mod"])
        assert_contains(stdout_res.stdout, "module custom.img_mod\n", "custom module name")

        # 4. Generate bindings for mini_kv.h and img_filter.h
        print("[4/9] Running cli_bindgen on mini_kv.h and img_filter.h...")
        mini_kv_gdl = tmpd / "mini_kv.gl"
        img_filter_gdl = tmpd / "img_filter.gl"
        run_cmd([runner_bin, str(TEST_DIR / "mini_kv.h"), "-o", str(mini_kv_gdl)])
        run_cmd([runner_bin, str(TEST_DIR / "img_filter.h"), "-o", str(img_filter_gdl)])

        kv_text = mini_kv_gdl.read_text()
        img_text = img_filter_gdl.read_text()

        # Verify key generated idioms in mini_kv.gl
        assert_contains(kv_text, "module mini_kv\n", "mini_kv module")
        assert_contains(kv_text, "pub const KV_MAX_CAPACITY: u64 = 256\n", "decimal #define")
        assert_contains(kv_text, "pub const KV_MAGIC: u64 = 0x4b563031\n", "hex #define")
        assert_contains(kv_text, "pub const KV_ERR_NOMEM: i64 = -10\n", "negative #define")
        assert_contains(kv_text, "pub const KV_FLAG_ALL: u64 = 3\n", "bitmask expr #define")
        assert_contains(kv_text, "pub type kv_status_t = i32\n", "enum typedef")
        assert_contains(kv_text, "pub const KV_CREATED: i32 = 1\n", "sequential enum item")
        assert_contains(kv_text, "pub const KV_ERR_NOT_FOUND: i32 = -1\n", "negative enum item")
        assert_contains(kv_text, "@[repr(C)]\npub struct kv_header_t {\n", "repr(C) typedef struct")
        assert_contains(kv_text, "  tag: [u8; 8]\n", "#define-resolved array field")
        assert_contains(kv_text, "  type_: u32\n", "escaped reserved keyword `type`")
        assert_contains(kv_text, "  match_: u32\n", "escaped reserved keyword `match`")
        assert_contains(kv_text, "  in_: u32\n", "escaped reserved keyword `in`")
        assert_contains(kv_text, "@[repr(C,packed)]\npub struct kv_wire_tag_t {\n", "packed repr(C) struct")
        assert_contains(kv_text, "pub type kv_store_t = u64\n", "opaque struct typedef")
        assert_contains(kv_text, "pub type kv_handle_t = u64\n", "pointer typedef")
        assert_contains(kv_text, '@[extern_c("kv_open")]\npub fn kv_open(capacity: u32, flags: u32) -> u64 ! FFI\n', "kv_open")
        assert_contains(kv_text, '@[extern_c("kv_close")]\npub fn kv_close(store: u64) ! FFI\n', "kv_close")
        assert_contains(kv_text, '@[extern_c("kv_put")]\npub fn kv_put(store: u64, key: u64, val: i64) -> i32 ! FFI\n', "kv_put typedef chain")
        assert_contains(kv_text, '@[extern_c("kv_version_magic")]\npub fn kv_version_magic() -> u32 ! FFI\n', "zero-arg void fn")
        assert_contains(kv_text, '@[extern_c("kv_load_factor")]\npub fn kv_load_factor(store: u64, weight: f64) -> f64 ! FFI\n', "f64 fn")
        assert_contains(kv_text, '@[extern_c("kv_mix_score")]\npub fn kv_mix_score(a: f32, b: f32, bias: f32) -> f32 ! FFI\n', "f32 fn")
        assert_contains(kv_text, '@[extern_c("kv_match")]\npub fn kv_match(match_: i32, type_: i32, in_: i32) -> i32 ! FFI\n', "escaped fn params")
        assert_contains(kv_text, '@[extern_c("kv_unnamed_add")]\npub fn kv_unnamed_add(arg0: i32, arg1: i32) -> i32 ! FFI\n', "synthesized unnamed params")
        assert_contains(kv_text, '@[extern_c_variadic("kv_debug_log",1)]\npub fn kv_debug_log(fmt: u64) -> i32 ! FFI\n', "variadic emitted cleanly")
        assert_not_contains(kv_text, "kv_inline_helper", "static inline skipped")

        # Verify key generated idioms in img_filter.gl
        assert_contains(img_text, "module img_filter\n", "img_filter module")
        assert_contains(img_text, "pub type img_ctx = u64\n", "opaque self-typedef")
        assert_contains(img_text, "pub type img_progress_fn = u64\n", "fn ptr typedef")
        assert_contains(img_text, "pub const IMG_MODE_BOTH: i32 = 3\n", "enum bitwise expr")
        assert_contains(img_text, "  width: u32\n  height: u32\n", "multi-declarator struct fields")
        assert_contains(img_text, "  kernel: [[f32; 3]; 3]\n", "2D fixed-size array field")
        assert_contains(img_text, '@[extern_c("img_ctx_is_valid")]\npub fn img_ctx_is_valid(ctx: u64) -> bool ! FFI\n', "bool return")
        assert_contains(img_text, '@[extern_c("img_checksum_decay")]\npub fn img_checksum_decay(data_: u64, len: usize) -> u32 ! FFI\n', "array param decay + escaped `data` keyword")
        assert_contains(img_text, '@[extern_c("img_signed_delta")]\npub fn img_signed_delta(a: i8, b: i8, scale: u16) -> i16 ! FFI\n', "narrow signed/unsigned ints")

        # 5. Zero-manual-edit fmt --check and godel check on generated bindings
        print("[5/9] Verifying `godel fmt --check` and `godel check` on generated bindings (zero edits)...")
        run_cmd([GODEL, "fmt", "--check", str(mini_kv_gdl), str(img_filter_gdl)])
        run_cmd([GODEL, "check", "--no-cache", str(mini_kv_gdl)])
        run_cmd([GODEL, "check", "--no-cache", str(img_filter_gdl)])

        # 6. Check & machine-prove Godel caller + safe refined wrappers with gkernel
        print("[6/9] Checking & proving tests/c_bindgen/kv_app.gl (safe refined FFI wrappers)...")
        run_cmd([GODEL, "fmt", "--check", str(TEST_DIR / "kv_app.gl")])
        run_cmd([GODEL, "check", "--no-cache", "--path", str(tmpd), str(TEST_DIR / "kv_app.gl")])
        prove_res = run_cmd([GODEL, "prove", "--no-cache", "--path", str(tmpd), str(TEST_DIR / "kv_app.gl")])
        print(prove_res.stdout.strip())
        assert "verified" in prove_res.stdout or "PROVED" in prove_res.stdout, f"expected verified/PROVED in prove output: {prove_res.stdout}"

        # 7. Compile Godel caller to .o and C libraries with gcc -O2 -c, then link
        print("[7/9] Compiling kv_app.gl (--emit obj) + mini_kv.c + img_filter.c and linking...")
        kv_app_o = tmpd / "kv_app.o"
        mini_kv_o = tmpd / "mini_kv.o"
        img_filter_o = tmpd / "img_filter.o"
        app_bin = tmpd / "bindgen_e2e"
        run_cmd([GODEL, "build", "--no-cache", "--path", str(tmpd), str(TEST_DIR / "kv_app.gl"), "--emit", "obj", "-o", str(kv_app_o)])
        run_cmd([GCC, "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(TEST_DIR / "mini_kv.c"), "-o", str(mini_kv_o)])
        run_cmd([GCC, "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(TEST_DIR / "img_filter.c"), "-o", str(img_filter_o)])
        run_cmd([GCC, str(kv_app_o), str(mini_kv_o), str(img_filter_o), "-o", str(app_bin)])

        # 8. Execute linked native binary end-to-end
        print("[8/9] Running linked native AArch64 executable...")
        run_res = run_cmd([app_bin])
        print(run_res.stdout.strip())
        assert "BINDGEN_E2E_PASS: kv_count=2 crc=0xcbf43926" in run_res.stdout, f"unexpected run output: {run_res.stdout!r}"

        # 9. Edge-case stress header (all C integer combos, casts, continuations, fn-ptr param, >8 args, by-val struct)
        print("[9/9] Stress-testing edge-case C header (`fmt --check` + `godel check` zero edits)...")
        edge_h = tmpd / "edge_cases.h"
        edge_gdl = tmpd / "edge_cases.gl"
        edge_h.write_text(EDGE_HEADER)
        run_cmd([runner_bin, str(edge_h), "-o", str(edge_gdl)])
        edge_text = edge_gdl.read_text()
        assert_contains(edge_text, "pub const EDGE_HEX: u64 = 0xcafebabe\n", "EDGE_HEX")
        assert_contains(edge_text, "pub const EDGE_OCT: u64 = 493\n", "EDGE_OCT")
        assert_contains(edge_text, "pub const EDGE_BIN: u64 = 22\n", "EDGE_BIN")
        assert_contains(edge_text, "pub const EDGE_CHAR: u64 = 65\n", "EDGE_CHAR")
        assert_contains(edge_text, "pub const EDGE_NEG: i64 = -42\n", "EDGE_NEG")
        assert_contains(edge_text, "pub const EDGE_CAST: u64 = 7\n", "EDGE_CAST")
        assert_contains(edge_text, "pub const EDGE_EXPR: u64 = 256\n", "EDGE_EXPR line continuation")
        assert_contains(edge_text, "  uc: u8\n  sc: i8\n  us: u16\n  ss: i16\n  ui: u32\n  si: i32\n  ul: u64\n  sl: i64\n  ull: u64\n  sll: i64\n  sz: usize\n  ssz: i64\n  uptr: u64\n  iptr: i64\n  flt: f32\n  dbl: f64\n  flag: bool\n  next: u64\n", "all C scalar types")
        assert_contains(edge_text, '@[extern_c("match")]\npub fn match_(let_: i32, var_: i32, def_: i32, end_: i32, mod_: i32, fn_: i32) -> i32 ! FFI\n', "escaped fn + keyword params")
        assert_contains(edge_text, '@[extern_c("reg_cb")]\npub fn reg_cb(ctx: u64, cb: u64) -> i32 ! FFI\n', "inline fn ptr param + __attribute__")
        assert_contains(edge_text, '@[extern_c("get_banner")]\npub fn get_banner(prefix: u64) -> u64 ! FFI\n', "const volatile restrict + deprecated attr")
        assert_contains(edge_text, '@[extern_c("too_many_args")]\npub fn too_many_args(\n  a0: i32,\n  a1: i32,\n  a2: i32,\n  a3: i32,\n  a4: i32,\n  a5: i32,\n  a6: i32,\n  a7: i32,\n  a8: i32,\n) -> i32 ! FFI\n', ">8 args emitted via Complete C-ABI")
        assert_contains(edge_text, '@[extern_c("by_value_ret")]\npub fn by_value_ret(r: fwd_rec) -> fwd_rec ! FFI\n', "by-value struct emitted via Complete C-ABI")
        run_cmd([GODEL, "fmt", "--check", str(edge_gdl)])
        run_cmd([GODEL, "check", "--no-cache", str(edge_gdl)])

        print("=== ALL C BINDGEN E2E TESTS PASSED ===")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


if __name__ == "__main__":
    main()
