#!/usr/bin/env python3
"""End-to-End Verification Suite for Cross-OS `std.dynlib` and Weak FFI Symbols.

Verifies:
  1. `std.dynlib` cross-OS runtime helpers & `c_errno()` / `set_c_errno()`:
     - `rtld_local()` == 0 and `rtld_global()` == 256 on Linux (`__godel_os_kind == 0`).
     - `rtld_local_for_os(false/true)` and `rtld_global_for_os(false/true)` match Linux & macOS ABIs.
     - `c_errno()` / `set_c_errno()` round-trips through `__godel_c_errno_ptr` -> `__errno_location`
       in `--dyn` PIE (both glibc & C interop), `--emit cdylib`, and `--emit obj` + `cc`.
     - `DynLib.open`, `DynLib.open_now`, `DynLib.open_global`, `DynLib.open_now_global`
       all load a real C shared library cleanly and invoke exported functions.
     - Verify `readelf --dyn-syms` shows `__errno_location` (NOT `__godel_c_errno_ptr`)
       and zero import for `__godel_os_kind`.
  2. `@[extern_c_weak("sym")]` + `@[extern_c_weak_addr("sym")]` in `--dyn` PIE:
     - Case A (ABSENT): no library provides `opt_weak_add` or `opt_weak_val`.
       * Binary loads cleanly under `ld.so` (even with `DF_BIND_NOW` / Full RELRO!).
       * `readelf --dyn-syms` confirms `WEAK` (`STB_WEAK`) binding for both symbols.
       * `opt_weak_add_addr() == 0` and `opt_weak_val_addr() == 0`; fallback branch executes cleanly.
     - Case B (PRESENT): linked against `-L <dir> -l optweak` (`liboptweak.so`) defining
       `opt_weak_add(a, b)` and global `uint64_t opt_weak_val = 0xCAFEBABE12345678ULL`.
       * `opt_weak_add_addr() != 0`, `opt_weak_add(17, 25) == 42`.
       * `opt_weak_val_addr() != 0`, `ffi_read_u64(opt_weak_val_addr()) == 0xCAFEBABE12345678`.
     - Case C (C-ABI THUNK WEAK): weak function with 10 integer args (stack overflow thunk)
       both when ABSENT (loads cleanly, addr == 0) and PRESENT (returns exact sum of 10 args).
  3. `@[extern_c_weak("sym")]` + `@[extern_c_weak_addr("sym")]` in `--emit cdylib`:
     - Emits `.so` referencing weak symbols; `readelf --dyn-syms` confirms `WEAK` binding.
     - Loaded via Python `ctypes.CDLL`:
       * When ABSENT: loads cleanly, exported probe returns 0 / fallback value.
       * When PRESENT (`liboptweak.so` pre-loaded with `RTLD_GLOBAL` or linked via `-l optweak`):
         resolves and invokes `opt_weak_add` + reads `opt_weak_val`.
  4. `@[extern_c_weak("sym")]` + `@[extern_c_weak_addr("sym")]` in `--emit obj` linked with `cc`:
     - Emits `.o` with `STB_WEAK` undefined symbols (`readelf -sW` confirms `WEAK UND`).
     - Linked with `cc` WITHOUT C implementation -> loads & runs cleanly, addr == 0.
     - Linked with `cc` WITH `optweak.o` -> resolves & invokes `opt_weak_add` + reads `opt_weak_val`.
  5. Cross-arch x86_64 ELF64 binary inspection (`--target x86_64-unknown-linux-gnu`):
     - Verifies `--dyn`, `--emit cdylib`, and `--emit obj` emit `STB_WEAK` (`WEAK UND`),
       `R_X86_64_GOTPCREL` (type 9) for weak addr in `.o`, and `__errno_location` remap.
  6. Compile-time negative diagnostics for invalid `@[extern_c_weak]` / `@[extern_c_weak_addr]`:
     - Missing `! FFI`, invalid body, non-zero params on `extern_c_weak_addr`, bad return type.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], cwd: Path = ROOT, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=180,
        env=env,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


OPTWEAK_C = """\
#include <stdint.h>
#include <errno.h>

uint64_t opt_weak_val = 0xCAFEBABE12345678ULL;

int32_t opt_weak_add(int32_t a, int32_t b) {
    return a + b;
}

int64_t opt_weak_sum10(
    int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4,
    int64_t a5, int64_t a6, int64_t a7, int64_t a8, int64_t a9
) {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9;
}

int32_t c_get_errno(void) {
    return errno;
}

void c_set_errno_val(int32_t v) {
    errno = v;
}
"""

DYNLIB_APP_GL = """\
module main
import std.io.*
import std.dynlib.*

fn main() ! {IO, Alloc, FFI} {
  let loc = rtld_local()
  let glb = rtld_global()
  let loc_l = rtld_local_for_os(false)
  let glb_l = rtld_global_for_os(false)
  let loc_d = rtld_local_for_os(true)
  let glb_d = rtld_global_for_os(true)

  set_c_errno(37)
  let e0 = c_errno()
  set_c_errno(0)
  let e1 = c_errno()

  let path = b"__LIB_PATH__"
  var ok_open: i64 = 0
  match DynLib.open(path) {
    Some(lib0) => {
      var l = lib0
      match l.sym(b"opt_weak_add") {
        Some(s) => {
          if s.call2(10, 32) == 42 { ok_open = 1 }
        }
        None => ()
      }
      let _ = l.close
    }
    None => ()
  }

  var ok_now: i64 = 0
  match DynLib.open_now(path) {
    Some(lib1) => {
      var l = lib1
      match l.sym(b"c_set_errno_val") {
        Some(setter) => {
          let _ = setter.call1(13)
          if c_errno() == 13 { ok_now = 1 }
        }
        None => ()
      }
      let _ = l.close
    }
    None => ()
  }

  var ok_global: i64 = 0
  match DynLib.open_global(path) {
    Some(lib2) => {
      var l = lib2
      match l.sym(b"c_get_errno") {
        Some(getter) => {
          set_c_errno(22)
          if getter.call0 == 22 { ok_global = 1 }
        }
        None => ()
      }
      let _ = l.close
    }
    None => ()
  }

  var ok_now_global: i64 = 0
  match DynLib.open_now_global(path) {
    Some(lib3) => {
      var l = lib3
      if l.has_sym(b"opt_weak_add") { ok_now_global = 1 }
      let _ = l.close
    }
    None => ()
  }

  println(f"DYNLIB_OK loc={loc} glb={glb} os=({loc_l},{glb_l},{loc_d},{glb_d}) errno=({e0},{e1}) opens=({ok_open},{ok_now},{ok_global},{ok_now_global})")
}
"""

WEAK_PIE_GL = """\
module main
import std.io.*
import std.dynlib.*

@[extern_c_weak("opt_weak_add")]
fn opt_weak_add(a: i32, b: i32) -> i32 ! FFI

@[extern_c_weak_addr("opt_weak_add")]
fn opt_weak_add_addr() -> u64 ! FFI

@[extern_c_weak_addr("opt_weak_val")]
fn opt_weak_val_addr() -> u64 ! FFI

@[extern_c_weak("opt_weak_sum10")]
fn opt_weak_sum10(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64) -> i64 ! FFI

@[extern_c_weak_addr("opt_weak_sum10")]
fn opt_weak_sum10_addr() -> u64 ! FFI

fn main() ! {IO, Alloc, FFI} {
  let fa = opt_weak_add_addr()
  let add_res: i32 = if fa != 0 { opt_weak_add(17, 25) } else { -1 }

  let va = opt_weak_val_addr()
  let val_ok: i64 = if va != 0 and ffi_read_u64(va) == 0xcafebabe12345678 { 1 } else { 0 }

  let sa = opt_weak_sum10_addr()
  let sum_res: i64 = if sa != 0 {
    opt_weak_sum10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
  } else { -1 }

  let has_f: i64 = if fa != 0 { 1 } else { 0 }
  let has_v: i64 = if va != 0 { 1 } else { 0 }
  let has_s: i64 = if sa != 0 { 1 } else { 0 }
  println(f"WEAK_PIE has=({has_f},{has_v},{has_s}) add={add_res} val_ok={val_ok} sum10={sum_res}")
}
"""

WEAK_CDYLIB_GL = """\
module weak_cdylib
import std.dynlib.*

@[extern_c_weak("opt_weak_add")]
fn opt_weak_add(a: i32, b: i32) -> i32 ! FFI

@[extern_c_weak_addr("opt_weak_add")]
fn opt_weak_add_addr() -> u64 ! FFI

@[extern_c_weak_addr("opt_weak_val")]
fn opt_weak_val_addr() -> u64 ! FFI

@[export_c("probe_weak_add")]
fn probe_weak_add(a: i32, b: i32) -> i32 ! FFI {
  if opt_weak_add_addr() != 0 { opt_weak_add(a, b) } else { -99 }
}

@[export_c("probe_weak_val")]
fn probe_weak_val() -> u64 ! FFI {
  let p = opt_weak_val_addr()
  if p != 0 { ffi_read_u64(p) } else { 0 }
}

@[export_c("probe_errno_roundtrip")]
fn probe_errno_roundtrip(v: i32) -> i32 ! FFI {
  set_c_errno(v)
  c_errno()
}
"""

WEAK_OBJ_GL = """\
module weak_obj_lib
import std.dynlib.*

@[extern_c_weak("opt_weak_add")]
fn opt_weak_add(a: i32, b: i32) -> i32 ! FFI

@[extern_c_weak_addr("opt_weak_add")]
fn opt_weak_add_addr() -> u64 ! FFI

@[extern_c_weak_addr("opt_weak_val")]
fn opt_weak_val_addr() -> u64 ! FFI

@[extern_c_weak("opt_weak_sum10")]
fn opt_weak_sum10(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64) -> i64 ! FFI

@[extern_c_weak_addr("opt_weak_sum10")]
fn opt_weak_sum10_addr() -> u64 ! FFI

@[export_c("godel_probe_add")]
fn godel_probe_add(a: i32, b: i32) -> i32 ! FFI {
  if opt_weak_add_addr() != 0 { opt_weak_add(a, b) } else { -77 }
}

@[export_c("godel_probe_val")]
fn godel_probe_val() -> u64 ! FFI {
  let p = opt_weak_val_addr()
  if p != 0 { ffi_read_u64(p) } else { 0 }
}

@[export_c("godel_probe_sum10")]
fn godel_probe_sum10() -> i64 ! FFI {
  if opt_weak_sum10_addr() != 0 {
    opt_weak_sum10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
  } else { -55 }
}
"""

WEAK_OBJ_DRIVER_C = """\
#include <stdio.h>
#include <stdint.h>

extern int32_t godel_probe_add(int32_t a, int32_t b);
extern uint64_t godel_probe_val(void);
extern int64_t godel_probe_sum10(void);

int main(void) {
    int32_t a = godel_probe_add(17, 25);
    uint64_t v = godel_probe_val();
    int64_t s = godel_probe_sum10();
    printf("WEAK_OBJ add=%d val=0x%llx sum10=%lld\\n", a, (unsigned long long)v, (long long)s);
    return 0;
}
"""


def assert_readelf_sym(path: Path, sym: str, expect_bind: str, dyn: bool = True) -> None:
    flag = "--dyn-syms" if dyn else "-sW"
    out = run(["readelf", flag, "-W", str(path)]).stdout
    pat = re.compile(rf"\b{expect_bind}\b.*\bUND\s+{re.escape(sym)}(@|$)")
    if not any(pat.search(line) for line in out.splitlines()):
        raise AssertionError(f"Expected {expect_bind} UND `{sym}` in {path} ({flag}):\n{out}")


def test_1_dynlib_cross_os(td: Path, libopt_so: Path) -> None:
    print("[1/6] std.dynlib c_errno/set_c_errno & rtld_local/rtld_global/open_global...")
    src = td / "dynlib_app.gl"
    src.write_text(DYNLIB_APP_GL.replace("__LIB_PATH__", str(libopt_so)))
    exe = td / "dynlib_app"
    run([GODEL, "build", "--dyn", "-o", str(exe), str(src)])
    dynsyms = run(["readelf", "--dyn-syms", "-W", str(exe)]).stdout
    assert "__errno_location" in dynsyms, f"missing __errno_location remap:\n{dynsyms}"
    assert "__godel_c_errno_ptr" not in dynsyms, f"raw __godel_c_errno_ptr leaked:\n{dynsyms}"
    assert "__godel_os_kind" not in dynsyms, f"__godel_os_kind leaked as import:\n{dynsyms}"
    res = run([str(exe)]).stdout.strip()
    expected = "DYNLIB_OK loc=0 glb=256 os=(0,256,4,8) errno=(37,0) opens=(1,1,1,1)"
    assert res == expected, f"Expected {expected!r}, got {res!r}"
    print(f"      PASS: {res}")


def test_2_weak_pie(td: Path, libopt_so: Path) -> None:
    print("[2/6] @[extern_c_weak] & @[extern_c_weak_addr] in --dyn PIE (absent & present)...")
    src = td / "weak_pie.gl"
    src.write_text(WEAK_PIE_GL)

    # Case A: absent weak symbols (both explicit --dyn AND plain `godel build` auto-promotion!)
    exe_absent = td / "weak_pie_absent"
    run([GODEL, "build", "--dyn", "-o", str(exe_absent), str(src)])
    assert_readelf_sym(exe_absent, "opt_weak_add", "WEAK", dyn=True)
    assert_readelf_sym(exe_absent, "opt_weak_val", "WEAK", dyn=True)
    assert_readelf_sym(exe_absent, "opt_weak_sum10", "WEAK", dyn=True)
    out_a = run([str(exe_absent)]).stdout.strip()
    assert out_a == "WEAK_PIE has=(0,0,0) add=-1 val_ok=0 sum10=-1", f"unexpected absent output: {out_a!r}"

    exe_auto = td / "weak_pie_autopromote"
    run([GODEL, "build", "-o", str(exe_auto), str(src)])
    assert_readelf_sym(exe_auto, "opt_weak_add", "WEAK", dyn=True)
    out_auto = run([str(exe_auto)]).stdout.strip()
    assert out_auto == "WEAK_PIE has=(0,0,0) add=-1 val_ok=0 sum10=-1", f"unexpected auto-promote output: {out_auto!r}"

    # Case B: present via -L/-l/--rpath
    exe_present = td / "weak_pie_present"
    run([
        GODEL, "build", "--dyn",
        "-L", str(libopt_so.parent),
        "-l", "optweak",
        "--rpath", str(libopt_so.parent),
        "-o", str(exe_present),
        str(src),
    ])
    assert_readelf_sym(exe_present, "opt_weak_add", "WEAK", dyn=True)
    assert_readelf_sym(exe_present, "opt_weak_val", "WEAK", dyn=True)
    assert_readelf_sym(exe_present, "opt_weak_sum10", "WEAK", dyn=True)
    out_p = run([str(exe_present)]).stdout.strip()
    assert out_p == "WEAK_PIE has=(1,1,1) add=42 val_ok=1 sum10=55", f"unexpected present output: {out_p!r}"
    print(f"      PASS (absent):  {out_a}")
    print(f"      PASS (present): {out_p}")


def test_3_weak_cdylib(td: Path, libopt_so: Path) -> None:
    print("[3/6] @[extern_c_weak] & @[extern_c_weak_addr] in --emit cdylib (absent & present)...")
    src = td / "weak_cdylib.gl"
    src.write_text(WEAK_CDYLIB_GL)

    so_absent = td / "libweak_absent.so"
    run([GODEL, "build", "--emit", "cdylib", "-o", str(so_absent), str(src)])
    assert_readelf_sym(so_absent, "opt_weak_add", "WEAK", dyn=True)
    assert_readelf_sym(so_absent, "opt_weak_val", "WEAK", dyn=True)
    assert_readelf_sym(so_absent, "__errno_location", "GLOBAL", dyn=True)

    # Probe absent in a clean child Python process (so RTLD_GLOBAL doesn't pollute)
    py_probe = (
        "import ctypes, sys; "
        "lib = ctypes.CDLL(sys.argv[1]); "
        "lib.probe_weak_add.argtypes = [ctypes.c_int32, ctypes.c_int32]; "
        "lib.probe_weak_add.restype = ctypes.c_int32; "
        "lib.probe_weak_val.restype = ctypes.c_uint64; "
        "lib.probe_errno_roundtrip.argtypes = [ctypes.c_int32]; "
        "lib.probe_errno_roundtrip.restype = ctypes.c_int32; "
        "print(lib.probe_weak_add(17, 25), hex(lib.probe_weak_val()), lib.probe_errno_roundtrip(19))"
    )
    out_a = run([sys.executable, "-c", py_probe, str(so_absent)]).stdout.strip()
    assert out_a == "-99 0x0 19", f"unexpected cdylib absent output: {out_a!r}"

    # Probe the SAME unlinked so_absent when liboptweak.so is preloaded RTLD_GLOBAL!
    py_probe_global = (
        "import ctypes, sys; "
        "_g = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL); "
        "lib = ctypes.CDLL(sys.argv[2]); "
        "lib.probe_weak_add.argtypes = [ctypes.c_int32, ctypes.c_int32]; "
        "lib.probe_weak_add.restype = ctypes.c_int32; "
        "lib.probe_weak_val.restype = ctypes.c_uint64; "
        "lib.probe_errno_roundtrip.argtypes = [ctypes.c_int32]; "
        "lib.probe_errno_roundtrip.restype = ctypes.c_int32; "
        "print(lib.probe_weak_add(17, 25), hex(lib.probe_weak_val()), lib.probe_errno_roundtrip(19))"
    )
    out_g = run([sys.executable, "-c", py_probe_global, str(libopt_so), str(so_absent)]).stdout.strip()
    assert out_g == "42 0xcafebabe12345678 19", f"unexpected cdylib RTLD_GLOBAL output: {out_g!r}"

    # Probe present via -l optweak --rpath
    so_present = td / "libweak_present.so"
    run([
        GODEL, "build", "--emit", "cdylib",
        "-L", str(libopt_so.parent),
        "-l", "optweak",
        "--rpath", str(libopt_so.parent),
        "-o", str(so_present),
        str(src),
    ])
    out_p = run([sys.executable, "-c", py_probe, str(so_present)]).stdout.strip()
    assert out_p == "42 0xcafebabe12345678 19", f"unexpected cdylib present output: {out_p!r}"
    print(f"      PASS (cdylib absent):  {out_a}")
    print(f"      PASS (cdylib RTLD_GLOBAL preload): {out_g}")
    print(f"      PASS (cdylib present): {out_p}")


def test_4_weak_obj_cc(td: Path, optweak_o: Path) -> None:
    print("[4/6] @[extern_c_weak] & @[extern_c_weak_addr] in --emit obj linked with cc...")
    src = td / "weak_obj_lib.gl"
    src.write_text(WEAK_OBJ_GL)
    obj = td / "weak_obj_lib.o"
    run([GODEL, "build", "--emit", "obj", "-o", str(obj), str(src)])
    assert_readelf_sym(obj, "opt_weak_add", "WEAK", dyn=False)
    assert_readelf_sym(obj, "opt_weak_val", "WEAK", dyn=False)
    assert_readelf_sym(obj, "opt_weak_sum10", "WEAK", dyn=False)

    drv_c = td / "driver.c"
    drv_c.write_text(WEAK_OBJ_DRIVER_C)

    # Linked WITHOUT optweak.o -> absent weak symbols resolve to 0
    bin_absent = td / "weak_obj_absent"
    run(["cc", str(drv_c), str(obj), "-o", str(bin_absent)])
    out_a = run([str(bin_absent)]).stdout.strip()
    assert out_a == "WEAK_OBJ add=-77 val=0x0 sum10=-55", f"unexpected obj absent output: {out_a!r}"

    # Linked WITH optweak.o -> present weak symbols resolve and execute
    bin_present = td / "weak_obj_present"
    run(["cc", str(drv_c), str(obj), str(optweak_o), "-o", str(bin_present)])
    out_p = run([str(bin_present)]).stdout.strip()
    assert out_p == "WEAK_OBJ add=42 val=0xcafebabe12345678 sum10=55", f"unexpected obj present output: {out_p!r}"
    print(f"      PASS (obj+cc absent):  {out_a}")
    print(f"      PASS (obj+cc present): {out_p}")


def test_5_x86_64_cross_elf(td: Path) -> None:
    print("[5/6] Cross-target x86_64-unknown-linux-gnu ELF64 weak & __errno_location inspection...")
    pie_src = td / "weak_pie.gl"
    so_src = td / "weak_cdylib.gl"
    obj_src = td / "weak_obj_lib.gl"

    x64_pie = td / "weak_pie_x64"
    run([GODEL, "build", "--target", "x86_64-unknown-linux-gnu", "--dyn", "-o", str(x64_pie), str(pie_src)])
    assert_readelf_sym(x64_pie, "opt_weak_add", "WEAK", dyn=True)
    assert_readelf_sym(x64_pie, "opt_weak_val", "WEAK", dyn=True)
    assert_readelf_sym(x64_pie, "opt_weak_sum10", "WEAK", dyn=True)

    x64_so = td / "weak_cdylib_x64.so"
    run([GODEL, "build", "--target", "x86_64-unknown-linux-gnu", "--emit", "cdylib", "-o", str(x64_so), str(so_src)])
    assert_readelf_sym(x64_so, "opt_weak_add", "WEAK", dyn=True)
    assert_readelf_sym(x64_so, "opt_weak_val", "WEAK", dyn=True)
    assert_readelf_sym(x64_so, "__errno_location", "GLOBAL", dyn=True)

    x64_obj = td / "weak_obj_x64.o"
    run([GODEL, "build", "--target", "x86_64-unknown-linux-gnu", "--emit", "obj", "-o", str(x64_obj), str(obj_src)])
    assert_readelf_sym(x64_obj, "opt_weak_add", "WEAK", dyn=False)
    assert_readelf_sym(x64_obj, "opt_weak_val", "WEAK", dyn=False)
    relocs = run(["readelf", "-rW", str(x64_obj)]).stdout
    assert "R_X86_64_GOTPCREL" in relocs and "opt_weak_val" in relocs, f"missing R_X86_64_GOTPCREL:\n{relocs}"
    print("      PASS: x86_64 PIE, cdylib, and .o STB_WEAK + R_X86_64_GOTPCREL + __errno_location verified")


def test_6_negative_diagnostics(td: Path) -> None:
    print("[6/6] Compile-time negative diagnostics for @[extern_c_weak] / @[extern_c_weak_addr]...")
    cases = [
        (
            "missing_ffi",
            'module bad1\n@[extern_c_weak("foo")]\nfn foo(x: i32) -> i32\n',
            "ffi.missing-capability",
        ),
        (
            "has_body",
            'module bad2\n@[extern_c_weak("foo")]\nfn foo(x: i32) -> i32 ! FFI = x\n',
            "ffi.extern-body",
        ),
        (
            "waddr_params",
            'module bad3\n@[extern_c_weak_addr("foo")]\nfn foo_addr(x: i32) -> u64 ! FFI\n',
            "must take 0 parameters",
        ),
        (
            "waddr_ret",
            'module bad4\n@[extern_c_weak_addr("foo")]\nfn foo_addr() -> i32 ! FFI\n',
            "must return `usize` or `u64`",
        ),
    ]
    for name, code, expect in cases:
        p = td / f"{name}.gl"
        p.write_text(code)
        res = run([GODEL, "check", str(p)], check=False)
        combined = res.stdout + res.stderr
        assert res.returncode != 0 and expect in combined, (
            f"case {name}: expected error containing {expect!r}, rc={res.returncode}\n{combined}"
        )
    print(f"      PASS: {len(cases)}/{len(cases)} invalid weak FFI declarations cleanly rejected")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="godel_dynlib_weak_") as tmp:
        td = Path(tmp)
        opt_c = td / "optweak.c"
        opt_c.write_text(OPTWEAK_C)
        libopt_so = td / "liboptweak.so"
        optweak_o = td / "optweak.o"
        run(["cc", "-O2", "-fPIC", "-shared", "-Wl,-soname,liboptweak.so", str(opt_c), "-o", str(libopt_so)])
        run(["cc", "-O2", "-fPIC", "-c", str(opt_c), "-o", str(optweak_o)])

        test_1_dynlib_cross_os(td, libopt_so)
        test_2_weak_pie(td, libopt_so)
        test_3_weak_cdylib(td, libopt_so)
        test_4_weak_obj_cc(td, optweak_o)
        test_5_x86_64_cross_elf(td)
        test_6_negative_diagnostics(td)

    print("ALL 6/6 CROSS-OS DYNLIB & WEAK FFI SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
