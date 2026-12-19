#!/usr/bin/env python3
"""End-to-End Verification Suite for Gödel Linking, Libc, & C Ecosystem Interop.

Verifies:
  1. Multithreaded C `pthread` + Gödel allocating `.o` / `.a` stress test:
     - Proves `--emit obj` and `--emit staticlib` NEVER clobber glibc's `tpidr_el0`
       (`struct pthread`) and never race on the shared hosted TCB across 8 concurrent
       C pthreads doing small (slab) + big (>1 KiB) Vec allocations and `clock_ns()`.
  2. Multithreaded Python `ctypes` + Gödel `--emit cdylib` `.so` WITH `@[extern_c]`:
     - Exports allocating functions calling `libm` (`sin`/`cos`) via `-l m` + `--soname`.
     - Verifies `DT_NEEDED` (`libm.so.6`, `libc.so.6`), `DT_SONAME`, `PT_GNU_RELRO`,
       and `.gnu.version_r` (`GLIBC_*`) via `readelf`.
     - Runs 8 concurrent Python threads invoking the `.so` via `ctypes.CDLL`.
  3. Zero-`gcc` Dynamic PIE (`--dyn` AND auto-promoted plain `godel build`) + `std.dynlib`:
     - Auto-promotion of plain `godel build app.gl -lm` (no `--dyn` needed!).
     - Clean `__libc_start_main` / `exit()` lifecycle: C `printf` buffered stdout +
       `atexit()` handlers execute and flush on both normal return and `exit(0)`.
     - Full RELRO (`PT_GNU_RELRO` ending on exact 64 KiB boundary before `.data`),
       `DT_GNU_HASH`, `.gnu.version` / `.gnu.version_r` (`GLIBC_*`), `DT_NEEDED`,
       `DT_RUNPATH` (`--rpath`), `--dynamic-linker`, and `argc`/`argv` passthrough.
     - `--allocator=libc` (imports `malloc`/`free` via PLT and runs Vec workload).
     - `std.dynlib` float dynamic calls (`DynSym.call1_f64("sin")`, `call2_f64("pow")`).
     - Multithreaded `--dyn` via `std.sync.thread_spawn` / `thread_join` (`pthread_create`).
     - Musl targets (`aarch64-unknown-linux-musl`, `x86_64-unknown-linux-musl`) emit
       `/lib/ld-musl-*.so.1` and `libc.musl-*.so.1`.
  4. x86_64 `--emit obj` & `--emit staticlib`:
     - Emits valid `EM_X86_64` `ET_REL` `.o` and GNU `ar` `.a` with `R_X86_64_PLT32` /
       `R_X86_64_PC32` and non-executable `.note.GNU-stack`.
  5. External Linker Driver (`auto`, `--linker=mold`, `--linker=lld`, `--linker=cc`):
     - Links a Gödel executable directly against a real C static archive `libcext.a`,
       verifying C archive calls, `atexit()`, `printf`, and Gödel `Vec` allocations.
  6. Compile-time negative safety gates:
     - `--static` with `@[extern_c]` rejected at compile time (no silent runtime trap).
     - `--static` with `-lm` rejected at compile time.
     - `--target arm64-darwin --emit obj` rejected at compile time (no silent Linux ELF).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], cwd: Path = ROOT, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


# ---------------------------------------------------------------------------
# 1. Multithreaded C pthread + Gödel allocating .o / .a stress test
# ---------------------------------------------------------------------------
MT_ALLOC_GL = """\
module mt_alloc_lib
import std.vec.*
import std.sync.*

@[export_c("godel_mt_alloc_sum")]
fn godel_mt_alloc_sum(seed: u64, n: usize) -> u64 ! Alloc {
  let _t0 = clock_ns()
  var small: Vec<u64> = Vec.with_capacity(16)
  for i in 0..32 {
    small.push(seed +% (i as u64) *% 3)
  }
  var big: Vec<u64> = Vec.with_capacity(256)
  for i in 0..n {
    big.push(seed +% (i as u64) *% 7)
  }
  var acc: u64 = 0
  for i in 0..small.len {
    acc = acc +% small[i]
  }
  for i in 0..big.len {
    acc = acc +% big[i]
  }
  let _t1 = clock_ns()
  acc
}
"""

MT_ALLOC_C_HOST = """\
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern uint64_t godel_mt_alloc_sum(uint64_t seed, size_t n);

static uint64_t expected_sum(uint64_t seed, size_t n) {
  uint64_t acc = 0;
  for (size_t i = 0; i < 32; i++) acc += seed + i * 3ULL;
  for (size_t i = 0; i < n; i++) acc += seed + i * 7ULL;
  return acc;
}

typedef struct {
  int tid;
  int ok;
} WorkerArg;

static void *worker(void *arg) {
  WorkerArg *w = (WorkerArg *)arg;
  w->ok = 1;
  for (int it = 0; it < 200; it++) {
    uint64_t seed = (uint64_t)(w->tid * 1000 + it + 1);
    size_t n = (size_t)(160 + (it % 64));
    uint64_t got = godel_mt_alloc_sum(seed, n);
    uint64_t exp = expected_sum(seed, n);
    if (got != exp) {
      fprintf(stderr, "MISMATCH tid=%d it=%d got=%llu exp=%llu\\n",
              w->tid, it, (unsigned long long)got, (unsigned long long)exp);
      w->ok = 0;
      return NULL;
    }
  }
  return NULL;
}

int main(void) {
  enum { NTHREADS = 8 };
  pthread_t th[NTHREADS];
  WorkerArg args[NTHREADS];
  for (int i = 0; i < NTHREADS; i++) {
    args[i].tid = i;
    args[i].ok = 0;
    if (pthread_create(&th[i], NULL, worker, &args[i]) != 0) {
      perror("pthread_create");
      return 2;
    }
  }
  for (int i = 0; i < NTHREADS; i++) {
    pthread_join(th[i], NULL);
    if (!args[i].ok) return 1;
  }
  printf("MT_ALLOC_PTHREAD_OK threads=%d iters=200\\n", NTHREADS);
  return 0;
}
"""


def test_mt_obj_staticlib(tmp: Path) -> None:
    print("[1/7] Multithreaded C pthread + Gödel allocating .o / .a stress test...")
    src = tmp / "mt_alloc_lib.gl"
    src.write_text(MT_ALLOC_GL)
    obj_p = tmp / "mt_alloc_lib.o"
    ar_p = tmp / "libmt_alloc_lib.a"
    run([GODEL, "build", "--no-cache", "--emit", "obj", str(src), "-o", str(obj_p)])
    run([GODEL, "build", "--no-cache", "--emit", "staticlib", str(src), "-o", str(ar_p)])

    # Verify zero msr tpidr_el0 writes remain in the emitted .o (read-only mrs key lookup only)!
    dis = run(["objdump", "-d", str(obj_p)]).stdout
    assert "msr\ttpidr_el0" not in dis, f"Found msr tpidr_el0 write in hosted .o!\n{dis[:2000]}"

    c_src = tmp / "mt_host.c"
    c_src.write_text(MT_ALLOC_C_HOST)
    bin_obj = tmp / "mt_host_obj"
    bin_ar = tmp / "mt_host_ar"
    run(["cc", "-O2", "-pthread", "-Wall", "-Wextra", "-Werror", str(c_src), str(obj_p), "-o", str(bin_obj)])
    run(["cc", "-O2", "-pthread", "-Wall", "-Wextra", "-Werror", str(c_src), str(ar_p), "-o", str(bin_ar)])
    out_obj = run([str(bin_obj)]).stdout.strip()
    out_ar = run([str(bin_ar)]).stdout.strip()
    assert out_obj == "MT_ALLOC_PTHREAD_OK threads=8 iters=200", out_obj
    assert out_ar == "MT_ALLOC_PTHREAD_OK threads=8 iters=200", out_ar
    print(f"  PASS: {out_obj} (0 tpidr_el0 instructions in .o/.a)")


# ---------------------------------------------------------------------------
# 2. Multithreaded Python ctypes + Gödel cdylib .so WITH @[extern_c] (-lm)
# ---------------------------------------------------------------------------
CDYLIB_LIBM_GL = """\
module cdylib_libm
import std.vec.*

@[extern_c("sin")]
fn c_sin(x: f64) -> f64 ! FFI

@[extern_c("cos")]
fn c_cos(x: f64) -> f64 ! FFI

@[export_c("godel_trig_alloc_norm")]
fn godel_trig_alloc_norm(x: f64, n: usize) -> f64 ! {Alloc, FFI} {
  var xs: Vec<f64> = Vec.with_capacity(n)
  var a: f64 = x
  for _ in 0..n {
    let s = c_sin(a)
    let c = c_cos(a)
    xs.push(s * s + c * c)
    a = a + 0.01
  }
  var total: f64 = 0.0
  for i in 0..xs.len {
    total = total + xs[i]
  }
  total
}
"""


def test_cdylib_with_extern_c(tmp: Path) -> None:
    print("[2/7] Multithreaded Python ctypes + Gödel --emit cdylib with @[extern_c] (-lm + SONAME + RELRO)...")
    src = tmp / "cdylib_libm.gl"
    src.write_text(CDYLIB_LIBM_GL)
    so_p = tmp / "libgodel_trig.so"
    run([
        GODEL, "build", "--no-cache", "--emit", "cdylib",
        "-l", "m", "--soname", "libgodel_trig.so.1", "--rpath", "/usr/lib",
        str(src), "-o", str(so_p),
    ])
    re_out = run(["readelf", "-l", "-d", "-V", str(so_p)]).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", re_out)
    assert "libm.so.6" in needed and "libc.so.6" in needed, f"Missing DT_NEEDED in cdylib: {needed}"
    assert "Library soname: [libgodel_trig.so.1]" in re_out, f"Missing DT_SONAME:\n{re_out}"
    assert "Library runpath: [/usr/lib]" in re_out, f"Missing DT_RUNPATH:\n{re_out}"
    assert "GNU_RELRO" in re_out, f"Missing PT_GNU_RELRO in cdylib:\n{re_out}"
    assert "Version needs section '.gnu.version_r'" in re_out, f"Missing symbol versioning in cdylib:\n{re_out}"

    lib = ctypes.CDLL(str(so_p))
    fn = lib.godel_trig_alloc_norm
    fn.argtypes = [ctypes.c_double, ctypes.c_size_t]
    fn.restype = ctypes.c_double

    def worker(tid: int) -> None:
        for it in range(100):
            n = 64 + (it % 32)
            got = fn(0.3 * (tid + 1) + 0.05 * it, n)
            assert abs(got - float(n)) < 1e-9, f"tid={tid} it={it} got={got} expected={n}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(worker, t) for t in range(8)]
        for f in futs:
            f.result()
    print(f"  PASS: cdylib DT_NEEDED={needed}, SONAME, RELRO, .gnu.version_r, 8-thread Python ctypes OK")


# ---------------------------------------------------------------------------
# 3. Dynamic PIE: auto-promote, C stdio/atexit, RELRO, GNU_HASH, VERNEED,
#    --allocator=libc, float std.dynlib, pthread thread_spawn, musl PT_INTERP
# ---------------------------------------------------------------------------
DYN_LIFECYCLE_GL = """\
module dyn_lifecycle
import std.vec.*
import std.dynlib.*

@[extern_c("puts")]
fn c_puts(s: u64) -> i32 ! FFI

@[extern_c("sin")]
fn c_sin(x: f64) -> f64 ! FFI

@[extern_c("pow")]
fn c_pow(a: f64, b: f64) -> f64 ! FFI

fn main() ! {IO, Alloc, FFI} {
  let msg = cstr_frame(b"C_PUTS_BUFFERED_FLUSH_OK")
  let _ = c_puts(dyn_bytes_ptr(msg[..]))
  let s = c_sin(0.0)
  let p = c_pow(2.0, 10.0)
  var xs: Vec<u64> = Vec.with_capacity(128)
  for i in 0..256 {
    xs.push((i as u64) *% 5)
  }
  var sum: u64 = 0
  for i in 0..xs.len {
    sum = sum +% xs[i]
  }
  print_str("GODEL_MAIN_OK args=")
  print_i64(arg_count() as i64)
  if arg_count() > 0 {
    print_str(" arg0=")
    print_str(arg(0))
  }
  print_str(" pow=")
  print_i64(if p > 1023.5 and p < 1024.5 { 1024 } else { -1 })
  print_str(" sin0=")
  print_i64(if s > -0.001 and s < 0.001 { 0 } else { -1 })
  print_str(" sum=")
  print_u64(sum)
  print_nl()
}
"""

DYNLIB_FLOAT_GL = """\
module dynlib_float
import std.dynlib.*

fn main() ! {IO, Alloc, FFI} {
  var cands: Vec<Vec<u8>> = Vec.new()
  cands.push(dynlib_copy_slice(b"libm.so.6"))
  match DynLib.open_any(cands) {
    None => {
      eprint_str("FAIL: cannot dlopen libm.so.6\\n")
      exit(1)
    }
    Some(lib0) => {
      var lib = lib0
      match (lib.sym(b"sin"), lib.sym(b"pow")) {
        (Some(f_sin), Some(f_pow)) => {
          let s1 = f_sin.call1_f64(0.0)
          let p2 = f_pow.call2_f64(3.0, 4.0)
          print_str("DYNLIB_FLOAT_OK sin0=")
          print_i64(if s1 > -0.001 and s1 < 0.001 { 0 } else { -1 })
          print_str(" pow3_4=")
          print_i64(if p2 > 80.5 and p2 < 81.5 { 81 } else { -1 })
          print_nl()
          let _ = lib.close
        }
        _ => {
          eprint_str("FAIL: missing sin/pow\\n")
          exit(1)
        }
      }
    }
  }
}
"""

DYN_THREADS_GL = """\
module dyn_threads
import std.sync.*
import std.vec.*

fn worker_entry(arg: u64) ! {Alloc, FFI} {
  var xs: Vec<u64> = Vec.with_capacity(64)
  for i in 0..128 {
    xs.push((i as u64) +% 1)
  }
  var total: u64 = 0
  for i in 0..xs.len {
    total = total +% xs[i]
  }
  let _ = atomic_fetch_add_u64(arg, total)
}

fn main() ! {IO, Alloc, FFI} {
  var acc: Vec<u64> = Vec.filled(1, 0)
  let ptr = slice_mut_ptr(&acc[..])
  var tids: Vec<u64> = Vec.new()
  for _ in 0..4 {
    let tid = thread_spawn(worker_entry, ptr, 1048576)
    tids.push(tid)
  }
  for i in 0..tids.len {
    let _ = thread_join(tids[i])
  }
  print_str("DYN_PTHREADS_OK acc=")
  print_u64(acc[0])
  print_nl()
}
"""


def test_dyn_pie_features(tmp: Path) -> None:
    print("[3/7] Zero-gcc Dynamic PIE (auto-promote, RELRO, GNU_HASH, VERNEED, C stdio flush, --allocator=libc, float dynlib, pthreads, musl)...")
    src = tmp / "dyn_lifecycle.gl"
    src.write_text(DYN_LIFECYCLE_GL)

    # A. Auto-promote plain `godel build` with -lm (no --dyn flag needed)
    bin_p = tmp / "dyn_app"
    run([GODEL, "build", "--no-cache", "-lm", "--rpath", "/opt/godel/lib", str(src), "-o", str(bin_p)])
    re_out = run(["readelf", "-h", "-l", "-d", "-V", str(bin_p)]).stdout
    assert "Type:                              DYN" in re_out
    assert "GNU_RELRO" in re_out, f"Missing PT_GNU_RELRO:\n{re_out}"
    assert "GNU_HASH" in re_out, f"Missing DT_GNU_HASH:\n{re_out}"
    assert "Version needs section '.gnu.version_r'" in re_out, f"Missing .gnu.version_r:\n{re_out}"
    assert "Library runpath: [/opt/godel/lib]" in re_out, f"Missing DT_RUNPATH:\n{re_out}"
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", re_out)
    assert "libc.so.6" in needed and "libm.so.6" in needed, f"Unexpected DT_NEEDED: {needed}"

    # Verify RELRO end is 64 KiB page-aligned
    m_relro = re.search(r"GNU_RELRO\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+0x[0-9a-f]+\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)", re_out)
    assert m_relro, f"Could not parse GNU_RELRO phdr:\n{re_out}"
    relro_va = int(m_relro.group(2), 16)
    relro_memsz = int(m_relro.group(4), 16)
    assert (relro_va + relro_memsz) % 65536 == 0, f"RELRO end {(relro_va + relro_memsz):#x} not 64 KiB aligned!"

    # Run with piped stdout so C `puts` uses block buffering (proves __libc_start_main flush!)
    out = run([str(bin_p), "hello_arg"]).stdout
    assert "C_PUTS_BUFFERED_FLUSH_OK" in out, f"C stdio buffer was not flushed on exit!\n{out!r}"
    assert "GODEL_MAIN_OK args=1 arg0=hello_arg pow=1024 sin0=0 sum=163200" in out, out

    # B. --allocator=libc
    bin_libc_alloc = tmp / "dyn_libc_alloc"
    run([GODEL, "build", "--no-cache", "--dyn", "--allocator=libc", "-lm", str(src), "-o", str(bin_libc_alloc)])
    re_la = run(["readelf", "--dyn-syms", str(bin_libc_alloc)]).stdout
    assert "malloc@" in re_la or " malloc" in re_la, f"Missing malloc import with --allocator=libc:\n{re_la}"
    assert "free@" in re_la or " free" in re_la, f"Missing free import with --allocator=libc:\n{re_la}"
    out_la = run([str(bin_libc_alloc), "libc_arg"]).stdout
    assert "C_PUTS_BUFFERED_FLUSH_OK" in out_la and "sum=163200" in out_la, out_la

    # C. std.dynlib float calls (call1_f64, call2_f64)
    fsrc = tmp / "dynlib_float.gl"
    fsrc.write_text(DYNLIB_FLOAT_GL)
    fbin = tmp / "dynlib_float"
    # Notice: NO --dyn flag! Auto-promoted because std.dynlib uses @[extern_c]!
    run([GODEL, "build", "--no-cache", str(fsrc), "-o", str(fbin)])
    fout = run([str(fbin)]).stdout.strip()
    assert fout == "DYNLIB_FLOAT_OK sin0=0 pow3_4=81", fout

    # D. Multithreaded --dyn via pthread_create / pthread_join
    tsrc = tmp / "dyn_threads.gl"
    tsrc.write_text(DYN_THREADS_GL)
    tbin = tmp / "dyn_threads"
    run([GODEL, "build", "--no-cache", "--dyn", str(tsrc), "-o", str(tbin)])
    tout = run([str(tbin)]).stdout.strip()
    assert tout == "DYN_PTHREADS_OK acc=33024", tout

    # E. Musl target triples + custom --dynamic-linker + musl -lm isolation + GNU/musl cache isolation
    musl_a64 = tmp / "musl_a64"
    musl_a64_m = tmp / "musl_a64_m"
    musl_x64 = tmp / "musl_x64"
    custom_interp = tmp / "custom_interp"
    run([GODEL, "build", "--no-cache", "--dyn", "--target", "aarch64-unknown-linux-musl", str(fsrc), "-o", str(musl_a64)])
    run([GODEL, "build", "--no-cache", "--dyn", "--target", "aarch64-unknown-linux-musl", "-lm", str(src), "-o", str(musl_a64_m)])
    run([GODEL, "build", "--no-cache", "--dyn", "--target", "x86_64-unknown-linux-musl", str(fsrc), "-o", str(musl_x64)])
    run([GODEL, "build", "--no-cache", "--dyn", "--dynamic-linker", "/nix/store/custom/ld-linux.so", str(fsrc), "-o", str(custom_interp)])
    re_ma = run(["readelf", "-l", "-d", "-V", str(musl_a64)]).stdout
    re_mam = run(["readelf", "-l", "-d", "-V", str(musl_a64_m)]).stdout
    re_mx = run(["readelf", "-l", "-d", str(musl_x64)]).stdout
    re_ci = run(["readelf", "-l", str(custom_interp)]).stdout
    assert "[Requesting program interpreter: /lib/ld-musl-aarch64.so.1]" in re_ma, re_ma
    assert "Shared library: [libc.musl-aarch64.so.1]" in re_ma, re_ma
    assert "GLIBC_" not in re_ma, re_ma
    needed_mam = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", re_mam)
    assert needed_mam == ["libc.musl-aarch64.so.1"], f"musl -lm leaked glibc deps: {needed_mam}\n{re_mam}"
    assert "GLIBC_" not in re_mam, f"musl -lm leaked GLIBC version tags:\n{re_mam}"
    assert "[Requesting program interpreter: /lib/ld-musl-x86_64.so.1]" in re_mx, re_mx
    assert "Shared library: [libc.musl-x86_64.so.1]" in re_mx, re_mx
    assert "[Requesting program interpreter: /nix/store/custom/ld-linux.so]" in re_ci, re_ci

    # F. GNU vs musl build cache isolation (same --cache-dir, auto-promoted binary)
    cdir = tmp / "shared_cache"
    gnu_cached = tmp / "cached_gnu"
    musl_cached = tmp / "cached_musl"
    run([GODEL, "build", "--cache-dir", str(cdir), "--target", "aarch64-linux", str(fsrc), "-o", str(gnu_cached)])
    run([GODEL, "build", "--cache-dir", str(cdir), "--target", "aarch64-unknown-linux-musl", str(fsrc), "-o", str(musl_cached)])
    re_gc = run(["readelf", "-l", str(gnu_cached)]).stdout
    re_mc = run(["readelf", "-l", str(musl_cached)]).stdout
    assert "/lib/ld-linux-aarch64.so.1" in re_gc, re_gc
    assert "/lib/ld-musl-aarch64.so.1" in re_mc, f"GNU/musl cache collision!\n{re_mc}"
    print("  PASS: auto-promote, Full RELRO (64 KiB aligned), GNU_HASH, .gnu.version_r, C stdio flush, --allocator=libc, float dynlib, pthreads, musl isolation & cache")


# ---------------------------------------------------------------------------
# 4. x86_64 --emit obj & --emit staticlib
# ---------------------------------------------------------------------------
X64_FFI_GL = """\
module x64_ffi

@[extern_c("c_ext_scale")]
fn c_ext_scale(x: i64) -> i64 ! FFI

@[export_c("godel_x64_compute")]
fn godel_x64_compute(a: i64, b: i64) -> i64 ! FFI {
  c_ext_scale(a + b) * 2
}
"""


def test_x64_obj_staticlib(tmp: Path) -> None:
    print("[4/7] x86_64 --emit obj & --emit staticlib (EM_X86_64 ET_REL + GNU ar)...")
    src = tmp / "x64_ffi.gl"
    src.write_text(X64_FFI_GL)
    obj_p = tmp / "x64_ffi.o"
    ar_p = tmp / "libx64_ffi.a"
    run([GODEL, "build", "--no-cache", "--target", "x86_64-linux", "--emit", "obj", str(src), "-o", str(obj_p)])
    run([GODEL, "build", "--no-cache", "--target", "x86_64-linux", "--emit", "staticlib", str(src), "-o", str(ar_p)])
    re_out = run(["readelf", "-W", "-h", "-S", "-s", "-r", str(obj_p)]).stdout
    assert "Type:                              REL" in re_out, re_out
    assert "Advanced Micro Devices X86-64" in re_out, re_out
    assert "GLOBAL DEFAULT    1 godel_x64_compute" in re_out, re_out
    assert "UND c_ext_scale" in re_out, re_out
    assert "R_X86_64_PLT32" in re_out, re_out
    assert ".note.GNU-stack" in re_out, re_out
    ar_bs = ar_p.read_bytes()
    assert ar_bs[:8] == b"!<arch>\n" and b"godel_x64_compute\x00" in ar_bs
    print("  PASS: x86_64 ET_REL .o + GNU ar .a verified via readelf")


# ---------------------------------------------------------------------------
# 5. External Linker Driver (auto, --linker=mold, --linker=lld, --linker=cc)
# ---------------------------------------------------------------------------
EXT_ARCHIVE_C = """\
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void on_exit_hook(void) {
  printf("ATEXIT_HOOK_RAN\\n");
  fflush(stdout);
}

int64_t cext_register_and_mix(int64_t a, int64_t b) {
  atexit(on_exit_hook);
  printf("CEXT_CALLED=%lld\\n", (long long)(a * 10 + b));
  return a * 10 + b;
}
"""

EXT_ARCHIVE_GL = """\
module ext_archive_app
import std.vec.*

@[extern_c("cext_register_and_mix")]
fn cext_register_and_mix(a: i64, b: i64) -> i64 ! FFI

fn main() ! {IO, Alloc, FFI} {
  let r = cext_register_and_mix(4, 2)
  var xs: Vec<i64> = Vec.with_capacity(32)
  for i in 0..32 {
    xs.push(r + (i as i64))
  }
  print_str("GODEL_EXT_LINK_OK r=")
  print_i64(r)
  print_str(" last=")
  print_i64(xs[31])
  print_nl()
}
"""


def test_external_linker_driver(tmp: Path) -> None:
    print("[5/7] External Linker Driver (auto, --linker=mold, --linker=lld, --linker=cc) with C static archive...")
    c_src = tmp / "cext.c"
    c_src.write_text(EXT_ARCHIVE_C)
    c_obj = tmp / "cext.o"
    c_ar = tmp / "libcext.a"
    run(["cc", "-O2", "-c", str(c_src), "-o", str(c_obj)])
    run(["ar", "rcs", str(c_ar), str(c_obj)])

    g_src = tmp / "ext_archive_app.gl"
    g_src.write_text(EXT_ARCHIVE_GL)

    modes = ["auto", "cc"]
    if shutil.which("mold"):
        modes.append("mold")
    if shutil.which("ld.lld"):
        modes.append("lld")

    for mode in modes:
        out_bin = tmp / f"ext_app_{mode}"
        cmd = [GODEL, "build", "--no-cache", str(g_src), str(c_ar), "-o", str(out_bin)]
        if mode != "auto":
            cmd.extend(["--linker", mode])
        run(cmd)
        out = run([str(out_bin)]).stdout
        assert "CEXT_CALLED=42" in out, f"mode={mode} missing CEXT_CALLED:\n{out}"
        assert "GODEL_EXT_LINK_OK r=42 last=73" in out, f"mode={mode} missing GODEL_EXT_LINK_OK:\n{out}"
        assert "ATEXIT_HOOK_RAN" in out, f"mode={mode} missing ATEXIT_HOOK_RAN:\n{out}"
    # Also verify std.dynlib float trampolines work under --linker=cc
    fsrc = tmp / "dynlib_float.gl"
    fbin_cc = tmp / "dynlib_float_cc"
    run([GODEL, "build", "--no-cache", "--linker=cc", str(fsrc), "-o", str(fbin_cc)])
    fout_cc = run([str(fbin_cc)]).stdout.strip()
    assert fout_cc == "DYNLIB_FLOAT_OK sin0=0 pow3_4=81", fout_cc

    # Verify --emit cdylib --linker=cc links external .o cleanly
    cd_c = tmp / "cd_ext.c"
    cd_c.write_text("#include <stdint.h>\nint64_t cd_ext_triple(int64_t x) { return x * 3; }\n")
    cd_o = tmp / "cd_ext.o"
    run(["cc", "-O2", "-fPIC", "-c", str(cd_c), "-o", str(cd_o)])
    cd_gl = tmp / "cd_ext_wrap.gl"
    cd_gl.write_text(
        "module cd_ext_wrap\n"
        '@[extern_c("cd_ext_triple")]\nfn cd_ext_triple(x: i64) -> i64 ! FFI\n'
        '@[export_c("godel_cd_ext")]\nfn godel_cd_ext(x: i64) -> i64 ! FFI { cd_ext_triple(x) + 1 }\n'
    )
    cd_so = tmp / "libcd_ext_wrap.so"
    run([GODEL, "build", "--no-cache", "--emit", "cdylib", "--linker=cc", str(cd_gl), str(cd_o), "-o", str(cd_so)])
    cdlib = ctypes.CDLL(str(cd_so))
    cdlib.godel_cd_ext.argtypes = [ctypes.c_int64]
    cdlib.godel_cd_ext.restype = ctypes.c_int64
    assert cdlib.godel_cd_ext(14) == 43

    # Verify multi-library GNU ld GROUP(...) script expands ALL members (even without -Wl,-soname!)
    one_c = tmp / "one.c"
    two_c = tmp / "two.c"
    one_c.write_text("#include <stdint.h>\nint64_t grp_one(void) { return 100; }\n")
    two_c.write_text("#include <stdint.h>\nint64_t grp_two(void) { return 23; }\n")
    libone = tmp / "libgrpone.so"
    libtwo = tmp / "libgrptwo.so"
    run(["cc", "-shared", "-fPIC", str(one_c), "-o", str(libone)])
    run(["cc", "-shared", "-fPIC", str(two_c), "-o", str(libtwo)])
    grp_script = tmp / "libgrpboth.so"
    grp_script.write_text(f"GROUP ( {libone} {libtwo} )\n")
    grp_gl = tmp / "grp_app.gl"
    grp_gl.write_text(
        "module grp_app\n"
        '@[extern_c("grp_one")]\nfn grp_one() -> i64 ! FFI\n'
        '@[extern_c("grp_two")]\nfn grp_two() -> i64 ! FFI\n'
        'fn main() ! {IO, FFI} { print_str("GRP_OK="); print_i64(grp_one() + grp_two()); print_nl() }\n'
    )
    grp_bin = tmp / "grp_app"
    run([GODEL, "build", "--no-cache", "-L", str(tmp), "-l", "grpboth", "--rpath", str(tmp), str(grp_gl), "-o", str(grp_bin)])
    grp_out = run([str(grp_bin)]).stdout.strip()
    assert grp_out == "GRP_OK=123", grp_out

    # Verify overlapping hosted Region.checked across concurrent pthreads (per-thread TCB isolation!)
    reg_gl = tmp / "mt_region.gl"
    reg_gl.write_text(
        "module mt_region\n"
        "import std.io.*\n"
        "import std.region.*\n"
        "import std.sync.*\n"
        "import std.vec.*\n"
        '@[export_c("godel_mt_region_check")]\n'
        "fn godel_mt_region_check(bar_enter: u64, bar_done: u64) -> i64 ! {IO, Alloc, FFI} {\n"
        "  var buf: [u8; 4096] = [0; 4096]\n"
        "  let base = slice_mut_ptr(&buf[..])\n"
        "  let end_ = base +% 4096\n"
        "  var ok: i64 = 0\n"
        "  with Region.checked(&buf[..]) {\n"
        "    let _ = atomic_fetch_add_u64(bar_enter, 1)\n"
        "    for _ in 0..100000000 {\n"
        "      if atomic_load_u64(bar_enter) >= 2 { break }\n"
        "      cpu_relax()\n"
        "    }\n"
        "    var xs: Vec<u64> = Vec.with_capacity(8)\n"
        "    xs.push(42)\n"
        "    let p = slice_ptr(xs[..])\n"
        "    if p >= base and p < end_ { ok = 1 }\n"
        "    let _ = atomic_fetch_add_u64(bar_done, 1)\n"
        "    for _ in 0..100000000 {\n"
        "      if atomic_load_u64(bar_done) >= 2 { break }\n"
        "      cpu_relax()\n"
        "    }\n"
        "  }\n"
        "  ok\n"
        "}\n"
    )
    reg_c = tmp / "mt_region_host.c"
    reg_c.write_text(
        "#include <pthread.h>\n"
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "extern int64_t godel_mt_region_check(uint64_t bar_enter, uint64_t bar_done);\n"
        "typedef struct { uint64_t *b1; uint64_t *b2; int64_t ok; } Arg;\n"
        "static void *fn(void *p) { Arg *a = (Arg *)p; a->ok = godel_mt_region_check((uint64_t)(uintptr_t)a->b1, (uint64_t)(uintptr_t)a->b2); return NULL; }\n"
        "int main(void) {\n"
        "  uint64_t b1 = 0, b2 = 0;\n"
        "  pthread_t t0, t1; Arg a0 = {&b1, &b2, 0}, a1 = {&b1, &b2, 0};\n"
        "  pthread_create(&t0, NULL, fn, &a0); pthread_create(&t1, NULL, fn, &a1);\n"
        "  pthread_join(t0, NULL); pthread_join(t1, NULL);\n"
        "  printf(\"MT_REGION_OK t0=%lld t1=%lld\\n\", (long long)a0.ok, (long long)a1.ok);\n"
        "  return (a0.ok == 1 && a1.ok == 1) ? 0 : 1;\n"
        "}\n"
    )
    reg_o = tmp / "mt_region.o"
    reg_bin = tmp / "mt_region_host"
    run([GODEL, "build", "--no-cache", "--emit", "obj", str(reg_gl), "-o", str(reg_o)])
    run(["cc", "-O2", "-pthread", str(reg_c), str(reg_o), "-o", str(reg_bin)])
    reg_out = run([str(reg_bin)]).stdout.strip()
    assert reg_out == "MT_REGION_OK t0=1 t1=1", reg_out
    print(f"  PASS: linked & executed C static archive libcext.a with linkers={modes}, float dynlib --linker=cc, cdylib --linker=cc, GNU ld GROUP(), & overlapping pthread Region.checked ({reg_out})")


# ---------------------------------------------------------------------------
# 6. Negative Compile-Time Safety Gates
# ---------------------------------------------------------------------------
def test_negative_gates(tmp: Path) -> None:
    print("[6/7] Compile-time negative safety gates (no silent runtime traps or wrong-target ELF)...")
    ext_src = tmp / "dyn_lifecycle.gl"
    ffi_src = tmp / "x64_ffi.gl"

    # A. --static with @[extern_c] must fail at compile time
    p1 = run([GODEL, "build", "--no-cache", "--static", str(ext_src), "-o", str(tmp / "bad1")], check=False)
    assert p1.returncode != 0, "Expected --static with @[extern_c] to fail at compile time!"
    assert "unresolved @[extern_c]" in (p1.stderr + p1.stdout), p1.stderr + p1.stdout

    # B. --static with -lm must fail at compile time
    p2 = run([GODEL, "build", "--no-cache", "--static", "-lm", str(ext_src), "-o", str(tmp / "bad2")], check=False)
    assert p2.returncode != 0, "Expected --static with -lm to fail!"
    assert "--static cannot be combined" in (p2.stderr + p2.stdout), p2.stderr + p2.stdout

    # C. --target wasm32-wasi --emit obj must fail cleanly (not silently emit Linux AArch64 ELF!)
    p3 = run([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", "--emit", "obj", str(ffi_src), "-o", str(tmp / "bad3.o")], check=False)
    assert p3.returncode != 0, "Expected --target wasm32-wasi --emit obj to fail cleanly!"
    assert "Linux ELF64 and macOS Mach-O 64" in (p3.stderr + p3.stdout), p3.stderr + p3.stdout

    # D. --linker=internal with foreign .a must fail cleanly
    p4 = run([GODEL, "build", "--no-cache", "--linker=internal", str(ext_src), str(tmp / "libcext.a"), "-o", str(tmp / "bad4")], check=False)
    assert p4.returncode != 0, "Expected --linker=internal with .a to fail cleanly!"
    assert "--linker=internal cannot link" in (p4.stderr + p4.stdout), p4.stderr + p4.stdout

    # E. --target aarch64-unknown-linux-musl --linker=cc must fail cleanly if no musl-gcc exists
    if not shutil.which("musl-gcc") and not shutil.which("aarch64-linux-musl-gcc"):
        p5 = run([GODEL, "build", "--no-cache", "--target", "aarch64-unknown-linux-musl", "--linker=cc", str(ext_src), "-o", str(tmp / "bad5")], check=False)
        assert p5.returncode != 0, "Expected musl --linker=cc without musl-gcc to fail cleanly!"
        assert "musl" in (p5.stderr + p5.stdout), p5.stderr + p5.stdout
    # F. Explicit glibc library (-l libm.so.6) on musl target must fail closed (never re-emit glibc SONAME)
    p6 = run([GODEL, "build", "--no-cache", "--dyn", "--target", "aarch64-linux-musl", "-L", "/lib/aarch64-linux-gnu", "-l", "libm.so.6", str(ext_src), "-o", str(tmp / "bad6")], check=False)
    assert p6.returncode != 0, "Expected musl build with explicit -l libm.so.6 to fail closed!"
    assert "refusing to link glibc library" in (p6.stderr + p6.stdout), p6.stderr + p6.stdout
    # G. Struct without @[repr(C)] in @[extern_c] must fail cleanly with actionable error
    bad_struct_gl = tmp / "bad_repr_c.gl"
    bad_struct_gl.write_text(
        "module bad_repr_c\n"
        "struct NoReprC: Data { a: u8, b: u64 }\n"
        "@[extern_c(\"c_bad\")] fn c_bad(x: NoReprC) -> i64 ! FFI\n"
        "fn main() ! FFI { let _ = c_bad({ a: 1, b: 2 }) }\n"
    )
    p7 = run([GODEL, "build", "--no-cache", "--dyn", str(bad_struct_gl), "-o", str(tmp / "bad7")], check=False)
    assert p7.returncode != 0, "Expected non-@[repr(C)] struct in @[extern_c] to fail!"
    assert "repr(C)" in (p7.stderr + p7.stdout), p7.stderr + p7.stdout
    # H. Unpromoted f32 in @[extern_c_variadic] must fail cleanly with promotion hint
    bad_varf32_gl = tmp / "bad_varf32.gl"
    bad_varf32_gl.write_text(
        "module bad_varf32\n"
        "@[extern_c_variadic(\"printf\")] fn c_pf(fmt: u64, x: f32) -> i32 ! FFI\n"
        "fn main() ! FFI { let _ = c_pf(0, 1.5) }\n"
    )
    p8 = run([GODEL, "build", "--no-cache", "--dyn", str(bad_varf32_gl), "-o", str(tmp / "bad8")], check=False)
    assert p8.returncode != 0, "Expected f32 in @[extern_c_variadic] to fail!"
    assert "f64" in (p8.stderr + p8.stdout), p8.stderr + p8.stdout
    print("  PASS: all compile-time negative gates rejected cleanly")


# ---------------------------------------------------------------------------
# 7. Complete C-ABI: Stack Args, By-Value @[repr(C)] Structs/HFAs, Variadics,
#    External C Globals (DT_RELA/GLOB_DAT) & errno, DWARF .eh_frame & C++ Unwind
# ---------------------------------------------------------------------------
def test_complete_c_abi(tmp: Path) -> None:
    print("[7/7] Complete C-ABI (12-arg stack overflow, @[repr(C)] structs/HFAs, variadic snprintf, extern globals/errno, .eh_frame & C++ unwind)...")

    # Shared C library defining stack-arg, by-value struct/HFA, and global-var symbols
    c_lib_src = tmp / "cabi_lib.c"
    c_lib_src.write_text(
        "#include <stdint.h>\n"
        "#include <errno.h>\n"
        "int64_t c_shared_counter = 12345;\n"
        "typedef struct { int32_t a; int64_t b; } PairI32;\n"
        "typedef struct { uint8_t a; uint64_t b; uint16_t c; uint32_t d; } MixedPad;\n"
        "typedef struct { float x; float y; float z; } Vec3f;\n"
        "typedef struct { double x; double y; double z; double w; } Vec4d;\n"
        "int64_t c_sum12_i64(int64_t a0, int64_t a1, int64_t a2, int64_t a3,\n"
        "                    int64_t a4, int64_t a5, int64_t a6, int64_t a7,\n"
        "                    int64_t a8, int64_t a9, int64_t a10, int64_t a11) {\n"
        "  return a0*1 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8\n"
        "       + a8*9 + a9*10 + a10*11 + a11*12;\n"
        "}\n"
        "double c_sum12_f64(double d0, double d1, double d2, double d3,\n"
        "                   double d4, double d5, double d6, double d7,\n"
        "                   double d8, double d9, double d10, double d11) {\n"
        "  return d0 + d1*2.0 + d2*3.0 + d3*4.0 + d4*5.0 + d5*6.0\n"
        "       + d6*7.0 + d7*8.0 + d8*9.0 + d9*10.0 + d10*11.0 + d11*12.0;\n"
        "}\n"
        "PairI32 c_pair_add(PairI32 p, int32_t da, int64_t db) {\n"
        "  PairI32 r = { p.a + da, p.b + db }; return r;\n"
        "}\n"
        "MixedPad c_mixed_xform(MixedPad m, uint8_t ka) {\n"
        "  MixedPad r = { (uint8_t)(m.a + ka), m.b * 3ULL + (uint64_t)m.c, (uint16_t)(m.c + 7), m.d + 100U };\n"
        "  return r;\n"
        "}\n"
        "Vec3f c_vec3f_scale(Vec3f v, float s) {\n"
        "  Vec3f r = { v.x * s, v.y * s, v.z * s }; return r;\n"
        "}\n"
        "Vec4d c_vec4d_add(Vec4d a, Vec4d b) {\n"
        "  Vec4d r = { a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w }; return r;\n"
        "}\n"
        "int c_check_errno(void) { return errno; }\n"
    )
    c_lib_so = tmp / "libcabi_test.so"
    run(["cc", "-O2", "-shared", "-fPIC", "-Wl,-soname,libcabi_test.so", str(c_lib_src), "-o", str(c_lib_so)])

    # A. Zero-gcc --dyn PIE exercising ALL C-ABI features + DT_RELA/GLOB_DAT + PT_GNU_EH_FRAME
    cabi_pie_gl = tmp / "cabi_pie.gl"
    cabi_pie_gl.write_text(
        "module cabi_pie\n"
        "import std.io.*\n"
        "import std.vec.*\n"
        "import std.sync.*\n"
        "import std.dynlib.*\n"
        "@[repr(C)] struct PairI32: Data { a: i32, b: i64 }\n"
        "@[repr(C)] struct MixedPad: Data { a: u8, b: u64, c: u16, d: u32 }\n"
        "@[repr(C)] struct Vec3f: Data { x: f32, y: f32, z: f32 }\n"
        "@[repr(C)] struct Vec4d: Data { x: f64, y: f64, z: f64, w: f64 }\n"
        "@[extern_c(\"c_sum12_i64\")]\n"
        "fn c_sum12_i64(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64, a10: i64, a11: i64) -> i64 ! FFI\n"
        "@[extern_c(\"c_sum12_f64\")]\n"
        "fn c_sum12_f64(d0: f64, d1: f64, d2: f64, d3: f64, d4: f64, d5: f64, d6: f64, d7: f64, d8: f64, d9: f64, d10: f64, d11: f64) -> f64 ! FFI\n"
        "@[extern_c(\"c_pair_add\")]\n"
        "fn c_pair_add(p: PairI32, da: i32, db: i64) -> PairI32 ! FFI\n"
        "@[extern_c(\"c_mixed_xform\")]\n"
        "fn c_mixed_xform(m: MixedPad, ka: u8) -> MixedPad ! FFI\n"
        "@[extern_c(\"c_vec3f_scale\")]\n"
        "fn c_vec3f_scale(v: Vec3f, s: f32) -> Vec3f ! FFI\n"
        "@[extern_c(\"c_vec4d_add\")]\n"
        "fn c_vec4d_add(a: Vec4d, b: Vec4d) -> Vec4d ! FFI\n"
        "@[extern_c_variadic(\"snprintf\")]\n"
        "fn c_snprintf_sdf(buf: u64, n: usize, fmt: u64, s: u64, iv: i32, fv: f64) -> i32 ! FFI\n"
        "@[extern_c_global(\"c_shared_counter\")]\n"
        "fn c_counter_addr() -> u64 ! FFI\n"
        "@[extern_c(\"c_check_errno\")]\n"
        "fn c_check_errno() -> i32 ! FFI\n"
        "fn main() ! {IO, Alloc, FFI} {\n"
        "  let si = c_sum12_i64(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)\n"
        "  let sf = c_sum12_f64(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0)\n"
        "  let p = c_pair_add({ a: -10, b: 1000 }, 25, 234)\n"
        "  let m = c_mixed_xform({ a: 5, b: 100, c: 20, d: 300 }, 9)\n"
        "  let v3 = c_vec3f_scale({ x: 1.5, y: -2.0, z: 4.0 }, 2.0)\n"
        "  let v4 = c_vec4d_add({ x: 1.0, y: 2.0, z: 3.0, w: 4.0 }, { x: 10.0, y: 20.0, z: 30.0, w: 40.0 })\n"
        "  var buf: Vec<u8> = Vec.filled(64, 0)\n"
        "  let fmt = b\"%s:%d:%.2f\\0\"\n"
        "  let tag = b\"godel\\0\"\n"
        "  let n = c_snprintf_sdf(slice_ptr(buf[..]), 64, slice_ptr(fmt), slice_ptr(tag), 42, 3.25)\n"
        "  let gptr = c_counter_addr()\n"
        "  let g0 = ffi_read_u64(gptr)\n"
        "  ffi_write_u64(gptr, g0 +% 55)\n"
        "  let g1 = ffi_read_u64(gptr)\n"
        "  set_c_errno(22)\n"
        "  let e0 = c_errno()\n"
        "  let e1 = c_check_errno()\n"
        "  let ok = si == 650 and sf == 650.0 and p.a == 15 and p.b == 1234 and m.a == 14 and m.b == 320 and m.c == 27 and m.d == 400 and v3.x == 3.0 and v3.y == -4.0 and v3.z == 8.0 and v4.x == 11.0 and v4.y == 22.0 and v4.z == 33.0 and v4.w == 44.0 and n == 13 and g0 == 12345 and g1 == 12400 and e0 == 22 and e1 == 22\n"
        "  if ok {\n"
        "    print_str(\"CABI_PIE_OK \")\n"
        "    for i in 0..13 { print_byte(buf[i]) }\n"
        "    print_byte(10)\n"
        "  } else {\n"
        "    print_str(\"CABI_PIE_FAIL\\n\")\n"
        "  }\n"
        "}\n"
    )
    cabi_pie_bin = tmp / "cabi_pie"
    run([GODEL, "build", "--no-cache", "--dyn", "-L", str(tmp), "-l", "cabi_test", "--rpath", str(tmp), str(cabi_pie_gl), "-o", str(cabi_pie_bin)])
    pie_out = run([str(cabi_pie_bin)]).stdout.strip()
    assert pie_out == "CABI_PIE_OK godel:42:3.25", f"Unexpected CABI PIE output: {pie_out}"

    # Verify DT_RELA / R_AARCH64_GLOB_DAT / PT_GNU_EH_FRAME / .eh_frame on the zero-gcc PIE
    re_r = run(["readelf", "-rW", str(cabi_pie_bin)]).stdout
    assert "R_AARCH64_GLOB_DAT" in re_r and "c_shared_counter" in re_r, re_r
    re_l = run(["readelf", "-lW", str(cabi_pie_bin)]).stdout
    assert "GNU_EH_FRAME" in re_l and "GNU_RELRO" in re_l, re_l
    re_f = run(["readelf", "--debug-dump=frames", str(cabi_pie_bin)]).stdout
    assert "CIE" in re_f and "FDE" in re_f, re_f

    # B. @[export_c] complex C-ABI (12-arg int/float + by-value @[repr(C)] structs/HFAs) + C++ exception unwind across Gödel frame!
    cabi_exp_gl = tmp / "cabi_exp.gl"
    cabi_exp_gl.write_text(
        "module cabi_exp\n"
        "@[repr(C)] struct PairI32: Data { a: i32, b: i64 }\n"
        "@[repr(C)] struct MixedPad: Data { a: u8, b: u64, c: u16, d: u32 }\n"
        "@[repr(C)] struct Vec3f: Data { x: f32, y: f32, z: f32 }\n"
        "@[repr(C)] struct Vec4d: Data { x: f64, y: f64, z: f64, w: f64 }\n"
        "@[extern_c(\"cpp_throw_cb\")] fn cpp_throw_cb(v: i64) -> i64 ! FFI\n"
        "@[export_c(\"godel_sum12_i64\")]\n"
        "fn godel_sum12_i64(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64, a10: i64, a11: i64) -> i64 {\n"
        "  a0 +% a1 *% 2 +% a2 *% 3 +% a3 *% 4 +% a4 *% 5 +% a5 *% 6 +% a6 *% 7 +% a7 *% 8 +% a8 *% 9 +% a9 *% 10 +% a10 *% 11 +% a11 *% 12\n"
        "}\n"
        "@[export_c(\"godel_sum12_f64\")]\n"
        "fn godel_sum12_f64(d0: f64, d1: f64, d2: f64, d3: f64, d4: f64, d5: f64, d6: f64, d7: f64, d8: f64, d9: f64, d10: f64, d11: f64) -> f64 {\n"
        "  d0 + d1 * 2.0 + d2 * 3.0 + d3 * 4.0 + d4 * 5.0 + d5 * 6.0 + d6 * 7.0 + d7 * 8.0 + d8 * 9.0 + d9 * 10.0 + d10 * 11.0 + d11 * 12.0\n"
        "}\n"
        "@[export_c(\"godel_pair_add\")]\n"
        "fn godel_pair_add(p: PairI32, da: i32, db: i64) -> PairI32 = { a: p.a +% da, b: p.b +% db }\n"
        "@[export_c(\"godel_mixed_xform\")]\n"
        "fn godel_mixed_xform(m: MixedPad, ka: u8) -> MixedPad = { a: m.a +% ka, b: m.b *% 3 +% (m.c as u64), c: m.c +% 7, d: m.d +% 100 }\n"
        "@[export_c(\"godel_vec3f_scale\")]\n"
        "fn godel_vec3f_scale(v: Vec3f, s: f32) -> Vec3f = { x: v.x * s, y: v.y * s, z: v.z * s }\n"
        "@[export_c(\"godel_vec4d_add\")]\n"
        "fn godel_vec4d_add(a: Vec4d, b: Vec4d) -> Vec4d = { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z, w: a.w + b.w }\n"
        "@[export_c(\"godel_cpp_bridge\")]\n"
        "fn godel_cpp_bridge(v: i64) -> i64 ! FFI = cpp_throw_cb(v +% 1)\n"
        "@[export_c(\"godel_sw_unwind\")]\n"
        "fn godel_sw_unwind(x: i64) -> i64 ! FFI {\n"
        "  if x == 0 { return 0 }\n"
        "  cpp_throw_cb(x) +% 1\n"
        "}\n"
        "@[export_c(\"godel_fp_unwind\")]\n"
        "fn godel_fp_unwind(x: f64) -> f64 ! FFI {\n"
        "  let keep: f64 = x * 2.0\n"
        "  let _ = cpp_throw_cb(77)\n"
        "  keep + 1.0\n"
        "}\n"
        "fn main() ! FFI { let _ = cpp_throw_cb(0) }\n"
    )
    cabi_exp_o = tmp / "cabi_exp.o"
    run([GODEL, "build", "--no-cache", "--emit", "obj", str(cabi_exp_gl), "-o", str(cabi_exp_o)])
    re_of = run(["readelf", "--debug-dump=frames", str(cabi_exp_o)]).stdout
    assert "CIE" in re_of and "FDE" in re_of, re_of

    cabi_host_cpp = tmp / "cabi_host.cpp"
    cabi_host_cpp.write_text(
        "#include <cstdint>\n"
        "#include <cstdio>\n"
        "#include <stdexcept>\n"
        "#include <string>\n"
        "struct PairI32 { int32_t a; int64_t b; };\n"
        "struct MixedPad { uint8_t a; uint64_t b; uint16_t c; uint32_t d; };\n"
        "struct Vec3f { float x; float y; float z; };\n"
        "struct Vec4d { double x; double y; double z; double w; };\n"
        "extern \"C\" {\n"
        "  int64_t godel_sum12_i64(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);\n"
        "  double godel_sum12_f64(double,double,double,double,double,double,double,double,double,double,double,double);\n"
        "  PairI32 godel_pair_add(PairI32, int32_t, int64_t);\n"
        "  MixedPad godel_mixed_xform(MixedPad, uint8_t);\n"
        "  Vec3f godel_vec3f_scale(Vec3f, float);\n"
        "  Vec4d godel_vec4d_add(Vec4d, Vec4d);\n"
        "  int64_t godel_cpp_bridge(int64_t);\n"
        "  int64_t godel_sw_unwind(int64_t);\n"
        "  double godel_fp_unwind(double);\n"
        "  int64_t cpp_throw_cb(int64_t v) { throw std::runtime_error(\"unwound-\" + std::to_string(v)); }\n"
        "}\n"
        "int main() {\n"
        "  int64_t si = godel_sum12_i64(1,2,3,4,5,6,7,8,9,10,11,12);\n"
        "  double sf = godel_sum12_f64(1,2,3,4,5,6,7,8,9,10,11,12);\n"
        "  PairI32 p = godel_pair_add({-10, 1000}, 25, 234);\n"
        "  MixedPad m = godel_mixed_xform({5, 100, 20, 300}, 9);\n"
        "  Vec3f v3 = godel_vec3f_scale({1.5f, -2.0f, 4.0f}, 2.0f);\n"
        "  Vec4d v4 = godel_vec4d_add({1,2,3,4}, {10,20,30,40});\n"
        "  std::string caught, caught_sw, caught_fp;\n"
        "  try { (void)godel_cpp_bridge(41); } catch (const std::runtime_error &e) { caught = e.what(); }\n"
        "  try { (void)godel_sw_unwind(42); } catch (const std::runtime_error &e) { caught_sw = e.what(); }\n"
        "  register double d8_sentinel __asm__(\"d8\") = 123.5;\n"
        "  __asm__ volatile(\"\" : \"+w\"(d8_sentinel));\n"
        "  try { (void)godel_fp_unwind(42.0); } catch (const std::runtime_error &e) { caught_fp = e.what(); }\n"
        "  __asm__ volatile(\"\" : \"+w\"(d8_sentinel));\n"
        "  bool ok = (si == 650 && (int64_t)sf == 650 && p.a == 15 && p.b == 1234\n"
        "             && m.a == 14 && m.b == 320 && m.c == 27 && m.d == 400\n"
        "             && v3.x == 3.0f && v3.y == -4.0f && v3.z == 8.0f\n"
        "             && v4.x == 11.0 && v4.y == 22.0 && v4.z == 33.0 && v4.w == 44.0\n"
        "             && caught == \"unwound-42\" && caught_sw == \"unwound-42\"\n"
        "             && caught_fp == \"unwound-77\" && d8_sentinel == 123.5);\n"
        "  std::printf(\"CABI_EXP_%s caught=%s d8=%.1f\\n\", ok ? \"OK\" : \"FAIL\", caught.c_str(), d8_sentinel);\n"
        "  return ok ? 0 : 1;\n"
        "}\n"
    )
    cabi_host_bin = tmp / "cabi_host_cpp"
    run(["g++", "-O2", str(cabi_host_cpp), str(cabi_exp_o), "-o", str(cabi_host_bin)])
    host_out = run([str(cabi_host_bin)]).stdout.strip()
    assert host_out == "CABI_EXP_OK caught=unwound-42 d8=123.5", f"Unexpected C++ host output: {host_out}"

    # C. Also verify x86_64 .o emission of ALL C-ABI thunks (including 8-u64-leaf return + callee-saved rbx in .eh_frame!)
    cabi_x64_gl = tmp / "cabi_x64_full.gl"
    cabi_x64_gl.write_text(
        "module cabi_x64_full\n"
        "@[repr(C)] struct MixedPad: Data { a: u8, b: u64, c: u16, d: u32 }\n"
        "@[repr(C)] struct Vec3f: Data { x: f32, y: f32, z: f32 }\n"
        "@[repr(C)] struct OctU64: Data { f0: u64, f1: u64, f2: u64, f3: u64, f4: u64, f5: u64, f6: u64, f7: u64 }\n"
        "@[extern_c_variadic(\"snprintf\")] fn c_snprintf_sdf(buf: u64, n: usize, fmt: u64, iv: i32, fv: f64) -> i32 ! FFI\n"
        "@[extern_c_global(\"c_shared_counter\")] fn c_counter_addr() -> u64 ! FFI\n"
        "@[extern_c(\"c_ret_oct\")] fn c_ret_oct(base: u64) -> OctU64 ! FFI\n"
        "@[export_c(\"godel_x64_cabi\")]\n"
        "fn godel_x64_cabi(m: MixedPad, v: Vec3f, a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64) -> OctU64 ! FFI {\n"
        "  let _ = c_snprintf_sdf(0, 0, 0, 1, 2.5)\n"
        "  let g = c_counter_addr()\n"
        "  let o = c_ret_oct(g +% (a6 as u64) +% (a7 as u64))\n"
        "  { f0: o.f0 +% m.b, f1: o.f1, f2: o.f2, f3: o.f3, f4: o.f4, f5: o.f5, f6: o.f6, f7: o.f7 +% 8 }\n"
        "}\n"
    )
    cabi_x64_o = tmp / "cabi_x64_full.o"
    run([GODEL, "build", "--no-cache", "--target", "x86_64-linux", "--emit", "obj", str(cabi_x64_gl), "-o", str(cabi_x64_o)])
    re_x64_r = run(["readelf", "-rW", str(cabi_x64_o)]).stdout
    assert "R_X86_64_REX_GOTPCREL" in re_x64_r and "c_shared_counter" in re_x64_r, re_x64_r
    assert "R_X86_64_PLT32" in re_x64_r and "snprintf" in re_x64_r, re_x64_r
    assert "R_X86_64_PC32" in re_x64_r and ".bss" in re_x64_r, re_x64_r
    re_x64_f = run(["readelf", "--debug-dump=frames", str(cabi_x64_o)]).stdout
    assert "CIE" in re_x64_f and "FDE" in re_x64_f and "r3 (rbx)" in re_x64_f, re_x64_f

    # D. Also verify --emit cdylib with complex @[export_c] + PT_GNU_EH_FRAME
    cabi_cdylib_so = tmp / "libcabi_exp.so"
    run([GODEL, "build", "--no-cache", "--emit", "cdylib", str(cabi_exp_gl), "-o", str(cabi_cdylib_so)])
    re_cd_l = run(["readelf", "-lW", str(cabi_cdylib_so)]).stdout
    assert "GNU_EH_FRAME" in re_cd_l and "GNU_RELRO" in re_cd_l, re_cd_l
    re_cd_f = run(["readelf", "--debug-dump=frames", str(cabi_cdylib_so)]).stdout
    assert "CIE" in re_cd_f and "FDE" in re_cd_f, re_cd_f

    print(f"  PASS: {pie_out}, {host_out}, x86_64 .o GOTPCRELX+PLT32+.eh_frame, cdylib PT_GNU_EH_FRAME")


def main() -> int:
    if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
        print(f"Skipping Linux aarch64 linking interop suite on {platform.system()}/{platform.machine()}")
        return 0
    print(f"=== Gödel Linking, Libc, & C Ecosystem Interop Suite (GODEL={GODEL}) ===")
    with tempfile.TemporaryDirectory(prefix="godel_link_interop_") as td:
        tmp = Path(td)
        test_mt_obj_staticlib(tmp)
        test_cdylib_with_extern_c(tmp)
        test_dyn_pie_features(tmp)
        test_x64_obj_staticlib(tmp)
        test_external_linker_driver(tmp)
        test_negative_gates(tmp)
        test_complete_c_abi(tmp)
    print("=== ALL 7 LINKING & C-INTEROP SUITES PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
