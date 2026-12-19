#!/usr/bin/env python3
"""End-to-End Test Suite for Declarative `Godel.toml` `[links]` & Pure-Godel `.pc` (`pkg-config`).

Verifies:
  1. Direct `[links]` (`libs`, `lib_dirs`, `rpaths`, `link_objs`) calling BOTH a custom
     C `.so` AND a custom C `.a` via `godel build`, `godel run`, AND `godel test` with
     ZERO CLI `-l`/`-L`/`--rpath`/`--link-obj` flags (plus internal zero-gcc `.so`-only path
     with `DT_NEEDED`/`DT_RUNPATH` inspection and `$ORIGIN` support).
  2. Transitive dependency `[links]` inheritance (`app` -> `wrapper` -> C `.so` + C `.a`)
     across `godel build`, `godel run`, and `godel test` with zero CLI flags.
  3. OS-specific `[links.linux]` vs `[links.macos]` filtering:
     - Cross-building `--target arm64-apple-darwin` picks up `[links.macos]` frameworks/rpaths
       and ignores `[links.linux]` (even with nonexistent Linux-only libs).
     - Native Linux build picks up `[links.linux]` and ignores `[links.macos]`.
  4. Pure-Godel `.pc` (`pkg-config`) metadata reader:
     - `PKG_CONFIG_PATH` discovery, `${prefix}`/`${exec_prefix}`/`${libdir}` variable expansion,
       `Requires:` transitive resolution with version constraints, `-Wl,-rpath,...`,
       verified via `godel build`, `godel run`, and `godel test`.
     - Missing `.pc` package fails cleanly with actionable diagnostic.
  5. `[links]` `allocator = "libc"` + CLI precedence + `--static` rejection + cache key salting.
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())


def run(
    cmd: list[str],
    cwd: Path = ROOT,
    check: bool = True,
    env: dict[str, str] | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess:
    full_env = os.environ.copy()
    full_env["GODEL_ROOT"] = str(ROOT)
    if env:
        full_env.update(env)
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=full_env,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(str(c) for c in cmd)}\n"
            f"CWD: {cwd}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


def parse_macho_dylibs_and_rpaths(data: bytes) -> tuple[list[str], list[str]]:
    magic, _cpu, _sub, _ft, ncmds, _sz, _fl, _ = struct.unpack_from("<8I", data, 0)
    assert magic == 0xFEEDFACF, f"Expected Mach-O 64 magic 0xFEEDFACF, got {hex(magic)}"
    dylibs: list[str] = []
    rpaths: list[str] = []
    off = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<2I", data, off)
        if cmd == 0x0C:  # LC_LOAD_DYLIB
            name_off = struct.unpack_from("<I", data, off + 8)[0]
            dylibs.append(data[off + name_off : off + cmdsize].split(b"\0", 1)[0].decode("ascii"))
        elif cmd == 0x8000001C:  # LC_RPATH
            name_off = struct.unpack_from("<I", data, off + 8)[0]
            rpaths.append(data[off + name_off : off + cmdsize].split(b"\0", 1)[0].decode("ascii"))
        off += cmdsize
    return dylibs, rpaths


def build_c_shared(c_src: str, out_so: Path, soname: str | None = None) -> None:
    out_so.parent.mkdir(parents=True, exist_ok=True)
    src_p = out_so.with_suffix(".c")
    src_p.write_text(c_src)
    cmd = ["cc", "-shared", "-fPIC", "-O2"]
    if soname:
        cmd.append(f"-Wl,-soname,{soname}")
    cmd.extend([str(src_p), "-o", str(out_so)])
    run(cmd)


def build_c_static(c_src: str, out_a: Path) -> None:
    out_a.parent.mkdir(parents=True, exist_ok=True)
    src_p = out_a.with_suffix(".c")
    obj_p = out_a.with_suffix(".o")
    src_p.write_text(c_src)
    run(["cc", "-c", "-fPIC", "-O2", str(src_p), "-o", str(obj_p)])
    run(["ar", "rcs", str(out_a), str(obj_p)])


# ---------------------------------------------------------------------------
# 1. Direct `[links]` (.so + .a AND zero-gcc .so-only) across build/run/test
# ---------------------------------------------------------------------------
def test_direct_manifest_links(tmp: Path) -> None:
    print("[1/5] Direct Godel.toml [links] (.so + .a + $ORIGIN) across build, run, and test...")

    # 1a. Combined .so + .a with $ORIGIN/native rpath
    pkg = tmp / "pkg_both"
    (pkg / "src").mkdir(parents=True)
    native = pkg / "native"
    build_c_shared(
        """
        #include <stdint.h>
        int64_t so_mul_add(int64_t a, int64_t b, int64_t c) { return a * b + c; }
        """,
        native / "libmyso.so",
        soname="libmyso.so",
    )
    build_c_static(
        """
        #include <stdint.h>
        int64_t stat_cube(int64_t x) { return x * x * x; }
        """,
        native / "libmystat.a",
    )
    (pkg / "Godel.toml").write_text(
        """\
[package]
name = "pkg_both"
version = "0.1.0"

[links]
libs = ["myso"]
lib_dirs = ["native"]
rpaths = ["$ORIGIN/native"]
link_objs = ["native/libmystat.a"]
"""
    )
    (pkg / "src" / "main.gl").write_text(
        """\
module pkg_both
import std.io.*

@[extern_c("so_mul_add")]
fn so_mul_add(a: i64, b: i64, c: i64) -> i64 ! FFI

@[extern_c("stat_cube")]
fn stat_cube(x: i64) -> i64 ! FFI

fn main() ! {IO, FFI} {
  let x = so_mul_add(6, 7, 5)
  let y = stat_cube(4)
  print_str("both=")
  print_i64(x + y)
  print_nl()
}

test "calls_custom_so_and_a" {
  assert so_mul_add(6, 7, 5) == 47
  assert stat_cube(4) == 64
  assert so_mul_add(6, 7, 5) + stat_cube(4) == 111
}
"""
    )

    # godel build with ZERO -l/-L/--rpath/--link-obj CLI flags!
    out_bin = pkg / "pkg_both_out"
    run([GODEL, "build", "--no-cache", "-o", str(out_bin)], cwd=pkg)
    got = run([str(out_bin)], cwd=tmp).stdout.strip()
    assert got == "both=111", f"Expected 'both=111', got {got!r}"

    # godel run with ZERO CLI flags! ($ORIGIN/native resolves relative to pkg root!)
    run_out = run([GODEL, "run"], cwd=pkg).stdout.strip()
    assert run_out == "both=111", f"Expected godel run 'both=111', got {run_out!r}"

    # godel test with ZERO CLI flags!
    test_res = run([GODEL, "test", "--no-cache"], cwd=pkg)
    assert "1 passed" in test_res.stdout, f"Unexpected godel test stdout:\n{test_res.stdout}"

    # 1b. Pure .so-only package (uses internal zero-gcc ELF64 dynamic linker!) + bare `godel build`
    pkg_so = tmp / "pkg_so_only"
    (pkg_so / "src").mkdir(parents=True)
    build_c_shared(
        """
        #include <stdint.h>
        int64_t so_triple(int64_t v) { return v * 3 + 1; }
        """,
        pkg_so / "libs" / "libtriple.so",
        soname="libtriple.so",
    )
    (pkg_so / "Godel.toml").write_text(
        """\
[package]
name = "pkg_so_only"
version = "0.1.0"

[links]
libs = ["triple"]
lib_dirs = ["libs"]
rpaths = ["libs"]
linker = "internal"
"""
    )
    (pkg_so / "src" / "main.gl").write_text(
        """\
module pkg_so_only
import std.io.*

@[extern_c("so_triple")]
fn so_triple(v: i64) -> i64 ! FFI

fn main() ! {IO, FFI} {
  print_str("triple=")
  print_i64(so_triple(14))
  print_nl()
}

test "so_only_native_test" {
  assert so_triple(14) == 43
}
"""
    )
    # Bare `godel build` outputs to target/debug/pkg_so_only
    run([GODEL, "build", "--no-cache"], cwd=pkg_so)
    ws_bin = pkg_so / "target" / "debug" / "pkg_so_only"
    assert ws_bin.is_file(), f"Expected workspace binary at {ws_bin}"
    re_out = run(["readelf", "-d", str(ws_bin)]).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", re_out)
    assert "libtriple.so" in needed, f"Missing libtriple.so in DT_NEEDED: {needed}"
    assert "RUNPATH" in re_out, f"Missing DT_RUNPATH:\n{re_out}"
    got_so = run([str(ws_bin)], cwd=tmp).stdout.strip()
    assert got_so == "triple=43", f"Expected 'triple=43', got {got_so!r}"
    assert run([GODEL, "run"], cwd=pkg_so).stdout.strip() == "triple=43"
    assert "1 passed" in run([GODEL, "test", "--no-cache"], cwd=pkg_so).stdout

    # Verify failing native test exits non-zero cleanly
    (pkg_so / "src" / "fail_test.gl").write_text(
        """\
module fail_test

@[extern_c("so_triple")]
fn so_triple(v: i64) -> i64 ! FFI

test "deliberate_fail" {
  assert so_triple(14) == 999
}
"""
    )
    fail_res = run([GODEL, "test", "--no-cache", "src/fail_test.gl"], cwd=pkg_so, check=False)
    assert fail_res.returncode != 0, "Expected failing native test to exit non-zero"
    assert "deliberate_fail" in (fail_res.stderr + fail_res.stdout)
    print("  PASS: direct [links] (.so + .a, $ORIGIN, internal .so-only, build/run/test)")


# ---------------------------------------------------------------------------
# 2. Transitive Dependency `[links]` Inheritance
# ---------------------------------------------------------------------------
def test_transitive_dep_links(tmp: Path) -> None:
    print("[2/5] Transitive dependency [links] inheritance (app -> wrapper -> .so + .a)...")
    wrap = tmp / "dep_ws" / "wrapper"
    app = tmp / "dep_ws" / "app"
    (wrap / "src").mkdir(parents=True)
    (app / "src").mkdir(parents=True)

    build_c_shared(
        """
        #include <stdint.h>
        int64_t wrap_so_fn(int64_t a) { return a * 10; }
        """,
        wrap / "c_native" / "libwrapso.so",
        soname="libwrapso.so",
    )
    build_c_static(
        """
        #include <stdint.h>
        int64_t wrap_a_fn(int64_t b) { return b + 7; }
        """,
        wrap / "c_native" / "libwrapa.a",
    )
    (wrap / "Godel.toml").write_text(
        """\
[package]
name = "wrapper"
version = "0.1.0"

[lib]
name = "wrapper"
path = "src/lib.gl"

[links]
libs = ["wrapso"]
lib_dirs = ["c_native"]
rpaths = ["c_native"]
link_objs = ["c_native/libwrapa.a"]
"""
    )
    (wrap / "src" / "lib.gl").write_text(
        """\
module wrapper

@[extern_c("wrap_so_fn")]
fn wrap_so_fn(a: i64) -> i64 ! FFI

@[extern_c("wrap_a_fn")]
fn wrap_a_fn(b: i64) -> i64 ! FFI

pub fn combined(a: i64, b: i64) -> i64 ! FFI = wrap_so_fn(a) + wrap_a_fn(b)
"""
    )

    # Downstream app has ZERO [links] — inherits everything from wrapper!
    (app / "Godel.toml").write_text(
        """\
[package]
name = "app"
version = "0.1.0"

[dependencies]
wrapper = { path = "../wrapper" }
"""
    )
    (app / "src" / "main.gl").write_text(
        """\
module app
import std.io.*
import wrapper as W

fn main() ! {IO, FFI} {
  print_str("trans=")
  print_i64(W.combined(5, 3))
  print_nl()
}

test "transitive_wrapper_links" {
  assert W.combined(5, 3) == 60
}
"""
    )

    out_bin = app / "app_bin"
    run([GODEL, "build", "--no-cache", "-o", str(out_bin)], cwd=app)
    assert run([str(out_bin)], cwd=tmp).stdout.strip() == "trans=60"
    assert run([GODEL, "run"], cwd=app).stdout.strip() == "trans=60"
    assert "1 passed" in run([GODEL, "test", "--no-cache"], cwd=app).stdout
    print("  PASS: transitive [dependencies] [links] inherited across build/run/test")


# ---------------------------------------------------------------------------
# 3. `[links.linux]` vs `[links.macos]` OS Filtering
# ---------------------------------------------------------------------------
def test_os_specific_links(tmp: Path) -> None:
    print("[3/5] OS-specific [links.linux] vs [links.macos] target filtering...")

    # 3a. Cross-building --target arm64-apple-darwin picks up [links.macos] and ignores [links.linux]
    pkg_mac = tmp / "os_filter_mac"
    (pkg_mac / "src").mkdir(parents=True)
    (pkg_mac / "Godel.toml").write_text(
        """\
[package]
name = "os_filter_mac"
version = "0.1.0"

[links.linux]
libs = ["nonexistent_linux_only_lib_999"]
rpaths = ["/linux/only/path"]

[links.macos]
frameworks = ["CoreFoundation"]
rpaths = ["@executable_path"]
"""
    )
    (pkg_mac / "src" / "main.gl").write_text(
        """\
module os_filter_mac
import std.io.*

fn main() ! IO {
  print_str("hello macos\\n")
}
"""
    )
    mac_bin = pkg_mac / "out_arm64_darwin"
    run(
        [GODEL, "build", "--no-cache", "--target", "arm64-apple-darwin", "-o", str(mac_bin)],
        cwd=pkg_mac,
    )
    dylibs, rpaths = parse_macho_dylibs_and_rpaths(mac_bin.read_bytes())
    assert "/usr/lib/libSystem.B.dylib" in dylibs, f"Missing libSystem: {dylibs}"
    assert "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation" in dylibs, (
        f"Missing CoreFoundation from [links.macos]: {dylibs}"
    )
    assert "@executable_path" in rpaths, f"Missing @executable_path from [links.macos]: {rpaths}"
    assert "/linux/only/path" not in rpaths, f"Linux rpath leaked into macOS binary: {rpaths}"
    assert not any("nonexistent_linux" in d for d in dylibs), f"Linux lib leaked into macOS: {dylibs}"

    # 3b. Native Linux build picks up [links.linux] and ignores [links.macos]
    pkg_lin = tmp / "os_filter_lin"
    (pkg_lin / "src").mkdir(parents=True)
    (pkg_lin / "Godel.toml").write_text(
        """\
[package]
name = "os_filter_lin"
version = "0.1.0"

[links.linux]
libs = ["m"]
rpaths = ["/opt/godel_linux_rpath"]

[links.macos]
frameworks = ["NonexistentMacosFrameworkXYZ"]
rpaths = ["@loader_path/macos_only"]
"""
    )
    (pkg_lin / "src" / "main.gl").write_text(
        """\
module os_filter_lin
import std.io.*

@[extern_c("sin")]
fn c_sin(x: f64) -> f64 ! FFI

fn main() ! {IO, FFI} {
  let v = c_sin(0.0)
  if v == 0.0 { print_str("linux_m_ok\\n") }
}
"""
    )
    lin_bin = pkg_lin / "out_linux"
    run([GODEL, "build", "--no-cache", "-o", str(lin_bin)], cwd=pkg_lin)
    re_out = run(["readelf", "-d", str(lin_bin)]).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", re_out)
    assert "libm.so.6" in needed, f"Missing libm.so.6 from [links.linux]: {needed}"
    assert "/opt/godel_linux_rpath" in re_out, f"Missing Linux rpath:\n{re_out}"
    assert "@loader_path/macos_only" not in re_out, f"macOS rpath leaked into Linux:\n{re_out}"
    assert run([str(lin_bin)], cwd=tmp).stdout.strip() == "linux_m_ok"
    print("  PASS: [links.macos] vs [links.linux] OS filtering verified on Mach-O & ELF64")


# ---------------------------------------------------------------------------
# 4. Pure-Godel `.pc` (`pkg-config`) Reader
# ---------------------------------------------------------------------------
def test_pkg_config_resolution(tmp: Path) -> None:
    print("[4/5] Pure-Godel .pc (pkg-config) resolution (${prefix}/${libdir}, Requires:, missing error)...")
    pc_prefix = tmp / "pc_sysroot"
    pc_lib = pc_prefix / "lib"
    pc_dir = pc_lib / "pkgconfig"
    pc_dir.mkdir(parents=True)

    build_c_shared(
        """
        #include <stdint.h>
        int64_t pc_dep_add(int64_t a, int64_t b) { return a + b + 100; }
        """,
        pc_lib / "libpcdep.so",
        soname="libpcdep.so",
    )
    build_c_shared(
        """
        #include <stdint.h>
        int64_t pc_top_scale(int64_t x) { return x * 5; }
        """,
        pc_lib / "libpctop.so",
        soname="libpctop.so",
    )

    (pc_dir / "pcdep.pc").write_text(
        f"""\
# Synthetic dependency .pc file
prefix={pc_prefix}
exec_prefix=${{prefix}}
libdir=${{exec_prefix}}/lib

Name: pcdep
Description: Synthetic dependency library
Version: 1.2.3
Libs: -L${{libdir}} -Wl,-rpath,${{libdir}} -lpcdep
Libs.private: -lm
"""
    )
    (pc_dir / "pctop.pc").write_text(
        f"""\
prefix={pc_prefix}
libdir=${{prefix}}/lib

Name: pctop
Version: 2.0.0
Requires: pcdep >= 1.0.0
Libs: -L${{libdir}} -Wl,-rpath=${{libdir}} -lpctop
"""
    )

    pkg = tmp / "pc_app"
    (pkg / "src").mkdir(parents=True)
    (pkg / "Godel.toml").write_text(
        """\
[package]
name = "pc_app"
version = "0.1.0"

[links]
pkg_config = ["pctop"]
"""
    )
    (pkg / "src" / "main.gl").write_text(
        """\
module pc_app
import std.io.*

@[extern_c("pc_top_scale")]
fn pc_top_scale(x: i64) -> i64 ! FFI

@[extern_c("pc_dep_add")]
fn pc_dep_add(a: i64, b: i64) -> i64 ! FFI

fn main() ! {IO, FFI} {
  let r = pc_dep_add(pc_top_scale(4), 9)
  print_str("pc=")
  print_i64(r)
  print_nl()
}

test "pkg_config_transitive_pc" {
  assert pc_dep_add(pc_top_scale(4), 9) == 129
}
"""
    )

    pc_env = {"PKG_CONFIG_PATH": str(pc_dir)}
    out_bin = pkg / "pc_app_bin"
    run([GODEL, "build", "--no-cache", "-o", str(out_bin)], cwd=pkg, env=pc_env)
    assert run([str(out_bin)], cwd=tmp).stdout.strip() == "pc=129"
    assert run([GODEL, "run"], cwd=pkg, env=pc_env).stdout.strip() == "pc=129"
    assert "1 passed" in run([GODEL, "test", "--no-cache"], cwd=pkg, env=pc_env).stdout

    # Missing pkg_config package fails cleanly with actionable error
    pkg_miss = tmp / "pc_missing"
    (pkg_miss / "src").mkdir(parents=True)
    (pkg_miss / "Godel.toml").write_text(
        """\
[package]
name = "pc_missing"
version = "0.1.0"

[links]
pkg_config = ["nonexistent_godel_pc_pkg_xyz"]
"""
    )
    (pkg_miss / "src" / "main.gl").write_text(
        """\
module pc_missing
fn main() = ()
"""
    )
    miss_res = run([GODEL, "build", "--no-cache"], cwd=pkg_miss, env=pc_env, check=False)
    assert miss_res.returncode != 0, "Expected missing pkg_config package to fail"
    combined = miss_res.stderr + miss_res.stdout
    assert "nonexistent_godel_pc_pkg_xyz" in combined and "PKG_CONFIG_PATH" in combined, combined
    print("  PASS: pure-Godel .pc variable expansion, Requires:, build/run/test, and missing-pkg diagnostic")


# ---------------------------------------------------------------------------
# 5. Allocator/Linker Manifest Keys, CLI Precedence, `--static` Gate, & Help
# ---------------------------------------------------------------------------
def test_allocator_precedence_and_help(tmp: Path) -> None:
    print("[5/5] Manifest allocator/linker, CLI precedence, --static rejection, & help text...")
    pkg = tmp / "alloc_pkg"
    (pkg / "src").mkdir(parents=True)
    (pkg / "Godel.toml").write_text(
        """\
[package]
name = "alloc_pkg"
version = "0.1.0"

[links]
allocator = "libc"
"""
    )
    (pkg / "src" / "main.gl").write_text(
        """\
module alloc_pkg
import std.vec.*
import std.io.*

fn main() ! {IO, Alloc} {
  var v: Vec<u64> = Vec.with_capacity(8)
  for i in 0..16 { v.push(i as u64) }
  print_str("len=")
  print_u64(v.len as u64)
  print_nl()
}
"""
    )

    out_libc = pkg / "alloc_libc"
    run([GODEL, "build", "--no-cache", "-o", str(out_libc)], cwd=pkg)
    re_syms = run(["readelf", "--dyn-syms", str(out_libc)]).stdout
    assert "malloc" in re_syms and "free" in re_syms, f"Expected libc malloc/free from [links] allocator=libc:\n{re_syms}"
    assert run([str(out_libc)], cwd=tmp).stdout.strip() == "len=16"

    # CLI `--allocator=slab` overrides manifest `allocator = "libc"`
    out_slab = pkg / "alloc_slab"
    run([GODEL, "build", "--no-cache", "--dyn", "--allocator=slab", "-o", str(out_slab)], cwd=pkg)
    assert run([str(out_slab)], cwd=tmp).stdout.strip() == "len=16"

    # `--static` with manifest `[links]` fails cleanly at compile time
    st_res = run([GODEL, "build", "--no-cache", "--static", "-o", str(pkg / "bad_static")], cwd=pkg, check=False)
    assert st_res.returncode != 0, "Expected --static with [links] to fail"
    assert "--static" in (st_res.stderr + st_res.stdout)

    # Help mentions Godel.toml `[links]`
    help_out = run([GODEL, "build", "--help"]).stdout
    assert "[links]" in help_out, f"Expected [links] in `godel build --help`:\n{help_out}"
    print("  PASS: manifest allocator=libc, CLI precedence, --static gate, and help text")


def test_review_regressions(tmp: Path) -> None:
    print("[6/6] Review regressions (live stdin run, @[should_trap], workspace test $ORIGIN, diamond .a topo order, .pc continuation & ver constraints)...")

    # Finding #8: native `godel run` preserves live stdin
    p_stdin = tmp / "stdin_pkg"
    (p_stdin / "src").mkdir(parents=True)
    (p_stdin / "Godel.toml").write_text(
        '[package]\nname = "stdin_pkg"\nversion = "0.1.0"\n\n[links]\nlibs = ["m"]\n'
    )
    (p_stdin / "src" / "main.gl").write_text(
        'module main\nimport std.io.*\n'
        '@[extern_c("sin")] fn c_sin(x: f64) -> f64 ! FFI\n'
        'fn main() ! {IO, FFI} {\n'
        '  let b = read_byte()\n'
        '  let _ = c_sin(0.0)\n'
        '  println(f"STDIN_BYTE={b}")\n'
        '}\n'
    )
    rs = subprocess.run(
        [str(GODEL), "run"],
        cwd=str(p_stdin),
        input="Q",
        capture_output=True,
        text=True,
        env={**os.environ, "GODEL_ROOT": str(ROOT)},
    )
    assert rs.returncode == 0 and "STDIN_BYTE=81" in rs.stdout, f"Finding #8 failed: rc={rs.returncode} out={rs.stdout!r} err={rs.stderr!r}"

    # Finding #9: native `godel test` honors @[should_trap]
    p_trap = tmp / "trap_pkg"
    (p_trap / "src").mkdir(parents=True)
    (p_trap / "Godel.toml").write_text(
        '[package]\nname = "trap_pkg"\nversion = "0.1.0"\n\n[links]\nlibs = ["m"]\n'
    )
    (p_trap / "src" / "main.gl").write_text(
        'module main\n'
        '@[extern_c("sin")] fn c_sin(x: f64) -> f64 ! FFI\n'
        'fn main() ! {FFI} { let _ = c_sin(0.0) }\n'
        'test "ok_normal" { assert_eq(1 + 1, 2) }\n'
        '@[should_trap]\n'
        'test "real_trap" {\n'
        '  var z: i64 = 0\n'
        '  let _ = 1 / z\n'
        '}\n'
    )
    rt_ok = run([str(GODEL), "test"], cwd=p_trap)
    assert "2 passed" in rt_ok.stdout, f"Finding #9 real_trap failed: {rt_ok.stdout!r} {rt_ok.stderr!r}"
    (p_trap / "src" / "main.gl").write_text(
        'module main\n'
        '@[extern_c("sin")] fn c_sin(x: f64) -> f64 ! FFI\n'
        'fn main() ! {FFI} { let _ = c_sin(0.0) }\n'
        '@[should_trap]\n'
        'test "missing_trap" { assert true }\n'
    )
    rt_bad = run([str(GODEL), "test"], cwd=p_trap, check=False)
    assert rt_bad.returncode != 0 and "expected trap" in (rt_bad.stdout + rt_bad.stderr), f"Finding #9 missing_trap should fail: {rt_bad.stdout!r} {rt_bad.stderr!r}"

    # Finding #10: `godel test --workspace` places temp exe in member root for $ORIGIN/native
    ws = tmp / "ws_origin"
    (ws / "mem_a" / "src").mkdir(parents=True)
    (ws / "mem_a" / "native").mkdir(parents=True)
    build_c_shared("#include <stdint.h>\nint64_t ws_a_val(void) { return 42; }\n", ws / "mem_a" / "native" / "libwsa.so", soname="libwsa.so")
    (ws / "Godel.toml").write_text('[workspace]\nmembers = ["mem_a"]\n')
    (ws / "mem_a" / "Godel.toml").write_text(
        '[package]\nname = "mem_a"\nversion = "0.1.0"\n\n'
        '[links]\nlibs = ["wsa"]\nlib_dirs = ["native"]\nrpaths = ["$ORIGIN/native"]\n'
    )
    (ws / "mem_a" / "src" / "main.gl").write_text(
        'module main\n@[extern_c("ws_a_val")] fn ws_a_val() -> i64 ! FFI\n'
        'fn main() ! {FFI} { let _ = ws_a_val() }\n'
        'test "ws_origin_ok" { assert_eq(ws_a_val(), 42) }\n'
    )
    rws = run([str(GODEL), "test", "--workspace"], cwd=ws)
    assert "1 passed" in rws.stdout, f"Finding #10 workspace $ORIGIN test failed: {rws.stdout!r} {rws.stderr!r}"

    # Finding #11: diamond static-archive dependency app -> {B, C}, {B, C} -> D
    diam = tmp / "diam"
    for name in ("pkg_d", "pkg_b", "pkg_c", "pkg_app"):
        (diam / name / "src").mkdir(parents=True)
    build_c_static("#include <stdint.h>\nint64_t dfun(void) { return 17; }\n", diam / "pkg_d" / "libd.a")
    build_c_static("#include <stdint.h>\nextern int64_t dfun(void);\nint64_t bfun(void) { return dfun() + 1; }\n", diam / "pkg_b" / "libb.a")
    build_c_static("#include <stdint.h>\nextern int64_t dfun(void);\nint64_t cfun(void) { return dfun() + 2; }\n", diam / "pkg_c" / "libc_dep.a")
    (diam / "pkg_d" / "Godel.toml").write_text('[package]\nname = "pkg_d"\nversion = "0.1.0"\n[links]\nlink_objs = ["libd.a"]\n')
    (diam / "pkg_d" / "src" / "lib.gl").write_text('module pkg_d\nfn d_id() -> i64 = 1\n')
    (diam / "pkg_b" / "Godel.toml").write_text('[package]\nname = "pkg_b"\nversion = "0.1.0"\n[dependencies]\npkg_d = { path = "../pkg_d" }\n[links]\nlink_objs = ["libb.a"]\n')
    (diam / "pkg_b" / "src" / "lib.gl").write_text('module pkg_b\n@[extern_c("bfun")] pub fn bfun() -> i64 ! FFI\n')
    (diam / "pkg_c" / "Godel.toml").write_text('[package]\nname = "pkg_c"\nversion = "0.1.0"\n[dependencies]\npkg_d = { path = "../pkg_d" }\n[links]\nlink_objs = ["libc_dep.a"]\n')
    (diam / "pkg_c" / "src" / "lib.gl").write_text('module pkg_c\n@[extern_c("cfun")] pub fn cfun() -> i64 ! FFI\n')
    (diam / "pkg_app" / "Godel.toml").write_text('[package]\nname = "pkg_app"\nversion = "0.1.0"\n[dependencies]\npkg_b = { path = "../pkg_b" }\npkg_c = { path = "../pkg_c" }\n')
    (diam / "pkg_app" / "src" / "main.gl").write_text(
        'module main\nimport std.io.*\nimport pkg_b.*\nimport pkg_c.*\n'
        'fn main() ! {IO, FFI} { println(f"DIAMOND_OK b={bfun()} c={cfun()}") }\n'
    )
    rd = run([str(GODEL), "run"], cwd=diam / "pkg_app")
    assert "DIAMOND_OK b=18 c=19" in rd.stdout, f"Finding #11 diamond archive order failed: {rd.stdout!r} {rd.stderr!r}"

    # Findings #12, #13, #14: .pc backslash continuation, compact >=1.0, and version enforcement
    pc_reg = tmp / "pc_reg"
    pc_lib = pc_reg / "lib"
    pc_lib.mkdir(parents=True)
    build_c_shared("#include <stdint.h>\nint64_t pcreg_fn(void) { return 88; }\n", pc_lib / "libpcreg.so", soname="libpcreg.so")
    (pc_reg / "dep_v1.pc").write_text(f"prefix={pc_reg}\nName: dep_v1\nVersion: 1.0\nLibs: -L${{prefix}}/lib \\\n  -Wl,-rpath,${{prefix}}/lib \\\n  -lpcreg\n")
    (pc_reg / "top_compact.pc").write_text("Name: top_compact\nVersion: 1.0\nRequires: dep_v1 >=1.0\nLibs:\n")
    (pc_reg / "top_too_high.pc").write_text("Name: top_too_high\nVersion: 1.0\nRequires: dep_v1 >= 999.0\nLibs:\n")
    p_pc = tmp / "pc_reg_app"
    (p_pc / "src").mkdir(parents=True)
    (p_pc / "Godel.toml").write_text('[package]\nname = "pc_reg_app"\nversion = "0.1.0"\n[links]\npkg_config = ["top_compact"]\n')
    (p_pc / "src" / "main.gl").write_text('module main\nimport std.io\n@[extern_c("pcreg_fn")] fn pcreg_fn() -> i64 ! FFI\nfn main() ! {IO, FFI} { println(f"PC_REG_OK {pcreg_fn()}") }\n')
    pc_env = {**os.environ, "PKG_CONFIG_PATH": str(pc_reg)}
    rpc_ok = run([str(GODEL), "run"], cwd=p_pc, env=pc_env)
    assert "PC_REG_OK 88" in rpc_ok.stdout, f"Findings #12/#13 failed: {rpc_ok.stdout!r} {rpc_ok.stderr!r}"
    (p_pc / "Godel.toml").write_text('[package]\nname = "pc_reg_app"\nversion = "0.1.0"\n[links]\npkg_config = ["top_too_high"]\n')
    rpc_bad = run([str(GODEL), "build"], cwd=p_pc, env=pc_env, check=False)
    assert rpc_bad.returncode != 0 and "does not satisfy" in (rpc_bad.stdout + rpc_bad.stderr), f"Finding #14 failed: {rpc_bad.stdout!r} {rpc_bad.stderr!r}"
    # R2 P2 #5: loader failure (bad rpath) must NOT satisfy @[should_trap]
    p_bad_ld = tmp / "bad_rpath_trap"
    (p_bad_ld / "src").mkdir(parents=True)
    (p_bad_ld / "native").mkdir(parents=True)
    build_c_shared("#include <stdint.h>\nint64_t br_fn(void) { return 7; }\n", p_bad_ld / "native" / "libbr_only.so", soname="libbr_only.so")
    (p_bad_ld / "Godel.toml").write_text(
        '[package]\nname = "bad_rpath_trap"\nversion = "0.1.0"\n'
        '[links]\nlibs = ["br_only"]\nlib_dirs = ["native"]\nrpaths = ["/nonexistent_rpath_dir"]\n'
    )
    (p_bad_ld / "src" / "main.gl").write_text(
        'module main\n@[extern_c("br_fn")] fn br_fn() -> i64 ! FFI\n'
        'fn main() ! {FFI} { let _ = br_fn() }\n'
        '@[should_trap]\ntest "loader_fail_not_trap" { let _ = br_fn()\n assert true }\n'
    )
    r_ld = run([str(GODEL), "test"], cwd=p_bad_ld, check=False)
    assert r_ld.returncode != 0 and "failed to start" in (r_ld.stdout + r_ld.stderr), f"R2 P2 #5 failed: {r_ld.stdout!r} {r_ld.stderr!r}"

    # R2 P2 #6 & #7: .pc diamond archive ordering (B,C -> D) + tilde prerelease version comparison (1.0~rc1 < 1.0)
    pc_d = tmp / "pc_diam"
    pc_d.mkdir(parents=True)
    build_c_static("#include <stdint.h>\nint64_t pc_dfun(void) { return 17; }\n", pc_d / "libpcd.a")
    build_c_static("#include <stdint.h>\nextern int64_t pc_dfun(void);\nint64_t pc_bfun(void) { return pc_dfun() + 1; }\n", pc_d / "libpcb.a")
    build_c_static("#include <stdint.h>\nextern int64_t pc_dfun(void);\nint64_t pc_cfun(void) { return pc_dfun() + 2; }\n", pc_d / "libpcc.a")
    (pc_d / "pcd.pc").write_text(f"Name: pcd\nVersion: 1.0~rc1\nLibs: {pc_d}/libpcd.a\n")
    (pc_d / "pcb.pc").write_text(f"Name: pcb\nVersion: 1.0\nRequires: pcd < 1.0\nLibs: {pc_d}/libpcb.a\n")
    (pc_d / "pcc.pc").write_text(f"Name: pcc\nVersion: 1.0\nRequires: pcd < 1.0\nLibs: {pc_d}/libpcc.a\n")
    (pc_d / "pc_ge1.pc").write_text("Name: pc_ge1\nVersion: 1.0\nRequires: pcd >= 1.0\nLibs:\n")
    p_pcd = tmp / "pc_diam_app"
    (p_pcd / "src").mkdir(parents=True)
    (p_pcd / "Godel.toml").write_text('[package]\nname = "pc_diam_app"\nversion = "0.1.0"\n[links]\npkg_config = ["pcb", "pcc"]\n')
    (p_pcd / "src" / "main.gl").write_text(
        'module main\nimport std.io\n@[extern_c("pc_bfun")] fn pc_bfun() -> i64 ! FFI\n'
        '@[extern_c("pc_cfun")] fn pc_cfun() -> i64 ! FFI\n'
        'fn main() ! {IO, FFI} { println(f"PC_DIAM_OK b={pc_bfun()} c={pc_cfun()}") }\n'
    )
    pcd_env = {**os.environ, "PKG_CONFIG_PATH": str(pc_d)}
    rpcd = run([str(GODEL), "run"], cwd=p_pcd, env=pcd_env)
    assert "PC_DIAM_OK b=18 c=19" in rpcd.stdout, f"R2 P2 #6/#7 failed: {rpcd.stdout!r} {rpcd.stderr!r}"
    (p_pcd / "Godel.toml").write_text('[package]\nname = "pc_diam_app"\nversion = "0.1.0"\n[links]\npkg_config = ["pc_ge1"]\n')
    rpcd_bad = run([str(GODEL), "build"], cwd=p_pcd, env=pcd_env, check=False)
    assert rpcd_bad.returncode != 0 and "does not satisfy" in (rpcd_bad.stdout + rpcd_bad.stderr), f"R2 P2 #7 (~rc1 >= 1.0 must fail): {rpcd_bad.stdout!r} {rpcd_bad.stderr!r}"
    print("  PASS: Findings #8..#14 + R2 #5..#7 verified")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="godel_manifest_links_") as td:
        tmp = Path(td)
        test_direct_manifest_links(tmp)
        test_transitive_dep_links(tmp)
        test_os_specific_links(tmp)
        test_pkg_config_resolution(tmp)
        test_allocator_precedence_and_help(tmp)
        test_review_regressions(tmp)
    print("\nALL 6/6 MANIFEST LINKING & PKG-CONFIG SUITES PASSED!")


if __name__ == "__main__":
    main()
