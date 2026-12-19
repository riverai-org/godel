#!/usr/bin/env python3
"""End-to-end verification suite for Task E1:
  1. Intrinsic Spec-Free Package Verification in `godel pkg lock` & `godel pkg verify`
     (`proved = true`, `require_proved = true`, `[package] proved = true`, `gkernel` VCs
     & `proof_sha256` recorded in `godel.lock`, zero custom `ensures` specs required).
  2. Automatic refutation of planted off-by-one `xs[i + 1]` panics, `a + b` integer
     overflows, `a / b` div-by-zero, `axiom` escape hatches, and `@[extern_c]` FFI
     escape hatches (with `allow_ffi = true` opt-in).
  3. `godel audit` Trust & Specification Scorecard (monochrome bold-white + dim
     typography, red only for errors/warnings) and `--strict` gate.
  4. `GPLUG01` Proof-Carrying Native Plugin bundler + `<5 ms` in-process `gkernel`
     certificate verification + tamper/effect/axiom/open-VC/stack-limit rejection.
"""

import os
import re
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))

DRIVER_SRC = r'''module e1_driver
import std.io
import std.slice
import std.text
import std.time
import std.vec
import godelc.cli.pkg
import godelc.cli.audit

fn main() ! {IO, Alloc, Clock, Div} {
  let argc = arg_count()
  if argc < 1 {
    eprint_str("usage: e1_driver <pkg-lock|pkg-verify|audit|audit-color|plugin-bundle|plugin-verify|plugin-bench|cert-check> ...\n")
    exit(2)
  }
  let cmd = arg(0)
  if cmd.as_bytes().eq("pkg-lock".as_bytes()) {
    let mp = if argc >= 2 { Vec.from_slice(arg(1).as_bytes()) } else { Vec.from_slice("godel.toml".as_bytes()) }
    let col = argc >= 3 and arg(2).as_bytes().eq("--color".as_bytes())
    exit(run_pkg_lock(mp, col) as u8)
  } else if cmd.as_bytes().eq("pkg-verify".as_bytes()) {
    let mp = if argc >= 2 { Vec.from_slice(arg(1).as_bytes()) } else { Vec.from_slice("godel.toml".as_bytes()) }
    let col = argc >= 3 and arg(2).as_bytes().eq("--color".as_bytes())
    exit(run_pkg_verify(mp, col) as u8)
  } else if cmd.as_bytes().eq("audit".as_bytes()) or cmd.as_bytes().eq("audit-color".as_bytes()) {
    let col = cmd.as_bytes().eq("audit-color".as_bytes())
    var args: Vec<Vec<u8>> = Vec.new()
    for i in 1..argc {
      args.push(Vec.from_slice(arg(i).as_bytes()))
    }
    exit(run_cli_audit(args, col) as u8)
  } else if cmd.as_bytes().eq("plugin-bundle".as_bytes()) {
    if argc < 3 { exit(2) }
    let src = Vec.from_slice(arg(1).as_bytes())
    let out = Vec.from_slice(arg(2).as_bytes())
    let lim: u64 = if argc >= 4 {
      match pkg_parse_u64(Vec.from_slice(arg(3).as_bytes())) {
        Some(v) => v
        None => 0
      }
    } else { 4096 }
    match bundle_verified_plugin(src, out, lim, false) {
      Err(e) => {
        eprint_bytes(e[..])
        if e.len == 0 or e[e.len - 1] != b'\n' { eprint_str("\n") }
        exit(1)
      }
      Ok(meta) => {
        print_str("BUNDLE_OK name=")
        print_bytes(meta.name[..])
        print_str(" code_len=")
        print_usize(meta.code_len)
        print_str(" cert_len=")
        print_usize(meta.cert_len)
        print_str(" max_stack=")
        print_u64(meta.max_stack_bytes)
        print_str(" vcs=")
        print_u32(meta.vcs_count)
        print_str(" decls=")
        print_u64(meta.gkernel_decls)
        print_str(" bundle_ms=")
        print_u64(meta.bundle_ms)
        print_nl()
        exit(0)
      }
    }
  } else if cmd.as_bytes().eq("plugin-verify".as_bytes()) {
    if argc < 2 { exit(2) }
    let bp = Vec.from_slice(arg(1).as_bytes())
    let lim: u64 = if argc >= 3 {
      match pkg_parse_u64(Vec.from_slice(arg(2).as_bytes())) {
        Some(v) => v
        None => 0
      }
    } else { 4096 }
    match verify_and_load_plugin(bp, lim) {
      Err(e) => {
        eprint_bytes(e[..])
        eprint_str("\n")
        exit(1)
      }
      Ok(vp) => {
        print_str("VERIFY_OK name=")
        print_bytes(vp.name[..])
        print_str(" verify_ms=")
        print_u64(vp.verify_ms)
        print_str(" decls=")
        print_u64(vp.gkernel_decls)
        print_str(" thms=")
        print_u64(vp.gkernel_thms)
        print_str(" vcs=")
        print_u32(vp.vcs_count)
        print_str(" max_stack=")
        print_u64(vp.max_stack_bytes)
        print_str(" code_len=")
        print_usize(vp.code.len)
        print_nl()
        exit(0)
      }
    }
  } else if cmd.as_bytes().eq("plugin-bench".as_bytes()) {
    if argc < 3 { exit(2) }
    let bp = Vec.from_slice(arg(1).as_bytes())
    let iters: usize = match pkg_parse_u64(Vec.from_slice(arg(2).as_bytes())) {
      Some(v) => v as usize
      None => 10
    }
    let t0 = now_ms()
    var last_decls: u64 = 0
    var last_thms: u64 = 0
    for _ in 0..iters {
      match verify_and_load_plugin(bp, 4096) {
        Err(e) => {
          eprint_bytes(e[..])
          eprint_str("\n")
          exit(1)
        }
        Ok(vp) => {
          last_decls = vp.gkernel_decls
          last_thms = vp.gkernel_thms
        }
      }
    }
    let total_ms = now_ms() -% t0
    print_str("BENCH_OK iters=")
    print_usize(iters)
    print_str(" total_ms=")
    print_u64(total_ms)
    print_str(" decls=")
    print_u64(last_decls)
    print_str(" thms=")
    print_u64(last_thms)
    print_nl()
    exit(0)
  } else if cmd.as_bytes().eq("cert-check".as_bytes()) {
    if argc < 2 { exit(2) }
    match pkg_read_path(Vec.from_slice(arg(1).as_bytes())) {
      None => {
        eprint_str("cannot read cert\n")
        exit(1)
      }
      Some(bytes) => {
        match gplug_verify_cic_ndjson(bytes[..], 1) {
          Err(e) => {
            eprint_bytes(e[..])
            eprint_str("\n")
            exit(1)
          }
          Ok((nd, nt)) => {
            print_str("CERT_OK decls=")
            print_u64(nd)
            print_str(" thms=")
            print_u64(nt)
            print_nl()
            exit(0)
          }
        }
      }
    }
  } else {
    eprint_str("unknown command\n")
    exit(2)
  }
}
'''


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def run_bin(bin_path, args, cwd=None, env=None):
    merged_env = os.environ.copy()
    merged_env["GODEL_ROOT"] = ROOT
    if env:
        merged_env.update(env)
    return subprocess.run(
        [bin_path] + args,
        cwd=cwd or ROOT,
        env=merged_env,
        capture_output=True,
        text=True,
    )


def build_driver(td):
    drv_gdl = os.path.join(td, "e1_driver.gl")
    drv_bin = os.path.join(td, "e1_driver")
    with open(drv_gdl, "w") as f:
        f.write(DRIVER_SRC)
    t0 = time.monotonic()
    r = subprocess.run(
        [GODEL, "build", drv_gdl, "-o", drv_bin, "--backend", "a64", "--unchecked", "--root", ROOT, "--path", ROOT],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    dt = (time.monotonic() - t0) * 1000.0
    check(r.returncode == 0, f"failed to build e1_driver:\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}")
    print(f"  [BUILD] compiled e1_driver (native AArch64) in {dt:.0f} ms")
    return drv_bin


CLEAN_TINY_PARSER = """module tiny_parser
import std.slice

fn peek_byte(xs: Slice<u8>, i: usize) -> u8 {
  if i < xs.len { xs[i] } else { 0 }
}

fn read_u16_be(xs: Slice<u8>, i: usize) -> u32 {
  if i + 1 < xs.len {
    let hi = (xs[i] as u32) << 8
    let lo = xs[i + 1] as u32
    hi | lo
  } else { 0 }
}

fn add_small(a: u32, b: u32) -> u32 {
  if a <= 10000 and b <= 10000 { a + b } else { 0 }
}
"""

OOB_TINY_PARSER = """module tiny_parser
import std.slice

fn peek_byte(xs: Slice<u8>, i: usize) -> u8 {
  if i < xs.len { xs[i + 1] } else { 0 }
}
"""

OVF_TINY_PARSER = """module tiny_parser
import std.slice

fn add_small(a: u32, b: u32) -> u32 = a + b
"""

DIV0_TINY_PARSER = """module tiny_parser
import std.slice

fn ratio(a: u32, b: u32) -> u32 = a / b
"""

FFI_TINY_PARSER = """module tiny_parser
import std.slice

@[extern_c("c_raw_peek")]
fn c_raw_peek(x: u64) -> u64 ! FFI

fn peek_byte(xs: Slice<u8>, i: usize) -> u8 {
  if i < xs.len { xs[i] } else { 0 }
}
"""

AXIOM_TINY_PARSER = """module tiny_parser
import std.slice

axiom magic_unsound: forall (x: u32) => x == 0

fn peek_byte(xs: Slice<u8>, i: usize) -> u8 {
  if i < xs.len { xs[i] } else { 0 }
}
"""

AUDITED_WITH_SPECS = """module verified_codec
import std.slice

spec fn is_digit(b: u8) -> bool = b >= 48 and b <= 57

fn parse_digit(xs: Slice<u8>, i: usize) -> u8
  requires in_bounds: i < xs.len
  ensures bounded: result <= 9
{
  let b = xs[i]
  if b >= 48 and b <= 57 { b - 48 } else { 0 }
}

theorem parse_digit_zero_safe(b: u8): b >= 48 and b <= 57 ==> b - 48 <= 9 {
  by auto
}
"""

PURE_PLUGIN_SRC = """module packet_filter
import std.slice

fn checksum_pair(a: u32, b: u32) -> u32
  requires bounded: a <= 65535 and b <= 65535
{
  a + b
}

fn peek_header(buf: Slice<u8>, i: usize) -> u8 {
  if i < buf.len { buf[i] } else { 0 }
}

fn clamp_port(p: u32) -> u32 {
  if p > 65535 { 65535 } else { p }
}
"""

IO_PLUGIN_SRC = """module bad_io_plugin
import std.io

fn leak_it(x: u32) -> Unit ! IO {
  print_u32(x)
}
"""

DIV_PLUGIN_SRC = """module bad_div_plugin

fn spin(x: u32) -> u32 ! Div {
  if x == 0 { 0 } else { spin(x) }
}
"""


def test_1_and_2_pkg_verified(drv, td):
    print("\n=== 1 & 2. Intrinsic Spec-Free `godel pkg lock` / `verify` ===")
    dep_dir = os.path.join(td, "tiny_parser")
    dep_src_dir = os.path.join(dep_dir, "src")
    app_dir = os.path.join(td, "app")
    app_src_dir = os.path.join(app_dir, "src")
    os.makedirs(dep_src_dir, exist_ok=True)
    os.makedirs(app_src_dir, exist_ok=True)

    dep_gdl = os.path.join(dep_src_dir, "tiny_parser.gl")
    with open(dep_gdl, "w") as f:
        f.write(CLEAN_TINY_PARSER)
    with open(os.path.join(app_src_dir, "main.gl"), "w") as f:
        f.write('module app\nimport std.io\n\nfn main() ! IO {\n  print_str("ok\\n")\n}\n')
    app_toml = os.path.join(app_dir, "godel.toml")
    with open(app_toml, "w") as f:
        f.write(
            '[package]\n'
            'name = "app"\n'
            'version = "0.1.0"\n'
            'entry = "src/main.gl"\n\n'
            '[dependencies]\n'
            'tiny_parser = { path = "../tiny_parser", proved = true }\n'
        )

    # 1a. Clean panic-free tiny_parser (zero custom `ensures`) passes `pkg lock` + `pkg verify`
    t0 = time.monotonic()
    r_lock = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    lock_ms = (time.monotonic() - t0) * 1000.0
    check(r_lock.returncode == 0, f"clean pkg-lock failed: {r_lock.stdout}\n{r_lock.stderr}")
    lock_path = os.path.join(app_dir, "godel.lock")
    check(os.path.isfile(lock_path), "godel.lock not written")
    lock_txt = open(lock_path).read()
    check("proved = true" in lock_txt, f"missing proved = true in lockfile:\n{lock_txt}")
    check("has_div = false" in lock_txt, f"missing has_div = false in lockfile:\n{lock_txt}")
    check("has_ffi = false" in lock_txt, f"missing has_ffi = false in lockfile:\n{lock_txt}")
    m_vcs = re.search(r"vcs = (\d+)", lock_txt)
    m_gk = re.search(r"gkernel_vcs = (\d+)", lock_txt)
    m_psha = re.search(r'proof_sha256 = "([0-9a-f]{64})"', lock_txt)
    check(m_vcs and int(m_vcs.group(1)) >= 3, f"expected >= 3 intrinsic VCs in lockfile:\n{lock_txt}")
    check(m_gk and m_gk.group(1) == m_vcs.group(1), f"gkernel_vcs != vcs in lockfile:\n{lock_txt}")
    check(m_psha is not None, f"missing 64-hex proof_sha256 in lockfile:\n{lock_txt}")

    t1 = time.monotonic()
    r_ver = run_bin(drv, ["pkg-verify", app_toml], cwd=app_dir)
    ver_ms = (time.monotonic() - t1) * 1000.0
    check(
        r_ver.returncode == 0 and "[ok]" in r_ver.stdout and "verified" in r_ver.stdout,
        f"clean pkg-verify failed: {r_ver.stdout}\n{r_ver.stderr}",
    )
    print(
        f"  [PASS] clean spec-free tiny_parser locked & verified "
        f"({m_gk.group(1)}/{m_vcs.group(1)} gkernel VCs, lock={lock_ms:.0f} ms, verify={ver_ms:.0f} ms)"
    )

    # 1b. Tampered `proof_sha256` in `godel.lock` MUST fail `pkg verify`
    tampered_lock = lock_txt.replace(m_psha.group(1), "0" * 64)
    with open(lock_path, "w") as f:
        f.write(tampered_lock)
    r_tlock = run_bin(drv, ["pkg-verify", app_toml], cwd=app_dir)
    check(
        r_tlock.returncode == 1 and "error[pkg-prove]" in r_tlock.stderr and "proof digest mismatch" in r_tlock.stderr,
        f"tampered proof_sha256 should fail verify:\n{r_tlock.stderr}",
    )
    with open(lock_path, "w") as f:
        f.write(lock_txt)
    print("  [PASS] tampered proof_sha256 in godel.lock rejected by pkg verify")

    # 1c. Standalone `[package] proved = true` in tiny_parser/godel.toml + `require_proved = true` in consumer
    dep_toml = os.path.join(dep_dir, "godel.toml")
    with open(dep_toml, "w") as f:
        f.write('[package]\nname = "tiny_parser"\nversion = "0.1.0"\nproved = true\n')
    r_self_lock = run_bin(drv, ["pkg-lock", dep_toml], cwd=dep_dir)
    check(r_self_lock.returncode == 0, f"standalone [package] proved=true lock failed: {r_self_lock.stderr}")
    r_self_ver = run_bin(drv, ["pkg-verify", dep_toml], cwd=dep_dir)
    check(r_self_ver.returncode == 0, f"standalone [package] proved=true verify failed: {r_self_ver.stderr}")
    print("  [PASS] standalone `[package] proved = true` lock + verify passed")

    # Test `require_proved = true` in `[package]` (even when dep entry omits `proved = true`)
    with open(app_toml, "w") as f:
        f.write(
            '[package]\n'
            'name = "app"\n'
            'version = "0.1.0"\n'
            'require_proved = true\n\n'
            '[dependencies]\n'
            'tiny_parser = { path = "../tiny_parser" }\n'
        )
    os.remove(dep_toml)
    r_req = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    check(r_req.returncode == 0 and "proved = true" in open(lock_path).read(), f"require_proved lock failed: {r_req.stderr}")
    print("  [PASS] `[package] require_proved = true` enforces proofs on all deps")

    # Restore per-dep `proved = true` manifest for fault injection tests
    with open(app_toml, "w") as f:
        f.write(
            '[package]\n'
            'name = "app"\n'
            'version = "0.1.0"\n\n'
            '[dependencies]\n'
            'tiny_parser = { path = "../tiny_parser", proved = true }\n'
        )

    # 2a. Plant 1-byte off-by-one `xs[i + 1]` panic -> MUST refuse with counterexample!
    with open(dep_gdl, "w") as f:
        f.write(OOB_TINY_PARSER)
    r_oob_ver = run_bin(drv, ["pkg-verify", app_toml], cwd=app_dir)
    check(r_oob_ver.returncode == 1, "OOB dep must fail pkg-verify")
    r_oob = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    check(
        r_oob.returncode == 1
        and "error[pkg-prove]" in r_oob.stderr
        and "bounds.index" in r_oob.stderr
        and "counterexample" in r_oob.stderr,
        f"OOB xs[i + 1] must be refused with counterexample:\n{r_oob.stderr}",
    )
    print("  [PASS] planted off-by-one `xs[i + 1]` refused with `error[pkg-prove]` + counterexample")

    # 2b. Plant integer overflow `a + b` -> MUST refuse with counterexample!
    with open(dep_gdl, "w") as f:
        f.write(OVF_TINY_PARSER)
    r_ovf = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    check(
        r_ovf.returncode == 1
        and "error[pkg-prove]" in r_ovf.stderr
        and "range.add" in r_ovf.stderr
        and "counterexample" in r_ovf.stderr,
        f"overflow a + b must be refused with counterexample:\n{r_ovf.stderr}",
    )
    print("  [PASS] planted `u32` overflow `a + b` refused with `error[pkg-prove]` + counterexample")

    # 2c. Plant div-by-zero `a / b` -> MUST refuse with counterexample!
    with open(dep_gdl, "w") as f:
        f.write(DIV0_TINY_PARSER)
    r_div = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    check(
        r_div.returncode == 1
        and "error[pkg-prove]" in r_div.stderr
        and "div.nonzero" in r_div.stderr
        and "counterexample" in r_div.stderr,
        f"div-by-zero a / b must be refused with counterexample:\n{r_div.stderr}",
    )
    print("  [PASS] planted div-by-zero `a / b` refused with `error[pkg-prove]` + counterexample")

    # 2d. Plant `@[extern_c]` FFI escape hatch -> MUST refuse unless `allow_ffi = true`!
    with open(dep_gdl, "w") as f:
        f.write(FFI_TINY_PARSER)
    r_ffi = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    check(
        r_ffi.returncode == 1
        and "error[pkg-prove]" in r_ffi.stderr
        and "c_raw_peek" in r_ffi.stderr,
        f"unapproved @[extern_c] must be refused:\n{r_ffi.stderr}",
    )
    with open(app_toml, "w") as f:
        f.write(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            '[dependencies]\n'
            'tiny_parser = { path = "../tiny_parser", proved = true, allow_ffi = true }\n'
        )
    r_ffi_ok = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    check(
        r_ffi_ok.returncode == 0 and "has_ffi = true" in open(lock_path).read(),
        f"allow_ffi = true should allow locking and record has_ffi = true:\n{r_ffi_ok.stderr}",
    )
    print("  [PASS] `@[extern_c]` refused by default; explicitly tracked as `has_ffi = true` when opted in")

    # 2e. Plant `axiom` escape hatch -> MUST ALWAYS refuse!
    with open(dep_gdl, "w") as f:
        f.write(AXIOM_TINY_PARSER)
    r_ax = run_bin(drv, ["pkg-lock", app_toml], cwd=app_dir)
    check(
        r_ax.returncode == 1
        and "error[pkg-prove]" in r_ax.stderr
        and "axiom" in r_ax.stderr
        and "magic_unsound" in r_ax.stderr,
        f"axiom escape hatch must be refused:\n{r_ax.stderr}",
    )
    print("  [PASS] `axiom magic_unsound` refused by pkg lock")

    # Restore clean tiny_parser
    with open(dep_gdl, "w") as f:
        f.write(CLEAN_TINY_PARSER)


def test_3_cli_audit(drv, td):
    print("\n=== 3. `godel audit` Trust Scorecard & `--strict` Gate ===")
    clean_gdl = os.path.join(td, "verified_codec.gl")
    with open(clean_gdl, "w") as f:
        f.write(AUDITED_WITH_SPECS)

    # 3a. Clean module passes `--strict` and prints tabular scorecard
    r_clean = run_bin(drv, ["audit", "--strict", clean_gdl])
    check(r_clean.returncode == 0, f"clean audit --strict failed:\n{r_clean.stdout}\n{r_clean.stderr}")
    for needle in [
        "audit",
        "functions",
        "1 pure",
        "1 terminating",
        "proofs",
        "1 theorems",
        "1 specs",
        "0 axioms",
        "ffi",
        "spec ratio",
        "[ok] clean",
    ]:
        check(needle in r_clean.stdout, f"missing {needle!r} in audit scorecard:\n{r_clean.stdout}")
    print("  [PASS] clean module passes `audit --strict` with full tabular scorecard")

    # 3b. Semantic ANSI typography check (bold \x1b[1m + dim \x1b[2m + bold green [ok]; ZERO blue/cyan soup!)
    r_col = run_bin(drv, ["audit-color", "--strict", clean_gdl])
    check(r_col.returncode == 0, "audit-color failed")
    check("\x1b[1m" in r_col.stdout and "\x1b[2m" in r_col.stdout and "\x1b[1;32m[ok]\x1b[0m" in r_col.stdout, "expected bold+dim+green [ok] ANSI codes")
    for forbidden in ["\x1b[1;34m", "\x1b[34m", "\x1b[1;36m", "\x1b[36m"]:
        check(forbidden not in r_col.stdout, f"forbidden color soup code {forbidden!r} found in output!")
    print("  [PASS] semantic bold-green [ok] + bold/dim typography verified (zero blue/cyan soup)")

    # 3c. Leaky OOB module: non-strict exits 0 with [warn]; `--strict` exits 1 with [fail] + counterexample
    oob_gdl = os.path.join(td, "audit_oob.gl")
    with open(oob_gdl, "w") as f:
        f.write(OOB_TINY_PARSER)
    r_oob_warn = run_bin(drv, ["audit", oob_gdl])
    check(r_oob_warn.returncode == 0 and "[warn]" in r_oob_warn.stdout, f"expected [warn] on non-strict audit:\n{r_oob_warn.stdout}")
    r_oob_strict = run_bin(drv, ["audit", "--strict", oob_gdl])
    check(
        r_oob_strict.returncode == 1
        and "[fail]" in r_oob_strict.stdout
        and "counterexample" in r_oob_strict.stdout,
        f"expected [fail] + counterexample on strict audit:\n{r_oob_strict.stdout}",
    )
    print("  [PASS] leaky OOB module flagged [warn] / gated [fail] under `--strict`")

    # 3d. Module with `axiom`: gated [fail] under `--strict`
    ax_gdl = os.path.join(td, "audit_axiom.gl")
    with open(ax_gdl, "w") as f:
        f.write(AXIOM_TINY_PARSER)
    r_ax = run_bin(drv, ["audit", "--strict", ax_gdl])
    check(
        r_ax.returncode == 1 and "1 axioms" in r_ax.stdout and "magic_unsound" in r_ax.stdout,
        f"expected axiom failure in strict audit:\n{r_ax.stdout}",
    )
    print("  [PASS] `axiom` module gated [fail] under `--strict`")

    # 3e. Module with `@[extern_c]`: gated [fail] under `--strict`, passes with `--allow-ffi c_raw_peek`
    ffi_gdl = os.path.join(td, "audit_ffi.gl")
    with open(ffi_gdl, "w") as f:
        f.write(FFI_TINY_PARSER)
    r_ffi_fail = run_bin(drv, ["audit", "--strict", ffi_gdl])
    check(
        r_ffi_fail.returncode == 1 and "c_raw_peek" in r_ffi_fail.stdout and "[fail]" in r_ffi_fail.stdout,
        f"expected undeclared FFI failure in strict audit:\n{r_ffi_fail.stdout}",
    )
    r_ffi_allow = run_bin(drv, ["audit", "--strict", "--allow-ffi", "c_raw_peek", ffi_gdl])
    check(
        r_ffi_allow.returncode == 0 and "[ok]" in r_ffi_allow.stdout,
        f"expected --allow-ffi c_raw_peek to pass:\n{r_ffi_allow.stdout}",
    )
    print("  [PASS] `@[extern_c]` FFI surface detected, gated by `--strict`, and allowlisted with `--allow-ffi`")


def test_4_gplug01_plugins(drv, td):
    print("\n=== 4. `GPLUG01` Proof-Carrying Native Plugin + <5 ms `gkernel` Verification ===")
    plug_src = os.path.join(td, "packet_filter.gl")
    plug_bin = os.path.join(td, "packet_filter.gplugin")
    with open(plug_src, "w") as f:
        f.write(PURE_PLUGIN_SRC)

    # 4a. Bundle clean pure, total, bounded-stack plugin
    r_bun = run_bin(drv, ["plugin-bundle", plug_src, plug_bin, "4096"])
    check(r_bun.returncode == 0 and "BUNDLE_OK" in r_bun.stdout, f"plugin bundle failed:\n{r_bun.stdout}\n{r_bun.stderr}")
    raw = open(plug_bin, "rb").read()
    check(raw[:8] == b"GPLUG01\x00", f"bad GPLUG01 magic: {raw[:8]!r}")
    name_len, exp_len, code_len, cert_len = struct.unpack_from("<IIII", raw, 288)
    code_off = 304 + name_len + exp_len
    cert_off = code_off + code_len
    check(raw[code_off : code_off + 4] == b"\x7fELF", "embedded native code is not ELF64 AArch64!")
    cert_bytes = raw[cert_off : cert_off + cert_len]
    check(b'"format":{"version":"3.1.0"}' in cert_bytes and b'"end":{' in cert_bytes, "embedded cert is not sealed lean4export v3.1.0!")
    print(f"  [PASS] bundled GPLUG01 ({len(raw)} B total: {code_len} B AArch64 code + {cert_len} B sealed .lean4export cert)")
    print(f"         {r_bun.stdout.strip()}")

    # 4b. Verify through in-process `gkernel` in <5 ms!
    r_ver = run_bin(drv, ["plugin-verify", plug_bin, "4096"])
    check(r_ver.returncode == 0 and "VERIFY_OK" in r_ver.stdout, f"plugin verify failed:\n{r_ver.stdout}\n{r_ver.stderr}")
    m_ms = re.search(r"verify_ms=(\d+)", r_ver.stdout)
    m_decls = re.search(r"decls=(\d+)", r_ver.stdout)
    m_thms = re.search(r"thms=(\d+)", r_ver.stdout)
    check(m_ms is not None and int(m_ms.group(1)) <= 5, f"verification latency > 5 ms: {r_ver.stdout}")
    check(m_decls is not None and int(m_decls.group(1)) >= 2, f"expected >= 2 gkernel decls: {r_ver.stdout}")
    check(m_thms is not None and int(m_thms.group(1)) >= 2, f"expected >= 2 gkernel theorems: {r_ver.stdout}")

    # Measure amortized 20-run latency inside single process (must be strictly < 5.0 ms!)
    r_bench = run_bin(drv, ["plugin-bench", plug_bin, "20"])
    check(r_bench.returncode == 0 and "BENCH_OK" in r_bench.stdout, f"plugin bench failed: {r_bench.stderr}")
    m_tot = re.search(r"total_ms=(\d+)", r_bench.stdout)
    avg_ms = int(m_tot.group(1)) / 20.0
    check(avg_ms < 5.0, f"average gkernel verify latency {avg_ms:.2f} ms >= 5 ms!")
    print(
        f"  [PASS] in-process gkernel verified packet_filter GPLUG01 in {m_ms.group(1)} ms "
        f"(20-run avg: {avg_ms:.2f} ms/verify, {m_decls.group(1)} CIC decls, {m_thms.group(1)} theorems)"
    )

    # 4b2. Also measure pure slice-bounds plugin (`header_peek`) -> sub-2ms gkernel verification!
    peek_src = os.path.join(td, "header_peek.gl")
    peek_bin = os.path.join(td, "header_peek.gplugin")
    with open(peek_src, "w") as f:
        f.write(
            "module header_peek\nimport std.slice\n\n"
            "fn peek_header(buf: Slice<u8>, i: usize) -> u8 {\n"
            "  if i < buf.len { buf[i] } else { 0 }\n}\n"
        )
    r_pb = run_bin(drv, ["plugin-bundle", peek_src, peek_bin, "4096"])
    check(r_pb.returncode == 0 and "BUNDLE_OK" in r_pb.stdout, f"header_peek bundle failed: {r_pb.stderr}")
    r_pbench = run_bin(drv, ["plugin-bench", peek_bin, "20"])
    check(r_pbench.returncode == 0 and "BENCH_OK" in r_pbench.stdout, f"header_peek bench failed: {r_pbench.stderr}")
    m_ptot = re.search(r"total_ms=(\d+)", r_pbench.stdout)
    peek_avg_ms = int(m_ptot.group(1)) / 20.0
    check(peek_avg_ms < 2.5, f"header_peek gkernel verify latency {peek_avg_ms:.2f} ms >= 2.5 ms!")
    print(f"  [PASS] in-process gkernel verified header_peek GPLUG01 (20-run avg: {peek_avg_ms:.2f} ms/verify)")

    # 4c. Tamper 1 byte in native AArch64 code -> MUST reject!
    tamp_code = bytearray(raw)
    tamp_code[code_off + 16] ^= 0x01
    tamp_code_path = os.path.join(td, "tampered_code.gplugin")
    open(tamp_code_path, "wb").write(tamp_code)
    r_tc = run_bin(drv, ["plugin-verify", tamp_code_path, "4096"])
    check(r_tc.returncode == 1 and "native AArch64 code" in r_tc.stderr, f"code tamper not rejected:\n{r_tc.stderr}")
    print("  [PASS] 1-bit tamper in native AArch64 code rejected")

    # 4d. Tamper 1 byte in `.lean4export` CIC certificate -> MUST reject!
    tamp_cert = bytearray(raw)
    tamp_cert[cert_off + 10] ^= 0x01
    tamp_cert_path = os.path.join(td, "tampered_cert.gplugin")
    open(tamp_cert_path, "wb").write(tamp_cert)
    r_tcert = run_bin(drv, ["plugin-verify", tamp_cert_path, "4096"])
    check(r_tcert.returncode == 1 and "CIC proof certificate" in r_tcert.stderr, f"cert tamper not rejected:\n{r_tcert.stderr}")
    print("  [PASS] 1-bit tamper in `.lean4export` CIC certificate rejected")

    # 4e. Tamper header `max_stack` field -> MUST reject!
    tamp_hdr = bytearray(raw)
    struct.pack_into("<Q", tamp_hdr, 16, 0)
    tamp_hdr_path = os.path.join(td, "tampered_hdr.gplugin")
    open(tamp_hdr_path, "wb").write(tamp_hdr)
    r_thdr = run_bin(drv, ["plugin-verify", tamp_hdr_path, "4096"])
    check(r_thdr.returncode == 1 and "header metadata" in r_thdr.stderr, f"header tamper not rejected:\n{r_thdr.stderr}")
    print("  [PASS] tampered GPLUG01 header (`max_stack`) rejected")

    # 4f. Direct `gkernel` seal & axiom rejection on raw `.lean4export` cert
    raw_cert_path = os.path.join(td, "raw_cert.ndjson")
    open(raw_cert_path, "wb").write(cert_bytes)
    r_cc_ok = run_bin(drv, ["cert-check", raw_cert_path])
    check(r_cc_ok.returncode == 0 and "CERT_OK" in r_cc_ok.stdout, f"valid raw cert failed: {r_cc_ok.stderr}")
    bad_cert = bytearray(cert_bytes)
    bad_cert[20] ^= 0x01
    bad_cert_path = os.path.join(td, "bad_cert.ndjson")
    open(bad_cert_path, "wb").write(bad_cert)
    r_cc_bad = run_bin(drv, ["cert-check", bad_cert_path])
    check(r_cc_bad.returncode == 1 and "seal" in r_cc_bad.stderr, f"tampered raw cert seal not rejected: {r_cc_bad.stderr}")
    print("  [PASS] direct gkernel FNV-1a seal check rejects 1-bit tampered certificate")

    # 4g. Reject bundling plugins with open VC, `axiom`, `! IO`, `@[extern_c]`, or `! Div`
    for label, src_txt, needle in [
        ("open/refuted obligation", OOB_TINY_PARSER, "open or refuted obligations"),
        ("axiom", AXIOM_TINY_PARSER, "axiom"),
        ("forbidden IO effect", IO_PLUGIN_SRC, "forbidden effect"),
        ("forbidden FFI/@[extern_c]", FFI_TINY_PARSER, "extern_c"),
        ("forbidden Div effect", DIV_PLUGIN_SRC, "forbidden effect"),
    ]:
        p_bad = os.path.join(td, f"bad_{label.replace(' ', '_').replace('/', '_')}.gl")
        p_out = p_bad + ".gplugin"
        open(p_bad, "w").write(src_txt)
        r_bad = run_bin(drv, ["plugin-bundle", p_bad, p_out, "4096"])
        check(
            r_bad.returncode == 1 and needle in r_bad.stderr,
            f"bad plugin ({label}) should be rejected with {needle!r}:\n{r_bad.stderr}",
        )
        print(f"  [PASS] GPLUG01 bundler refused plugin with {label}")

    # 4h. Reject plugin exceeding host `--max-stack` ceiling
    r_stk = run_bin(drv, ["plugin-verify", plug_bin, "1"])
    check(r_stk.returncode == 1 and "exceeds host limit" in r_stk.stderr, f"host stack limit not enforced:\n{r_stk.stderr}")
    print("  [PASS] host max_stack ceiling enforced at plugin load time")

    return avg_ms


def main():
    print(f"=== Task E1 Verification Suite ({GODEL}) ===")
    with tempfile.TemporaryDirectory(prefix="godel-e1-test-") as td:
        drv = build_driver(td)
        test_1_and_2_pkg_verified(drv, td)
        test_3_cli_audit(drv, td)
        avg_ms = test_4_gplug01_plugins(drv, td)
    print(f"\nALL TASK E1 TESTS PASSED! (GPLUG01 gkernel verify avg: {avg_ms:.2f} ms)")


if __name__ == "__main__":
    main()
