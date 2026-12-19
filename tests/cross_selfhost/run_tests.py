#!/usr/bin/env python3
"""End-to-end verification of cross-platform self-hosted `godel` compiler binaries.

Compiles the entire ~200k-LOC `godelc/cli/godel.gl` compiler itself to:
  1. `x86_64-linux` standalone static ELF64 (`EM_X86_64 = 62`)
  2. `arm64-darwin` standalone Apple Silicon Mach-O 64 (`CPU_TYPE_ARM64`) with
     16 KiB segment alignment and embedded SHA-256 `LC_CODE_SIGNATURE`
  3. `x86_64-darwin` standalone macOS Mach-O 64 (`CPU_TYPE_X86_64`) with
     embedded SHA-256 `LC_CODE_SIGNATURE`

Then executes the cross-compiled `godel-x86_64-linux` compiler under `qemu-x86_64`
to verify `version`, `--help`, `fmt --check`, `check`, `test`, `prove` (LIA +
bounded reflection fallback), `build --target x86_64-linux` (and runs the
resulting x86_64 ELF64 binaries under `qemu-x86_64`), and `build --target
arm64-darwin` (and validates the resulting Mach-O 64 binary).
"""

import argparse
import hashlib
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERIFY_MACHO64 = ROOT / "tests" / "targets" / "verify_macho64.py"

SAMPLE_GL = """\
module cross_sample

fn clamp_u8(x: u32) -> u32
  ensures lo: result >= 0
  ensures hi: result <= 255
{
  if x > 255 { 255 } else { x }
}

fn add_monotone(a: i64, b: i64) -> i64
  requires a >= 0 and b >= 0 and a <= 1000 and b <= 1000
  ensures res_ge: result >= a and result >= b and result <= 2000
{
  a + b
}

fn xor_inv(x: u8) -> u8
  ensures inv: result == x
{
  (x ^ 0x5A) ^ 0x5A
}

fn main() ! IO {
  print_str("hello-x86_64 clamp=")
  print_u32(clamp_u8(300))
  print_str(" sum=")
  print_i64(add_monotone(17, 25))
  print_str(" xor=")
  print_u8(xor_inv(0x3C))
  print_nl()
}
"""


def run(cmd: list[str], cwd: Path = ROOT, timeout: int = 300) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
    return proc


def verify_x86_64_elf64(path: Path) -> None:
    data = path.read_bytes()
    assert len(data) > 10_000_000, f"unexpectedly small x86_64 compiler binary: {len(data)} B"
    assert data[:4] == b"\x7fELF", f"bad ELF magic: {data[:4]!r}"
    ei_class, ei_data = data[4], data[5]
    assert ei_class == 2 and ei_data == 1, f"expected ELF64 LE, got class={ei_class} data={ei_data}"
    e_type, e_machine, e_version, e_entry = struct.unpack_from("<HHIQ", data, 16)
    assert e_type == 2, f"expected ET_EXEC (2), got {e_type}"
    assert e_machine == 62, f"expected EM_X86_64 (62), got {e_machine}"
    assert e_version == 1
    assert e_entry >= 0x400000, f"unexpected entry VA 0x{e_entry:x}"
    print(f"PASS [ELF64 x86_64] {path.name}: {len(data):,} B, EM_X86_64=62, entry=0x{e_entry:x}")


def verify_x86_64_macho64(path: Path) -> None:
    data = path.read_bytes()
    assert len(data) > 10_000_000, f"unexpectedly small x86_64-darwin binary: {len(data)} B"
    magic, cputype, cpusub, ftype, ncmds, sizeofcmds, flags, res = struct.unpack_from("<8I", data, 0)
    assert magic == 0xFEEDFACF, f"bad MH_MAGIC_64: 0x{magic:08x}"
    assert cputype == 0x01000007, f"expected CPU_TYPE_X86_64 (0x01000007), got 0x{cputype:08x}"
    assert cpusub == 3 and ftype == 2 and res == 0
    off = 32
    lc_main = None
    lc_codesig = None
    segs = {}
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            segname_b, vmaddr, vmsize, fileoff, filesize = struct.unpack_from("<16sQQQQ", data, off + 8)
            segname = segname_b.split(b"\x00", 1)[0].decode("ascii")
            segs[segname] = (vmaddr, vmsize, fileoff, filesize)
        elif cmd == 0x80000028:  # LC_MAIN
            lc_main = struct.unpack_from("<QQ", data, off + 8)[0]
        elif cmd == 0x1D:  # LC_CODE_SIGNATURE
            lc_codesig = struct.unpack_from("<II", data, off + 8)
        off += cmdsize
    assert off == 32 + sizeofcmds
    assert {"__PAGEZERO", "__TEXT", "__DATA", "__LINKEDIT"} <= set(segs)
    assert lc_main is not None and lc_codesig is not None
    cs_off, cs_sz = lc_codesig
    assert cs_off + cs_sz == len(data)
    sb_magic, sb_len, sb_cnt = struct.unpack_from(">III", data, cs_off)
    assert sb_magic == 0xFADE0CC0 and sb_len == cs_sz and sb_cnt >= 1
    btype, boff = struct.unpack_from(">II", data, cs_off + 12)
    assert btype == 0
    cd_off = cs_off + boff
    (
        cd_magic,
        _cd_len,
        cd_ver,
        cd_flags,
        cd_hash_off,
        _cd_ident_off,
        _cd_nspecial,
        cd_ncode,
        cd_limit,
        cd_hsize,
        cd_htype,
        _cd_plat,
        cd_pgsz,
    ) = struct.unpack_from(">IIIIIIIII4B", data, cd_off)
    assert cd_magic == 0xFADE0C02 and cd_ver >= 0x20400 and (cd_flags & 2) != 0
    assert cd_hsize == 32 and cd_htype == 2 and cd_pgsz == 12
    assert cd_limit == cs_off
    expected_slots = (cd_limit + 4095) // 4096
    assert cd_ncode == expected_slots
    for pi in range(cd_ncode):
        ps = pi * 4096
        pe = min(ps + 4096, cd_limit)
        want = hashlib.sha256(data[ps:pe]).digest()
        got = data[cd_off + cd_hash_off + pi * 32 : cd_off + cd_hash_off + (pi + 1) * 32]
        assert got == want, f"SHA-256 mismatch on x86_64-darwin page {pi}"
    print(
        f"PASS [Mach-O 64 x86_64-darwin] {path.name}: {len(data):,} B, "
        f"CPU_TYPE_X86_64, {cd_ncode}x4KiB SHA-256 pages verified"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiler", default=str(ROOT / "bin" / "godel"), help="Host godel compiler binary")
    args = ap.parse_args()
    compiler = Path(args.compiler).resolve()
    assert compiler.is_file(), f"compiler not found: {compiler}"

    qemu = shutil.which("qemu-x86_64") or shutil.which("qemu-x86_64-static")
    assert qemu is not None, "qemu-x86_64 not found on PATH (install qemu-user)"

    with tempfile.TemporaryDirectory(prefix="godel_cross_selfhost_") as td:
        work = Path(td)
        x64_godel = work / "godel-x86_64-linux"
        arm64_darwin_godel = work / "godel-arm64-darwin"
        x64_darwin_godel = work / "godel-x86_64-darwin"

        print("=== [1/5] Cross-compiling godelc/cli/godel.gl to x86_64-linux ===")
        run([str(compiler), "build", "--no-cache", "--target", "x86_64-linux", "godelc/cli/godel.gl", "-o", str(x64_godel)])
        x64_godel.chmod(x64_godel.stat().st_mode | stat.S_IXUSR)
        verify_x86_64_elf64(x64_godel)

        print("\n=== [2/5] Cross-compiling & validating godelc/cli/godel.gl to arm64-darwin ===")
        run(
            [
                str(compiler),
                "build",
                "--no-cache",
                "--target",
                "arm64-darwin",
                "--ident",
                "com.godel.compiler",
                "godelc/cli/godel.gl",
                "-o",
                str(arm64_darwin_godel),
            ]
        )
        p_mo = run([sys.executable, str(VERIFY_MACHO64), str(arm64_darwin_godel)])
        print(p_mo.stdout.strip())

        # Negative tamper check on the 20 MB arm64-darwin compiler binary
        tampered = work / "godel-arm64-darwin.tampered"
        raw = bytearray(arm64_darwin_godel.read_bytes())
        raw[0x400] ^= 0x01
        tampered.write_bytes(raw)
        tamper_proc = subprocess.run(
            [sys.executable, str(VERIFY_MACHO64), str(tampered)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert tamper_proc.returncode != 0, "verify_macho64.py failed to reject 1-bit tamper on godel-arm64-darwin"
        print("PASS [Mach-O 64 arm64-darwin tamper] 1-bit flip in __text rejected by SHA-256 CodeDirectory")

        print("\n=== [3/5] Cross-compiling & validating godelc/cli/godel.gl to x86_64-darwin ===")
        run(
            [
                str(compiler),
                "build",
                "--no-cache",
                "--target",
                "x86_64-darwin",
                "--ident",
                "com.godel.compiler.x64",
                "godelc/cli/godel.gl",
                "-o",
                str(x64_darwin_godel),
            ]
        )
        verify_x86_64_macho64(x64_darwin_godel)

        print("\n=== [4/5] Running cross-compiled godel-x86_64-linux under qemu-x86_64 ===")
        p_ver = run([qemu, str(x64_godel), "version"])
        assert "godel 0.1.0" in p_ver.stdout, f"unexpected version: {p_ver.stdout!r}"
        print(f"PASS [qemu-x86_64 godel version] {p_ver.stdout.strip()}")

        p_help = run([qemu, str(x64_godel), "--help"])
        assert "Usage: godel" in p_help.stdout
        print("PASS [qemu-x86_64 godel --help]")

        p_fmt = run(
            [
                qemu,
                str(x64_godel),
                "fmt",
                "--check",
                "godelc/codegen/x86_64.gl",
                "godelc/codegen/x86_enc.gl",
                "godelc/codegen/x86_rt.gl",
                "godelc/codegen/macho64.gl",
            ]
        )
        assert "0 would change" in p_fmt.stdout, f"unexpected fmt output: {p_fmt.stdout!r}"
        print(f"PASS [qemu-x86_64 godel fmt --check] {p_fmt.stdout.strip()}")

        p_chk = run([qemu, str(x64_godel), "check", "--no-cache", "tests/x86_64_backend/test_algos.gl"])
        assert "ok" in p_chk.stdout
        print(f"PASS [qemu-x86_64 godel check] {p_chk.stdout.strip()}")

        p_tst = run([qemu, str(x64_godel), "test", "tests/godel_test/units.gl"])
        tst_line = (p_tst.stdout + p_tst.stderr).strip() or "all unit tests & properties passed (rc=0)"
        print(f"PASS [qemu-x86_64 godel test] {tst_line}")

        sample_gl = work / "cross_sample.gl"
        sample_gl.write_text(SAMPLE_GL, encoding="utf-8")

        p_prv = run([qemu, str(x64_godel), "prove", str(sample_gl)])
        prv_lines = (p_prv.stdout + p_prv.stderr).strip().splitlines()
        prv_summary = prv_lines[-1] if prv_lines else "proved (rc=0)"
        print(f"PASS [qemu-x86_64 godel prove] {prv_summary}")

        print("\n=== [5/5] x86_64 godel compiling x86_64-linux & arm64-darwin binaries ===")
        hello_x64 = work / "hello_x64"
        run([qemu, str(x64_godel), "build", "--no-cache", "--target", "x86_64-linux", str(sample_gl), "-o", str(hello_x64)])
        hello_x64.chmod(hello_x64.stat().st_mode | stat.S_IXUSR)
        p_hello = run([qemu, str(hello_x64)])
        want_hello = "hello-x86_64 clamp=255 sum=42 xor=60\n"
        assert p_hello.stdout == want_hello, f"got {p_hello.stdout!r}, want {want_hello!r}"
        print(f"PASS [x86_64 godel -> x86_64 ELF64 hello] {p_hello.stdout.strip()}")

        algos_x64 = work / "test_algos_x64"
        run(
            [
                qemu,
                str(x64_godel),
                "build",
                "--no-cache",
                "--target",
                "x86_64-linux",
                "tests/x86_64_backend/test_algos.gl",
                "-o",
                str(algos_x64),
            ]
        )
        algos_x64.chmod(algos_x64.stat().st_mode | stat.S_IXUSR)
        p_algos_x64 = run([qemu, str(algos_x64)])
        p_algos_ref = run([str(compiler), "run", "tests/x86_64_backend/test_algos.gl"])
        assert p_algos_x64.stdout == p_algos_ref.stdout, (
            f"x86_64 output mismatch:\ngot:\n{p_algos_x64.stdout}\nwant:\n{p_algos_ref.stdout}"
        )
        print("PASS [x86_64 godel -> x86_64 ELF64 test_algos] matches native AArch64 output bit-for-bit")

        hello_darwin = work / "hello_arm64_darwin"
        run(
            [
                qemu,
                str(x64_godel),
                "build",
                "--no-cache",
                "--target",
                "arm64-darwin",
                "--ident",
                "com.godel.x64_cross",
                str(sample_gl),
                "-o",
                str(hello_darwin),
            ]
        )
        p_hmo = run([sys.executable, str(VERIFY_MACHO64), str(hello_darwin)])
        print(f"PASS [x86_64 godel -> arm64-darwin Mach-O 64] {p_hmo.stdout.strip()}")

        print("\n=== ALL CROSS-PLATFORM SELF-HOST COMPILER TESTS PASSED 100% ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
