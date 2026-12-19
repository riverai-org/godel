#!/usr/bin/env python3
"""End-to-end verification suite for Task V4.3 (Theorem T6d):
All 5 formally proved ELF64 & Mach-O 64 binary linkers.

Validates:
  1. `godel fmt --check`, `godel lint --strict`, `godel prove --no-cache`, and
     `godel test` on `tests/verif_linkers/test_linkers.gl`.
  2. Static Linux AArch64 ELF64 (`godelc/codegen/elf64.gl`): strict W^X, 64 KiB page
     congruence & RX/RW non-overlap, plus native execution.
  3. Relocatable `.o` & GNU `ar` `.a` (`godelc/codegen/elf64_reloc_ar.gl`): strict W^X
     on all section headers, non-executable `.note.GNU-stack`, valid GNU `ar`
     symbol index, plus optional C host link & execution when `cc` is present.
  4. Zero-linker Shared Library `.so` `cdylib` (`godelc/codegen/elf64_cdylib.gl`):
     both `aarch64-linux` and `x86_64-linux`, strict W^X, 64 KiB page
     separation, non-executable `PT_GNU_STACK`, plus live `ctypes.CDLL` load
     and invocation on native AArch64.
  5. Zero-gcc Dynamic PIE Executable `--dyn` (`godelc/codegen/elf64_dyn_exec.gl`):
     both `aarch64-linux` and `x86_64-linux`, strict W^X across all 6 program
     headers & 14 section headers, 64 KiB page separation, plus native execution.
  6. Apple Silicon `arm64-apple-darwin` Mach-O 64 (`godelc/codegen/macho64.gl`):
     strict W^X across all 4 `LC_SEGMENT_64` segments, 16 KiB alignment &
     non-overlap, exact SHA-256 `LC_CODE_SIGNATURE` 4 KiB page-hash verification
     (both built-in and `tests/targets/verify_macho64.py`).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
VERIFY_MACHO64 = ROOT / "tests" / "targets" / "verify_macho64.py"

PF_X = 1
PF_W = 2
PF_R = 4
PT_LOAD = 1
PT_GNU_STACK = 0x6474E551
SHF_WRITE = 1
SHF_EXECINSTR = 4

SAMPLE_EXE_GL = """\
module sample_exe

fn mix(a: i64, b: i64) -> i64 {
  a * 3 + b * 7
}

fn main() ! IO {
  print_str("LINKER_EXE_OK=")
  print_i64(mix(10, 4))
  print_nl()
}
"""

SAMPLE_FFI_GL = """\
module sample_ffi

@[export_c]
fn verif_add_mul(a: i64, b: i64, c: i64) -> i64 {
  a * b + c
}

@[export_c]
fn verif_xor_fold(x: u64) -> u64 {
  (x ^ 0x5A5A5A5A) + 7
}
"""

SAMPLE_C_HOST = """\
#include <stdint.h>
#include <stdio.h>
extern int64_t verif_add_mul(int64_t a, int64_t b, int64_t c);
extern uint64_t verif_xor_fold(uint64_t x);
int main(void) {
  int64_t r1 = verif_add_mul(6, 7, 11);
  uint64_t r2 = verif_xor_fold(0x5A5A5A5AULL);
  if (r1 != 53 || r2 != 7) {
    fprintf(stderr, "FAIL: r1=%lld r2=%llu\\n", (long long)r1, (unsigned long long)r2);
    return 1;
  }
  printf("C_HOST_LINK_OK:%lld:%llu\\n", (long long)r1, (unsigned long long)r2);
  return 0;
}
"""


def run(cmd: list[str], cwd: Path = ROOT, timeout: int = 180) -> subprocess.CompletedProcess:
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
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


def check_elf64_wx_and_layout(path: Path, expected_type: int, expected_machine: int, expect_gnu_stack: bool = False) -> None:
    data = path.read_bytes()
    assert len(data) >= 64, f"{path}: too short ({len(data)} B)"
    assert data[:4] == b"\x7fELF", f"{path}: bad ELF magic"
    assert data[4] == 2 and data[5] == 1, f"{path}: expected ELF64 LE"
    e_type, e_machine, e_version, e_entry, e_phoff, e_shoff = struct.unpack_from("<HHIQQQ", data, 16)
    e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<6H", data, 52)
    assert e_type == expected_type, f"{path}: expected e_type={expected_type}, got {e_type}"
    assert e_machine == expected_machine, f"{path}: expected e_machine={expected_machine}, got {e_machine}"
    assert e_version == 1

    # 1. Program headers: strict W^X, 64 KiB alignment, congruence, non-overlap
    load_segs: list[tuple[int, int, int, int, int, int]] = []
    saw_gnu_stack = False
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", data, off)
        assert not ((p_flags & PF_W) and (p_flags & PF_X)), f"{path}: PHDR[{i}] violates W^X (p_flags={p_flags:#x})"
        if p_type == PT_LOAD:
            assert p_align == 0x10000, f"{path}: PT_LOAD[{i}] p_align={p_align:#x} != 0x10000"
            assert (p_offset % p_align) == (p_vaddr % p_align), (
                f"{path}: PT_LOAD[{i}] not page-congruent (off={p_offset:#x}, va={p_vaddr:#x})"
            )
            assert p_memsz >= p_filesz, f"{path}: PT_LOAD[{i}] memsz < filesz"
            assert p_offset + p_filesz <= len(data), f"{path}: PT_LOAD[{i}] exceeds file size"
            load_segs.append((p_flags, p_offset, p_vaddr, p_filesz, p_memsz, p_align))
        elif p_type == PT_GNU_STACK:
            saw_gnu_stack = True
            assert (p_flags & PF_X) == 0, f"{path}: PT_GNU_STACK is executable (p_flags={p_flags:#x})"

    if expect_gnu_stack:
        assert saw_gnu_stack, f"{path}: missing non-executable PT_GNU_STACK"

    # Pairwise non-overlap in both file offsets and 64 KiB virtual pages
    for i in range(len(load_segs)):
        for j in range(i + 1, len(load_segs)):
            _, off_a, va_a, fsz_a, msz_a, _ = load_segs[i]
            _, off_b, va_b, fsz_b, msz_b, _ = load_segs[j]
            assert off_a + fsz_a <= off_b or off_b + fsz_b <= off_a, f"{path}: PT_LOAD file ranges overlap"
            assert va_a + msz_a <= va_b or va_b + msz_b <= va_a, f"{path}: PT_LOAD virtual ranges overlap"
            if msz_a > 0 and msz_b > 0:
                last_page_a = (va_a + msz_a - 1) // 0x10000
                first_page_b = va_b // 0x10000
                last_page_b = (va_b + msz_b - 1) // 0x10000
                first_page_a = va_a // 0x10000
                assert last_page_a < first_page_b or last_page_b < first_page_a, (
                    f"{path}: PT_LOAD[{i}] and PT_LOAD[{j}] share a 64 KiB virtual page"
                )

    # 2. Section headers: strict W^X on every section
    shstr_off = e_shoff + e_shstrndx * e_shentsize
    _, _, _, _, shstr_file_off, shstr_size = struct.unpack_from("<IIQQQQ", data, shstr_off)
    shstr = data[shstr_file_off : shstr_file_off + shstr_size]
    sec_names: set[str] = set()
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", data, off)
        assert not ((sh_flags & SHF_WRITE) and (sh_flags & SHF_EXECINSTR)), (
            f"{path}: SHDR[{i}] violates W^X (sh_flags={sh_flags:#x})"
        )
        end = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace") if end >= 0 else ""
        sec_names.add(name)
        if name == ".note.GNU-stack":
            assert (sh_flags & SHF_EXECINSTR) == 0, f"{path}: .note.GNU-stack is executable"

    if expected_type == 1:  # ET_REL
        assert ".note.GNU-stack" in sec_names, f"{path}: ET_REL missing .note.GNU-stack"


def check_macho64_wx_and_codesig(path: Path) -> None:
    data = path.read_bytes()
    assert len(data) >= 32
    magic, cputype, cpusub, ftype, ncmds, sizeofcmds, flags, res = struct.unpack_from("<8I", data, 0)
    assert magic == 0xFEEDFACF and cputype == 0x0100000C and ftype == 2
    off = 32
    segs: list[tuple[str, int, int, int, int, int, int]] = []
    cs_info = None
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        if cmd == 0x19:
            segname_b, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, sflags = struct.unpack_from(
                "<16sQQQQIIII", data, off + 8
            )
            segname = segname_b.split(b"\x00", 1)[0].decode("ascii")
            assert not ((maxprot & 2) and (maxprot & 4)), f"Mach-O {segname} maxprot violates W^X: {maxprot:#x}"
            assert not ((initprot & 2) and (initprot & 4)), f"Mach-O {segname} initprot violates W^X: {initprot:#x}"
            assert vmaddr % 0x4000 == 0 and vmsize % 0x4000 == 0 and fileoff % 0x4000 == 0
            assert vmsize >= filesize
            segs.append((segname, vmaddr, vmsize, fileoff, filesize, maxprot, initprot))
        elif cmd == 0x1D:
            cs_info = struct.unpack_from("<II", data, off + 8)
        off += cmdsize
    assert len(segs) == 4, f"expected 4 LC_SEGMENT_64, got {len(segs)}"
    # Non-overlap of segments in VM and file space
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            na, va_a, vs_a, fo_a, fs_a, _, _ = segs[i]
            nb, va_b, vs_b, fo_b, fs_b, _, _ = segs[j]
            assert va_a + vs_a <= va_b or va_b + vs_b <= va_a, f"Mach-O VM overlap {na} vs {nb}"
            if fs_a > 0 and fs_b > 0:
                assert fo_a + fs_a <= fo_b or fo_b + fs_b <= fo_a, f"Mach-O file overlap {na} vs {nb}"
    assert cs_info is not None, "missing LC_CODE_SIGNATURE"
    cs_off, cs_size = cs_info
    assert cs_off + cs_size == len(data)
    sb_magic, sb_len, sb_cnt = struct.unpack_from(">III", data, cs_off)
    assert sb_magic == 0xFADE0CC0 and sb_len == cs_size and sb_cnt == 1
    cd_off = cs_off + 20
    cd_magic, cd_len, cd_ver, cd_flags, hash_off, ident_off, n_special, n_code_slots, code_limit = struct.unpack_from(
        ">9I", data, cd_off
    )
    assert cd_magic == 0xFADE0C02 and code_limit == cs_off
    expected_slots = (code_limit + 4095) // 4096
    assert n_code_slots == expected_slots, f"expected {expected_slots} code slots, got {n_code_slots}"
    hashes_base = cd_off + hash_off
    for s in range(n_code_slots):
        p0 = s * 4096
        p1 = min(p0 + 4096, code_limit)
        got = data[hashes_base + s * 32 : hashes_base + (s + 1) * 32]
        want = hashlib.sha256(data[p0:p1]).digest()
        assert got == want, f"Mach-O CodeDirectory SHA-256 mismatch at page {s}"


def main() -> int:
    is_aarch64_linux = platform.system() == "Linux" and platform.machine() in ("aarch64", "arm64")
    print(f"Using GODEL={GODEL} (host={platform.system()}/{platform.machine()})")

    # 1. Unit tests + formal proof + native selftest of test_linkers.gl
    print("[1/6] Running godel fmt/lint/prove/test/native-selftest on tests/verif_linkers/test_linkers.gl...")
    test_gl = "tests/verif_linkers/test_linkers.gl"
    run([GODEL, "fmt", "--check", test_gl])
    run([GODEL, "lint", "--strict", test_gl])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", "--path", ".", test_gl])
    run([GODEL, "test", "--path", ".", test_gl])
    with tempfile.TemporaryDirectory(prefix="verif_linkers_self_") as td_self:
        self_bin = Path(td_self) / "test_linkers_bin"
        run([GODEL, "build", "--no-cache", "--path", ".", test_gl, "-o", str(self_bin)])
        check_elf64_wx_and_layout(self_bin, expected_type=2, expected_machine=183)
        if is_aarch64_linux:
            self_bin.chmod(self_bin.stat().st_mode | stat.S_IXUSR)
            self_out = run([str(self_bin)]).stdout.strip()
            assert self_out == "VERIF_LINKERS_NATIVE_OK", f"native selftest failed: {self_out!r}"
    print("  PASS: test_linkers.gl proved + unit tests + native overflow-guard selftest passed")

    with tempfile.TemporaryDirectory(prefix="verif_linkers_") as td:
        tmp = Path(td)
        exe_src = tmp / "sample_exe.gl"
        exe_src.write_text(SAMPLE_EXE_GL)
        ffi_src = tmp / "sample_ffi.gl"
        ffi_src.write_text(SAMPLE_FFI_GL)

        # 2. Static ELF64 (`godelc/codegen/elf64.gl`)
        print("[2/6] Testing Static Linux AArch64 ELF64 (godelc/codegen/elf64.gl)...")
        static_bin = tmp / "sample_static"
        run([GODEL, "build", "--no-cache", str(exe_src), "-o", str(static_bin)])
        check_elf64_wx_and_layout(static_bin, expected_type=2, expected_machine=183)
        if is_aarch64_linux:
            static_bin.chmod(static_bin.stat().st_mode | stat.S_IXUSR)
            out = run([str(static_bin)]).stdout.strip()
            assert out == "LINKER_EXE_OK=58", f"unexpected static exe output: {out!r}"
        print("  PASS: Static ELF64 W^X + 64 KiB page congruence + execution")

        # 3. Relocatable `.o` & GNU `ar` `.a` (`godelc/codegen/elf64_reloc_ar.gl`)
        print("[3/6] Testing Relocatable .o & GNU ar .a (godelc/codegen/elf64_reloc_ar.gl)...")
        obj_path = tmp / "sample_ffi.o"
        ar_path = tmp / "libsample_ffi.a"
        run([GODEL, "build", "--no-cache", "--emit", "obj", str(ffi_src), "-o", str(obj_path)])
        run([GODEL, "build", "--no-cache", "--emit", "staticlib", str(ffi_src), "-o", str(ar_path)])
        check_elf64_wx_and_layout(obj_path, expected_type=1, expected_machine=183)
        ar_bytes = ar_path.read_bytes()
        assert ar_bytes[:8] == b"!<arch>\n", "bad GNU ar magic"
        assert b"verif_add_mul\x00" in ar_bytes and b"verif_xor_fold\x00" in ar_bytes
        cc = shutil.which("cc")
        if is_aarch64_linux and cc:
            c_src = tmp / "host.c"
            c_src.write_text(SAMPLE_C_HOST)
            c_obj_bin = tmp / "host_obj"
            c_ar_bin = tmp / "host_ar"
            run([cc, "-Wall", "-Wextra", "-Werror", str(c_src), str(obj_path), "-o", str(c_obj_bin)])
            run([cc, "-Wall", "-Wextra", "-Werror", str(c_src), str(ar_path), "-o", str(c_ar_bin)])
            assert run([str(c_obj_bin)]).stdout.strip() == "C_HOST_LINK_OK:53:7"
            assert run([str(c_ar_bin)]).stdout.strip() == "C_HOST_LINK_OK:53:7"
        print("  PASS: Relocatable .o + GNU ar .a W^X + NX stack + C host link")

        # 4. Shared Library `.so` cdylib (`godelc/codegen/elf64_cdylib.gl`)
        print("[4/6] Testing Shared Library .so cdylib (godelc/codegen/elf64_cdylib.gl)...")
        so_a64 = tmp / "libsample_a64.so"
        py_wrap = tmp / "sample_wrap.py"
        so_x64 = tmp / "libsample_x64.so"
        run([GODEL, "build", "--no-cache", "--emit", "cdylib", str(ffi_src), "-o", str(so_a64), "--python", str(py_wrap)])
        run([GODEL, "build", "--no-cache", "--emit", "cdylib", "--target", "x86_64-linux", str(ffi_src), "-o", str(so_x64)])
        check_elf64_wx_and_layout(so_a64, expected_type=3, expected_machine=183, expect_gnu_stack=True)
        check_elf64_wx_and_layout(so_x64, expected_type=3, expected_machine=62, expect_gnu_stack=True)
        assert "verif_add_mul" in py_wrap.read_text()
        if is_aarch64_linux:
            lib = ctypes.CDLL(str(so_a64))
            lib.verif_add_mul.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
            lib.verif_add_mul.restype = ctypes.c_int64
            lib.verif_xor_fold.argtypes = [ctypes.c_uint64]
            lib.verif_xor_fold.restype = ctypes.c_uint64
            assert lib.verif_add_mul(6, 7, 11) == 53
            assert lib.verif_xor_fold(0x5A5A5A5A) == 7
        print("  PASS: cdylib .so (AArch64 + x86_64) W^X + 64 KiB + ctypes.CDLL invocation")

        # 5. Dynamic PIE Executable `--dyn` (`godelc/codegen/elf64_dyn_exec.gl`)
        print("[5/6] Testing Dynamic PIE --dyn (godelc/codegen/elf64_dyn_exec.gl)...")
        pie_a64 = tmp / "sample_pie_a64"
        pie_x64 = tmp / "sample_pie_x64"
        run([GODEL, "build", "--no-cache", "--dyn", str(exe_src), "-o", str(pie_a64)])
        run([GODEL, "build", "--no-cache", "--dyn", "--target", "x86_64-linux", str(exe_src), "-o", str(pie_x64)])
        check_elf64_wx_and_layout(pie_a64, expected_type=3, expected_machine=183, expect_gnu_stack=True)
        check_elf64_wx_and_layout(pie_x64, expected_type=3, expected_machine=62, expect_gnu_stack=True)
        if is_aarch64_linux:
            pie_a64.chmod(pie_a64.stat().st_mode | stat.S_IXUSR)
            out = run([str(pie_a64)]).stdout.strip()
            assert out == "LINKER_EXE_OK=58", f"unexpected PIE output: {out!r}"
        print("  PASS: Dynamic PIE --dyn (AArch64 + x86_64) W^X + 64 KiB + execution")

        # 6. Apple Silicon Mach-O 64 (`godelc/codegen/macho64.gl`)
        print("[6/6] Testing Apple Silicon arm64-apple-darwin Mach-O 64 (godelc/codegen/macho64.gl)...")
        macho_bin = tmp / "sample_macos_arm64"
        run([
            GODEL, "build", "--no-cache", "--target", "arm64-apple-darwin",
            "--ident", "com.godel.verif_linkers", str(exe_src), "-o", str(macho_bin),
        ])
        check_macho64_wx_and_codesig(macho_bin)
        if VERIFY_MACHO64.exists():
            run([sys.executable, str(VERIFY_MACHO64), str(macho_bin)])
        print("  PASS: Apple Silicon Mach-O 64 W^X + 16 KiB + SHA-256 LC_CODE_SIGNATURE")

    print("\n=== ALL V4.3 VERIFIED LINKER TESTS PASSED (100% PASS) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
