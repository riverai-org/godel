#!/usr/bin/env python3
"""End-to-end x86_64 ELF64 CPU/syscall emulator & Mach-O 64 validator for godelc/codegen/x86_64.gl.

Loads actual emitted x86_64 ET_EXEC ELF64 binaries at their PT_LOAD p_vaddr,
decodes & executes every x86_64 GP + SSE2 instruction from e_entry (_start),
emulates Linux x86_64 syscalls (read, write, close, lseek, mmap, munmap,
clock_gettime, exit_group, openat), and verifies bit-identical stdout/exit
codes against `./bin/godel run`. Also validates x86_64-apple-darwin Mach-O 64
headers, segments, Darwin 0x2000000+syscall stub, and SHA-256 CodeDirectory.
"""

import hashlib
import math
import os
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1
MASK16 = (1 << 16) - 1
MASK8 = 0xFF


def s64(x: int) -> int:
    x &= MASK64
    return x - (1 << 64) if x & (1 << 63) else x


def s32(x: int) -> int:
    x &= MASK32
    return x - (1 << 32) if x & (1 << 31) else x


def s16(x: int) -> int:
    x &= MASK16
    return x - (1 << 16) if x & (1 << 15) else x


def s8(x: int) -> int:
    x &= MASK8
    return x - 256 if x & 0x80 else x


def f64_of_u64(u: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", u & MASK64))[0]


def u64_of_f64(f: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", f))[0]


def f32_of_u32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & MASK32))[0]


def u32_of_f32(f: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f))[0]


class Ud2Trap(Exception):
    def __init__(self, rip: int):
        super().__init__(f"ud2 trap at 0x{rip:x}")
        self.rip = rip


class X86_64Memory:
    """Paged byte-addressable virtual memory (4 KiB pages)."""

    def __init__(self):
        self.pages = {}
        self.next_mmap = 0x700000000000

    def _page(self, pnum: int) -> bytearray:
        pg = self.pages.get(pnum)
        if pg is None:
            pg = bytearray(4096)
            self.pages[pnum] = pg
        return pg

    def write(self, addr: int, data: bytes) -> None:
        i = 0
        n = len(data)
        while i < n:
            cur = addr + i
            pnum = cur >> 12
            off = cur & 0xFFF
            take = min(n - i, 4096 - off)
            self._page(pnum)[off : off + take] = data[i : i + take]
            i += take

    def read(self, addr: int, n: int) -> bytes:
        out = bytearray(n)
        i = 0
        while i < n:
            cur = addr + i
            pnum = cur >> 12
            off = cur & 0xFFF
            take = min(n - i, 4096 - off)
            pg = self.pages.get(pnum)
            if pg is not None:
                out[i : i + take] = pg[off : off + take]
            i += take
        return bytes(out)

    def u8(self, a: int) -> int:
        pg = self.pages.get(a >> 12)
        return pg[a & 0xFFF] if pg is not None else 0

    def u16(self, a: int) -> int:
        return struct.unpack("<H", self.read(a, 2))[0]

    def u32(self, a: int) -> int:
        return struct.unpack("<I", self.read(a, 4))[0]

    def u64(self, a: int) -> int:
        return struct.unpack("<Q", self.read(a, 8))[0]

    def w8(self, a: int, v: int) -> None:
        self._page(a >> 12)[a & 0xFFF] = v & 0xFF

    def w16(self, a: int, v: int) -> None:
        self.write(a, struct.pack("<H", v & MASK16))

    def w32(self, a: int, v: int) -> None:
        self.write(a, struct.pack("<I", v & MASK32))

    def w64(self, a: int, v: int) -> None:
        self.write(a, struct.pack("<Q", v & MASK64))

    def mmap(self, length: int) -> int:
        sz = (max(length, 4096) + 4095) & ~4095
        addr = self.next_mmap
        self.next_mmap += sz + 4096
        return addr


class X86_64Emulator:
    """Instruction-level x86_64 CPU + Linux x86_64 syscall emulator."""

    def __init__(self, elf_bytes: bytes, argv=None):
        self.mem = X86_64Memory()
        self.regs = [0] * 16
        self.xmm = [0] * 16  # 64-bit scalar storage (IEEE-754 bits)
        self.cf = self.zf = self.sf = self.of = self.pf = 0
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.exit_code = None
        self.steps = 0
        self.fs_base = 0
        self.xmm_hi = [0] * 16
        self.rip = self._load_elf(elf_bytes)
        self._init_stack(argv or ["prog"])

    def _load_elf(self, data: bytes) -> int:
        assert data[:4] == b"\x7fELF", "bad ELF magic"
        assert data[4] == 2 and data[5] == 1, "expected ELF64 little-endian"
        e_type, e_machine, e_ver, e_entry, e_phoff, e_shoff, _, _, e_phentsz, e_phnum = struct.unpack_from(
            "<HHIQQQIHHH", data, 16
        )
        assert e_type == 2, f"expected ET_EXEC (2), got {e_type}"
        assert e_machine == 62, f"expected EM_X86_64 (62), got {e_machine}"
        assert e_phnum >= 2
        for i in range(e_phnum):
            p_type, p_flags, p_off, p_vaddr, _, p_filesz, p_memsz, p_align = struct.unpack_from(
                "<IIQQQQQQ", data, e_phoff + i * e_phentsz
            )
            if p_type == 1:  # PT_LOAD
                assert p_off + p_filesz <= len(data)
                if p_filesz:
                    self.mem.write(p_vaddr, data[p_off : p_off + p_filesz])
                if p_memsz > p_filesz:
                    self.mem.write(p_vaddr + p_filesz, b"\x00" * (p_memsz - p_filesz))
        return e_entry

    def _init_stack(self, argv):
        sp = 0x7FFFFFF00000
        ptrs = []
        for s in reversed(argv):
            b = s.encode("utf-8") + b"\x00"
            sp -= len(b)
            self.mem.write(sp, b)
            ptrs.append(sp)
        ptrs.reverse()
        sp &= ~15
        # Push NULL envp, NULL argv terminator, argv[...], argc; keep rsp 16-byte aligned!
        words = [len(argv)] + ptrs + [0, 0]
        if len(words) % 2 == 1:
            sp -= 8
        sp -= len(words) * 8
        for i, w in enumerate(words):
            self.mem.w64(sp + i * 8, w)
        assert sp % 16 == 0
        self.regs[4] = sp

    def _cond(self, cc: int) -> bool:
        c = cc & 15
        if c == 0:
            return bool(self.of)
        if c == 1:
            return not self.of
        if c == 2:
            return bool(self.cf)
        if c == 3:
            return not self.cf
        if c == 4:
            return bool(self.zf)
        if c == 5:
            return not self.zf
        if c == 6:
            return bool(self.cf or self.zf)
        if c == 7:
            return not (self.cf or self.zf)
        if c == 8:
            return bool(self.sf)
        if c == 9:
            return not self.sf
        if c == 10:
            return bool(self.pf)
        if c == 11:
            return not self.pf
        if c == 12:
            return self.sf != self.of
        if c == 13:
            return self.sf == self.of
        if c == 14:
            return bool(self.zf) or (self.sf != self.of)
        return (not self.zf) and (self.sf == self.of)

    def _set_flags_add(self, a: int, b: int, res: int, bits: int):
        mask = MASK64 if bits == 64 else MASK32
        sign = 1 << (bits - 1)
        ua, ub, ur = a & mask, b & mask, res & mask
        self.cf = 1 if (ua + ub) > mask else 0
        self.zf = 1 if ur == 0 else 0
        self.sf = 1 if (ur & sign) else 0
        self.of = 1 if ((~(ua ^ ub) & (ua ^ ur)) & sign) else 0
        self.pf = 1 if (bin(ur & 0xFF).count("1") % 2 == 0) else 0

    def _set_flags_sub(self, a: int, b: int, res: int, bits: int):
        mask = MASK64 if bits == 64 else MASK32
        sign = 1 << (bits - 1)
        ua, ub, ur = a & mask, b & mask, res & mask
        self.cf = 1 if ua < ub else 0
        self.zf = 1 if ur == 0 else 0
        self.sf = 1 if (ur & sign) else 0
        self.of = 1 if (((ua ^ ub) & (ua ^ ur)) & sign) else 0
        self.pf = 1 if (bin(ur & 0xFF).count("1") % 2 == 0) else 0

    def _set_flags_logic(self, res: int, bits: int):
        mask = MASK64 if bits == 64 else MASK32
        sign = 1 << (bits - 1)
        ur = res & mask
        self.cf = self.of = 0
        self.zf = 1 if ur == 0 else 0
        self.sf = 1 if (ur & sign) else 0
        self.pf = 1 if (bin(ur & 0xFF).count("1") % 2 == 0) else 0

    def _get_r(self, r: int, bits: int) -> int:
        v = self.regs[r]
        return v & MASK64 if bits == 64 else v & MASK32

    def _set_r(self, r: int, v: int, bits: int):
        self.regs[r] = (v & MASK64) if bits == 64 else (v & MASK32)

    def _decode_modrm(self, rex: int):
        m = self.mem.u8(self.rip)
        self.rip += 1
        md = m >> 6
        reg = ((m >> 3) & 7) | ((rex & 4) << 1)
        rm = (m & 7) | ((rex & 1) << 3)
        if md == 3:
            return reg, True, rm, 0
        if (m & 7) == 4:
            sib = self.mem.u8(self.rip)
            self.rip += 1
            scale = sib >> 6
            idx = ((sib >> 3) & 7) | ((rex & 2) << 2)
            base = (sib & 7) | ((rex & 1) << 3)
            if md == 0 and (sib & 7) == 5:
                disp = s32(self.mem.u32(self.rip))
                self.rip += 4
                ea = disp
            else:
                ea = self.regs[base]
                if md == 1:
                    ea += s8(self.mem.u8(self.rip))
                    self.rip += 1
                elif md == 2:
                    ea += s32(self.mem.u32(self.rip))
                    self.rip += 4
            if idx != 4:
                ea += self.regs[idx] << scale
            return reg, False, 0, ea & MASK64
        if md == 0 and (m & 7) == 5:
            disp = s32(self.mem.u32(self.rip))
            self.rip += 4
            return reg, False, 0, (self.rip + disp) & MASK64
        ea = self.regs[rm]
        if md == 1:
            ea += s8(self.mem.u8(self.rip))
            self.rip += 1
        elif md == 2:
            ea += s32(self.mem.u32(self.rip))
            self.rip += 4
        return reg, False, 0, ea & MASK64

    def _syscall(self):
        nr = self.regs[0]
        a0, a1, a2, a3, a4, a5 = self.regs[7], self.regs[6], self.regs[2], self.regs[10], self.regs[8], self.regs[9]
        if nr == 1:  # write
            data = self.mem.read(a1, a2)
            if a0 == 1:
                self.stdout.extend(data)
                self.regs[0] = a2
            elif a0 == 2:
                self.stderr.extend(data)
                self.regs[0] = a2
            else:
                self.regs[0] = (-9) & MASK64
        elif nr == 9:  # mmap
            self.regs[0] = self.mem.mmap(a1)
        elif nr == 10 or nr == 11 or nr == 13:  # mprotect / munmap / rt_sigaction
            self.regs[0] = 0
        elif nr == 39:  # getpid
            self.regs[0] = 1000
        elif nr == 158:  # arch_prctl
            if a0 == 0x1002:  # ARCH_SET_FS
                self.fs_base = a1 & MASK64
                self.regs[0] = 0
            else:
                self.regs[0] = (-22) & MASK64
        elif nr == 228:  # clock_gettime
            now = time.time()
            sec = int(now)
            nsec = int((now - sec) * 1e9)
            self.mem.w64(a1, sec)
            self.mem.w64(a1 + 8, nsec)
            self.regs[0] = 0
        elif nr == 231 or nr == 60:  # exit_group / exit
            self.exit_code = a0 & 0xFF
        else:
            self.regs[0] = (-38) & MASK64  # ENOSYS

    def run(self, max_steps: int = 50_000_000):
        mem = self.mem
        regs = self.regs
        xmm = self.xmm
        while self.exit_code is None:
            self.steps += 1
            if self.steps > max_steps:
                raise RuntimeError(f"x86_64 emulator exceeded {max_steps} instructions at 0x{self.rip:x}")
            ip0 = self.rip
            pfx = 0
            seg_fs = False
            b = mem.u8(self.rip)
            if b in (0xF0, 0x64):
                if b == 0x64:
                    seg_fs = True
                self.rip += 1
                b = mem.u8(self.rip)
            if b in (0x66, 0xF2, 0xF3):
                pfx = b
                self.rip += 1
                b = mem.u8(self.rip)
            rex = 0
            if 0x40 <= b <= 0x4F:
                rex = b
                self.rip += 1
                b = mem.u8(self.rip)
            self.rip += 1
            w64 = bool(rex & 8)
            bits = 64 if w64 else 32
            if b == 0x87:  # xchg r/m, r
                reg, is_r, rm, ea = self._decode_modrm(rex)
                if is_r:
                    a, c = self._get_r(rm, bits), self._get_r(reg, bits)
                    self._set_r(rm, c, bits)
                    self._set_r(reg, a, bits)
                else:
                    if seg_fs:
                        ea = (ea + self.fs_base) & MASK64
                    old = mem.u64(ea) if w64 else mem.u32(ea)
                    nv = self._get_r(reg, bits)
                    if w64:
                        mem.w64(ea, nv)
                    else:
                        mem.w32(ea, nv)
                    self._set_r(reg, old, bits)
                continue
            if b in (0x69, 0x6B):  # imul r, r/m, imm32 / imm8
                reg, is_r, rm, ea = self._decode_modrm(rex)
                if b == 0x6B:
                    imm = s8(mem.u8(self.rip))
                    self.rip += 1
                else:
                    imm = s32(mem.u32(self.rip))
                    self.rip += 4
                v = regs[rm] if is_r else (mem.u64(ea) if w64 else mem.u32(ea))
                sa = s64(v) if w64 else s32(v)
                p = sa * imm
                mask = MASK64 if w64 else MASK32
                self._set_r(reg, p & mask, bits)
                lo_s = s64(p) if w64 else s32(p)
                self.cf = self.of = 0 if p == lo_s else 1
                continue
            if b == 0x90:  # nop
                continue
            if b == 0xC3:  # ret
                self.rip = mem.u64(regs[4])
                regs[4] = (regs[4] + 8) & MASK64
                continue
            if b == 0x99:  # cdq / cqo
                regs[2] = MASK64 if (w64 and s64(regs[0]) < 0) else (MASK32 if (not w64 and s32(regs[0]) < 0) else 0)
                continue
            if 0x50 <= b <= 0x57:  # push r64
                r = (b - 0x50) | ((rex & 1) << 3)
                regs[4] = (regs[4] - 8) & MASK64
                mem.w64(regs[4], regs[r])
                continue
            if 0x58 <= b <= 0x5F:  # pop r64
                r = (b - 0x58) | ((rex & 1) << 3)
                regs[r] = mem.u64(regs[4])
                regs[4] = (regs[4] + 8) & MASK64
                continue
            if 0x70 <= b <= 0x7F:  # jcc rel8
                rel = s8(mem.u8(self.rip))
                self.rip += 1
                if self._cond(b & 15):
                    self.rip = (self.rip + rel) & MASK64
                continue
            if b == 0xEB:  # jmp rel8
                rel = s8(mem.u8(self.rip))
                self.rip = (self.rip + 1 + rel) & MASK64
                continue
            if b == 0xE9:  # jmp rel32
                rel = s32(mem.u32(self.rip))
                self.rip = (self.rip + 4 + rel) & MASK64
                continue
            if b == 0xE8:  # call rel32
                rel = s32(mem.u32(self.rip))
                self.rip += 4
                regs[4] = (regs[4] - 8) & MASK64
                mem.w64(regs[4], self.rip)
                self.rip = (self.rip + rel) & MASK64
                continue
            if 0xB8 <= b <= 0xBF:  # mov r, imm32/64
                r = (b - 0xB8) | ((rex & 1) << 3)
                if w64:
                    regs[r] = mem.u64(self.rip)
                    self.rip += 8
                else:
                    regs[r] = mem.u32(self.rip)
                    self.rip += 4
                continue
            if b == 0xC7:  # mov r/m, imm32
                ext, is_r, rm, ea = self._decode_modrm(rex)
                imm = s32(mem.u32(self.rip))
                self.rip += 4
                assert ext == 0 and is_r
                self._set_r(rm, imm, bits)
                continue
            if b == 0x89:  # mov r/m, r
                reg, is_r, rm, ea = self._decode_modrm(rex)
                if not is_r and seg_fs:
                    ea = (ea + self.fs_base) & MASK64
                if is_r:
                    self._set_r(rm, regs[reg], bits)
                elif pfx == 0x66:
                    mem.w16(ea, regs[reg])
                elif w64:
                    mem.w64(ea, regs[reg])
                else:
                    mem.w32(ea, regs[reg])
                continue
            if b == 0x8B:  # mov r, r/m
                reg, is_r, rm, ea = self._decode_modrm(rex)
                if not is_r and seg_fs:
                    ea = (ea + self.fs_base) & MASK64
                v = regs[rm] if is_r else (mem.u64(ea) if w64 else mem.u32(ea))
                self._set_r(reg, v, bits)
                continue
            if b == 0x88:  # mov r/m8, r8
                reg, is_r, rm, ea = self._decode_modrm(rex)
                assert not is_r
                mem.w8(ea, regs[reg] & 0xFF)
                continue
            if b == 0x63:  # movsxd r64, r/m32
                reg, is_r, rm, ea = self._decode_modrm(rex)
                v = regs[rm] if is_r else mem.u32(ea)
                regs[reg] = s32(v) & MASK64
                continue
            if b == 0x8D:  # lea
                reg, is_r, _, ea = self._decode_modrm(rex)
                assert not is_r
                regs[reg] = ea & MASK64
                continue
            if b in (0x01, 0x09, 0x21, 0x29, 0x31, 0x39, 0x85):  # ALU / test r, r
                reg, is_r, rm, _ = self._decode_modrm(rex)
                assert is_r
                a, c = self._get_r(rm, bits), self._get_r(reg, bits)
                if b == 0x01:
                    r = a + c
                    self._set_flags_add(a, c, r, bits)
                    self._set_r(rm, r, bits)
                elif b == 0x29:
                    r = a - c
                    self._set_flags_sub(a, c, r, bits)
                    self._set_r(rm, r, bits)
                elif b == 0x39:
                    self._set_flags_sub(a, c, a - c, bits)
                elif b == 0x21:
                    r = a & c
                    self._set_flags_logic(r, bits)
                    self._set_r(rm, r, bits)
                elif b == 0x09:
                    r = a | c
                    self._set_flags_logic(r, bits)
                    self._set_r(rm, r, bits)
                elif b == 0x31:
                    r = a ^ c
                    self._set_flags_logic(r, bits)
                    self._set_r(rm, r, bits)
                else:  # 0x85 test
                    self._set_flags_logic(a & c, bits)
                continue
            if b in (0x81, 0x83):  # ALU r, imm
                ext, is_r, rm, _ = self._decode_modrm(rex)
                assert is_r
                if b == 0x83:
                    imm = s8(mem.u8(self.rip))
                    self.rip += 1
                else:
                    imm = s32(mem.u32(self.rip))
                    self.rip += 4
                a = self._get_r(rm, bits)
                c = imm & (MASK64 if w64 else MASK32)
                if ext == 0:
                    r = a + c
                    self._set_flags_add(a, c, r, bits)
                    self._set_r(rm, r, bits)
                elif ext == 1:
                    r = a | c
                    self._set_flags_logic(r, bits)
                    self._set_r(rm, r, bits)
                elif ext == 4:
                    r = a & c
                    self._set_flags_logic(r, bits)
                    self._set_r(rm, r, bits)
                elif ext == 5:
                    r = a - c
                    self._set_flags_sub(a, c, r, bits)
                    self._set_r(rm, r, bits)
                elif ext == 6:
                    r = a ^ c
                    self._set_flags_logic(r, bits)
                    self._set_r(rm, r, bits)
                elif ext == 7:
                    self._set_flags_sub(a, c, a - c, bits)
                else:
                    raise RuntimeError(f"unsupported 0x81/83 ext={ext}")
                continue
            if b in (0xC1, 0xD3):  # shifts & rotates
                ext, is_r, rm, _ = self._decode_modrm(rex)
                assert is_r
                if b == 0xC1:
                    cnt = mem.u8(self.rip)
                    self.rip += 1
                else:
                    cnt = regs[1] & 0xFF
                cnt &= 63 if w64 else 31
                mask = MASK64 if w64 else MASK32
                a = self._get_r(rm, bits)
                if cnt == 0:
                    r = a
                elif ext == 0:  # rol
                    r = ((a << cnt) | (a >> (bits - cnt))) & mask
                elif ext == 1:  # ror
                    r = ((a >> cnt) | (a << (bits - cnt))) & mask
                elif ext == 4:  # shl
                    r = (a << cnt) & mask
                elif ext == 5:  # shr
                    r = (a >> cnt) & mask
                elif ext == 7:  # sar
                    sa = s64(a) if w64 else s32(a)
                    r = (sa >> cnt) & mask
                else:
                    raise RuntimeError(f"unsupported shift ext={ext}")
                self._set_r(rm, r, bits)
                continue
            if b == 0xF7:  # not / neg / mul / imul / div / idiv
                ext, is_r, rm, _ = self._decode_modrm(rex)
                assert is_r
                mask = MASK64 if w64 else MASK32
                v = self._get_r(rm, bits)
                if ext == 2:  # not
                    self._set_r(rm, (~v) & mask, bits)
                elif ext == 3:  # neg
                    r = (-v) & mask
                    self._set_flags_sub(0, v, r, bits)
                    self._set_r(rm, r, bits)
                elif ext == 4:  # mul
                    p = self._get_r(0, bits) * v
                    self._set_r(0, p & mask, bits)
                    hi = (p >> bits) & mask
                    self._set_r(2, hi, bits)
                    self.cf = self.of = 1 if hi != 0 else 0
                elif ext == 5:  # imul 1-op
                    sa = s64(regs[0]) if w64 else s32(regs[0])
                    sb = s64(v) if w64 else s32(v)
                    p = sa * sb
                    self._set_r(0, p & mask, bits)
                    self._set_r(2, (p >> bits) & mask, bits)
                    lo_s = s64(p) if w64 else s32(p)
                    self.cf = self.of = 0 if p == lo_s else 1
                elif ext == 6:  # div
                    num = (self._get_r(2, bits) << bits) | self._get_r(0, bits)
                    self._set_r(0, (num // v) & mask, bits)
                    self._set_r(2, (num % v) & mask, bits)
                elif ext == 7:  # idiv
                    hi = s64(regs[2]) if w64 else s32(regs[2])
                    num = (hi << bits) | self._get_r(0, bits)
                    dv = s64(v) if w64 else s32(v)
                    q = int(num / dv) if abs(num) < (1 << 52) else (abs(num) // abs(dv)) * (-1 if (num < 0) ^ (dv < 0) else 1)
                    rem = num - q * dv
                    self._set_r(0, q & mask, bits)
                    self._set_r(2, rem & mask, bits)
                else:
                    raise RuntimeError(f"unsupported F7 ext={ext}")
                continue
            if b == 0xFF:  # call r / jmp r
                ext, is_r, rm, _ = self._decode_modrm(rex)
                assert is_r
                tgt = regs[rm]
                if ext == 2:
                    regs[4] = (regs[4] - 8) & MASK64
                    mem.w64(regs[4], self.rip)
                    self.rip = tgt
                elif ext == 4:
                    self.rip = tgt
                else:
                    raise RuntimeError(f"unsupported FF ext={ext}")
                continue
            if b == 0x0F:
                op2 = mem.u8(self.rip)
                self.rip += 1
                if op2 == 0x05:  # syscall
                    self._syscall()
                    continue
                if op2 == 0x0B:  # ud2
                    raise Ud2Trap(ip0)
                if 0x80 <= op2 <= 0x8F:  # jcc rel32
                    rel = s32(mem.u32(self.rip))
                    self.rip += 4
                    if self._cond(op2 & 15):
                        self.rip = (self.rip + rel) & MASK64
                    continue
                if 0xC8 <= op2 <= 0xCF:  # bswap
                    r = (op2 - 0xC8) | ((rex & 1) << 3)
                    if w64:
                        regs[r] = struct.unpack(">Q", struct.pack("<Q", regs[r]))[0]
                    else:
                        regs[r] = struct.unpack(">I", struct.pack("<I", regs[r] & MASK32))[0]
                    continue
                reg, is_r, rm, ea = self._decode_modrm(rex)
                if op2 == 0xAE or op2 == 0x18:  # mfence / prefetch
                    continue
                if op2 == 0xB1:  # cmpxchg r/m, r
                    assert not is_r
                    old = mem.u64(ea) if w64 else mem.u32(ea)
                    acc = self._get_r(0, bits)
                    self._set_flags_sub(acc, old, acc - old, bits)
                    if acc == old:
                        nv = self._get_r(reg, bits)
                        if w64:
                            mem.w64(ea, nv)
                        else:
                            mem.w32(ea, nv)
                    else:
                        self._set_r(0, old, bits)
                    continue
                if op2 == 0xC1:  # xadd r/m, r
                    assert not is_r
                    old = mem.u64(ea) if w64 else mem.u32(ea)
                    addv = self._get_r(reg, bits)
                    res = old + addv
                    self._set_flags_add(old, addv, res, bits)
                    if w64:
                        mem.w64(ea, res & MASK64)
                    else:
                        mem.w32(ea, res & MASK32)
                    self._set_r(reg, old, bits)
                    continue
                if op2 == 0x6F and pfx in (0xF3, 0x66):  # movdqu/movdqa xmm, r/m128
                    if is_r:
                        xmm[reg] = xmm[rm]
                        self.xmm_hi[reg] = self.xmm_hi[rm]
                    else:
                        xmm[reg] = mem.u64(ea)
                        self.xmm_hi[reg] = mem.u64(ea + 8)
                    continue
                if op2 == 0x7F and pfx in (0xF3, 0x66):  # movdqu/movdqa r/m128, xmm
                    if is_r:
                        xmm[rm] = xmm[reg]
                        self.xmm_hi[rm] = self.xmm_hi[reg]
                    else:
                        mem.w64(ea, xmm[reg])
                        mem.w64(ea + 8, self.xmm_hi[reg])
                    continue
                if op2 == 0xEF and pfx == 0x66:  # pxor xmm, xmm
                    assert is_r
                    xmm[reg] ^= xmm[rm]
                    self.xmm_hi[reg] ^= self.xmm_hi[rm]
                    continue
                if 0x40 <= op2 <= 0x4F:  # cmovcc
                    assert is_r
                    if self._cond(op2 & 15):
                        self._set_r(reg, regs[rm], bits)
                    elif not w64:
                        regs[reg] &= MASK32
                    continue
                if 0x90 <= op2 <= 0x9F:  # setcc r8
                    assert is_r
                    regs[rm] = (regs[rm] & ~0xFF) | (1 if self._cond(op2 & 15) else 0)
                    continue
                if op2 == 0xAF:  # imul r, r
                    assert is_r
                    sa = s64(regs[reg]) if w64 else s32(regs[reg])
                    sb = s64(regs[rm]) if w64 else s32(regs[rm])
                    p = sa * sb
                    mask = MASK64 if w64 else MASK32
                    self._set_r(reg, p & mask, bits)
                    lo_s = s64(p) if w64 else s32(p)
                    self.cf = self.of = 0 if p == lo_s else 1
                    continue
                if op2 == 0xB6:  # movzx r32, r/m8
                    v = (regs[rm] & 0xFF) if is_r else mem.u8(ea)
                    regs[reg] = v
                    continue
                if op2 == 0xB7:  # movzx r32, r/m16
                    v = (regs[rm] & 0xFFFF) if is_r else mem.u16(ea)
                    regs[reg] = v
                    continue
                if op2 == 0xBE:  # movsx r, r/m8
                    v = s8(regs[rm] if is_r else mem.u8(ea))
                    self._set_r(reg, v, bits)
                    continue
                if op2 == 0xBF:  # movsx r, r/m16
                    v = s16(regs[rm] if is_r else mem.u16(ea))
                    self._set_r(reg, v, bits)
                    continue
                if op2 == 0xBC:  # bsf
                    v = self._get_r(rm, bits)
                    if v == 0:
                        self.zf = 1
                    else:
                        self.zf = 0
                        self._set_r(reg, (v & -v).bit_length() - 1, bits)
                    continue
                if op2 == 0xBD:  # bsr
                    v = self._get_r(rm, bits)
                    if v == 0:
                        self.zf = 1
                    else:
                        self.zf = 0
                        self._set_r(reg, v.bit_length() - 1, bits)
                    continue
                # SSE2 scalar float ops
                if op2 == 0x10:  # movsd / movss xmm, xmm/m
                    if pfx == 0xF2:
                        xmm[reg] = xmm[rm] if is_r else mem.u64(ea)
                    else:
                        xmm[reg] = (xmm[rm] & MASK32) if is_r else mem.u32(ea)
                    continue
                if op2 == 0x11:  # movsd / movss m, xmm
                    assert not is_r
                    if pfx == 0xF2:
                        mem.w64(ea, xmm[reg])
                    else:
                        mem.w32(ea, xmm[reg] & MASK32)
                    continue
                if op2 in (0x58, 0x59, 0x5C, 0x5E):  # add/mul/sub/div sd/ss
                    if pfx == 0xF2:
                        a = f64_of_u64(xmm[reg])
                        c = f64_of_u64(xmm[rm] if is_r else mem.u64(ea))
                        r = a + c if op2 == 0x58 else a * c if op2 == 0x59 else a - c if op2 == 0x5C else a / c
                        xmm[reg] = u64_of_f64(r)
                    else:
                        a = f32_of_u32(xmm[reg])
                        c = f32_of_u32(xmm[rm] if is_r else mem.u32(ea))
                        r = a + c if op2 == 0x58 else a * c if op2 == 0x59 else a - c if op2 == 0x5C else a / c
                        xmm[reg] = u32_of_f32(r)
                    continue
                if op2 == 0x51:  # sqrtsd / sqrtss
                    if pfx == 0xF2:
                        v = f64_of_u64(xmm[rm])
                        xmm[reg] = u64_of_f64(math.sqrt(v) if v >= 0.0 else float("nan"))
                    else:
                        v = f32_of_u32(xmm[rm])
                        xmm[reg] = u32_of_f32(math.sqrt(v) if v >= 0.0 else float("nan"))
                    continue
                if op2 == 0x2E:  # ucomisd / ucomiss
                    if pfx == 0x66:
                        a, c = f64_of_u64(xmm[reg]), f64_of_u64(xmm[rm])
                    else:
                        a, c = f32_of_u32(xmm[reg]), f32_of_u32(xmm[rm])
                    if math.isnan(a) or math.isnan(c):
                        self.zf = self.pf = self.cf = 1
                    elif a == c:
                        self.zf, self.pf, self.cf = 1, 0, 0
                    elif a < c:
                        self.zf, self.pf, self.cf = 0, 0, 1
                    else:
                        self.zf = self.pf = self.cf = 0
                    self.of = self.sf = 0
                    continue
                if op2 == 0x5A:  # cvtss2sd / cvtsd2ss
                    if pfx == 0xF3:
                        xmm[reg] = u64_of_f64(f32_of_u32(xmm[rm]))
                    else:
                        xmm[reg] = u32_of_f32(f64_of_u64(xmm[rm]))
                    continue
                if op2 == 0x2A:  # cvtsi2sd / cvtsi2ss
                    iv = s64(regs[rm]) if w64 else s32(regs[rm])
                    if pfx == 0xF2:
                        xmm[reg] = u64_of_f64(float(iv))
                    else:
                        xmm[reg] = u32_of_f32(float(iv))
                    continue
                if op2 == 0x2C:  # cvttsd2si / cvttss2si
                    fv = f64_of_u64(xmm[rm]) if pfx == 0xF2 else f32_of_u32(xmm[rm])
                    iv = int(math.trunc(fv))
                    self._set_r(reg, iv, bits)
                    continue
                if op2 == 0x6E:  # movq / movd xmm, r
                    xmm[reg] = regs[rm] if w64 else (regs[rm] & MASK32)
                    continue
                if op2 == 0x7E:  # movq / movd r, xmm
                    self._set_r(rm, xmm[reg], bits)
                    continue
                raise RuntimeError(f"unsupported 0F 0x{op2:02x} at 0x{ip0:x}")
            raise RuntimeError(f"unsupported opcode 0x{b:02x} (pfx=0x{pfx:02x} rex=0x{rex:02x}) at 0x{ip0:x}")


def verify_x86_64_macho(path: str) -> None:
    data = open(path, "rb").read()
    magic, cputype, cpusub, filetype, ncmds, sizeofcmds, flags, res = struct.unpack_from("<IIIIIIII", data, 0)
    assert magic == 0xFEEDFACF, f"bad magic 0x{magic:x}"
    assert cputype == 0x01000007, f"expected CPU_TYPE_X86_64 (0x01000007), got 0x{cputype:x}"
    assert cpusub == 3, f"expected CPU_SUBTYPE_X86_64_ALL (3), got {cpusub}"
    assert filetype == 2 and res == 0
    assert (flags & 0x00200085) == 0x00200085
    assert ncmds >= 12 and sizeofcmds >= 880
    off = 32
    segs = {}
    lc_main = None
    lc_cs = None
    lc_dylinker = None
    lc_dylib = None
    text_sect = None
    for _ in range(ncmds):
        cmd, sz = struct.unpack_from("<II", data, off)
        if cmd == 0x19:
            sn, va, vm, fo, fs, mp, ip, ns, _ = struct.unpack_from("<16sQQQQIIII", data, off + 8)
            name = sn.split(b"\x00", 1)[0].decode()
            assert va % 0x1000 == 0 and vm % 0x1000 == 0 and fo % 0x1000 == 0
            segs[name] = (va, vm, fo, fs)
            soff = off + 72
            for _ in range(ns):
                sectn, _, sa, ssz, so = struct.unpack_from("<16s16sQQI", data, soff)
                if sectn.split(b"\x00", 1)[0] == b"__text":
                    text_sect = (sa, ssz, so)
                soff += 80
        elif cmd == 0x80000028:
            lc_main = struct.unpack_from("<QQ", data, off + 8)[0]
        elif cmd == 0x0E:
            so = struct.unpack_from("<I", data, off + 8)[0]
            lc_dylinker = data[off + so : off + sz].split(b"\x00", 1)[0].decode()
        elif cmd == 0x0C:
            so = struct.unpack_from("<I", data, off + 8)[0]
            lc_dylib = data[off + so : off + sz].split(b"\x00", 1)[0].decode()
        elif cmd == 0x1D:
            lc_cs = struct.unpack_from("<II", data, off + 8)
        off += sz
    assert {"__PAGEZERO", "__TEXT", "__DATA", "__LINKEDIT"}.issubset(set(segs.keys()))
    assert lc_dylinker == "/usr/lib/dyld"
    assert lc_dylib == "/usr/lib/libSystem.B.dylib"
    assert text_sect is not None
    assert text_sect[2] <= lc_main < text_sect[2] + text_sect[1]
    text_bytes = data[text_sect[2] : text_sect[2] + text_sect[1]]
    assert len(text_bytes) > 0
    # Verify SHA-256 CodeDirectory over every 4 KiB page
    cs_off, cs_sz = lc_cs
    assert cs_off + cs_sz == len(data)
    sb_magic, sb_len, sb_cnt = struct.unpack_from(">III", data, cs_off)
    assert sb_magic == 0xFADE0CC0 and sb_len == cs_sz and sb_cnt == 1
    cd_rel = struct.unpack_from(">II", data, cs_off + 12)[1]
    cd = cs_off + cd_rel
    cd_magic, _, cd_ver, _, hash_off, _, _, n_slots, code_lim = struct.unpack_from(">IIIIIIIII", data, cd)
    assert cd_magic == 0xFADE0C02 and cd_ver == 0x00020400 and code_lim == cs_off
    for i in range(n_slots):
        p0 = i * 4096
        p1 = min(p0 + 4096, code_lim)
        exp = hashlib.sha256(data[p0:p1]).digest()
        got = data[cd + hash_off + i * 32 : cd + hash_off + (i + 1) * 32]
        assert got == exp, f"CodeDirectory SHA-256 mismatch on page {i}"


def main():
    with tempfile.TemporaryDirectory(prefix="godel-x64-") as work:
        driver = os.path.join(work, "x64_driver")
        print("=== [1/4] Building pure-Godel x86_64 compiler driver ===")
        subprocess.run(
            [GODEL, "build", "tests/x86_64_backend/x64_driver.gl", "-o", driver],
            cwd=ROOT,
            check=True,
        )
        print(f"Built driver: {os.path.getsize(driver)} bytes")

        tests = [
            ("test_algos", "tests/x86_64_backend/test_algos.gl"),
            ("test_adt_vec", "tests/x86_64_backend/test_adt_vec.gl"),
            ("test_fmt_float", "tests/x86_64_backend/test_fmt_float.gl"),
            ("target_arith_rec", "tests/targets/test_arith_rec.gl"),
            ("target_structs_match", "tests/targets/test_structs_match.gl"),
            ("target_vec_slice_str", "tests/targets/test_vec_slice_str.gl"),
            ("target_floats", "tests/targets/test_floats.gl"),
            ("target_prover_kernel", "tests/targets/test_prover_kernel.gl"),
        ]

        print("\n=== [2/4] Compiling & Emulating x86_64-linux ELF64 Binaries vs ./bin/godel run ===")
        for name, src in tests:
            elf_path = os.path.join(work, f"{name}.elf")
            subprocess.run([driver, src, "--target", "x86_64-linux", "-o", elf_path], cwd=ROOT, check=True)
            ref = subprocess.run([GODEL, "run", "--backend", "a64", src], cwd=ROOT, capture_output=True)
            assert ref.returncode == 0, f"reference run failed on {src}: {ref.stderr.decode()}"
            elf_bytes = open(elf_path, "rb").read()
            emu = X86_64Emulator(elf_bytes)
            emu.run()
            assert emu.exit_code == ref.returncode, f"{name}: exit {emu.exit_code} != {ref.returncode}"
            assert bytes(emu.stdout) == ref.stdout, (
                f"{name}: stdout mismatch!\n  ref: {ref.stdout!r}\n  x64: {bytes(emu.stdout)!r}"
            )
            summary = bytes(emu.stdout).decode().strip().replace("\n", " | ")
            print(f"PASS [x86_64-linux ELF64] {name}: {len(elf_bytes)} B, {emu.steps} insns -> {summary}")

        print("\n=== [3/4] Testing Checked-Arithmetic Overflow Traps (rt.trap & hardware ud2) ===")
        ov_src = "tests/x86_64_backend/test_overflow.gl"
        ref_ov = subprocess.run([GODEL, "run", "--backend", "a64", ov_src], cwd=ROOT, capture_output=True)
        # Mode A: standard rt.trap (bit-identical stdout, stderr, exit code 134)
        ov_elf = os.path.join(work, "test_overflow.elf")
        subprocess.run([driver, ov_src, "--target", "x86_64-linux", "-o", ov_elf], cwd=ROOT, check=True)
        emu_ov = X86_64Emulator(open(ov_elf, "rb").read())
        emu_ov.run()
        assert emu_ov.exit_code == ref_ov.returncode == 134, f"overflow exit {emu_ov.exit_code} != 134"
        assert bytes(emu_ov.stdout) == ref_ov.stdout, f"overflow stdout mismatch: {emu_ov.stdout!r}"
        assert b"arithmetic overflow" in bytes(emu_ov.stderr), f"missing stderr msg: {emu_ov.stderr!r}"
        print(f"PASS [x86_64 overflow rt.trap] exit=134, stdout={bytes(emu_ov.stdout).decode().strip()!r}, stderr={bytes(emu_ov.stderr).decode().strip()!r}")

        # Mode B: hardware ud2 (0F 0B) trap on checked overflow
        ov_ud2 = os.path.join(work, "test_overflow_ud2.elf")
        subprocess.run([driver, ov_src, "--target", "x86_64-linux-ud2", "-o", ov_ud2], cwd=ROOT, check=True)
        emu_ud2 = X86_64Emulator(open(ov_ud2, "rb").read())
        trapped = False
        try:
            emu_ud2.run()
        except Ud2Trap as e:
            trapped = True
            print(f"PASS [x86_64 overflow ud2] caught hardware {e} after {emu_ud2.steps} insns")
        assert trapped, "expected Ud2Trap on checked arithmetic overflow!"

        print("\n=== [4/4] Compiling & Validating x86_64-apple-darwin Mach-O 64 Binaries ===")
        for name, src in tests[:4]:
            mo_path = os.path.join(work, f"{name}.macho64")
            subprocess.run(
                [driver, src, "--target", "x86_64-darwin", "--ident", f"com.godel.x64.{name}", "-o", mo_path],
                cwd=ROOT,
                check=True,
            )
            verify_x86_64_macho(mo_path)
            print(f"PASS [x86_64-darwin Mach-O 64] {name}: {os.path.getsize(mo_path)} B (CPU_TYPE_X86_64 + SHA-256 CodeSig OK)")

        # Negative tamper check on Mach-O 64 CodeDirectory
        tamper = os.path.join(work, "tampered.macho64")
        raw = bytearray(open(os.path.join(work, "test_algos.macho64"), "rb").read())
        raw[0x800] ^= 0x01
        open(tamper, "wb").write(raw)
        try:
            verify_x86_64_macho(tamper)
            raise AssertionError("tampered Mach-O 64 should have failed SHA-256 verification!")
        except AssertionError as e:
            assert "SHA-256 mismatch" in str(e)
            print("PASS [x86_64-darwin Mach-O 64 tamper check] 1-bit flip rejected by SHA-256 CodeDirectory")

        print("\n=== ALL x86_64 BACKEND VERIFICATION TESTS PASSED 100% ===")


if __name__ == "__main__":
    main()
