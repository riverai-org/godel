#!/usr/bin/env python3
"""
Bare-Metal AMD Instinct MI300X (`gfx942` CDNA3) ELF64 HSACO Loader,
32/64-bit Machine-Word Decoder, and 64-Lane Wavefront Emulator with
Async `vmcnt`/`lgkmcnt` Hardware Scoreboard Hazard Traps.
"""

from dataclasses import dataclass
import math
import struct
from typing import Dict, List, Set, Tuple

EM_AMDGPU = 224
ET_DYN = 3
ELFOSABI_AMDGPU_HSA = 64
EF_AMDGPU_MACH_AMDGCN_GFX942 = 0x04C

OP_VCC_LO = 106
OP_EXEC_LO = 126
OP_LITERAL = 255
SADDR_OFF = 127


class ScoreboardHazardError(RuntimeError):
    """Raised when a kernel reads an unawaited async memory destination or hits an unsafe barrier."""


@dataclass
class AmdhsaKernelDescriptor:
    group_segment_fixed_size: int
    private_segment_fixed_size: int
    kernarg_size: int
    kernel_code_entry_byte_offset: int
    compute_pgm_rsrc3: int
    compute_pgm_rsrc1: int
    compute_pgm_rsrc2: int
    kernel_code_properties: int
    accum_offset: int
    granulated_workitem_vgpr_count: int
    granulated_wavefront_sgpr_count: int
    user_sgpr_count: int
    enable_sgpr_workgroup_id_x: bool
    enable_sgpr_kernarg_segment_ptr: bool
    uses_wavefront_size32: bool


@dataclass
class HsacoImage:
    elf_class: int
    elf_data: int
    osabi: int
    abiversion: int
    e_type: int
    e_machine: int
    e_flags: int
    sections: Dict[str, Tuple[int, int, int, int]]  # name -> (sh_type, sh_flags, sh_addr, sh_offset, sh_size)
    symbols: Dict[str, Tuple[int, int, int]]  # name -> (st_info, st_value, st_size)
    descriptor: AmdhsaKernelDescriptor
    rodata_addr: int
    entry_addr: int
    text_addr: int
    text_words: List[int]
    note_bytes: bytes


def u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_to_u32(f: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


def u16_to_f16(u: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]


def f16_to_u16(f: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(f)))[0]


def fma_f32_exact(a: float, b: float, c: float) -> float:
    """IEEE-754 single-precision fused multiply-add."""
    if hasattr(math, "fma"):
        res = math.fma(float(a), float(b), float(c))
    else:
        # Exact product in float64 (f32 has 24-bit mantissa -> product is exact in 53-bit f64!)
        res = float(a) * float(b) + float(c)
    return u32_to_f32(f32_to_u32(res))


def sign_extend(val: int, bits: int) -> int:
    mask = 1 << (bits - 1)
    return (val & (mask - 1)) - (val & mask)


def parse_hsaco_elf64(data: bytes) -> HsacoImage:
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError("Invalid ELF magic")
    elf_class = data[4]
    elf_data = data[5]
    osabi = data[7]
    abiversion = data[8]
    if elf_class != 2 or elf_data != 1:
        raise ValueError(f"Expected ELF64 LSB, got class={elf_class} data={elf_data}")

    (
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)

    if e_machine != EM_AMDGPU:
        raise ValueError(f"Expected EM_AMDGPU ({EM_AMDGPU}), got {e_machine}")
    if (e_flags & 0xFF) != EF_AMDGPU_MACH_AMDGCN_GFX942:
        raise ValueError(f"Expected gfx942 (0x{EF_AMDGPU_MACH_AMDGCN_GFX942:03x}), got 0x{e_flags:03x}")

    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        shdrs.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

    shstr_hdr = shdrs[e_shstrndx]
    shstr_bytes = data[shstr_hdr[4] : shstr_hdr[4] + shstr_hdr[5]]

    def read_cstr(blob: bytes, idx: int) -> str:
        end = blob.find(b"\x00", idx)
        if end < 0:
            end = len(blob)
        return blob[idx:end].decode("utf-8")

    sections: Dict[str, Tuple[int, int, int, int, int]] = {}
    for sh in shdrs:
        name = read_cstr(shstr_bytes, sh[0])
        sections[name] = (sh[1], sh[2], sh[3], sh[4], sh[5])

    if ".rodata" not in sections or ".text" not in sections:
        raise ValueError("HSACO missing .rodata or .text section")

    _, _, ro_addr, ro_off, ro_size = sections[".rodata"]
    if ro_size < 64:
        raise ValueError(f".rodata too small for 64-byte amdhsa_kernel_descriptor_t: {ro_size}")

    kd_raw = data[ro_off : ro_off + 64]
    group_seg, priv_seg, kernarg_sz, _res0, entry_off = struct.unpack_from("<IIIIq", kd_raw, 0)
    rsrc3, rsrc1, rsrc2, kprops = struct.unpack_from("<IIIH", kd_raw, 0x2C)

    desc = AmdhsaKernelDescriptor(
        group_segment_fixed_size=group_seg,
        private_segment_fixed_size=priv_seg,
        kernarg_size=kernarg_sz,
        kernel_code_entry_byte_offset=entry_off,
        compute_pgm_rsrc3=rsrc3,
        compute_pgm_rsrc1=rsrc1,
        compute_pgm_rsrc2=rsrc2,
        kernel_code_properties=kprops,
        accum_offset=rsrc3 & 0x3F,
        granulated_workitem_vgpr_count=rsrc1 & 0x3F,
        granulated_wavefront_sgpr_count=(rsrc1 >> 6) & 0xF,
        user_sgpr_count=(rsrc2 >> 1) & 0x1F,
        enable_sgpr_workgroup_id_x=bool((rsrc2 >> 7) & 1),
        enable_sgpr_kernarg_segment_ptr=bool((kprops >> 3) & 1),
        uses_wavefront_size32=bool((kprops >> 10) & 1),
    )

    _, _, text_addr, text_off, text_size = sections[".text"]
    if text_size % 4 != 0:
        raise ValueError(f".text size not a multiple of 4: {text_size}")
    text_words = list(struct.unpack_from(f"<{text_size // 4}I", data, text_off))

    entry_addr = ro_addr + entry_off
    if entry_addr < text_addr or entry_addr >= text_addr + text_size:
        raise ValueError(
            f"kernel_code_entry_byte_offset points outside .text: entry=0x{entry_addr:x}, text=[0x{text_addr:x}, 0x{text_addr+text_size:x})"
        )

    symbols: Dict[str, Tuple[int, int, int]] = {}
    if ".symtab" in sections and ".strtab" in sections:
        _, _, _, sym_off, sym_size = sections[".symtab"]
        _, _, _, str_off, str_size = sections[".strtab"]
        str_bytes = data[str_off : str_off + str_size]
        for off in range(sym_off, sym_off + sym_size, 24):
            st_name, st_info, _st_other, _st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", data, off
            )
            sname = read_cstr(str_bytes, st_name)
            if sname:
                symbols[sname] = (st_info, st_value, st_size)

    note_bytes = b""
    if ".note" in sections:
        _, _, _, note_off, note_size = sections[".note"]
        note_bytes = data[note_off : note_off + note_size]

    return HsacoImage(
        elf_class=elf_class,
        elf_data=elf_data,
        osabi=osabi,
        abiversion=abiversion,
        e_type=e_type,
        e_machine=e_machine,
        e_flags=e_flags,
        sections=sections,
        symbols=symbols,
        descriptor=desc,
        rodata_addr=ro_addr,
        entry_addr=entry_addr,
        text_addr=text_addr,
        text_words=text_words,
        note_bytes=note_bytes,
    )


class Cdna3WavefrontEmulator:
    """64-lane AMD CDNA3 (`gfx942`) binary machine-code decoder & wavefront emulator."""

    def __init__(self, image: HsacoImage, global_mem: bytearray, kernarg_addr: int, wgid_x: int = 0):
        self.image = image
        self.mem = global_mem
        self.lds = bytearray(max(image.descriptor.group_segment_fixed_size, 65536))
        self.sgpr = [0] * 106
        self.vgpr = [[0] * 64 for _ in range(256)]
        self.agpr = [[0] * 64 for _ in range(256)]
        self.exec_mask = (1 << 64) - 1
        self.vcc = 0
        self.scc = 0

        # HSA ABI entry state: s[0:1] = kernarg ptr, s2 = workgroup_id_x, v0 = workitem_id_x
        self.sgpr[0] = kernarg_addr & 0xFFFFFFFF
        self.sgpr[1] = (kernarg_addr >> 32) & 0xFFFFFFFF
        if image.descriptor.enable_sgpr_workgroup_id_x:
            self.sgpr[2] = wgid_x & 0xFFFFFFFF
        for lane in range(64):
            self.vgpr[0][lane] = lane

        # Hardware async memory scoreboard tracking
        self.vm_pending_vgprs: Set[int] = set()
        self.lgkm_pending_vgprs: Set[int] = set()
        self.lgkm_pending_sgprs: Set[int] = set()
        self.lds_write_pending: bool = False
        self.vmcnt_waits: int = 0
        self.lgkmcnt_waits: int = 0
        self.barriers_hit: int = 0
        self.mfma_ops: int = 0
        self.decoded_trace: List[str] = []

    def _check_vgpr(self, reg: int, count: int, pc: int, opname: str) -> None:
        for r in range(reg, reg + count):
            if r in self.vm_pending_vgprs:
                raise ScoreboardHazardError(
                    f"VMCNT hazard at pc={pc} ({opname}): unawaited global_load destination v{r} read without s_waitcnt vmcnt(0)"
                )
            if r in self.lgkm_pending_vgprs:
                raise ScoreboardHazardError(
                    f"LGKMCNT hazard at pc={pc} ({opname}): unawaited ds_read destination v{r} read without s_waitcnt lgkmcnt(0)"
                )

    def _check_sgpr(self, reg: int, count: int, pc: int, opname: str) -> None:
        for r in range(reg, reg + count):
            if r in self.lgkm_pending_sgprs:
                raise ScoreboardHazardError(
                    f"LGKMCNT hazard at pc={pc} ({opname}): unawaited s_load destination s{r} read without s_waitcnt lgkmcnt(0)"
                )

    def _read_src9(self, src: int, lane: int, lit: int, pc: int, opname: str) -> int:
        if src < 106:
            self._check_sgpr(src, 1, pc, opname)
            return self.sgpr[src]
        if src == OP_VCC_LO:
            return self.vcc & 0xFFFFFFFF
        if src == OP_VCC_LO + 1:
            return (self.vcc >> 32) & 0xFFFFFFFF
        if src == OP_EXEC_LO:
            return self.exec_mask & 0xFFFFFFFF
        if src == OP_EXEC_LO + 1:
            return (self.exec_mask >> 32) & 0xFFFFFFFF
        if 128 <= src <= 192:
            return src - 128
        if 193 <= src <= 208:
            return (-(src - 192)) & 0xFFFFFFFF
        if src == 240:
            return f32_to_u32(0.5)
        if src == 241:
            return f32_to_u32(-0.5)
        if src == 242:
            return f32_to_u32(1.0)
        if src == 243:
            return f32_to_u32(-1.0)
        if src == 244:
            return f32_to_u32(2.0)
        if src == 255:
            return lit & 0xFFFFFFFF
        if 256 <= src <= 511:
            vreg = src - 256
            self._check_vgpr(vreg, 1, pc, opname)
            return self.vgpr[vreg][lane]
        raise ValueError(f"Unsupported CDNA3 9-bit operand {src} at pc={pc}")

    def _read_sgpr_u64(self, base: int, pc: int, opname: str) -> int:
        if base == OP_VCC_LO:
            return self.vcc
        if base == OP_EXEC_LO:
            return self.exec_mask
        self._check_sgpr(base, 2, pc, opname)
        return (self.sgpr[base] & 0xFFFFFFFF) | ((self.sgpr[base + 1] & 0xFFFFFFFF) << 32)

    def _write_sgpr_u64(self, base: int, val: int) -> None:
        val &= (1 << 64) - 1
        if base == OP_VCC_LO:
            self.vcc = val
        elif base == OP_EXEC_LO:
            self.exec_mask = val
        else:
            self.sgpr[base] = val & 0xFFFFFFFF
            self.sgpr[base + 1] = (val >> 32) & 0xFFFFFFFF

    def run(self, max_steps: int = 10000) -> int:
        words = self.image.text_words
        pc = (self.image.entry_addr - self.image.text_addr) // 4
        steps = 0

        while pc < len(words):
            if steps >= max_steps:
                raise RuntimeError("Exceeded max wavefront steps")
            steps += 1
            w0 = words[pc]

            # 1. SOPP: [31:23] == 0b101111111 (0x17f)
            if (w0 >> 23) == 0x17F:
                op = (w0 >> 16) & 0x7F
                simm16 = w0 & 0xFFFF
                pc += 1
                if op == 0:  # s_nop
                    self.decoded_trace.append("s_nop")
                elif op == 1:  # s_endpgm
                    self.decoded_trace.append("s_endpgm")
                    return steps
                elif op == 10:  # s_barrier
                    if self.lds_write_pending or self.lgkm_pending_vgprs or self.lgkm_pending_sgprs:
                        raise ScoreboardHazardError(
                            f"BARRIER hazard at pc={pc-1}: s_barrier with unawaited LDS/SMEM ops"
                        )
                    self.barriers_hit += 1
                    self.decoded_trace.append("s_barrier")
                elif op == 12:  # s_waitcnt
                    vmcnt = (simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4)
                    lgkmcnt = (simm16 >> 8) & 0xF
                    if vmcnt == 0:
                        self.vm_pending_vgprs.clear()
                        self.vmcnt_waits += 1
                    if lgkmcnt == 0:
                        self.lgkm_pending_vgprs.clear()
                        self.lgkm_pending_sgprs.clear()
                        self.lds_write_pending = False
                        self.lgkmcnt_waits += 1
                    self.decoded_trace.append(f"s_waitcnt vmcnt({vmcnt}) lgkmcnt({lgkmcnt})")
                else:
                    raise ValueError(f"Unsupported SOPP op {op} at pc={pc-1}")
                continue

            # 2. SOP1: [31:23] == 0b101111101 (0x17d)
            if (w0 >> 23) == 0x17D:
                sdst = (w0 >> 16) & 0x7F
                op = (w0 >> 8) & 0xFF
                ssrc0 = w0 & 0xFF
                pc += 1
                if op == 0:  # s_mov_b32
                    val = self._read_src9(ssrc0, 0, 0, pc - 1, "s_mov_b32")
                    self.sgpr[sdst] = val
                    self.decoded_trace.append(f"s_mov_b32 s{sdst}, {ssrc0}")
                elif op == 1:  # s_mov_b64
                    val = self._read_sgpr_u64(ssrc0, pc - 1, "s_mov_b64")
                    self._write_sgpr_u64(sdst, val)
                    self.decoded_trace.append(f"s_mov_b64 {sdst}, {ssrc0}")
                elif op == 32:  # s_and_saveexec_b64
                    old_exec = self.exec_mask
                    src_val = self._read_sgpr_u64(ssrc0, pc - 1, "s_and_saveexec_b64")
                    self._write_sgpr_u64(sdst, old_exec)
                    self.exec_mask = old_exec & src_val
                    self.scc = 1 if self.exec_mask != 0 else 0
                    self.decoded_trace.append(f"s_and_saveexec_b64 s[{sdst}:{sdst+1}], {ssrc0}")
                else:
                    raise ValueError(f"Unsupported SOP1 op {op} at pc={pc-1}")
                continue

            # 3. SMEM (64-bit): [31:26] == 0b110000 (0x30)
            if (w0 >> 26) == 0x30:
                w1 = words[pc + 1]
                op = (w0 >> 18) & 0xFF
                sdata = (w0 >> 6) & 0x7F
                sbase = (w0 & 0x3F) << 1
                offset = sign_extend(w1 & 0x1FFFFF, 21)
                base_addr = self._read_sgpr_u64(sbase, pc, "s_load")
                addr = base_addr + offset
                if op == 0:  # s_load_dword
                    self.sgpr[sdata] = struct.unpack_from("<I", self.mem, addr)[0]
                    self.lgkm_pending_sgprs.add(sdata)
                    self.decoded_trace.append(f"s_load_dword s{sdata}, s[{sbase}:{sbase+1}], {offset}")
                elif op == 1:  # s_load_dwordx2
                    lo, hi = struct.unpack_from("<II", self.mem, addr)
                    self.sgpr[sdata] = lo
                    self.sgpr[sdata + 1] = hi
                    self.lgkm_pending_sgprs.update([sdata, sdata + 1])
                    self.decoded_trace.append(
                        f"s_load_dwordx2 s[{sdata}:{sdata+1}], s[{sbase}:{sbase+1}], {offset}"
                    )
                elif op == 2:  # s_load_dwordx4
                    vals = struct.unpack_from("<4I", self.mem, addr)
                    for k in range(4):
                        self.sgpr[sdata + k] = vals[k]
                        self.lgkm_pending_sgprs.add(sdata + k)
                    self.decoded_trace.append(
                        f"s_load_dwordx4 s[{sdata}:{sdata+3}], s[{sbase}:{sbase+1}], {offset}"
                    )
                else:
                    raise ValueError(f"Unsupported SMEM op {op} at pc={pc}")
                pc += 2
                continue

            # 4. VOP3P (64-bit, CDNA3 MFMA + AGPR): [31:23] == 0b110100111 (0x1a7)
            if (w0 >> 23) == 0x1A7:
                w1 = words[pc + 1]
                op = (w0 >> 16) & 0x7F
                vdst = w0 & 0xFF
                src0 = w1 & 0x1FF
                src1 = (w1 >> 9) & 0x1FF
                src2 = (w1 >> 18) & 0x1FF
                if op == 0x59:  # v_accvgpr_write_b32
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            self.agpr[vdst][lane] = self._read_src9(src0, lane, 0, pc, "v_accvgpr_write_b32")
                    self.decoded_trace.append(f"v_accvgpr_write_b32 a{vdst}, {src0}")
                elif op == 0x58:  # v_accvgpr_read_b32
                    asrc = src0 - 256
                    self._check_vgpr(vdst, 1, pc, "v_accvgpr_read_b32")
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            self.vgpr[vdst][lane] = self.agpr[asrc][lane]
                    self.decoded_trace.append(f"v_accvgpr_read_b32 v{vdst}, a{asrc}")
                elif op == 0x4D:  # v_mfma_f32_16x16x16_f16
                    va = src0 - 256
                    vb = src1 - 256
                    ac = src2 - 256
                    self._check_vgpr(va, 2, pc, "v_mfma_f32_16x16x16_f16")
                    self._check_vgpr(vb, 2, pc, "v_mfma_f32_16x16x16_f16")
                    # Reconstruct 16x16 FP16 A and B matrices from exact CDNA3 64-lane register layout:
                    # Lane tid: row_grp = tid // 16 (0..3), col = tid % 16 (0..15)
                    #   A[m = col, k = 4*row_grp + p] from v[va + p//2][tid] (16-bit half p%2)
                    #   B[k = 4*row_grp + p, n = col] from v[vb + p//2][tid] (16-bit half p%2)
                    A = [[0.0] * 16 for _ in range(16)]
                    B = [[0.0] * 16 for _ in range(16)]
                    for tid in range(64):
                        rg = tid >> 4
                        c = tid & 15
                        w_a0 = self.vgpr[va][tid]
                        w_a1 = self.vgpr[va + 1][tid]
                        w_b0 = self.vgpr[vb][tid]
                        w_b1 = self.vgpr[vb + 1][tid]
                        A[c][4 * rg + 0] = u16_to_f16(w_a0 & 0xFFFF)
                        A[c][4 * rg + 1] = u16_to_f16((w_a0 >> 16) & 0xFFFF)
                        A[c][4 * rg + 2] = u16_to_f16(w_a1 & 0xFFFF)
                        A[c][4 * rg + 3] = u16_to_f16((w_a1 >> 16) & 0xFFFF)
                        B[4 * rg + 0][c] = u16_to_f16(w_b0 & 0xFFFF)
                        B[4 * rg + 1][c] = u16_to_f16((w_b0 >> 16) & 0xFFFF)
                        B[4 * rg + 2][c] = u16_to_f16(w_b1 & 0xFFFF)
                        B[4 * rg + 3][c] = u16_to_f16((w_b1 >> 16) & 0xFFFF)
                    # D[4*rg + i, col] = C[4*rg + i, col] + sum_{k=0..15} A[4*rg + i, k] * B[k, col]
                    for tid in range(64):
                        rg = tid >> 4
                        n = tid & 15
                        for i in range(4):
                            m = 4 * rg + i
                            acc = u32_to_f32(self.agpr[ac + i][tid])
                            for k in range(16):
                                acc = fma_f32_exact(A[m][k], B[k][n], acc)
                            self.agpr[vdst + i][tid] = f32_to_u32(acc)
                    self.mfma_ops += 1
                    self.decoded_trace.append(
                        f"v_mfma_f32_16x16x16_f16 a[{vdst}:{vdst+3}], v[{va}:{va+1}], v[{vb}:{vb+1}], a[{ac}:{ac+3}]"
                    )
                else:
                    raise ValueError(f"Unsupported VOP3P op 0x{op:x} at pc={pc}")
                pc += 2
                continue

            # 5. VOP3 (64-bit): [31:26] == 0b110100 (0x34)
            if (w0 >> 26) == 0x34:
                w1 = words[pc + 1]
                op = (w0 >> 16) & 0x3FF
                vdst = w0 & 0xFF
                src0 = w1 & 0x1FF
                src1 = (w1 >> 9) & 0x1FF
                src2 = (w1 >> 18) & 0x1FF
                self._check_vgpr(vdst, 1, pc, f"vop3_0x{op:x}")
                if op == 0x1CB:  # v_fma_f32
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            a = u32_to_f32(self._read_src9(src0, lane, 0, pc, "v_fma_f32"))
                            b = u32_to_f32(self._read_src9(src1, lane, 0, pc, "v_fma_f32"))
                            c = u32_to_f32(self._read_src9(src2, lane, 0, pc, "v_fma_f32"))
                            self.vgpr[vdst][lane] = f32_to_u32(fma_f32_exact(a, b, c))
                    self.decoded_trace.append(f"v_fma_f32 v{vdst}, {src0}, {src1}, {src2}")
                elif op == 0x285:  # v_mul_lo_u32
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            a = self._read_src9(src0, lane, 0, pc, "v_mul_lo_u32")
                            b = self._read_src9(src1, lane, 0, pc, "v_mul_lo_u32")
                            self.vgpr[vdst][lane] = (a * b) & 0xFFFFFFFF
                    self.decoded_trace.append(f"v_mul_lo_u32 v{vdst}")
                else:
                    raise ValueError(f"Unsupported VOP3 op 0x{op:x} at pc={pc}")
                pc += 2
                continue

            # 6. DS (LDS Shared Memory, 64-bit): [31:26] == 0b110110 (0x36)
            if (w0 >> 26) == 0x36:
                w1 = words[pc + 1]
                op = (w0 >> 18) & 0xFF
                off0 = w0 & 0xFF
                addr_reg = w1 & 0xFF
                data0_reg = (w1 >> 8) & 0xFF
                vdst = (w1 >> 24) & 0xFF
                if op == 0x0D:  # ds_write_b32
                    self._check_vgpr(addr_reg, 1, pc, "ds_write_b32")
                    self._check_vgpr(data0_reg, 1, pc, "ds_write_b32")
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            a = self.vgpr[addr_reg][lane] + off0
                            struct.pack_into("<I", self.lds, a, self.vgpr[data0_reg][lane])
                    self.lds_write_pending = True
                    self.decoded_trace.append(f"ds_write_b32 v{addr_reg}, v{data0_reg} offset:{off0}")
                elif op == 0x36:  # ds_read_b32
                    self._check_vgpr(addr_reg, 1, pc, "ds_read_b32")
                    self._check_vgpr(vdst, 1, pc, "ds_read_b32")
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            a = self.vgpr[addr_reg][lane] + off0
                            self.vgpr[vdst][lane] = struct.unpack_from("<I", self.lds, a)[0]
                    self.lgkm_pending_vgprs.add(vdst)
                    self.decoded_trace.append(f"ds_read_b32 v{vdst}, v{addr_reg} offset:{off0}")
                else:
                    raise ValueError(f"Unsupported DS op 0x{op:x} at pc={pc}")
                pc += 2
                continue

            # 7. GLOBAL (64-bit): [31:26] == 0b110111 (0x37)
            if (w0 >> 26) == 0x37:
                w1 = words[pc + 1]
                op = (w0 >> 18) & 0x7F
                offset = sign_extend(w0 & 0x1FFF, 13)
                vaddr = w1 & 0xFF
                vdata = (w1 >> 8) & 0xFF
                saddr = (w1 >> 16) & 0x7F
                vdst = (w1 >> 24) & 0xFF
                base = 0 if saddr == SADDR_OFF else self._read_sgpr_u64(saddr, pc, "global_mem")
                if op in (0x14, 0x15, 0x17):  # global_load_dword / x2 / x4
                    cnt = {0x14: 1, 0x15: 2, 0x17: 4}[op]
                    self._check_vgpr(vaddr, 1, pc, "global_load")
                    self._check_vgpr(vdst, cnt, pc, "global_load")
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            ea = base + self.vgpr[vaddr][lane] + offset
                            vals = struct.unpack_from(f"<{cnt}I", self.mem, ea)
                            for k in range(cnt):
                                self.vgpr[vdst + k][lane] = vals[k]
                    for k in range(cnt):
                        self.vm_pending_vgprs.add(vdst + k)
                    self.decoded_trace.append(f"global_load_x{cnt} v[{vdst}:{vdst+cnt-1}], v{vaddr}, s[{saddr}:{saddr+1}] off:{offset}")
                elif op in (0x1C, 0x1D, 0x1F):  # global_store_dword / x2 / x4
                    cnt = {0x1C: 1, 0x1D: 2, 0x1F: 4}[op]
                    self._check_vgpr(vaddr, 1, pc, "global_store")
                    self._check_vgpr(vdata, cnt, pc, "global_store")
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            ea = base + self.vgpr[vaddr][lane] + offset
                            vals = [self.vgpr[vdata + k][lane] for k in range(cnt)]
                            struct.pack_into(f"<{cnt}I", self.mem, ea, *vals)
                    self.decoded_trace.append(f"global_store_x{cnt} v{vaddr}, v[{vdata}:{vdata+cnt-1}], s[{saddr}:{saddr+1}] off:{offset}")
                else:
                    raise ValueError(f"Unsupported GLOBAL op 0x{op:x} at pc={pc}")
                pc += 2
                continue

            # 8. VOP1 (32-bit, optional 32-bit literal): [31:25] == 0b0111111 (0x3f)
            if (w0 >> 25) == 0x3F:
                vdst = (w0 >> 17) & 0xFF
                op = (w0 >> 9) & 0xFF
                src0 = w0 & 0x1FF
                lit = 0
                if src0 == OP_LITERAL:
                    lit = words[pc + 1]
                    pc += 2
                else:
                    pc += 1
                self._check_vgpr(vdst, 1, pc - 1, "vop1")
                if op == 1:  # v_mov_b32
                    for lane in range(64):
                        if (self.exec_mask >> lane) & 1:
                            self.vgpr[vdst][lane] = self._read_src9(src0, lane, lit, pc - 1, "v_mov_b32")
                    self.decoded_trace.append(f"v_mov_b32 v{vdst}, {src0}")
                else:
                    raise ValueError(f"Unsupported VOP1 op {op} at pc={pc-1}")
                continue

            # 9. VOPC (32-bit): [31:25] == 0b0111110 (0x3e)
            if (w0 >> 25) == 0x3E:
                op = (w0 >> 17) & 0xFF
                vsrc1 = (w0 >> 9) & 0xFF
                src0 = w0 & 0x1FF
                pc += 1
                self._check_vgpr(vsrc1, 1, pc - 1, "vopc")
                vcc_new = 0
                for lane in range(64):
                    if (self.exec_mask >> lane) & 1:
                        a = self._read_src9(src0, lane, 0, pc - 1, "vopc")
                        b = self.vgpr[vsrc1][lane]
                        if op == 0xC9:  # lt_u32
                            cond = a < b
                        elif op == 0xCA:  # eq_u32
                            cond = a == b
                        elif op == 0xCC:  # gt_u32 (a > b <=> b < a)
                            cond = a > b
                        else:
                            raise ValueError(f"Unsupported VOPC op 0x{op:x}")
                        if cond:
                            vcc_new |= 1 << lane
                self.vcc = vcc_new
                self.decoded_trace.append(f"v_cmp_0x{op:x} vcc, {src0}, v{vsrc1}")
                continue

            # 10. VOP2 (32-bit): [31] == 0
            if (w0 >> 31) == 0:
                op = (w0 >> 25) & 0x3F
                vdst = (w0 >> 17) & 0xFF
                vsrc1 = (w0 >> 9) & 0xFF
                src0 = w0 & 0x1FF
                pc += 1
                self._check_vgpr(vsrc1, 1, pc - 1, f"vop2_{op}")
                self._check_vgpr(vdst, 1, pc - 1, f"vop2_{op}")
                for lane in range(64):
                    if (self.exec_mask >> lane) & 1:
                        a = self._read_src9(src0, lane, 0, pc - 1, f"vop2_{op}")
                        b = self.vgpr[vsrc1][lane]
                        if op == 1:  # v_add_f32
                            res = f32_to_u32(u32_to_f32(a) + u32_to_f32(b))
                        elif op == 2:  # v_sub_f32
                            res = f32_to_u32(u32_to_f32(a) - u32_to_f32(b))
                        elif op == 5:  # v_mul_f32
                            res = f32_to_u32(u32_to_f32(a) * u32_to_f32(b))
                        elif op == 8:  # v_mul_u32_u24
                            res = ((a & 0xFFFFFF) * (b & 0xFFFFFF)) & 0xFFFFFFFF
                        elif op == 16:  # v_lshrrev_b32 (b >> (a & 31))
                            res = (b >> (a & 31)) & 0xFFFFFFFF
                        elif op == 18:  # v_lshlrev_b32 (b << (a & 31))
                            res = (b << (a & 31)) & 0xFFFFFFFF
                        elif op == 19:  # v_and_b32
                            res = a & b
                        elif op == 20:  # v_or_b32
                            res = a | b
                        elif op == 21:  # v_xor_b32
                            res = a ^ b
                        elif op == 52:  # v_add_u32
                            res = (a + b) & 0xFFFFFFFF
                        elif op == 53:  # v_sub_u32
                            res = (a - b) & 0xFFFFFFFF
                        elif op == 59:  # v_fmac_f32
                            c = u32_to_f32(self.vgpr[vdst][lane])
                            res = f32_to_u32(fma_f32_exact(u32_to_f32(a), u32_to_f32(b), c))
                        else:
                            raise ValueError(f"Unsupported VOP2 op {op} at pc={pc-1}")
                        self.vgpr[vdst][lane] = res
                self.decoded_trace.append(f"vop2_{op} v{vdst}, {src0}, v{vsrc1}")
                continue

            raise ValueError(f"Unrecognized CDNA3 machine word 0x{w0:08x} at pc={pc}")

        raise RuntimeError("Fell off end of .text without s_endpgm")
