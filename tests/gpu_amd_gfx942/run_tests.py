#!/usr/bin/env python3
"""
End-to-End Verification Suite for Task G2:
Bare-Metal AMD Instinct MI300X (`gfx942` CDNA3) Machine-Code Backend.

Verifies:
  1. Valid EM_AMDGPU (224) ELF64 HSACO + 64-byte amdhsa_kernel_descriptor_t
     (granulated_workitem_vgpr_count, granulated_wavefront_sgpr_count,
      group_segment_fixed_size, kernarg_size, kernel_code_entry_byte_offset).
  2. Negative test: missing `s_waitcnt vmcnt(0)` before reading a
     `global_load_dword` VGPR is caught BOTH by `verify_cdna3_scoreboards`
     at compile time AND by the binary wavefront hazard emulator!
  3. Bit-exact 64-lane wavefront execution of:
     - VectorAdd (f32)
     - Fused Multiply-Add (`v_fma_f32` VOP3)
     - LDS Workgroup Reduction (`ds_write_b32` + `s_waitcnt lgkmcnt(0)` + `s_barrier` + `ds_read_b32`)
     - 16x16x16 CDNA3 MFMA Matrix Multiply (`v_mfma_f32_16x16x16_f16` VOP3P + AGPRs)
"""

import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsaco_emu import (
    Cdna3WavefrontEmulator,
    EF_AMDGPU_MACH_AMDGCN_GFX942,
    ELFOSABI_AMDGPU_HSA,
    EM_AMDGPU,
    ET_DYN,
    ScoreboardHazardError,
    f16_to_u16,
    f32_to_u32,
    fma_f32_exact,
    parse_hsaco_elf64,
    u16_to_f16,
    u32_to_f32,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
EMIT_SRC = os.path.join(ROOT, "tests", "gpu_amd_gfx942", "emit_kernels.gdl")


def build_emitter(tmpdir: str) -> str:
    exe = os.path.join(tmpdir, "emit_kernels")
    res = subprocess.run(
        [GODEL, "build", EMIT_SRC, "-o", exe, "--backend", "a64"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed to build emit_kernels.gdl:\n{res.stdout}\n{res.stderr}")
    return exe


def emit_kernel(exe: str, mode: str):
    res = subprocess.run([exe, mode], cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"emit_kernels {mode} failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"Unexpected output from emit_kernels {mode}: {res.stdout!r}")
    header = lines[0].split()
    elf_bytes = bytes.fromhex(lines[1])
    return header, elf_bytes


def verify_hsaco_abi(img, expected_name: str, expected_lds: int, expected_kernarg: int):
    assert img.elf_class == 2, f"Expected ELFCLASS64, got {img.elf_class}"
    assert img.elf_data == 1, f"Expected ELFDATA2LSB, got {img.elf_data}"
    assert img.osabi == ELFOSABI_AMDGPU_HSA, f"Expected ELFOSABI_AMDGPU_HSA=64, got {img.osabi}"
    assert img.e_type == ET_DYN, f"Expected ET_DYN=3, got {img.e_type}"
    assert img.e_machine == EM_AMDGPU, f"Expected EM_AMDGPU=224, got {img.e_machine}"
    assert img.e_flags == EF_AMDGPU_MACH_AMDGCN_GFX942, f"Expected gfx942=0x04c, got 0x{img.e_flags:03x}"
    assert ".rodata" in img.sections and ".text" in img.sections and ".note" in img.sections
    assert f"{expected_name}.kd" in img.symbols, f"Missing symbol {expected_name}.kd"
    assert expected_name in img.symbols, f"Missing symbol {expected_name}"
    d = img.descriptor
    assert d.group_segment_fixed_size == expected_lds, (
        f"group_segment_fixed_size mismatch: {d.group_segment_fixed_size} != {expected_lds}"
    )
    assert d.kernarg_size == expected_kernarg, (
        f"kernarg_size mismatch: {d.kernarg_size} != {expected_kernarg}"
    )
    assert d.kernel_code_entry_byte_offset == img.text_addr - img.rodata_addr
    assert d.enable_sgpr_kernarg_segment_ptr is True
    assert d.enable_sgpr_workgroup_id_x is True
    assert d.uses_wavefront_size32 is False  # CDNA3 MI300X is native wave64
    assert d.granulated_workitem_vgpr_count >= 0
    assert d.granulated_wavefront_sgpr_count >= 0
    assert b"gfx942" in img.note_bytes


def test_vector_add(exe: str):
    hdr, elf = emit_kernel(exe, "vec_add")
    assert hdr[0] == "OK"
    img = parse_hsaco_elf64(elf)
    verify_hsaco_abi(img, "vec_add_f32", expected_lds=0, expected_kernarg=24)

    mem = bytearray(8192)
    ka_addr, a_addr, b_addr, c_addr = 0x100, 0x400, 0x800, 0xC00
    struct.pack_into("<QQQ", mem, ka_addr, a_addr, b_addr, c_addr)

    a_vals = [u32_to_f32(f32_to_u32(i * 1.25 - 17.5)) for i in range(64)]
    b_vals = [u32_to_f32(f32_to_u32((63 - i) * 0.375 + 3.125)) for i in range(64)]
    for i in range(64):
        struct.pack_into("<f", mem, a_addr + 4 * i, a_vals[i])
        struct.pack_into("<f", mem, b_addr + 4 * i, b_vals[i])

    emu = Cdna3WavefrontEmulator(img, mem, ka_addr)
    steps = emu.run()
    assert emu.vmcnt_waits >= 1 and emu.lgkmcnt_waits >= 1

    for i in range(64):
        got = struct.unpack_from("<I", mem, c_addr + 4 * i)[0]
        exp = f32_to_u32(a_vals[i] + b_vals[i])
        assert got == exp, f"VectorAdd lane {i} mismatch: got 0x{got:08x} != exp 0x{exp:08x}"

    d = img.descriptor
    print(
        f"  [PASS] VectorAdd (64 lanes, 0-ULP bit-exact): {len(elf)}B HSACO, "
        f"{len(img.text_words)} words, {steps} steps, "
        f"gran_vgpr={d.granulated_workitem_vgpr_count}, gran_sgpr={d.granulated_wavefront_sgpr_count}, "
        f"vm_waits={emu.vmcnt_waits}, lgkm_waits={emu.lgkmcnt_waits}"
    )


def test_fma(exe: str):
    hdr, elf = emit_kernel(exe, "fma")
    assert hdr[0] == "OK"
    img = parse_hsaco_elf64(elf)
    verify_hsaco_abi(img, "fma_f32", expected_lds=0, expected_kernarg=32)

    mem = bytearray(16384)
    ka_addr, a_addr, b_addr, c_addr, d_addr = 0x100, 0x400, 0x800, 0xC00, 0x1000
    struct.pack_into("<QQQQ", mem, ka_addr, a_addr, b_addr, c_addr, d_addr)

    a_vals = [u32_to_f32(f32_to_u32(1.0 + (i + 1) * 0.015625)) for i in range(64)]
    b_vals = [u32_to_f32(f32_to_u32(2.5 - i * 0.0625)) for i in range(64)]
    c_vals = [u32_to_f32(f32_to_u32(-1.5 + i * 0.125)) for i in range(64)]
    # Lane 0: classic FMA precision test (1 + 2^-12)^2 - 1 = 2^-11 + 2^-24 (needs true FMA!)
    a_vals[0] = u32_to_f32(f32_to_u32(1.0 + 2.0 ** -12))
    b_vals[0] = u32_to_f32(f32_to_u32(1.0 + 2.0 ** -12))
    c_vals[0] = u32_to_f32(f32_to_u32(-1.0))

    for i in range(64):
        struct.pack_into("<f", mem, a_addr + 4 * i, a_vals[i])
        struct.pack_into("<f", mem, b_addr + 4 * i, b_vals[i])
        struct.pack_into("<f", mem, c_addr + 4 * i, c_vals[i])

    emu = Cdna3WavefrontEmulator(img, mem, ka_addr)
    steps = emu.run()
    assert any(t.startswith("v_fma_f32") for t in emu.decoded_trace)

    for i in range(64):
        got = struct.unpack_from("<I", mem, d_addr + 4 * i)[0]
        exp = f32_to_u32(fma_f32_exact(a_vals[i], b_vals[i], c_vals[i]))
        assert got == exp, f"FMA lane {i} mismatch: got 0x{got:08x} != exp 0x{exp:08x}"

    print(
        f"  [PASS] Fused MulAdd VOP3 `v_fma_f32` (64 lanes, 0-ULP bit-exact): {len(elf)}B HSACO, "
        f"{len(img.text_words)} words, {steps} steps, vm_waits={emu.vmcnt_waits}"
    )


def test_lds_reduce(exe: str):
    hdr, elf = emit_kernel(exe, "lds_reduce")
    assert hdr[0] == "OK"
    img = parse_hsaco_elf64(elf)
    verify_hsaco_abi(img, "lds_reduce_f32", expected_lds=256, expected_kernarg=16)

    mem = bytearray(8192)
    ka_addr, in_addr, out_addr = 0x100, 0x400, 0x800
    struct.pack_into("<QQ", mem, ka_addr, in_addr, out_addr)

    vals = [u32_to_f32(f32_to_u32(float(i + 1) * 0.5)) for i in range(64)]
    for i in range(64):
        struct.pack_into("<f", mem, in_addr + 4 * i, vals[i])

    emu = Cdna3WavefrontEmulator(img, mem, ka_addr)
    steps = emu.run()
    assert emu.barriers_hit == 7, f"Expected 7 s_barrier hits, got {emu.barriers_hit}"
    assert emu.lgkmcnt_waits >= 8, f"Expected >= 8 lgkmcnt(0) waits, got {emu.lgkmcnt_waits}"

    # Exact tree-reduction reference
    buf = list(vals)
    for stride in (32, 16, 8, 4, 2, 1):
        for i in range(stride):
            buf[i] = u32_to_f32(f32_to_u32(buf[i] + buf[i + stride]))

    got = struct.unpack_from("<I", mem, out_addr)[0]
    exp = f32_to_u32(buf[0])
    assert got == exp, f"LDS Reduce mismatch: got {u32_to_f32(got)} != exp {buf[0]}"
    assert abs(u32_to_f32(got) - 1040.0) == 0.0  # sum_{i=1..64} i*0.5 = 2080 * 0.5 = 1040.0

    print(
        f"  [PASS] LDS Workgroup Reduction (64 lanes, .lds=256B, sum=1040.0 exact): "
        f"{len(elf)}B HSACO, {len(img.text_words)} words, {steps} steps, "
        f"barriers={emu.barriers_hit}, lgkm_waits={emu.lgkmcnt_waits}"
    )


def test_mfma_gemm16(exe: str):
    hdr, elf = emit_kernel(exe, "mfma_gemm16")
    assert hdr[0] == "OK"
    img = parse_hsaco_elf64(elf)
    verify_hsaco_abi(img, "mfma_gemm16_f16", expected_lds=0, expected_kernarg=24)

    mem = bytearray(16384)
    ka_addr, a_addr, bt_addr, d_addr = 0x100, 0x400, 0x800, 0x1000
    struct.pack_into("<QQQ", mem, ka_addr, a_addr, bt_addr, d_addr)

    # Non-symmetric 16x16 FP16 matrices A and B (B stored transposed as B^T for coalesced 64-bit loads)
    A = [[u16_to_f16(f16_to_u16(((m * 3 + k) % 7 - 3) * 0.5)) for k in range(16)] for m in range(16)]
    B = [[u16_to_f16(f16_to_u16(((k * 5 + n * 2) % 9 - 4) * 0.25)) for n in range(16)] for k in range(16)]

    for m in range(16):
        for k in range(16):
            struct.pack_into("<H", mem, a_addr + 2 * (m * 16 + k), f16_to_u16(A[m][k]))
    for n in range(16):
        for k in range(16):
            struct.pack_into("<H", mem, bt_addr + 2 * (n * 16 + k), f16_to_u16(B[k][n]))

    emu = Cdna3WavefrontEmulator(img, mem, ka_addr)
    steps = emu.run()
    assert emu.mfma_ops == 1, f"Expected 1 CDNA3 MFMA op, got {emu.mfma_ops}"

    max_err = 0.0
    for m in range(16):
        for n in range(16):
            acc = 0.0
            for k in range(16):
                acc = fma_f32_exact(A[m][k], B[k][n], acc)
            got_u = struct.unpack_from("<I", mem, d_addr + 4 * (m * 16 + n))[0]
            exp_u = f32_to_u32(acc)
            assert got_u == exp_u, (
                f"MFMA D[{m},{n}] mismatch: got {u32_to_f32(got_u)} (0x{got_u:08x}) != exp {acc} (0x{exp_u:08x})"
            )
            max_err = max(max_err, abs(u32_to_f32(got_u) - acc))

    d = img.descriptor
    print(
        f"  [PASS] 16x16x16 CDNA3 MFMA GEMM (`v_mfma_f32_16x16x16_f16` + AGPRs, 256/256 bit-exact, max_err={max_err}): "
        f"{len(elf)}B HSACO, {len(img.text_words)} words, {steps} steps, "
        f"accum_offset={d.accum_offset}, gran_vgpr={d.granulated_workitem_vgpr_count}"
    )


def test_negative_missing_waitcnt(exe: str):
    hdr, elf = emit_kernel(exe, "unsafe_vec_add")
    # 1. Verified compile-time rejection by `verify_cdna3_scoreboards` (plus >64 KiB LDS rejection)
    assert hdr[0] == "CAUGHT_VMCNT", f"Expected compile-time CAUGHT_VMCNT, got {hdr}"
    hazard_pc, hazard_reg = int(hdr[1]), int(hdr[2])

    # 2. Verified binary-level runtime trap in the 64-lane wavefront hazard emulator
    img = parse_hsaco_elf64(elf)
    mem = bytearray(8192)
    ka_addr, a_addr, b_addr, c_addr = 0x100, 0x400, 0x800, 0xC00
    struct.pack_into("<QQQ", mem, ka_addr, a_addr, b_addr, c_addr)

    emu = Cdna3WavefrontEmulator(img, mem, ka_addr)
    caught_emu = False
    err_msg = ""
    try:
        emu.run()
    except ScoreboardHazardError as exc:
        caught_emu = True
        err_msg = str(exc)

    assert caught_emu and "VMCNT hazard" in err_msg, (
        f"Expected VMCNT hazard trap in wavefront emulator, got caught={caught_emu} msg={err_msg!r}"
    )
    print(
        f"  [PASS] Negative Hazard Test (missing `s_waitcnt vmcnt(0)`): "
        f"caught at compile-time (`verify_cdna3_scoreboards` pc={hazard_pc}, v{hazard_reg}) "
        f"AND at binary runtime (`{err_msg}`)"
    )


def main() -> int:
    print("=== AMD Instinct MI300X (`gfx942` CDNA3) Bare-Metal HSACO Test Suite ===")
    with tempfile.TemporaryDirectory(prefix="g2_gfx942_") as tmpdir:
        exe = build_emitter(tmpdir)
        test_negative_missing_waitcnt(exe)
        test_vector_add(exe)
        test_fma(exe)
        test_lds_reduce(exe)
        test_mfma_gemm16(exe)
    print("=== ALL 5/5 BARE-METAL AMD GFX942 HSACO TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
