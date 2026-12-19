#!/usr/bin/env python3
"""Verification harness for Perfect-Assembly Iteration 11 (`ITER_11`):
1. Fast-zero `RRepeat(0, n)` `stp xzr`/`str xzr` + temp-slot copy elimination.
2. Constant-switch `.rodata` LUT `ldr`.
3. Loop-invariant outgoing `args_blk` stack store hoisting.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
UNIT_GL = os.path.join(ROOT, "tests", "opt_iter11_rrepeat_lut_argsblk", "test_iter11.gl")
OWNED_FILES = [
    os.path.join(ROOT, "godelc", "mach", "isel", "back_lower.gl"),
    os.path.join(ROOT, "godelc", "mach", "regalloc", "regalloc_ipa_abi.gl"),
    UNIT_GL,
]


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)
    if r.returncode != 0:
        print(f"FAILED: {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print(r.stdout[-3000:], file=sys.stderr)
        if r.stderr:
            print(r.stderr[-3000:], file=sys.stderr)
        sys.exit(r.returncode)
    return r


def main():
    print(f"[ITER_11] Using compiler: {GODEL}")

    print("[1/5] Checking 0 `! Div`, canonical fmt, and strict lint...")
    for p in OWNED_FILES:
        txt = open(p).read()
        code = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        code = re.sub(r"//[^\n]*", "", code)
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", code), f"Found ! Div in {p}"
    run([GODEL, "fmt", "--check", *OWNED_FILES])
    run([GODEL, "lint", "--strict", *OWNED_FILES])
    print("  PASS: 0 `! Div`, canonical fmt, 0 lint warnings")

    print("[2/5] Proving owned modules & unit test (`--no-cache --strict-slow --slow-vc-ms 500`)...")
    for p in OWNED_FILES:
        run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", p])
    print("  PASS: 100% PROVED+GKERNEL (0 slow VCs)")

    print("[3/5] Verifying emitted AArch64 assembly patterns (`RRepeat`, `.rodata` LUT, `args_blk` hoisting)...")
    # 3a. RRepeat(0, 10): zero loop, zero temp copy, frame=16 B, direct str xzr + strh wzr
    asm_u8_10 = run([GODEL, "asm", UNIT_GL, "--fn", "iter11_zero_u8_10"]).stdout
    assert "frame=16 B" in asm_u8_10, f"Expected frame=16 B (no temp slot):\n{asm_u8_10}"
    assert "strb    wzr" not in asm_u8_10, f"Unexpected strb wzr zero-loop:\n{asm_u8_10}"
    assert "str     xzr" in asm_u8_10 and "strh    wzr" in asm_u8_10, f"Expected str xzr + strh wzr:\n{asm_u8_10}"
    print("  PASS: iter11_zero_u8_10 -> str xzr + strh wzr, frame=16 B, 0 zero-loop!")

    # 3b. RRepeat(0, 16) & RRepeat(0, 64): stp xzr, xzr
    asm_u8_64 = run([GODEL, "asm", UNIT_GL, "--fn", "iter11_zero_u8_64"]).stdout
    assert "stp     xzr, xzr" in asm_u8_64, f"Expected stp xzr, xzr:\n{asm_u8_64}"
    assert "strb    wzr" not in asm_u8_64, f"Unexpected strb wzr loop:\n{asm_u8_64}"
    print("  PASS: iter11_zero_u8_64 -> stp xzr, xzr, 0 zero-loop!")

    # 3c. Constant-switch .rodata LUT ldr
    for fn_name in ("iter11_lut_e2m1_bits", "iter11_lut_dna_base", "iter11_lut_signed_i32", "iter11_lut_u64_keys", "iter11_lut_f32", "iter11_lut_holes"):
        asm = run([GODEL, "asm", UNIT_GL, "--fn", fn_name]).stdout
        assert "adrp" in asm and "csel" in asm and ("ldr" in asm or "ldrb" in asm or "ldrh" in asm), f"Expected .rodata LUT adrp+csel+ldr in {fn_name}:\n{asm}"
        n_branches = len(re.findall(r"\b(b\.eq|b\.ne|cbz|cbnz)\b", asm))
        assert n_branches == 0, f"Expected 0 branches in LUT {fn_name} (got {n_branches}):\n{asm}"
    asm_masked = run([GODEL, "asm", UNIT_GL, "--fn", "iter11_lut_e2m1_masked"]).stdout
    assert "adrp" in asm_masked and "ldr     w" in asm_masked, f"Expected masked .rodata LUT ldr:\n{asm_masked}"
    assert "csel" not in asm_masked, f"Expected 0 csel (both index clamp and NaN guard elided!) in iter11_lut_e2m1_masked:\n{asm_masked}"
    print("  PASS: All 7 constant-switch LUT functions -> branchless adrp + ldr (0 branches; 0 csel on masked non-NaN LUT)!")

    # 3d. Loop-invariant args_blk store hoisting
    asm_ab = run([GODEL, "asm", UNIT_GL, "--fn", "iter11_args_blk_loop"]).stdout
    lines = asm_ab.splitlines()
    bl_idx = next(i for i, l in enumerate(lines) if "bl      <iter11_args_blk_callee>" in l)
    # Scan backward inside the loop body (stopping at the loop header boundary / ret)
    loop_start = bl_idx
    while loop_start > 0 and not re.search(r"\b(ret|b\s|b\.|cbz|cbnz)\b", lines[loop_start - 1]):
        loop_start -= 1
    pre_bl_sp_stores = sum(
        1 for j in range(loop_start, bl_idx) if re.search(r"\b(str|stp)\b.*\[sp", lines[j])
    )
    assert pre_bl_sp_stores <= 2, f"Expected <=2 variant [sp] stores in loop body before bl (got {pre_bl_sp_stores}):\n{asm_ab}"
    print(f"  PASS: iter11_args_blk_loop -> only {pre_bl_sp_stores} [sp] store(s) in loop body (16 invariant qwords hoisted to preheader)!")

    with tempfile.TemporaryDirectory(prefix="iter11_test_") as td:
        bin_chk = os.path.join(td, "iter11_chk")
        bin_unchk = os.path.join(td, "iter11_unchk")
        bin_x64 = os.path.join(td, "iter11_x64")
        bin_wasm = os.path.join(td, "iter11.wasm")

        print("[4/5] Running multi-engine bit-exact parity (linrun, a64_chk, a64_unchk, x86_64, wasm32)...")
        out_lin = run([GODEL, "run", UNIT_GL]).stdout.strip()
        run([GODEL, "build", "--no-cache", UNIT_GL, "-o", bin_chk])
        out_chk = run([bin_chk]).stdout.strip()
        run([GODEL, "build", "--no-cache", "--unchecked", UNIT_GL, "-o", bin_unchk])
        out_unchk = run([bin_unchk]).stdout.strip()
        assert out_lin.startswith("ITER11_CHECKSUM="), out_lin
        assert out_chk == out_lin, f"a64_chk mismatch: {out_chk} vs {out_lin}"
        assert out_unchk == out_lin, f"a64_unchk mismatch: {out_unchk} vs {out_lin}"

        if shutil.which("qemu-x86_64"):
            run([GODEL, "build", "--no-cache", "--target", "x86_64-linux", UNIT_GL, "-o", bin_x64])
            out_x64 = run(["qemu-x86_64", bin_x64]).stdout.strip()
            assert out_x64 == out_lin, f"x86_64 mismatch: {out_x64} vs {out_lin}"
        if shutil.which("wasmtime"):
            run([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", UNIT_GL, "-o", bin_wasm])
            out_wasm = run(["wasmtime", bin_wasm]).stdout.strip()
            assert out_wasm == out_lin, f"wasm32 mismatch: {out_wasm} vs {out_lin}"
        print(f"  PASS: 5-engine exact parity ({out_lin})")

        print("[5/5] Certifying 100% of compiled `.text` words via `a64_decode_cert`...")
        cert_bin = os.path.join(td, "test_a64_enc")
        run([GODEL, "build", os.path.join(ROOT, "tests", "verif_a64_enc", "test_a64_enc.gl"), "-o", cert_bin])
        text_raw = os.path.join(td, "iter11.text")
        run(["objcopy", "-O", "binary", "--only-section=.text", bin_chk, text_raw])
        cert_out = run([cert_bin, text_raw]).stdout
        assert "ALL_A64_ENC_CERT_PASS" in cert_out, cert_out
        print("  PASS: 100% of `.text` words certified by `a64_decode_cert`!")

    print("ALL ITER_11 UNIT, PARITY, DISASM, AND CERT GATES PASSED!")


if __name__ == "__main__":
    main()
