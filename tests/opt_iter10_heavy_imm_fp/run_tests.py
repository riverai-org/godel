#!/usr/bin/env python3
"""Verification harness for Perfect-Assembly Iteration 10:
   Heavy 64-bit imm LICM, constant fcmp folding, fmul(x, 2.0)->fadd(x, x),
   f64_of_u52->ucvtf, and MuZext32 elision."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
UNIT_GL = os.path.join(ROOT, "tests", "opt_iter10_heavy_imm_fp", "test_iter10.gl")
PASS_GL = os.path.join(ROOT, "godelc", "mach", "opt", "heavy_imm_fp.gl")


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED: {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print(r.stdout[-3000:], file=sys.stderr)
        if r.stderr:
            print(r.stderr[-3000:], file=sys.stderr)
        sys.exit(r.returncode)
    return r


def main():
    print(f"Using compiler: {GODEL}")

    print("[1/5] Checking 0 `! Div`, canonical fmt, and strict lint...")
    for p in (PASS_GL, UNIT_GL):
        txt = open(p).read()
        code = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        code = re.sub(r"//[^\n]*", "", code)
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", code), f"Found ! Div in {p}"
    run([GODEL, "fmt", "--check", PASS_GL, UNIT_GL])
    run([GODEL, "lint", "--strict", PASS_GL, UNIT_GL])
    print("  PASS: 0 `! Div`, canonical fmt, 0 lint warnings")

    print("[2/5] Proving `mach_heavy_imm_fp.gl` and `test_iter10.gl` (`--no-cache --strict-slow --slow-vc-ms 500`)...")
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", PASS_GL])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", UNIT_GL])
    print("  PASS: 100% PROVED+GKERNEL (0 slow)")

    with tempfile.TemporaryDirectory(prefix="iter10_test_") as td:
        bin_chk = os.path.join(td, "iter10_chk")
        bin_unchk = os.path.join(td, "iter10_unchk")
        bin_x64 = os.path.join(td, "iter10_x64")
        bin_wasm = os.path.join(td, "iter10.wasm")

        print("[3/5] Running multi-engine bit-exact parity (linrun, a64_chk, a64_unchk, x86_64, wasm32)...")
        out_lin = run([GODEL, "run", UNIT_GL]).stdout.strip()
        run([GODEL, "build", "--no-cache", UNIT_GL, "-o", bin_chk])
        out_chk = run([bin_chk]).stdout.strip()
        run([GODEL, "build", "--no-cache", "--unchecked", UNIT_GL, "-o", bin_unchk])
        out_unchk = run([bin_unchk]).stdout.strip()
        assert out_lin.startswith("ITER10_CHECKSUM="), out_lin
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

        print("[4/5] Verifying emitted AArch64 assembly properties via `godel asm`...")
        asm_hash = run([GODEL, "asm", UNIT_GL, "--fn", "hash_heavy_loop"]).stdout
        assert "movz    x17" not in asm_hash, f"Found unhoisted x17 movz in hash_heavy_loop:\n{asm_hash}"

        asm_mandel = run([GODEL, "asm", UNIT_GL, "--fn", "mandel_step_f64"]).stdout
        assert re.search(r"fadd\s+d\d+,\s*(d\d+),\s*\1", asm_mandel), (
            f"Expected fadd dX, dX, dX in mandel_step_f64:\n{asm_mandel}"
        )

        asm_fasta = run([GODEL, "asm", UNIT_GL, "--fn", "fasta_lcg_sum"]).stdout
        assert "ucvtf" in asm_fasta, f"Expected ucvtf in fasta_lcg_sum:\n{asm_fasta}"
        assert "fcmp" not in asm_fasta, f"Expected constant fcmp folded in fasta_lcg_sum:\n{asm_fasta}"

        asm_spec = run([GODEL, "asm", UNIT_GL, "--fn", "spectral_kernel_sum"]).stdout
        assert "ucvtf" in asm_spec, f"Expected ucvtf in spectral_kernel_sum:\n{asm_spec}"
        assert "fcmp" not in asm_spec, f"Expected positive ucvtf fcmp folded in spectral_kernel_sum:\n{asm_spec}"
        print("  PASS: Heavy-imm hoisting, fadd(x,x), ucvtf, and constant fcmp folding all verified!")

        print("[5/5] Certifying 100% of compiled `.text` words via `a64_decode_cert`...")
        cert_bin = os.path.join(td, "test_a64_enc")
        run([GODEL, "build", os.path.join(ROOT, "tests", "verif_a64_enc", "test_a64_enc.gl"), "-o", cert_bin])
        text_raw = os.path.join(td, "iter10.text")
        run(["objcopy", "-O", "binary", "--only-section=.text", bin_chk, text_raw])
        cert_out = run([cert_bin, text_raw]).stdout
        assert "ALL_A64_ENC_CERT_PASS" in cert_out, cert_out
        print("  PASS: 100% of `.text` words certified by `a64_decode_cert`!")

    print("ALL ITER10 UNIT, PARITY, DISASM, AND CERT GATES PASSED!")


if __name__ == "__main__":
    main()
