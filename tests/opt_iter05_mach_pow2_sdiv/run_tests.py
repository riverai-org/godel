#!/usr/bin/env python3
"""Verification & codegen harness for ITER_05 (Mach Cross-Block Pow2 Mul, Non-Negative Sdiv->LSR, 2D BCE, Range Fusion)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
UNIT_GL = os.path.join(ROOT, "tests", "opt_iter05_mach_pow2_sdiv", "test_iter05.gl")
PASS_GL = os.path.join(ROOT, "godelc", "mach", "opt", "pow2_sdiv_2dbce.gl")
MACH_OPT_GL = os.path.join(ROOT, "godelc", "mach", "opt", "opt.gl")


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
    run([GODEL, "fmt", "--check", PASS_GL, MACH_OPT_GL, UNIT_GL])
    run([GODEL, "lint", "--strict", PASS_GL, MACH_OPT_GL, UNIT_GL])
    print("  PASS: 0 `! Div`, canonical fmt, 0 lint warnings")

    print("[2/5] Proving `mach_pow2_sdiv_2dbce.gl` & `test_iter05.gl` (`--no-cache --strict-slow --slow-vc-ms 500`)...")
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", PASS_GL, UNIT_GL])
    print("  PASS: 100% PROVED (0 slow)")

    with tempfile.TemporaryDirectory(prefix="iter05_test_") as td:
        bin_chk = os.path.join(td, "iter05_chk")
        bin_unchk = os.path.join(td, "iter05_unchk")
        bin_x64 = os.path.join(td, "iter05_x64")
        bin_wasm = os.path.join(td, "iter05.wasm")

        print("[3/5] Running multi-engine bit-exact parity (linrun, a64_chk, a64_unchk, x86_64, wasm32)...")
        out_lin = run([GODEL, "run", UNIT_GL]).stdout.strip()
        run([GODEL, "build", UNIT_GL, "-o", bin_chk])
        out_chk = run([bin_chk]).stdout.strip()
        run([GODEL, "build", "--unchecked", UNIT_GL, "-o", bin_unchk])
        out_unchk = run([bin_unchk]).stdout.strip()
        assert out_lin.startswith("ITER05_CHECKSUM="), out_lin
        assert out_chk == out_lin, f"a64_chk mismatch: {out_chk} vs {out_lin}"
        assert out_unchk == out_lin, f"a64_unchk mismatch: {out_unchk} vs {out_lin}"

        if shutil.which("qemu-x86_64"):
            run([GODEL, "build", "--target", "x86_64-linux", UNIT_GL, "-o", bin_x64])
            out_x64 = run(["qemu-x86_64", bin_x64]).stdout.strip()
            assert out_x64 == out_lin, f"x86_64 mismatch: {out_x64} vs {out_lin}"
        if shutil.which("wasmtime"):
            run([GODEL, "build", "--target", "wasm32-wasi", UNIT_GL, "-o", bin_wasm])
            out_wasm = run(["wasmtime", bin_wasm]).stdout.strip()
            assert out_wasm == out_lin, f"wasm32 mismatch: {out_wasm} vs {out_lin}"
        print(f"  PASS: multi-engine exact parity ({out_lin})")

        print("[4/5] Verifying emitted AArch64 assembly patterns via `godel asm`...")
        asm_xblk = run([GODEL, "asm", UNIT_GL, "--fn", "xblk_dfa_scan_256"]).stdout
        assert re.search(r"lsl #8", asm_xblk), f"Expected `lsl #8` in xblk_dfa_scan_256:\n{asm_xblk}"
        assert not re.search(r"\bmul\b", asm_xblk), f"Unexpected `mul` in xblk_dfa_scan_256:\n{asm_xblk}"

        asm_spec = run([GODEL, "asm", UNIT_GL, "--fn", "spectral_eval_a_i64"]).stdout
        assert not re.search(r"\bsdiv\b", asm_spec), f"Unexpected `sdiv` in spectral_eval_a_i64:\n{asm_spec}"
        assert not re.search(r"^\s+[0-9a-f]+\s+[0-9a-f]+\s+asr\b", asm_spec, re.M), f"Unexpected `asr` in spectral_eval_a_i64:\n{asm_spec}"
        assert re.search(r"lsr\s+x\d+,\s*x\d+,\s*#1|lsr #1", asm_spec), f"Expected `lsr #1` in spectral_eval_a_i64:\n{asm_spec}"

        asm_nn64 = run([GODEL, "asm", UNIT_GL, "--fn", "nonneg_sdiv_srem_i64"]).stdout
        assert not re.search(r"\bsdiv\b", asm_nn64), f"Unexpected `sdiv` in nonneg_sdiv_srem_i64:\n{asm_nn64}"
        assert not re.search(r"^\s+[0-9a-f]+\s+[0-9a-f]+\s+asr\b", asm_nn64, re.M), f"Unexpected `asr` in nonneg_sdiv_srem_i64:\n{asm_nn64}"

        asm_dfa5 = run([GODEL, "asm", UNIT_GL, "--fn", "dfa_regex5_checked"]).stdout
        assert not re.search(r"\bumulh\b", asm_dfa5), f"Unexpected `umulh` in dfa_regex5_checked:\n{asm_dfa5}"
        assert re.search(r"lsl #2", asm_dfa5), f"Expected `add ..., lsl #2` in dfa_regex5_checked:\n{asm_dfa5}"

        asm_low = run([GODEL, "asm", UNIT_GL, "--fn", "range_to_lower_ascii"]).stdout
        assert re.search(r"cmp\s+w\d+,\s*#25", asm_low), f"Expected fused `cmp wN, #25` in range_to_lower_ascii:\n{asm_low}"

        asm_dig = run([GODEL, "asm", UNIT_GL, "--fn", "range_is_digit"]).stdout
        assert re.search(r"cmp\s+w\d+,\s*#9", asm_dig), f"Expected fused `cmp wN, #9` in range_is_digit:\n{asm_dig}"
        print("  PASS: All ITER_05 AArch64 assembly assertions verified!")

        print("[5/5] Certifying 100% of compiled `.text` words via `a64_decode_cert`...")
        cert_bin = os.path.join(td, "test_a64_enc")
        run([GODEL, "build", os.path.join(ROOT, "tests", "verif_a64_enc", "test_a64_enc.gl"), "-o", cert_bin])
        text_raw = os.path.join(td, "iter05.text")
        run(["objcopy", "-O", "binary", "--only-section=.text", bin_chk, text_raw])
        cert_out = run([cert_bin, text_raw]).stdout
        assert "ALL_A64_ENC_CERT_PASS" in cert_out, cert_out
        print("  PASS: 100% of `.text` words certified by `a64_decode_cert`!")

    print("ALL ITER_05 UNIT, PARITY, DISASM, AND CERT GATES PASSED!")


if __name__ == "__main__":
    main()
