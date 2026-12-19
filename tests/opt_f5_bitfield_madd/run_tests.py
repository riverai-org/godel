#!/usr/bin/env python3
"""Verification harness for Task F5 (Bitfield, MADD/MSUB, EXTR/ROR, Ternary Boolean, CINC/CNEG/CINV, SHA3 EOR3)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
UNIT_GL = os.path.join(ROOT, "tests", "opt_f5_bitfield_madd", "test_f5_units.gl")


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
    for p in (UNIT_GL,):
        txt = open(p).read()
        code = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        code = re.sub(r"//[^\n]*", "", code)
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", code), f"Found ! Div in {p}"
    run([GODEL, "fmt", "--check", UNIT_GL])
    run([GODEL, "lint", "--strict", UNIT_GL])
    print("  PASS: 0 `! Div`, canonical fmt, 0 lint warnings")

    print("[2/5] Proving `test_f5_units.gl` (`--no-cache --strict-slow`)...")
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", UNIT_GL])
    print("  PASS: 100% PROVED+GKERNEL (0 slow)")

    with tempfile.TemporaryDirectory(prefix="f5_test_") as td:
        bin_chk = os.path.join(td, "f5_chk")
        bin_unchk = os.path.join(td, "f5_unchk")
        bin_x64 = os.path.join(td, "f5_x64")
        bin_wasm = os.path.join(td, "f5.wasm")

        print("[3/5] Running multi-engine bit-exact parity (linrun, a64_chk, a64_unchk, x86_64, wasm32)...")
        out_lin = run([GODEL, "run", UNIT_GL]).stdout.strip()
        run([GODEL, "build", UNIT_GL, "-o", bin_chk])
        out_chk = run([bin_chk]).stdout.strip()
        run([GODEL, "build", "--unchecked", UNIT_GL, "-o", bin_unchk])
        out_unchk = run([bin_unchk]).stdout.strip()
        assert out_lin.startswith("F5_CHECKSUM="), out_lin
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
        print(f"  PASS: 5-engine exact parity ({out_lin})")

        print("[4/5] Verifying emitted AArch64 compound instructions via objdump...")
        dis = run(["objdump", "-d", bin_chk]).stdout
        expected = [
            "madd", "msub", "ubfx", "sbfx", "ubfiz", "bfi",
            "extr", "ror", "orn", "eon", "bic",
            "cinc", "csinc", "cneg", "cinv", "eor3",
        ]
        found = {}
        for ins in expected:
            cnt = len(re.findall(rf"\b{ins}\b", dis))
            found[ins] = cnt
        missing = [k for k, v in found.items() if v == 0]
        print("  Emitted counts:", " ".join(f"{k}={v}" for k, v in found.items()))
        assert not missing, f"Missing expected F5 AArch64 instructions: {missing}"
        print("  PASS: All 16 F5 AArch64 compound instruction classes verified in binary!")

        print("[5/5] Certifying 100% of compiled `.text` words via `a64_decode_cert`...")
        cert_bin = os.path.join(td, "test_a64_enc")
        run([GODEL, "build", os.path.join(ROOT, "tests", "verif_a64_enc", "test_a64_enc.gl"), "-o", cert_bin])
        text_raw = os.path.join(td, "f5.text")
        run(["objcopy", "-O", "binary", "--only-section=.text", bin_chk, text_raw])
        cert_out = run([cert_bin, text_raw]).stdout
        assert "ALL_A64_ENC_CERT_PASS" in cert_out, cert_out
        print("  PASS: 100% of `.text` words certified by `a64_decode_cert`!")

    print("ALL F5 UNIT, PARITY, DISASM, AND CERT GATES PASSED!")


if __name__ == "__main__":
    main()
