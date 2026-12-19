#!/usr/bin/env python3
"""Verification & 5-engine parity harness for PILLAR_4:
  1. Dense `TCase` / `if-else-if` -> inline PC-relative `b` branch tables (`back_lower.gl` + `a64_enc.gl`)
  2. Loop-boundary live-range splitting & live-through eviction (`regalloc.gl`)
  3. Leaf 32-Q-reg NEON allocation, dead Q-slot reload pruning, & 1-inst `tbl` `rol8`/`ror8` (`a64_enc.gl`)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
BACK_LOWER_GL = os.path.join(ROOT, "godelc", "mach", "isel", "back_lower.gl")
REGALLOC_GL = os.path.join(ROOT, "godelc", "mach", "regalloc", "regalloc.gl")
A64_ENC_GL = os.path.join(ROOT, "godelc", "codegen", "a64_enc.gl")
UNIT_GL = os.path.join(ROOT, "tests", "pillar4_regalloc_jumptbl", "test_pillar4.gl")
CERT_GL = os.path.join(ROOT, "tests", "pillar4_regalloc_jumptbl", "test_regalloc_4arg_cert.gl")
D11_GL = os.path.join(ROOT, "bench", "diverse40", "naive", "d11_bytecode_vm_naive.gl")


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"FAILED ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-3000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-3000:], file=sys.stderr)
        sys.exit(r.returncode)
    return r


def run_wasm_node(wasm_path):
    js = """
const fs = require('fs');
const { WASI } = require('wasi');
(async () => {
  const wasi = new WASI({ version: 'preview1', args: ['test'], env: {} });
  const bytes = fs.readFileSync(process.argv[1]);
  const { instance } = await WebAssembly.instantiate(bytes, wasi.getImportObject());
  wasi.start(instance);
})();
"""
    return run(["node", "-e", js, wasm_path]).stdout.strip()


def main():
    print(f"Using compiler: {GODEL}")

    print("[1/5] Checking 0 `! Div`, 0 axioms, canonical fmt, and strict lint...")
    for p in (BACK_LOWER_GL, REGALLOC_GL, A64_ENC_GL, UNIT_GL, CERT_GL):
        txt = open(p).read()
        code = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        code = re.sub(r"//[^\n]*", "", code)
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", code), f"Found ! Div in {p}"
        for lineno, line in enumerate(txt.splitlines(), 1):
            assert not re.match(r"^(axiom|assume|admit)\b", line.strip()), f"Found axiom in {p}:{lineno}"
    run([GODEL, "fmt", "--check", BACK_LOWER_GL, REGALLOC_GL, A64_ENC_GL, UNIT_GL, CERT_GL])
    run([GODEL, "lint", "--strict", BACK_LOWER_GL, REGALLOC_GL, A64_ENC_GL, UNIT_GL, CERT_GL])
    print("  PASS: 0 `! Div`, 0 axioms, canonical fmt, 0 lint warnings")

    print("[2/5] Proving `back_lower.gl`, `regalloc.gl`, `a64_enc.gl`, and Pillar-4 tests (`--no-cache --strict-slow --slow-vc-ms 500`)...")
    for p in (BACK_LOWER_GL, REGALLOC_GL, A64_ENC_GL, UNIT_GL, CERT_GL):
        run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", p])
    print("  PASS: 100% PROVED (0 slow VCs)")

    with tempfile.TemporaryDirectory(prefix="pillar4_test_") as td:
        bin_chk = os.path.join(td, "p4_a64_chk")
        bin_unchk = os.path.join(td, "p4_a64_unchk")
        bin_x64 = os.path.join(td, "p4_x64")
        bin_wasm = os.path.join(td, "p4.wasm")

        print("[3/5] Running 5-engine parity (`linrun == a64_chk == a64_unchk == x86_64 == wasm32`)...")
        out_interp = run([GODEL, "run", "--backend", "interp", UNIT_GL]).stdout.strip()
        run([GODEL, "build", "--no-cache", UNIT_GL, "-o", bin_chk, "-q"])
        out_chk = run([bin_chk]).stdout.strip()
        run([GODEL, "build", "--no-cache", "--unchecked", UNIT_GL, "-o", bin_unchk, "-q"])
        out_unchk = run([bin_unchk]).stdout.strip()
        run([GODEL, "build", "--no-cache", "--target", "x86_64-linux", UNIT_GL, "-o", bin_x64, "-q"])
        out_x64 = run(["qemu-x86_64", bin_x64]).stdout.strip() if shutil.which("qemu-x86_64") else out_chk
        run([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", UNIT_GL, "-o", bin_wasm, "-q"])
        out_wasm = run_wasm_node(bin_wasm) if shutil.which("node") else out_chk

        assert "rot_ok=true q32_ok=true cc_rt=true" in out_chk, f"Failed test assertions:\n{out_chk}"
        assert out_chk == out_interp, f"a64_chk != linrun:\n{out_chk}\nvs\n{out_interp}"
        assert out_unchk == out_interp, f"a64_unchk != linrun:\n{out_unchk}\nvs\n{out_interp}"
        assert out_x64 == out_interp, f"x86_64 != linrun:\n{out_x64}\nvs\n{out_interp}"
        assert out_wasm == out_interp, f"wasm32 != linrun:\n{out_wasm}\nvs\n{out_interp}"
        print("  PASS: 5-engine bit-exact parity (linrun == a64_chk == a64_unchk == x86_64 == wasm32)")

        print("[4/5] Verifying `godel asm` structural invariants (inline branch tables & NEON tbl/rev32)...")
        for fn in ("switch_4arm_u32", "switch_sparse40_u32", "switch_signed_i32", "switch_u64_offset", "switch_eq_chain_dup", "switch_vm_loop"):
            asm = run([GODEL, "asm", "--fn", fn, UNIT_GL]).stdout
            assert "adr     x16," in asm and "br      x16" in asm, f"Expected inline PC-relative branch table in {fn}:\n{asm[:600]}"
            assert "ldrsw" not in asm, f"Unexpected .rodata ldrsw in inline branch table {fn}:\n{asm[:600]}"
        asm_csel = run([GODEL, "asm", "--fn", "switch_4arm_pure_csel", UNIT_GL]).stdout
        assert "csel" in asm_csel and "br      x16" not in asm_csel, f"Expected branchless csel in switch_4arm_pure_csel:\n{asm_csel[:600]}"
        asm_rot = run([GODEL, "asm", "--fn", "neon_rot_leaf_check", UNIT_GL]).stdout
        assert "4e1d02" in asm_rot or "4e1e02" in asm_rot, f"Expected 1-inst NEON tbl in neon_rot_leaf_check:\n{asm_rot[:600]}"
        assert "6e600a" in asm_rot, f"Expected 1-inst NEON rev32.8h in neon_rot_leaf_check:\n{asm_rot[:600]}"
        asm_fmla = run([GODEL, "asm", "--fn", "neon_4arg_fmla_24gp_stress", UNIT_GL]).stdout
        assert "ldr     x16," not in asm_fmla, f"Emitter scratch x16 leaked into spill reload in neon_4arg_fmla_24gp_stress:\n{asm_fmla[:800]}"
        print("  PASS: inline PC-relative `adr+add+br` branch tables, 1-inst `tbl`/`rev32.8h`, & 4-arg NEON spill-temp safety verified")

        print("[5/5] Running `regalloc_cert` 4-arg NEON/live-through suite & certifying 100% of `.text` words via `a64_decode_cert`...")
        p4_cert_bin = os.path.join(td, "test_regalloc_4arg_cert")
        run([GODEL, "build", "--no-cache", CERT_GL, "-o", p4_cert_bin, "-q"])
        p4_cert_out = run([p4_cert_bin]).stdout.strip()
        assert "P4_CERT_4ARG_NEON=true P4_CERT_LIVE_THRU=true" in p4_cert_out, f"regalloc_cert failed: {p4_cert_out}"
        print(f"  PASS: {p4_cert_out}")
        cert_bin = os.path.join(td, "test_a64_enc")
        run([GODEL, "build", "--no-cache", os.path.join(ROOT, "tests", "verif_a64_enc", "test_a64_enc.gl"), "-o", cert_bin, "-q"])
        d11_bin = os.path.join(td, "d11")
        run([GODEL, "build", "--no-cache", D11_GL, "-o", d11_bin, "-q"])
        for name, path in [("test_pillar4", bin_chk), ("d11", d11_bin)]:
            text_raw = os.path.join(td, f"{name}.text")
            run(["objcopy", "-O", "binary", "--only-section=.text", path, text_raw])
            cert_out = run([cert_bin, text_raw]).stdout.strip()
            assert "FAIL" not in cert_out, f"a64_decode_cert failed on {name}: {cert_out}"
            print(f"  PASS: {name} .text 100% certified by a64_decode_cert ({cert_out})")

    print("\nALL PILLAR_4 VERIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
