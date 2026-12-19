#!/usr/bin/env python3
"""End-to-End Verification & Differential Execution Suite for `LINIR_PR1`
(`TVec<Elem, Lanes>` + 18 `OpVec*` PrimOps + `TargetVecCaps` + Width-Legalizer
+ `linrun` / `lin_cert` / `loop_simd_tv_cert` / ARM64 NEON / Wasm SIMD128).

Verification Gates Enforced:
  1. Static hygiene (`0 ! Div`, `0` axioms / `sorry` / `assume`) + `reorganize_godelc_stages.py --check`.
  2. `godel fmt --check` + `godel lint --strict` on ALL touched `.gl` files + `test_linir_tvec.gl`.
  3. `godel prove --no-cache --strict-slow --slow-vc-ms 500` on ALL touched `.gl` files + `test_linir_tvec.gl`
     (`0` open, `0` slow, `0` sorry, `0` axioms).
  4. Native build & execution of `tests/linir_tvec/test_linir_tvec.gl`:
     - Pillar 1: `.lin` round-trip (`lintext` print -> parse -> `lin_cert`) across all 11 `VecElem`s
       and all 18 `OpVec*` ops at `16B`, `32B`, `64B` + negative `lin_cert` rejections + `TargetVecCaps`.
     - Pillar 2: 4-Engine Bit-Exact Differential Equivalence:
       * `linrun` unsplit (`64B`/`32B`),
       * `linrun` after `legalize_tvec_width(..., caps_a64_neon())` (`16B`),
       * Native compiled ARM64 NEON ELF64 binary execution,
       * Compiled Wasm SIMD128 `.wasm` execution under Node.js (`tests/targets/run_wasm.mjs`),
       including `OpVecReduceOrderedFp` bit-exact IEEE-754 rounding, `OpVecLoadMasked`/`OpVecStoreMasked`
       OOB tail safety, `VeBf16` RNE tie-to-even conversions, `OpVecDot` (`sdot`/`udot`/`bfdot`),
       and exact single-rounding `OpVecFma`.
     - Pillar 3: `loop_simd_tv_cert` certifying `TVec` + `OpVecReduceOrderedFp` under `FpBitExact`
       and rejecting unordered FP `OpVecReduce` under `FpBitExact`.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
WASM_RUNNER = os.path.join(ROOT, "tests", "targets", "run_wasm.mjs")

TOUCHED_GL = [
    "godelc/anf/anflower.gl",
    "godelc/elab/spec/etypes.gl",
    "godelc/lin/ir/linir.gl",
    "godelc/front/linfloat.gl",
    "godelc/lin/ir/lintext.gl",
    "godelc/lin/ir/linrun.gl",
    "godelc/lin/scalar/opt.gl",
    "godelc/lin/scalar/shard_codec.gl",
    "godelc/lin/mem/perceus_recycle_narrow.gl",
    "godelc/lin/vec/vec_legalize.gl",
    "godelc/mach/ir/mach.gl",
    "godelc/mach/isel/back_ctx.gl",
    "godelc/mach/isel/back_prim.gl",
    "godelc/mach/isel/back_lower.gl",
    "godelc/codegen/obj_cache.gl",
    "godelc/codegen/wasm32.gl",
    "godelc/verify/lin_cert.gl",
    "godelc/verify/lin_tv_cert.gl",
    "godelc/verify/loop_simd_tv_cert.gl",
]
TEST_GL = "tests/linir_tvec/test_linir_tvec.gl"


def run_cmd(cmd, label):
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = (time.monotonic() - t0) * 1000.0
    if r.returncode != 0:
        sys.stderr.write(f"FAIL [{label}] exit={r.returncode} ({dt:.0f} ms)\n")
        if r.stdout:
            sys.stderr.write("--- stdout ---\n" + r.stdout + "\n")
        if r.stderr:
            sys.stderr.write("--- stderr ---\n" + r.stderr + "\n")
        sys.exit(1)
    print(f"PASS [{label}] ({dt:.0f} ms)", flush=True)
    return r


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def audit_hygiene(files):
    forbidden = [
        (r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)", "! Div"),
        (r"^\s*axiom\s+", "axiom"),
        (r"\bsorry\b", "sorry"),
        (r"^\s*assume\b", "assume"),
    ]
    for rel in files:
        with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
            src = strip_comments(f.read())
        for pat, name in forbidden:
            m = re.search(pat, src, re.MULTILINE)
            if m is not None:
                sys.stderr.write(f"FAIL [hygiene] forbidden '{name}' in {rel}: {m.group(0)!r}\n")
                sys.exit(1)
    print(f"PASS [hygiene] 0 ! Div, 0 axioms/sorry/assume across {len(files)} files", flush=True)


def main():
    print(f"=== LINIR_PR1 TVec Verification & Differential Suite ({GODEL}) ===", flush=True)
    all_files = TOUCHED_GL + [TEST_GL]

    # 1. Stage layout & static hygiene
    run_cmd(["python3", "scripts/reorganize_godelc_stages.py", "--check"], "reorganize_godelc_stages --check")
    audit_hygiene(all_files)

    # 2. Canonical formatting & strict lint
    run_cmd([GODEL, "fmt", "--check"] + all_files, "fmt --check")
    r_lint = run_cmd([GODEL, "lint", "--strict"] + all_files, "lint --strict")
    assert r_lint.stdout == "" and r_lint.stderr == "", f"unexpected lint output:\n{r_lint.stdout}\n{r_lint.stderr}"

    # 3. 100% formal verification with strict slow-VC gate (< 500 ms)
    r_prove = run_cmd(
        [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500"] + all_files,
        f"prove --no-cache --strict-slow ({len(all_files)} files)",
    )
    assert "[fail]" not in r_prove.stderr
    assert "prove-slow" not in r_prove.stderr
    total_vcs = 0
    for rel in all_files:
        m = re.search(r"\[ok\]\s+" + re.escape(rel) + r"\s+(\d+)\s+verified", r_prove.stdout)
        assert m is not None, f"missing [ok] summary for {rel}:\n{r_prove.stdout}"
        total_vcs += int(m.group(1))
    print(f"  -> {total_vcs}/{total_vcs} VCs 100% PROVED+GKERNEL (0 open, 0 slow)", flush=True)

    # 4. Build & execute test_linir_tvec.gl + 4-engine differential verification
    with tempfile.TemporaryDirectory(prefix="godel-linir-tvec-") as td:
        bin_path = os.path.join(td, "test_linir_tvec")
        run_cmd(
            [GODEL, "build", "--no-cache", "--root", ROOT, "--path", ROOT, "-o", bin_path, TEST_GL],
            "build test_linir_tvec.gl",
        )
        r_run = run_cmd([bin_path, td], "run test_linir_tvec (Pillars 1, 2, 3)")
        for ln in r_run.stdout.splitlines():
            print("  " + ln, flush=True)
        assert "ALL_LINIR_TVEC_TESTS_PASSED" in r_run.stdout

        # Load golden output (already verified bit-identical between linrun unsplit 64B/32B and linrun legalized 16B)
        golden_path = os.path.join(td, "golden.txt")
        with open(golden_path, "r", encoding="utf-8") as f:
            golden = f.read()
        golden_lines = golden.strip().splitlines()
        assert len(golden_lines) >= 20, f"unexpected golden line count: {len(golden_lines)}\n{golden}"

        # Spot-check key bit-exact mathematical invariants in golden output:
        #   - bf16 tie-to-even: 0x3f808000 -> 0x3f80 (16256), 0x3f818000 -> 0x3f82 (16258),
        #     0x3f808001 -> 0x3f81 (16257), 0x3f807fff -> 0x3f80 (16256), 0xbf818000 -> 0xbf82 (49026)
        #   - exact single-rounding FMA: fma(1+2^-23, 1-2^-23, -1) = -2^-46 (0xa8800000)
        assert "16256" in golden_lines, f"missing bf16 tie-to-even 0x3f80 in golden:\n{golden}"
        assert "16258" in golden_lines, f"missing bf16 tie-to-odd->even 0x3f82 in golden:\n{golden}"
        assert "16257" in golden_lines, f"missing bf16 >half 0x3f81 in golden:\n{golden}"
        assert "49026" in golden_lines, f"missing bf16 neg tie 0xbf82 in golden:\n{golden}"
        assert "0xa8800000" in golden_lines or "a8800000" in golden.lower(), f"missing exact FMA -2^-46 (a8800000) in golden:\n{golden}"
        assert "b970000000000000" in golden.lower(), f"missing exact f64 FMA -2^-104 (b970000000000000) in golden:\n{golden}"
        assert "00000401" in golden.lower(), f"missing Boldo-Melquiond subnormal f32 FMA tie (00000401) in golden:\n{golden}"
        assert "7fc00000" in golden.lower(), f"missing canonical f32 qNaN (7fc00000) in golden:\n{golden}"
        assert "7ff8000000000000" in golden.lower(), f"missing canonical f64 qNaN (7ff8000000000000) in golden:\n{golden}"
        assert "255" in golden_lines and "-128" in golden_lines and "65535" in golden_lines and "32767" in golden_lines, f"missing saturating OpVecConvert clamps in golden:\n{golden}"
        assert "18446744073709551615" in golden_lines and "-9223372036854775808" in golden_lines, f"missing 64-bit saturating OpVecConvert clamps in golden:\n{golden}"
        print(f"PASS [golden invariants] bf16 RNE + exact f32/f64/subnormal FMA + sat convert + canonical qNaN ({len(golden_lines)} outputs)", flush=True)

        # Execute compiled native AArch64 NEON ELF64 binary and compare bit-for-bit
        elf_path = os.path.join(td, "diff_a64")
        os.chmod(elf_path, 0o755)
        r_a64 = run_cmd([elf_path], "exec native AArch64 NEON ELF64 (diff_a64)")
        if r_a64.stdout != golden:
            sys.stderr.write("FAIL [diff AArch64 NEON vs linrun]\n")
            sys.stderr.write("=== golden (linrun 64B/32B & 16B) ===\n" + golden + "\n")
            sys.stderr.write("=== native AArch64 NEON ===\n" + r_a64.stdout + "\n")
            sys.exit(1)
        print("PASS [diff] linrun (64B/32B) == linrun (16B) == native ARM64 NEON (100% bit-exact)", flush=True)

        # Execute compiled Wasm SIMD128 binary under Node.js and compare bit-for-bit
        wasm_path = os.path.join(td, "diff_wasm.wasm")
        with open(wasm_path, "rb") as f:
            wbytes = f.read()
        assert b"\xfd" in wbytes, "expected Wasm SIMD128 0xFD prefix opcodes in diff_wasm.wasm"
        assert shutil.which("node") and os.path.isfile(WASM_RUNNER), "node + run_wasm.mjs required for Wasm SIMD128 execution"
        r_wasm = run_cmd(["node", "--no-warnings", WASM_RUNNER, wasm_path], "exec Wasm SIMD128 (node)")
        if r_wasm.stdout != golden:
            sys.stderr.write("FAIL [diff Wasm SIMD128 vs linrun]\n")
            sys.stderr.write("=== golden (linrun 64B/32B & 16B) ===\n" + golden + "\n")
            sys.stderr.write("=== Wasm SIMD128 ===\n" + r_wasm.stdout + "\n")
            sys.exit(1)
        print("PASS [diff] linrun (64B/32B) == linrun (16B) == ARM64 NEON == Wasm SIMD128 (100% bit-exact!)", flush=True)

    print("=== ALL LINIR_PR1 TVEC GATES PASSED ===", flush=True)


if __name__ == "__main__":
    main()
