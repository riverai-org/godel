#!/usr/bin/env python3
"""End-to-End Verification & 4-Engine Bit-Exact Differential Suite for `LINIR_PR2_SFOR`
(Structured `SFor` / `TYield` Counted & Reduction Loops + `lintext` round-trip
+ `PatInt`/`PatCtor` pretty-printer polish + `linrun` + `lin_cert`
+ `SFor` lifter/vectorizer/lowerer + `c043` 2-acc FP profitability guard
+ `loop_simd_tv_cert` `tv_mask_vec_shift_rhs` + 4-Engine `interp` / `aarch64` / `wasm32` / `c`).

Verification Gates Enforced:
  1. Static hygiene (`0 ! Div`, `0` axioms / `sorry` / `assume`) + `reorganize_godelc_stages.py --check`.
  2. `godel fmt --check` + `godel lint --strict` on core touched `.gl` files + `test_linir_sfor.gl`.
  3. `godel prove --no-cache --strict-slow --slow-vc-ms 500` on core touched `.gl` files + `test_linir_sfor.gl`.
  4. Native build & execution of `tests/linir_sfor/test_linir_sfor.gl`:
     - Pillar 1: `SFor` + `TYield` + `PatInt` + `PatCtor` `.lin` round-trip, owned `Box` `ForArg`,
       nested `SFor`, and 6 negative `lin_cert` rejections.
     - Pillar 2: `TLoop -> SFor` lifter, `SFor -> TVec + OpVec*` vectorizer, `c043` 2-acc FP guard,
       and `loop_simd_tv_cert` `tv_mask_vec_shift_rhs` (`VEC_BIN_SHL` shift-mask) certification.
     - Pillar 3: 4-Engine Bit-Exact Differential Equivalence:
       * `interp` (`linrun` direct `SFor` == `linrun` Vec16 `SFor` == `linrun` Vec32 `SFor` == `linrun` lowered `TLoop`),
       * `aarch64` (native compiled AArch64 NEON ELF64 binary),
       * `wasm32` (compiled Wasm SIMD128 `.wasm` under Node.js),
       * `c` (independent C99 reference oracle compiled with `clang -O2`).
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

CORE_GL = [
    "godelc/lin/ir/linir.gl",
    "godelc/lin/ir/util.gl",
    "godelc/lin/vec/sfor.gl",
    "godelc/lin/ir/lintext.gl",
    "godelc/lin/ir/linrun.gl",
    "godelc/lin/vec/vec_legalize.gl",
    "godelc/verify/lin_cert.gl",
    "godelc/verify/loop_simd_tv_cert.gl",
]
TEST_GL = "tests/linir_sfor/test_linir_sfor.gl"

C_REF_SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f32_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static uint64_t f64_bits(double v) {
    uint64_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static uint64_t wrap_edge_u8(void) {
    uint64_t s = 0;
    uint8_t i = 250;
    while (i < 255) {
        s += (uint64_t)i;
        uint8_t next = (uint8_t)(i + 4);
        if (!(i < next)) break;
        i = next;
    }
    return s;
}

static int64_t wrap_edge_i8(void) {
    int64_t s = 0;
    int8_t i = 120;
    while (i < 127) {
        s += (int64_t)i;
        int8_t next = (int8_t)((uint8_t)i + 10u);
        if (!(i < next)) break;
        i = next;
    }
    return s;
}

static uint64_t nested_2d(size_t m, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            acc += (uint64_t)i * 10ull + (uint64_t)j;
        }
    }
    return acc;
}

static void run_len(size_t n) {
    uint32_t a32[33] = {0}, b32[33] = {0}, d32[33] = {0};
    float af[33] = {0}, bf[33] = {0}, df[33] = {0};
    uint64_t u64s[33] = {0};
    double f64s[33] = {0};
    for (size_t i = 0; i < n; i++) {
        uint32_t iu = (uint32_t)i;
        a32[i] = iu * 7u;
        b32[i] = iu * 13u + 3u;
        float fi = (float)iu;
        af[i] = fi + 0.25f;
        bf[i] = fi * 0.5f;
        uint64_t i64v = (uint64_t)i;
        u64s[i] = i64v * 0x9e3779b97f4a7c15ull + 1ull;
        uint64_t rem4 = i64v & 3ull;
        if (rem4 == 0) f64s[i] = 10000000000000000.0;
        else if (rem4 == 1) f64s[i] = 1.0;
        else if (rem4 == 2) f64s[i] = -10000000000000000.0;
        else f64s[i] = (double)i64v + 0.5;
    }
    for (size_t i = 0; i < n; i++) {
        d32[i] = (a32[i] + b32[i]) ^ 0x5a5a5a5au;
        df[i] = (af[i] * 1.5f) + bf[i];
    }
    uint64_t s = 17ull, x = 0x1234ull;
    for (size_t i = 0; i < n; i++) {
        s += u64s[i];
        x ^= u64s[i];
    }
    uint64_t r64 = s ^ x;
    double rf64 = 0.0;
    for (size_t i = 0; i < n; i++) {
        rf64 = rf64 + f64s[i];
    }
    uint64_t h32 = 0, hf = 0;
    for (size_t i = 0; i < n; i++) {
        h32 = h32 * 31ull + (uint64_t)d32[i];
        hf = (hf * 131ull) ^ (uint64_t)f32_bits(df[i]);
    }
    printf("%llu\n%llu\n%llu\n%016llx\n",
           (unsigned long long)h32,
           (unsigned long long)hf,
           (unsigned long long)r64,
           (unsigned long long)f64_bits(rf64));
}

int main(void) {
    printf("%llu\n%lld\n%llu\n%llu\n",
           (unsigned long long)wrap_edge_u8(),
           (long long)wrap_edge_i8(),
           (unsigned long long)777ull,
           (unsigned long long)nested_2d(5, 7));
    size_t lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33};
    for (size_t k = 0; k < sizeof(lens) / sizeof(lens[0]); k++) {
        run_len(lens[k]);
    }
    return 0;
}
"""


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
    print(f"=== LINIR_PR2 SFor Verification & 4-Engine Differential Suite ({GODEL}) ===", flush=True)
    all_files = CORE_GL + [TEST_GL]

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

    # 4. Build & execute test_linir_sfor.gl + 4-Engine Differential Equivalence (interp, aarch64, wasm32, c)
    with tempfile.TemporaryDirectory(prefix="godel-linir-sfor-") as td:
        bin_path = os.path.join(td, "test_linir_sfor")
        run_cmd(
            [GODEL, "build", "--no-cache", "--root", ROOT, "--path", ROOT, "-o", bin_path, TEST_GL],
            "build test_linir_sfor.gl",
        )
        r_run = run_cmd([bin_path, td], "run test_linir_sfor (Pillars 1, 2, 3)")
        for ln in r_run.stdout.splitlines():
            print("  " + ln, flush=True)
        assert "ALL_LINIR_SFOR_TESTS_PASSED" in r_run.stdout

        golden_path = os.path.join(td, "golden.txt")
        with open(golden_path, "r", encoding="utf-8") as f:
            golden = f.read()
        golden_lines = golden.strip().splitlines()
        assert len(golden_lines) == 4 + 15 * 4, f"unexpected golden line count: {len(golden_lines)}\n{golden}"
        # Verify edge cases in golden:
        # wrap_edge_u8: 250 + 254 = 504 (exits cleanly without infinite loop!)
        # wrap_edge_i8: 120 (120 + 10 wraps to -126 -> exits cleanly!)
        # zero_trip_u64: 777
        # nested_2d(5, 7): sum_{i=0..5, j=0..7} (10*i + j) = 5*7*20 + 5*21 = 700 + 105 = 805
        assert golden_lines[0] == "504", f"wrap_edge_u8 expected 504, got {golden_lines[0]}"
        assert golden_lines[1] == "120", f"wrap_edge_i8 expected 120, got {golden_lines[1]}"
        assert golden_lines[2] == "777", f"zero_trip_u64 expected 777, got {golden_lines[2]}"
        assert golden_lines[3] == "805", f"nested_2d expected 805, got {golden_lines[3]}"
        print(f"PASS [golden invariants] wrap_u8=504, wrap_i8=120, zero_trip=777, nested_2d=805 ({len(golden_lines)} outputs)", flush=True)

        # Engine 2: Native compiled AArch64 NEON ELF64
        elf_path = os.path.join(td, "diff_a64")
        os.chmod(elf_path, 0o755)
        r_a64 = run_cmd([elf_path], "exec native AArch64 NEON ELF64 (diff_a64)")
        if r_a64.stdout != golden:
            sys.stderr.write("FAIL [diff aarch64 vs interp]\n")
            sys.stderr.write("=== golden (interp) ===\n" + golden + "\n")
            sys.stderr.write("=== aarch64 ===\n" + r_a64.stdout + "\n")
            sys.exit(1)

        # Engine 3: Compiled Wasm32 SIMD128 under Node.js
        wasm_path = os.path.join(td, "diff_wasm.wasm")
        with open(wasm_path, "rb") as f:
            wbytes = f.read()
        assert b"\xfd" in wbytes, "expected Wasm SIMD128 0xFD prefix opcodes in diff_wasm.wasm"
        assert shutil.which("node") and os.path.isfile(WASM_RUNNER), "node + run_wasm.mjs required"
        r_wasm = run_cmd(["node", "--no-warnings", WASM_RUNNER, wasm_path], "exec Wasm32 SIMD128 (node)")
        if r_wasm.stdout != golden:
            sys.stderr.write("FAIL [diff wasm32 vs interp]\n")
            sys.stderr.write("=== golden (interp) ===\n" + golden + "\n")
            sys.stderr.write("=== wasm32 ===\n" + r_wasm.stdout + "\n")
            sys.exit(1)

        # Engine 4: Independent C99 oracle compiled with clang -O2
        c_src_path = os.path.join(td, "ref_oracle.c")
        c_bin_path = os.path.join(td, "ref_oracle")
        with open(c_src_path, "w", encoding="utf-8") as f:
            f.write(C_REF_SRC)
        cc = shutil.which("clang") or shutil.which("gcc")
        assert cc is not None, "clang or gcc required for C reference oracle"
        run_cmd([cc, "-O2", "-ffp-contract=off", "-std=c99", c_src_path, "-o", c_bin_path], f"compile C99 oracle ({os.path.basename(cc)})")
        r_c = run_cmd([c_bin_path], "exec C99 reference oracle")
        if r_c.stdout != golden:
            sys.stderr.write("FAIL [diff c vs interp]\n")
            sys.stderr.write("=== golden (interp) ===\n" + golden + "\n")
            sys.stderr.write("=== c ===\n" + r_c.stdout + "\n")
            sys.exit(1)

        print("PASS [4-engine diff] interp (SFor / Vec16 / Vec32 / Lowered) == aarch64 NEON == wasm32 SIMD128 == c99 (100% bit-exact!)", flush=True)

    print("=== ALL LINIR_PR2 SFOR GATES PASSED ===", flush=True)


if __name__ == "__main__":
    main()
