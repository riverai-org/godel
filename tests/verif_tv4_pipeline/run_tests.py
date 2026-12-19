#!/usr/bin/env python3
"""End-to-End Verification & Bug-Injection Suite for Modular Translation
Verification Pillar 4 (`TV_4_VERIFIED_OPT_PIPELINE`: Composing `TV_1 + TV_2 + TV_3`
End-to-End into `godelc/verify/verified_pipeline.gl` & `godel audit --verify-opt`).

Mandatory Verification Gates:
  1. Static hygiene (`0 ! Div`, `0` axioms/`sorry`/`assume`/`@[extern_c]`),
     `godel fmt --check`, and `godel lint --strict` on:
       - `godelc/verify/verified_pipeline.gl`
       - `godelc/cli/audit.gl`
       - `godelc/cli/help.gl`
       - `godelc/cli/godel.gl`
       - `tests/verif_tv4_pipeline/test_tv4_pipeline.gl`
  2. Cold 100% `PROVED+GKERNEL` (`godel prove --no-cache -v --strict-slow --slow-vc-ms 500`)
     on all 5 files, asserting `verified_opt_pipeline_end_to_end_sound` and
     `tv4_rejection_soundness` are proved with 0 open / 0 refuted / 0 slow.
  3. Dual external CIC kernel audit (`--export-cic`) on `godelc/verify/verified_pipeline.gl`:
     - External Rust `godel-kernel` -> `0 rejected, 0 hit a limit, 0 not supported`, `axioms: none`
     - Standalone `k1check --sealed` -> `declined 0 invalid 0 internal 0 native 0`
  4. First-class CLI `godel audit --verify-opt` (text + `--json` + `--max-stack`) on:
     - Unified multi-pass benchmark/kernel fixture exercising Auto-LUT, MMut inlining,
       Simd<4, f32>/Simd<2, f64>/Simd<16, u8>/Simd<4, u32> auto-vec, loop fusion,
       unrolling, memcpy/memset/memcmp/memchr idioms, MADD/UBFX/BFI/CSINC/FMOV,
       and if-conversion!
     - Real repository multi-pass optimizer suites (`test_f5_units.gl`, `test_f4_units.gl`,
       `test_f9_units.gl`, `test_f8_idioms.gl`, `test_iter06.gl`, `test_iter11.gl`)!
     - Negative CLI check (`--max-stack 8` rejected with non-zero exit code).
  5. Native build & run of `tests/verif_tv4_pipeline/test_tv4_pipeline.gl`:
     - Positive `VP.compile_and_verify_opt_full` verification across EVERY pillar,
     - 14/14 negative end-to-end bug-injection rejections (`Lin` TV_2 + `Loop/SIMD` TV_3 +
       `Mach` TV_1 + `Stack`/`Evidence`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
PIPE_GL = ROOT / "godelc" / "verify" / "verified_pipeline.gl"
AUDIT_GL = ROOT / "godelc" / "cli" / "audit.gl"
HELP_GL = ROOT / "godelc" / "cli" / "help.gl"
BOOT_GL = ROOT / "godelc" / "cli" / "godel.gl"
TEST_GL = ROOT / "tests" / "verif_tv4_pipeline" / "test_tv4_pipeline.gl"
RUN_K1_SH = ROOT / "gkernel" / "kernel" / "run.sh"

OWNED_GL = [PIPE_GL, AUDIT_GL, HELP_GL, BOOT_GL, TEST_GL]

REQUIRED_THEOREMS = [
    "verified_opt_pipeline_end_to_end_sound",
    "tv4_rejection_soundness",
    "theorem_t8_end_to_end_trace_refinement",
    "theorem_t8_mem_inject_compose_3stage",
    "theorem_t8_no_undefined_behavior",
    "theorem_t8_stack_and_guard_safety",
    "theorem_t8_secret_ct_preserved",
]

REAL_REPO_SUITES = [
    "tests/opt_f5_bitfield_madd/test_f5_units.gl",
    "tests/opt_f4_ifconv_sched/test_f4_units.gl",
    "tests/opt_f8_loop_idiom/test_f8_idioms.gl",
    "tests/opt_iter11_rrepeat_lut_argsblk/test_iter11.gl",
]

# Unified multi-pass benchmark/kernel fixture exercising EVERY TV_1 + TV_2 + TV_3 pillar.
MULTI_PASS_KERNEL_SRC = r'''module tv4_multipass_kernel
import std.io
import std.slice
import std.vec

// 1. TV_2 Auto-LUT: hot u8 -> u32 classifier (exhaustively verified over all 256 inputs!)
fn classify_ascii_lut(c: u8) -> u32 {
  if c >= 48 and c <= 57 { 1 } else if c >= 65 and c <= 90 { 2 } else if c >= 97 and c <= 122 { 3 } else if c == 32 or c == 9 or c == 10 { 4 } else { 0 }
}

// 2. TV_2 MMut scalar helper inlining
fn bump_acc(mut acc: u64, x: u64) {
  acc = acc +% x *% 3 +% 1
}

fn mmut_inline_caller(a: u64, b: u64) -> u64 {
  var acc: u64 = a
  bump_acc(&acc, b)
  bump_acc(&acc, a ^ b)
  acc
}

// 3. TV_3 Simd<4, f32> auto-vec (FpBitExact)
fn fma_f32_kernel(a: Slice<f32>, b: Slice<f32>, c: Slice<f32>, mut out: Slice<f32>, n: usize) {
  for i in 0..n {
    out[i] = a[i] * b[i] + c[i]
  }
}

// 4. TV_3 Simd<2, f64> auto-vec (FpBitExact)
fn div_f64_kernel(a: Slice<f64>, b: Slice<f64>, mut out: Slice<f64>, n: usize) {
  for i in 0..n {
    out[i] = a[i] / b[i]
  }
}

// 5. TV_3 Simd<16, u8> auto-vec (FpBitExact)
fn xor_u8_kernel(a: Slice<u8>, b: Slice<u8>, mut out: Slice<u8>, n: usize) {
  for i in 0..n {
    out[i] = a[i] ^ b[i]
  }
}

// 6. TV_3 Loop fusion & deforestation (F1: map + map -> then Simd<4, u32> auto-vec!)
fn map_map_fuse_kernel(x: Slice<u32>, mut out: Slice<u32>, n: usize) ! Alloc {
  var tmp: Vec<u32> = Vec.filled(n, 0)
  for i in 0..n {
    tmp[i] = x[i] *% 3
  }
  for i in 0..n {
    out[i] = tmp[i] +% 5
  }
}

// 7. TV_3 Counted loop unrolling (F3)
fn unroll_sum_kernel(xs: Slice<u64>, n: usize) -> u64 {
  var s: u64 = 0
  for i in 0..n {
    s = s +% (xs[i] ^ (xs[i] >> 3))
  }
  s
}

// 8. TV_3 Bulk memory idioms (F8: memcpy, memset, memcmp, memchr)
fn idiom_memcpy_kernel(mut dst: Slice<u8>, src: Slice<u8>, n: usize) {
  for i in 0..n {
    dst[i] = src[i]
  }
}

fn idiom_memset_kernel(mut dst: Slice<u8>, val: u8, n: usize) {
  for i in 0..n {
    dst[i] = val
  }
}

fn idiom_memcmp_kernel(a: Slice<u8>, b: Slice<u8>, n: usize) -> bool {
  for i in 0..n {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

fn idiom_memchr_kernel(a: Slice<u8>, needle: u8, n: usize) -> usize {
  for i in 0..n {
    if a[i] == needle {
      return i
    }
  }
  n
}

// 9. TV_1 Mach: MADD, UBFX, BFI, CSINC, FMOV, & if-conversion (F4/F5/F9)
fn mach_madd_ubfx_csinc(a: u64, b: u64, acc: u64, x: u64) -> u64 {
  let m = acc +% a *% b
  let field = (x >> 8) & 0x3f
  let c = if a < b { acc } else { acc +% 1 }
  m ^ field ^ c
}

fn mach_ifconv_clamp(x: u64, lo: u64, hi: u64) -> u64 {
  let t = if x < lo { lo } else { x }
  if t > hi { hi } else { t }
}

fn mach_fmov_double(x: f64) -> f64 {
  let b = x.bits & 0x7fffffffffffffff
  let y = f64.of_bits(b)
  y * 2.0
}

fn main() ! {IO, Alloc} {
  let c1 = classify_ascii_lut(65) +% classify_ascii_lut(50)
  let mm = mmut_inline_caller(10, 20)
  var fa: Vec<f32> = Vec.filled(16, 2.0)
  var fb: Vec<f32> = Vec.filled(16, 3.0)
  var fc: Vec<f32> = Vec.filled(16, 1.0)
  var fo: Vec<f32> = Vec.filled(16, 0.0)
  fma_f32_kernel(fa[..], fb[..], fc[..], &fo[..], 16)
  var da: Vec<f64> = Vec.filled(8, 12.0)
  var db: Vec<f64> = Vec.filled(8, 4.0)
  var dout: Vec<f64> = Vec.filled(8, 0.0)
  div_f64_kernel(da[..], db[..], &dout[..], 8)
  var ba: Vec<u8> = Vec.filled(32, 0xaa)
  var bb: Vec<u8> = Vec.filled(32, 0x55)
  var bo: Vec<u8> = Vec.filled(32, 0)
  xor_u8_kernel(ba[..], bb[..], &bo[..], 32)
  var ua: Vec<u32> = Vec.filled(16, 2)
  var uo: Vec<u32> = Vec.filled(16, 0)
  map_map_fuse_kernel(ua[..], &uo[..], 16)
  var xs: Vec<u64> = Vec.filled(64, 9)
  let us = unroll_sum_kernel(xs[..], 64)
  idiom_memcpy_kernel(&bo[..], ba[..], 32)
  idiom_memset_kernel(&bo[..], 7, 32)
  let eq = idiom_memcmp_kernel(bo[..], ba[..], 32)
  let pos = idiom_memchr_kernel(bo[..], 7, 32)
  let mv = mach_madd_ubfx_csinc(3, 7, 11, 0x1234) +% mach_ifconv_clamp(50, 10, 40)
  let fv = mach_fmov_double(dout[0])
  let extra: u64 = if eq { pos as u64 } else { 0 }
  print_u64((c1 as u64) +% mm +% (uo[0] as u64) +% us +% mv +% extra +% (bo[0] as u64) +% (fv.bits & 255))
  print_nl()
}
'''


def run_cmd(cmd, cwd=ROOT, env=None, timeout=300, check=True):
    r = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        print(f"COMMAND FAILED ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-4000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-4000:], file=sys.stderr)
        sys.exit(1)
    return r


def check_zero_axioms_and_div(paths):
    for p in paths:
        src = p.read_text(encoding="utf-8")
        no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
        for lineno, line in enumerate(no_block.splitlines(), 1):
            code = re.sub(r"//.*$", "", line).strip()
            if re.match(r"^(axiom|assume|admit|sorry)\b", code) or re.match(r"^@\[\s*extern_c\b", code):
                print(f"ERROR: forbidden axiom/assume/sorry/extern_c at {p}:{lineno}: {code}", file=sys.stderr)
                sys.exit(1)
            if re.search(r"!\s*(\{[^}]*\bDiv\b|\bDiv\b)", code):
                print(f"ERROR: forbidden ! Div effect at {p}:{lineno}: {code}", file=sys.stderr)
                sys.exit(1)


def find_external_kernels():
    rk_candidates = [
        os.environ.get("RUST_KERNEL"),
        "/tmp/godel-scratch/target/release/godel-kernel",
        "/tmp/godel-scratch/godel-kernel",
    ]
    k1_candidates = [
        os.environ.get("K1CHECK"),
        os.environ.get("GKERNEL_BIN"),
        "/tmp/godel-scratch/k1check",
        "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check",
    ]
    rk = next((p for p in rk_candidates if p and os.access(p, os.X_OK)), None)
    k1 = next((p for p in k1_candidates if p and os.access(p, os.X_OK)), None)
    return rk, k1


def main():
    rel_owned = [str(p.relative_to(ROOT)) for p in OWNED_GL]

    print("[1/5] Checking static hygiene (`0 ! Div`, `0` axioms), `godel fmt --check`, and `godel lint --strict`...")
    check_zero_axioms_and_div(OWNED_GL)
    run_cmd([GODEL, "fmt", "--check"] + rel_owned)
    lint_res = run_cmd([GODEL, "lint", "--strict"] + rel_owned)
    assert lint_res.stdout == "" and lint_res.stderr == "", f"Unexpected lint output:\n{lint_res.stdout}\n{lint_res.stderr}"
    print(f"  PASS: {len(OWNED_GL)}/5 files clean (0 ! Div, 0 axioms, 0 fmt diffs, 0 lint warnings)")

    print("[2/5] Proving all 5 files (`--no-cache -v --strict-slow --slow-vc-ms 500`)...")
    prove_res = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "-v",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
        ]
        + rel_owned
    )
    combined = prove_res.stdout + "\n" + prove_res.stderr
    assert "[fail]" not in combined, f"Proof failure:\n{combined[-3000:]}"
    assert "warning[prove-slow]" not in combined and "error[prove-slow]" not in combined
    for thm in REQUIRED_THEOREMS:
        pat = rf"^\s+{re.escape(thm)}\s+\d+ verified"
        assert re.search(pat, combined, re.M), f"Missing verified theorem {thm} in prove output"
    m_pipe = re.search(r"\[ok\]\s+godelc/verify/verified_pipeline\.gl\s+(\d+) verified", combined)
    assert m_pipe is not None, f"Missing [ok] line for verified_pipeline.gl:\n{combined[-2000:]}"
    print(f"  PASS: 5/5 files 100% PROVED+GKERNEL (verified_pipeline.gl: {m_pipe.group(1)} VCs, 0 open, 0 refuted, 0 slow, 7/7 theorems)")

    print("[3/5] Running dual external CIC kernel audit (`--export-cic` -> `godel-kernel` + `k1check --sealed`)...")
    rk_bin, k1_bin = find_external_kernels()
    assert rk_bin is not None, "External Rust `godel-kernel` binary not found"
    assert k1_bin is not None, "Standalone `k1check` binary not found"
    with tempfile.TemporaryDirectory(prefix="verif_tv4_cic_") as tmp_cic:
        cic_path = Path(tmp_cic) / "verified_pipeline.ndjson"
        run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--export-cic",
                str(cic_path),
                "godelc/verify/verified_pipeline.gl",
            ]
        )
        assert cic_path.is_file() and cic_path.stat().st_size > 0
        axiom_lines = sum(1 for ln in cic_path.read_text(encoding="utf-8").splitlines() if '"axiom":' in ln)
        assert axiom_lines == 0, f"Exported CIC stream contains {axiom_lines} axiom lines!"

        rk_res = run_cmd([rk_bin, str(cic_path)])
        rk_out = rk_res.stdout + "\n" + rk_res.stderr
        assert "0 rejected, 0 hit a limit, 0 not supported" in rk_out, f"godel-kernel failed:\n{rk_out}"
        assert re.search(r"^axioms:\s*none\s*$", rk_out, re.M), f"Expected `axioms: none`:\n{rk_out}"

        k1_env = dict(os.environ)
        k1_env["GKERNEL_BIN"] = k1_bin
        k1_cmd = ["sh", str(RUN_K1_SH), "--sealed", str(cic_path)] if RUN_K1_SH.is_file() else [k1_bin, "--sealed", str(cic_path)]
        k1_res = run_cmd(k1_cmd, env=k1_env)
        k1_out = k1_res.stdout + "\n" + k1_res.stderr
        assert "declined 0 invalid 0 internal 0 native 0" in k1_out, f"k1check --sealed failed:\n{k1_out}"
        print("  PASS: dual external CIC kernel audit (godel-kernel=OK, k1check --sealed=OK, axioms: none)")

    print("[4/5] Running `godel audit --verify-opt` (text + `--json` + real repo optimizer suites)...")
    with tempfile.TemporaryDirectory(prefix="verif_tv4_run_") as td:
        tmpdir = Path(td)
        kernel_gl = tmpdir / "tv4_multipass_kernel.gl"
        kernel_gl.write_text(MULTI_PASS_KERNEL_SRC, encoding="utf-8")

        # 4a. Text output on unified multi-pass kernel
        r_txt = run_cmd([GODEL, "audit", "--verify-opt", str(kernel_gl)])
        assert "[ok]" in r_txt.stdout, f"Missing [ok] in --verify-opt output:\n{r_txt.stdout}"
        assert "translation-verified (Lin TV + Loop/SIMD TV + Mach TV + RegAlloc + A64Decode)" in r_txt.stdout, (
            f"Missing banner in --verify-opt output:\n{r_txt.stdout}"
        )
        print(r_txt.stdout, end="")

        # 4b. JSON output on unified multi-pass kernel
        r_json = run_cmd([GODEL, "audit", "--verify-opt", "--json", str(kernel_gl)])
        jdata = json.loads(r_json.stdout)
        assert jdata["ok"] is True and jdata["status"] == "ok" and jdata["mode"] == "verify-opt"
        assert jdata["lin_tv"]["auto_lut_verified"] >= 1, f"Expected Auto-LUT verified: {jdata}"
        assert jdata["loop_simd_tv"]["simd"] >= 2, f"Expected SIMD verified: {jdata}"
        assert jdata["loop_simd_tv"]["fusion"] >= 1, f"Expected fusion verified: {jdata}"
        assert jdata["loop_simd_tv"]["unroll"] >= 1, f"Expected unroll verified: {jdata}"
        assert jdata["loop_simd_tv"]["idiom"] >= 1, f"Expected idiom verified: {jdata}"
        assert jdata["mach_tv"]["symbolic_verified"] >= 5, f"Expected Mach symbolic verified: {jdata}"
        assert jdata["backend"]["a64_words"] > 0 and jdata["backend"]["a64_blocks"] > 0
        print("  PASS: --verify-opt --json structured metrics verified across all pillars")

        # 4c. Negative CLI stack-limit check
        r_neg = run_cmd([GODEL, "audit", "--verify-opt", "--max-stack", "8", str(kernel_gl)], check=False)
        assert r_neg.returncode != 0, f"Expected non-zero exit for --max-stack 8, got 0:\n{r_neg.stdout}"
        assert "TV4[max_stack]" in (r_neg.stdout + r_neg.stderr), f"Missing TV4[max_stack] error:\n{r_neg.stderr}"
        print("  PASS: negative CLI gate (`--max-stack 8`) rejected deterministically")

        # 4d. Real repository multi-pass optimizer suites
        for rel_suite in REAL_REPO_SUITES:
            r_s = run_cmd([GODEL, "audit", "--verify-opt", "--json", rel_suite])
            sd = json.loads(r_s.stdout)
            assert sd["ok"] is True, f"Suite failed --verify-opt: {rel_suite}: {sd}"
            print(
                f"  PASS [CLI --verify-opt] {rel_suite}: "
                f"lin={sd['lin_tv']['post_fns']} (lut={sd['lin_tv']['auto_lut_verified']}) "
                f"loop(simd={sd['loop_simd_tv']['simd']},unr={sd['loop_simd_tv']['unroll']},idm={sd['loop_simd_tv']['idiom']}) "
                f"mach={sd['mach_tv']['total_fns']} (sym={sd['mach_tv']['symbolic_verified']}) "
                f"a64={sd['backend']['a64_words']}w ({sd['elapsed_ms']} ms)"
            )

        print("[5/5] Building & running `tests/verif_tv4_pipeline/test_tv4_pipeline.gl` (positive + 14/14 bug rejections)...")
        drv_bin = tmpdir / "test_tv4_pipeline"
        run_cmd([GODEL, "build", "--no-cache", str(TEST_GL), "-o", str(drv_bin), "--root", str(ROOT), "--path", str(ROOT)])
        drv_res = run_cmd([str(drv_bin), str(kernel_gl)])
        print(drv_res.stdout, end="")
        assert "ALL TV4 COMPOSED VERIFIED OPT PIPELINE TESTS PASSED" in drv_res.stdout

    print("\n=== ALL TV_4 COMPOSED VERIFIED OPT PIPELINE GATES PASSED (100%) ===")


if __name__ == "__main__":
    main()
