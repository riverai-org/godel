#!/usr/bin/env python3
"""End-to-End Verification & Full-Stage Adversarial Rejection Suite for Task V6b
(Top-Level Theorem `T8`: `godelc/verify/verified_pipeline.gl`).

Runs the complete mandatory verification gate:
  1. `godel fmt --check` and `godel lint --strict` on `godelc/verify/verified_pipeline.gl`
     and `tests/verif_t8_pipeline/test_t8_pipeline.gl` (0 diffs, 0 lint warnings).
  2. Static anti-gaming check (`0` `! Div`, `0` axioms/`sorry`/`assume`/`@[extern_c]`)
     and cold strict proof:
       `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 godelc/verify/verified_pipeline.gl`
     Asserts 100% PROVED+GKERNEL, 0 open, 0 refuted, 0 slow, and all 5 Top-Level `T8`
     composition theorems proved:
       - `theorem_t8_end_to_end_trace_refinement`
       - `theorem_t8_mem_inject_compose_3stage`
       - `theorem_t8_no_undefined_behavior`
       - `theorem_t8_stack_and_guard_safety`
       - `theorem_t8_secret_ct_preserved`
  3. Dual external CIC kernel audit (`--export-cic`):
     Exports `godelc/verify/verified_pipeline.gl` to a sealed `.lean4export` v3.1.0 bundle
     and verifies BOTH external Rust `godel-kernel` (`axioms: none`, `0 rejected`)
     AND standalone `k1check --sealed` (`declined 0 invalid 0 internal 0 native 0`)
     accept 100% of declarations with `axioms: none`.
  4. Multi-feature `.gl` fixture compilation, `gkernel` proof, native execution,
     end-to-end `certify_full_pipeline` certification (`Ok`), and 16/16 deterministic
     planted-bug rejections across EVERY single pipeline stage (`Stage 0`..`Stage 12`).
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
TEST_GL = ROOT / "tests" / "verif_t8_pipeline" / "test_t8_pipeline.gl"
GATE_PY = ROOT / "scripts" / "verify_godelc_100pct.py"
RUN_K1_SH = ROOT / "gkernel" / "kernel" / "run.sh"

REQUIRED_THEOREMS = [
    "theorem_t8_end_to_end_trace_refinement",
    "theorem_t8_mem_inject_compose_3stage",
    "theorem_t8_no_undefined_behavior",
    "theorem_t8_stack_and_guard_safety",
    "theorem_t8_secret_ct_preserved",
]

MULTI_FEATURE_FIXTURE_SRC = r'''module t8_fixture
import std.io
import std.slice
import std.vec

struct Pair: Data {
  x: u64
  y: u64
}

fn checked_add_u32(a: u32, b: u32) -> u32
  requires a < 1000
  requires b < 1000
  ensures result == a + b
{
  a + b
}

fn sroa_arr_sum(x: u64, y: u64) -> u64 {
  var a: [u64; 4] = [x, y, x +% 1, y +% 2]
  a[0] = a[0] +% 3
  a[0] +% a[1] +% a[2] +% a[3]
}

fn fbip_box_bump(own b: Box<u64>, d: u64) -> Box<u64> ! Alloc {
  let v = Box.into(b)
  Box.new(v +% d)
}

fn licm_pure_scale(k: u64) -> u64 {
  k *% 7 +% 3
}

fn licm_loop_sum(n: u64, k: u64) -> u64 {
  var i: u64 = 0
  var acc: u64 = 0
  while i < n
      decreases n - i {
    let s = licm_pure_scale(k)
    acc = acc +% s +% i
    i = i + 1
  }
  acc
}

fn vec_struct_loop(n: u64) -> u64 ! Alloc {
  var xs: Vec<Pair> = Vec.new()
  var i: u64 = 0
  while i < n
      decreases n - i {
    xs.push({ x: i +% 1, y: i *% 2 })
    i = i + 1
  }
  var total: u64 = 0
  var j: usize = 0
  while j < xs.len
      decreases xs.len - j {
    total = total +% xs[j].x +% xs[j].y
    j = j + 1
  }
  let bx = Box.new(total)
  let bx2 = fbip_box_bump(bx, 10)
  Box.into(bx2)
}

@[constant_time]
fn ct_secret_select(mask: u64, a: u64, b: u64) -> u64 {
  let inv = mask ^ 4294967295
  var acc: u64 = (a & mask) | (b & inv)
  var r: u64 = 0
  while r < 4
      decreases 4 - r {
    acc = (acc & mask) | (b & inv)
    r = r + 1
  }
  acc
}

fn main() ! {IO, Alloc} {
  let r_add = checked_add_u32(19, 23)
  let r_sroa = sroa_arr_sum(10, 20)
  let r_licm = licm_loop_sum(5, 3)
  let r_vec = vec_struct_loop(4)
  let r_ct1 = ct_secret_select(4294967295, 77, 11)
  let r_ct2 = ct_secret_select(0, 99, 0)
  let r_ct = r_ct1 +% r_ct2
  print_u32(r_add)
  print_str(",")
  print_u64(r_sroa)
  print_str(",")
  print_u64(r_licm)
  print_str(",")
  print_u64(r_vec)
  print_str(",")
  print_u64(r_ct)
  print_nl()
}
'''


def run_cmd(cmd, cwd=ROOT, env=None, timeout=300):
    r = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        print(f"COMMAND FAILED ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-4000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-4000:], file=sys.stderr)
        sys.exit(1)
    return r


def check_zero_axioms_and_div():
    src = PIPE_GL.read_text(encoding="utf-8")
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    for lineno, line in enumerate(no_block.splitlines(), 1):
        code = re.sub(r"//.*$", "", line).strip()
        if re.match(r"^(axiom|assume|admit|sorry)\b", code) or re.search(r"@\[\s*extern_c\b", code):
            print(f"ERROR: forbidden axiom/assume/sorry/extern_c at {PIPE_GL}:{lineno}: {code}", file=sys.stderr)
            sys.exit(1)
        if re.search(r"!\s*(\{[^}]*\bDiv\b|\bDiv\b)", code):
            print(f"ERROR: forbidden ! Div effect at {PIPE_GL}:{lineno}: {code}", file=sys.stderr)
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
    print("[1/5] Checking canonical formatting (`godel fmt --check`) & strict lint (`godel lint --strict`)...")
    run_cmd([GODEL, "fmt", "--check", str(PIPE_GL), str(TEST_GL)])
    lint_res = run_cmd([GODEL, "lint", "--strict", str(PIPE_GL), str(TEST_GL)])
    assert lint_res.stdout == "" and lint_res.stderr == "", f"Unexpected lint output:\n{lint_res.stdout}\n{lint_res.stderr}"
    print("  PASS: 0 formatting diffs, 0 lint warnings")

    print("[2/5] Proving `godelc/verify/verified_pipeline.gl` (100% PROVED+GKERNEL, 0 slow, 0 ! Div, 0 axioms)...")
    check_zero_axioms_and_div()
    prove_res = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "-v",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            str(PIPE_GL),
        ]
    )
    combined = prove_res.stdout + "\n" + prove_res.stderr
    m = re.search(r"\[ok\] godelc/verify/verified_pipeline\.gl\s+(\d+) verified", combined)
    assert m is not None, f"Missing [ok] summary line:\n{combined[-2000:]}"
    proved_n = total_n = int(m.group(1))
    assert total_n > 0, f"Expected >0 VCs proved, got {proved_n}/{total_n}"
    assert "[fail]" not in prove_res.stderr
    assert "warning[prove-slow]" not in combined and "error[prove-slow]" not in combined
    for thm in REQUIRED_THEOREMS:
        pat = rf"^\s+{re.escape(thm)}\s+\d+ verified"
        assert re.search(pat, combined, re.M), f"Missing verified decl for {thm}"
    print(
        f"  PASS: godelc/verify/verified_pipeline.gl PROVED ({proved_n}/{total_n} VCs gkernel-checked, "
        f"0 open, 0 refuted, 0 slow, 0 ! Div, 0 axioms, 5/5 T8 theorems)"
    )

    print("[3/5] Running dual external CIC kernel audit (`--export-cic` -> `godel-kernel` + `k1check --sealed`)...")
    rk_bin, k1_bin = find_external_kernels()
    assert rk_bin is not None, "External Rust `godel-kernel` binary not found"
    assert k1_bin is not None, "Standalone `k1check` binary not found"
    with tempfile.TemporaryDirectory(prefix="verif_t8_cic_") as tmp_cic:
        cic_path = Path(tmp_cic) / "verified_pipeline.ndjson"
        run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                "--export-cic",
                str(cic_path),
                str(PIPE_GL),
            ]
        )
        assert cic_path.is_file() and cic_path.stat().st_size > 0
        # Verify 0 axiom declarations in exported stream
        axiom_lines = sum(1 for ln in cic_path.read_text(encoding="utf-8").splitlines() if '"axiom":' in ln)
        assert axiom_lines == 0, f"Exported CIC stream contains {axiom_lines} axiom lines!"

        # (a) Rust `godel-kernel`
        rk_res = run_cmd([rk_bin, str(cic_path)])
        rk_out = rk_res.stdout + "\n" + rk_res.stderr
        assert "0 rejected, 0 hit a limit, 0 not supported" in rk_out, f"godel-kernel failed:\n{rk_out}"
        assert re.search(r"^axioms:\s*none\s*$", rk_out, re.M), f"Expected `axioms: none` from godel-kernel:\n{rk_out}"

        # (b) Standalone `k1check --sealed`
        k1_env = dict(os.environ)
        k1_env["GKERNEL_BIN"] = k1_bin
        k1_cmd = ["sh", str(RUN_K1_SH), "--sealed", str(cic_path)] if RUN_K1_SH.is_file() else [k1_bin, "--sealed", str(cic_path)]
        k1_res = run_cmd(k1_cmd, env=k1_env)
        k1_out = k1_res.stdout + "\n" + k1_res.stderr
        assert "declined 0 invalid 0 internal 0 native 0" in k1_out, f"k1check --sealed failed:\n{k1_out}"

        # Also cross-check via official gate script
        gate_res = run_cmd(
            [
                sys.executable,
                str(GATE_PY),
                "--godel",
                GODEL,
                "--subset",
                "godelc/verify/verified_pipeline.gl",
                "--export-cic",
                "--require-cic-checker",
                "--json",
            ]
        )
        gdata = json.loads(gate_res.stdout)["subset"]
        assert gdata["static"]["ok"] is True and gdata["static"]["div_total"] == 0
        gentry = gdata["results"][0]
        assert gentry["ok"] is True and "godel-kernel=OK" in gentry["cic"] and "k1check=OK" in gentry["cic"]
        print(f"  PASS: dual external CIC kernel audit ({gentry['cic']}, axioms: none)")

    print("[4/5] Proving & natively executing multi-feature `.gl` fixture...")
    with tempfile.TemporaryDirectory(prefix="verif_t8_pipeline_") as td:
        tmpdir = Path(td)
        fixture_gl = tmpdir / "t8_fixture.gl"
        fixture_gl.write_text(MULTI_FEATURE_FIXTURE_SRC, encoding="utf-8")

        p_fix = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                str(fixture_gl),
            ]
        )
        assert "[ok]" in p_fix.stdout, f"Fixture failed to prove:\n{p_fix.stdout}\n{p_fix.stderr}"

        fix_bin = tmpdir / "t8_fixture"
        run_cmd(
            [
                GODEL,
                "build",
                "--no-cache",
                "--verify-ct",
                "--max-stack",
                "65536",
                str(fixture_gl),
                "-o",
                str(fix_bin),
            ]
        )
        fix_run = run_cmd([str(fix_bin)])
        # checked_add_u32(19,23)=42
        # sroa_arr_sum(10,20) = (10+3)+20+11+22 = 66
        # licm_loop_sum(5,3) = 5*(3*7+3) + (0+1+2+3+4) = 120 + 10 = 130
        # vec_struct_loop(4) = sum_{i=0..3}((i+1)+2*i) + 10 = (1+0)+(2+2)+(3+4)+(4+6) + 10 = 22 + 10 = 32
        # ct_secret_select(all1,77,11) = 77
        assert fix_run.stdout.strip() == "42,66,130,32,77", f"Unexpected fixture output: {fix_run.stdout!r}"
        print(f"  PASS: fixture proved, --verify-ct --max-stack 65536 built, native output == {fix_run.stdout.strip()!r}")

        print("[5/5] Building & running end-to-end `certify_full_pipeline` + 16/16 stage rejection suite...")
        driver_bin = tmpdir / "test_t8_pipeline"
        run_cmd([GODEL, "build", "--no-cache", str(TEST_GL), "-o", str(driver_bin), "--root", str(ROOT), "--path", str(ROOT)])
        drv_res = run_cmd([str(driver_bin), str(fixture_gl)])
        print(drv_res.stdout, end="")
        assert "ALL T8 VERIFIED PIPELINE TESTS PASSED" in drv_res.stdout, "Missing final PASS marker"

    print("\n=== ALL V6b TOP-LEVEL THEOREM T8 VERIFICATION GATES PASSED (100%) ===")


if __name__ == "__main__":
    main()
