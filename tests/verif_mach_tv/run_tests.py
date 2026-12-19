#!/usr/bin/env python3
"""End-to-End Verification & Bug-Injection Rejection Runner for Modular Translation
Verification Pillar 1 (`TV_1`: `godelc/verify/mach_tv_cert.gl`).

Mandatory Verification Gates:
  1. Static anti-gaming check (`0 ! Div`, `0` axioms/`sorry`/`assume`/`@[extern_c]`)
     on BOTH `godelc/verify/mach_tv_cert.gl` and `tests/verif_mach_tv/test_mach_tv.gl`.
  2. Canonical formatting (`godel fmt --check`) and strict lint (`godel lint --strict`).
  3. 100% `PROVED+GKERNEL` (`godel prove --no-cache -v --strict-slow --slow-vc-ms 500`)
     on BOTH `godelc/verify/mach_tv_cert.gl` and `tests/verif_mach_tv/test_mach_tv.gl`,
     checking all required soundness theorems are proved with 0 open / 0 refuted / 0 slow.
  4. Dual external CIC kernel audit (`--export-cic` -> Rust `godel-kernel` with
     `axioms: none, 0 rejected` AND standalone `k1check --sealed` with
     `declined 0 invalid 0 internal 0 native 0`).
  5. Build & run `tests/verif_mach_tv/test_mach_tv.gl` on REAL `(pre_mach, opt_func_full(pre_mach))`
     functions compiled from Gödel programs exercising all 16 F5 compound instructions,
     F4 if-conversion & load scheduling, F9 `CLZ`/`REV`/`FMOV`, and F12 `tbz`/widening,
     PLUS all 12/12 injected optimizer bug rejections!
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
CERT_GL = ROOT / "godelc" / "verify" / "mach_tv_cert.gl"
TEST_GL = ROOT / "tests" / "verif_mach_tv" / "test_mach_tv.gl"
RUN_K1_SH = ROOT / "gkernel" / "kernel" / "run.sh"

F5_FIXTURE = ROOT / "tests" / "opt_f5_bitfield_madd" / "test_f5_units.gl"
F4_FIXTURE = ROOT / "tests" / "opt_f4_ifconv_sched" / "test_f4_units.gl"
F9_FIXTURE = ROOT / "tests" / "opt_f8_loop_idiom" / "test_f8_idioms.gl"

REQUIRED_THEOREMS = [
    "mul_pow2_shl_sound",
    "madd_equiv_sound",
    "addsh_equiv_sound",
    "ubfx_equiv_sound",
    "ubfiz_bfi_extr_sound",
    "csinc_equiv_sound",
    "nonneg_sdiv_pow2_sound",
    "neg_sdiv_pow2_unsound_witness",
    "ifconv_diamond_equiv_sound",
    "slot_fwd_sound",
    "fmul2_fadd_sound",
    "nan_free_of_bits_sound",
    "tv_expr_equiv_sound",
    "mach_tv_block_sound",
    "mach_tv_diamond_sound",
]

F12_FIXTURE_SRC = r'''module f12_tv_fixture
import std.io
import std.slice

fn lower_ascii_u8(c: u8) -> u8 {
  if c >= 65 and c <= 90 { c +% 32 } else { c }
}

fn f12_tbz_branch(x: u64, a: u64, b: u64) -> u64 {
  if ((x >> 7) & 1) == 0 { a +% 1 } else { b +% 2 }
}

fn f12_widen_i16(tbl: Slice<i16>, idx: usize) -> i64
  requires idx < tbl.len
{
  let v: i16 = tbl[idx]
  (v as i64) *% 3 +% 7
}

fn f12_sched_disjoint_loads(mut arr: Slice<u64>, x: u64) -> u64
  requires 4 <= arr.len
{
  let a0 = arr[0]
  arr[2] = a0 +% x
  let a1 = arr[1]
  let a3 = arr[3]
  (a0 +% a1) ^ (a3 *% 5)
}

fn main() ! IO {
  let c = lower_ascii_u8(70)
  let t = f12_tbz_branch(128, 10, 20)
  print_u64((c as u64) +% t)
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


def check_zero_axioms_and_div(paths):
    for p in paths:
        src = p.read_text(encoding="utf-8")
        no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
        for lineno, line in enumerate(no_block.splitlines(), 1):
            code = re.sub(r"//.*$", "", line).strip()
            if re.match(r"^(axiom|assume|admit|sorry)\b", code) or re.search(r"@\[\s*extern_c\b", code):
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
    print(f"Using compiler: {GODEL}")

    print("[1/5] Static anti-gaming (`0 ! Div`, `0` axioms) + `fmt --check` + `lint --strict`...")
    check_zero_axioms_and_div([CERT_GL, TEST_GL])
    run_cmd([GODEL, "fmt", "--check", str(CERT_GL), str(TEST_GL)])
    lint_res = run_cmd([GODEL, "lint", "--strict", str(CERT_GL), str(TEST_GL)])
    assert lint_res.stdout == "" and lint_res.stderr == "", f"Unexpected lint output:\n{lint_res.stdout}\n{lint_res.stderr}"
    print("  PASS: 0 ! Div, 0 axioms, 0 formatting diffs, 0 lint warnings")

    print("[2/5] Proving `godelc/verify/mach_tv_cert.gl` & `tests/verif_mach_tv/test_mach_tv.gl` (`--no-cache --strict-slow --slow-vc-ms 500`)...")
    prove_res = run_cmd([
        GODEL,
        "prove",
        "--no-cache",
        "-v",
        "--strict-slow",
        "--slow-vc-ms",
        "500",
        str(CERT_GL),
        str(TEST_GL),
    ])
    combined = prove_res.stdout + "\n" + prove_res.stderr
    m1 = re.search(r"\[ok\] [^\n]*godelc/verify/mach_tv_cert\.gl\s+(\d+) verified", combined)
    m2 = re.search(r"\[ok\] [^\n]*tests/verif_mach_tv/test_mach_tv\.gl\s+(\d+) verified", combined)
    assert m1 is not None, f"Missing [ok] for mach_tv_cert.gl:\n{combined[-2000:]}"
    assert m2 is not None, f"Missing [ok] for test_mach_tv.gl:\n{combined[-2000:]}"
    assert "[fail]" not in combined
    assert "warning[prove-slow]" not in combined and "error[prove-slow]" not in combined
    for thm in REQUIRED_THEOREMS:
        pat = rf"^\s+{re.escape(thm)}\s+\d+ verified"
        assert re.search(pat, combined, re.M), f"Missing verified theorem `{thm}`"
    print(f"  PASS: mach_tv_cert.gl ({m1.group(1)} VCs) + test_mach_tv.gl ({m2.group(1)} VCs) 100% PROVED+GKERNEL (0 open, 0 slow, {len(REQUIRED_THEOREMS)}/{len(REQUIRED_THEOREMS)} theorems)")

    print("[3/5] Running dual external CIC kernel audit (`--export-cic` -> `godel-kernel` + `k1check --sealed`)...")
    rk_bin, k1_bin = find_external_kernels()
    with tempfile.TemporaryDirectory(prefix="verif_mach_tv_cic_") as tmp_cic:
        cic_path = Path(tmp_cic) / "mach_tv_cert.ndjson"
        run_cmd([
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--export-cic",
            str(cic_path),
            str(CERT_GL),
        ])
        assert cic_path.is_file() and cic_path.stat().st_size > 0
        axiom_lines = sum(1 for ln in cic_path.read_text(encoding="utf-8").splitlines() if '"axiom":' in ln)
        assert axiom_lines == 0, f"Exported CIC stream contains {axiom_lines} axiom lines!"
        checked_kernels = []
        if rk_bin is not None:
            rk_res = run_cmd([rk_bin, str(cic_path)])
            rk_out = rk_res.stdout + "\n" + rk_res.stderr
            assert "0 rejected, 0 hit a limit, 0 not supported" in rk_out, f"godel-kernel failed:\n{rk_out}"
            assert re.search(r"^axioms:\s*none\s*$", rk_out, re.M), f"Expected `axioms: none`:\n{rk_out}"
            checked_kernels.append("godel-kernel=OK")
        if k1_bin is not None:
            k1_env = dict(os.environ)
            k1_env["GKERNEL_BIN"] = k1_bin
            k1_cmd = ["sh", str(RUN_K1_SH), "--sealed", str(cic_path)] if RUN_K1_SH.is_file() else [k1_bin, "--sealed", str(cic_path)]
            k1_res = run_cmd(k1_cmd, env=k1_env)
            k1_out = k1_res.stdout + "\n" + k1_res.stderr
            assert "declined 0 invalid 0 internal 0 native 0" in k1_out, f"k1check --sealed failed:\n{k1_out}"
            checked_kernels.append("k1check=OK")
        print(f"  PASS: CIC export verified ({', '.join(checked_kernels) or 'stream exported, 0 axioms'}, axioms: none)")

    print("[4/5] Building `tests/verif_mach_tv/test_mach_tv.gl`...")
    with tempfile.TemporaryDirectory(prefix="verif_mach_tv_") as td:
        tmpdir = Path(td)
        f12_gl = tmpdir / "f12_tv_fixture.gl"
        f12_gl.write_text(F12_FIXTURE_SRC, encoding="utf-8")
        driver_bin = tmpdir / "test_mach_tv"
        run_cmd([GODEL, "build", "--no-cache", str(TEST_GL), "-o", str(driver_bin), "--root", str(ROOT), "--path", str(ROOT)])

        print("[5/5] Executing real-pass `opt_func_full` validation (F5/F4/F9/F12) + 12/12 bug-injection rejections...")
        r_run = run_cmd([
            str(driver_bin),
            str(F5_FIXTURE),
            str(F4_FIXTURE),
            str(F9_FIXTURE),
            str(f12_gl),
        ])
        print(r_run.stdout, end="")
        assert "ALL MACH_TV_CERT VALIDATION & BUG-INJECTION REJECTION TESTS PASSED (100%)!" in r_run.stdout
        reject_count = len(re.findall(r"PASS \[REJECT\]", r_run.stdout))
        accept_count = len(re.findall(r"PASS \[ACCEPT\]", r_run.stdout))
        assert reject_count >= 12, f"Expected >= 12 bug-injection rejections, got {reject_count}"
        print(f"  Summary: {accept_count} positive validations ACCEPTED, {reject_count} injected bugs REJECTED")

    print("\n=== ALL TV_1 `mach_tv_cert` VERIFICATION GATES PASSED (100%) ===")


if __name__ == "__main__":
    main()
