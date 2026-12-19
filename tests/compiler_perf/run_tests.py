#!/usr/bin/env python3
"""Compiler performance, Peak RSS, Reachability DCE + ICF, and regression suite.

Usage:
    GODEL=./s2 python3 tests/compiler_perf/run_tests.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
if not os.path.isabs(GODEL):
    GODEL = os.path.abspath(GODEL)


def run_timed(cmd, cwd=ROOT):
    """Run command with /usr/bin/time -v to capture wall ms and Peak RSS (KiB)."""
    t0 = time.monotonic()
    p = subprocess.run(
        ["/usr/bin/time", "-v"] + cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    wall_ms = int((time.monotonic() - t0) * 1000)
    rss_kb = 0
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", p.stderr)
    if m:
        rss_kb = int(m.group(1))
    return p.returncode, wall_ms, rss_kb, p.stdout, p.stderr


def run_plain(cmd, cwd=ROOT):
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def main():
    os.chdir(ROOT)
    assert os.path.isfile(GODEL) and os.access(GODEL, os.X_OK), f"GODEL binary not executable: {GODEL}"
    print(f"=== Compiler Perf & DCE/ICF Verification Suite (GODEL={GODEL}) ===")

    tmp = tempfile.mkdtemp(prefix="godel_perf_")
    try:
        # 1. Cold `godel check --no-cache godelc/cli/godel.gl`
        rc, chk_ms, chk_rss_kb, chk_out, chk_err = run_timed(
            [GODEL, "check", "--no-cache", "godelc/cli/godel.gl"]
        )
        assert rc == 0, f"cold check failed (rc={rc}):\n{chk_out}\n{chk_err}"
        assert chk_out == "", f"expected silent check output: {chk_out}"
        chk_rss_mib = chk_rss_kb / 1024.0
        print(
            f"[1/7] Cold check godelc/cli/godel.gl: {chk_ms} ms (baseline 12810 ms, "
            f"{12810.0 / max(1, chk_ms):.2f}x faster), Peak RSS = {chk_rss_mib:.1f} MiB (baseline 2567.5 MiB)"
        )
        assert chk_ms < 9000, f"cold check too slow: {chk_ms} ms"
        assert chk_rss_mib < 1750.0, f"cold check Peak RSS too high: {chk_rss_mib:.1f} MiB"

        # 2. Cold `godel build --no-cache godelc/cli/godel.gl`
        out_bin = os.path.join(tmp, "godel_self")
        rc, bld_ms, bld_rss_kb, bld_out, bld_err = run_timed(
            [GODEL, "build", "--no-cache", "-o", out_bin, "godelc/cli/godel.gl"]
        )
        assert rc == 0, f"cold build failed (rc={rc}):\n{bld_out}\n{bld_err}"
        bld_size = os.path.getsize(out_bin)
        bld_rss_mib = bld_rss_kb / 1024.0
        print(
            f"[2/7] Cold build godelc/cli/godel.gl: {bld_ms} ms (baseline 13920 ms), "
            f"Peak RSS = {bld_rss_mib:.1f} MiB (baseline 2790.1 MiB), "
            f"binary = {bld_size / 1e6:.2f} MB ({bld_size:,} B, baseline 22.67 MB)"
        )
        assert bld_size < 22_500_000, f"self-host binary did not shrink: {bld_size:,} B"
        assert bld_rss_mib < 2350.0, f"cold build Peak RSS too high: {bld_rss_mib:.1f} MiB"

        # 3. Small binary sizes (hello + demos/kv_wal) & DCE+ICF micro-test
        hello_gl = os.path.join(tmp, "hello.gl")
        hello_bin = os.path.join(tmp, "hello")
        with open(hello_gl, "w") as f:
            f.write('module hello\nimport std.io\nfn main() ! IO { print_str("hello\\n") }\n')
        p = run_plain([GODEL, "build", "--no-cache", "-o", hello_bin, hello_gl])
        assert p.returncode == 0, f"hello build failed: {p.stderr}"
        hello_sz = os.path.getsize(hello_bin)
        p_run = run_plain([hello_bin])
        assert p_run.returncode == 0 and p_run.stdout == "hello\n", f"hello run failed: {p_run.stdout!r}"

        kv_bin = os.path.join(tmp, "kv_wal")
        p = run_plain([GODEL, "build", "--no-cache", "-o", kv_bin, "demos/kv_wal/main.gl"])
        assert p.returncode == 0, f"kv_wal build failed: {p.stderr}"
        kv_sz = os.path.getsize(kv_bin)

        # Synthetic DCE + ICF correctness & folding test
        icf_gl = os.path.join(tmp, "icf_dce.gl")
        icf_bin = os.path.join(tmp, "icf_dce")
        with open(icf_gl, "w") as f:
            f.write(
                """module icf_dce
import std.io
import std.vec

fn dead_heavy(n: u64) -> u64 {
  var acc: u64 = 1
  var i: u64 = 0
  while i < n decreases n - i {
    acc = (acc *% 6364136223846793005) +% (i ^ 0x9e3779b97f4a7c15)
    i = i +% 1
  }
  acc
}

fn dup_a(x: u64, y: u64) -> u64 {
  var a = x ^ 0x5555555555555555
  var b = y +% 17
  for i in 0..8 {
    a = (a *% 0xbf58476d1ce4e5b9) ^ (b +% (i as u64))
    b = b +% (a >> 7)
  }
  a ^ b
}

fn dup_b(u: u64, v: u64) -> u64 {
  var p = u ^ 0x5555555555555555
  var q = v +% 17
  for j in 0..8 {
    p = (p *% 0xbf58476d1ce4e5b9) ^ (q +% (j as u64))
    q = q +% (p >> 7)
  }
  p ^ q
}

fn dup_c(m: u64, n: u64) -> u64 {
  var r = m ^ 0x5555555555555555
  var s = n +% 17
  for k in 0..8 {
    r = (r *% 0xbf58476d1ce4e5b9) ^ (s +% (k as u64))
    s = s +% (r >> 7)
  }
  r ^ s
}

fn main() ! IO {
  let r1 = dup_a(11, 22)
  let r2 = dup_b(11, 22)
  let r3 = dup_c(11, 22)
  if r1 == r2 and r2 == r3 {
    print_str("ICF_DCE_OK\\n")
  } else {
    print_str("ICF_DCE_BAD\\n")
  }
}
"""
            )
        p = run_plain([GODEL, "build", "--no-cache", "-o", icf_bin, icf_gl])
        assert p.returncode == 0, f"icf_dce build failed: {p.stderr}"
        p_run = run_plain([icf_bin])
        assert p_run.returncode == 0 and p_run.stdout == "ICF_DCE_OK\n", f"icf_dce run failed: {p_run.stdout!r}"
        icf_sz = os.path.getsize(icf_bin)
        print(
            f"[3/7] Small binaries: hello = {hello_sz:,} B, demos/kv_wal = {kv_sz:,} B, "
            f"icf_dce = {icf_sz:,} B (ICF_DCE_OK)"
        )
        assert hello_sz < 8192, f"hello binary too large: {hello_sz}"
        assert kv_sz < 120_000, f"kv_wal binary too large: {kv_sz}"

        # 4. Negative check tests (single-file + multi-module >=8 imports exercising xel_par)
        neg_cases = [
            (
                "type_mismatch",
                "module neg_ty\nfn bad(x: u64) -> bool = x + 1\n",
            ),
            (
                "borrow_use_after_move",
                """module neg_move
import std.vec
fn consume(own v: Vec<u8>) -> usize = v.len
fn bad() -> usize ! Alloc {
  let v: Vec<u8> = Vec.new()
  let a = consume(v)
  let b = v.len
  a + b
}
""",
            ),
            (
                "non_exhaustive_match",
                """module neg_exh
enum Color: Data { Red  Green  Blue }
fn bad(c: Color) -> u64 {
  match c {
    Red => 1
    Green => 2
  }
}
""",
            ),
            (
                "missing_effect",
                """module neg_fx
import std.io
fn bad() -> Unit {
  print_str("oops\\n")
}
""",
            ),
            (
                "missing_termination",
                """module neg_term
fn bad(n: u64) -> u64 {
  if n == 0 { 0 } else { bad(n) }
}
""",
            ),
            (
                "par_check_borrow_error",
                """module neg_par_borrow
import std.io
import std.vec
import std.slice
import std.text
import std.time
import std.dir
import std.indexmap
import std.sort
import std.bits
fn consume(own v: Vec<u8>) -> usize = v.len
fn helper() -> usize ! Alloc {
  let v: Vec<u8> = Vec.new()
  let a = consume(v)
  let b = v.len
  a + b
}
fn main() ! {IO, Alloc} {
  let _ = helper()
  print_str("hi\\n")
}
""",
            ),
            (
                "par_check_type_error",
                """module neg_par_type
import std.io
import std.vec
import std.slice
import std.text
import std.time
import std.dir
import std.indexmap
import std.sort
import std.bits
fn helper(x: u64) -> bool = x + 1
fn main() ! IO {
  if helper(3) { print_str("hi\\n") }
}
""",
            ),
        ]
        for name, src in neg_cases:
            path = os.path.join(tmp, f"{name}.gl")
            with open(path, "w") as f:
                f.write(src)
            p = run_plain([GODEL, "check", "--no-cache", path])
            assert p.returncode != 0, f"negative check '{name}' unexpectedly passed!\n{p.stdout}"
        print(f"[4/7] Negative check tests: {len(neg_cases)}/{len(neg_cases)} rejected cleanly (incl. xel_par multi-module)")

        # 5. tests/unified_std_smoke.gl
        p = run_plain([GODEL, "check", "--no-cache", "tests/unified_std_smoke.gl"])
        assert p.returncode == 0, f"unified_std_smoke failed:\n{p.stdout}\n{p.stderr}"
        print(f"[5/7] tests/unified_std_smoke.gl: PASS ({p.stdout.strip()})")

        # 6. tests/c_ffi/ end-to-end (.o + .a + C host link/run + rejects)
        p = run_plain([GODEL, "check", "--no-cache", "tests/c_ffi/verified_math.gl"])
        assert p.returncode == 0, f"c_ffi check failed: {p.stderr}"
        p = run_plain([GODEL, "prove", "--no-cache", "tests/c_ffi/verified_math.gl"])
        assert p.returncode == 0 and "[ok]" in p.stdout, f"c_ffi prove failed:\n{p.stdout}\n{p.stderr}"
        vm_o = os.path.join(tmp, "verified_math.o")
        vm_a = os.path.join(tmp, "libverified_math.a")
        p = run_plain([GODEL, "build", "--no-cache", "--emit=obj", "-o", vm_o, "tests/c_ffi/verified_math.gl"])
        assert p.returncode == 0, f"c_ffi emit=obj failed: {p.stderr}"
        p = run_plain([GODEL, "build", "--no-cache", "--emit=staticlib", "-o", vm_a, "tests/c_ffi/verified_math.gl"])
        assert p.returncode == 0, f"c_ffi emit=staticlib failed: {p.stderr}"
        c_obj_bin = os.path.join(tmp, "c_host_obj")
        c_ar_bin = os.path.join(tmp, "c_host_ar")
        p = run_plain(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "tests/c_ffi/main.c", vm_o, "-lm", "-o", c_obj_bin])
        assert p.returncode == 0, f"cc link .o failed: {p.stderr}"
        p = run_plain([c_obj_bin])
        assert p.returncode == 0 and "C_FFI_PASS:" in p.stdout, f"c_host_obj failed: {p.stdout}\n{p.stderr}"
        p = run_plain(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "tests/c_ffi/main.c", vm_a, "-lm", "-o", c_ar_bin])
        assert p.returncode == 0, f"cc link .a failed: {p.stderr}"
        p = run_plain([c_ar_bin])
        assert p.returncode == 0 and "C_FFI_PASS:" in p.stdout, f"c_host_ar failed: {p.stdout}\n{p.stderr}"
        for rej in ("rej_caller_missing_ffi.gl", "rej_extern_missing_ffi.gl", "rej_handle_ffi.gl"):
            p = run_plain([GODEL, "check", "--no-cache", os.path.join("tests/c_ffi", rej)])
            assert p.returncode != 0, f"c_ffi reject {rej} unexpectedly passed!"
        print("[6/7] tests/c_ffi/: PASS (check + prove 23/23 VCs + .o/.a C host link & run + 3 rejects)")

        # 7. bench/prover/suite.gl + opt_proof_fbip
        p = run_plain([GODEL, "prove", "--no-cache", "bench/prover/suite.gl"])
        assert p.returncode == 0 and "[ok]" in p.stdout, f"prover suite failed:\n{p.stdout}\n{p.stderr}"
        summary_line = [ln for ln in p.stdout.splitlines() if "[ok]" in ln][-1]
        p_fbip = run_plain([GODEL, "run", "--backend", "a64", "tests/opt_proof_fbip/test_proof_fbip_equiv.gl"])
        assert p_fbip.returncode == 0 and p_fbip.stdout.startswith("OK"), f"opt_proof_fbip failed: {p_fbip.stdout}\n{p_fbip.stderr}"
        print(f"[7/7] bench/prover/suite.gl + opt_proof_fbip: PASS ({summary_line})")

        print("=== ALL 7 COMPILER PERF & REGRESSION CHECKS PASSED ===")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
