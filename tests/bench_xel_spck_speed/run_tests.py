#!/usr/bin/env python3
"""Task S7 — Stage-B Round-2 Build & Prove Reflection Speedup Part 3
(`xel` / `spck` / `xel_par` / `prover_front`) Verification & Benchmark Suite.

Verifies:
  1. Pure-Godel micro-benchmark & soundness test (`micro_bench.gl`) directly
     exercising `XcSwiss` (16-way NEON SwissTable in `godelc/elab/ctx/xcx.gl`),
     `SpSwiss` (16-way NEON SwissTable in `godelc/elab/spec/core.gl`),
     `is_leaf_arith_op` (`godelc/elab/check/core.gl`), and `xel_par` IPC/slot validators.
  2. Zero `! Div`, `fmt --check`, `lint --strict`, and 100% `PROVED+GKERNEL`
     (`0` open, `0` refuted, `0` slow) on all 10 modified compiler modules.
  3. Positive & negative view-borrow / exclusivity (`sp_check_view_borrows`)
     regression tests verifying the `VcIndex` + `shared_cnt` + `mut locals`
     fast paths never miss `borrow.overlap`, `borrow.shared-view`, or
     `borrow.source-in-use` diagnostics.
  4. Chained 16-way bitwise/wrapping arithmetic elaboration speed regression
     test (verifying `Simd.movemask64_u8x16`-style 16-deep `|` / `&` / `^` / `+%`
     expressions elaborate in O(N) rather than O(2^N)).
  5. Demand-driven target-only `godel prove` regression tests (multi-module
     imports with `fn` + `spec fn` + `const` + `struct`: positive proof,
     cross-module `spec fn` unfolding, and negative target type/proof rejection).
  6. Cold `--no-cache` end-to-end timings on:
     (a) `godel check --no-cache godelc/cli/godel.gl`
     (b) `godel build --no-cache godelc/cli/godel.gl`
     (c) `godel prove --no-cache --filter __nonexistent__ godelc/elab/check/pat.gl`
     (d) `godel prove --no-cache godelc/elab/check/pat.gl`
     with optional `BASE_GODEL` A/B comparison.

Usage:
  GODEL=./s2 python3 tests/bench_xel_spck_speed/run_tests.py
  BASE_GODEL=./base_godel GODEL=./s2 python3 tests/bench_xel_spck_speed/run_tests.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWNED_FILES = [
    "godelc/elab/ctx/xcx.gl",
    "godelc/elab/check/xel.gl",
    "godelc/elab/check/core.gl",
    "godelc/elab/driver/par.gl",
    "godelc/elab/check/call.gl",
    "godelc/elab/check/class.gl",
    "godelc/elab/spec/spck.gl",
    "godelc/elab/spec/core.gl",
    "godelc/prove/front.gl",
    "godelc/cli/godel.gl",
]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
DIV_RE = re.compile(r"!.*\bDiv\b")

VIEW_POS_CASES = [
    (
        "disjoint mut slice borrows + struct holding Slice read",
        r'''module s7_view_pos
import std.slice

view struct SpanView {
  buf: Slice<u8>
}

fn read_first(v: SpanView) -> u8 {
  if v.buf.len > 0 { v.buf[0] } else { 0 }
}

fn swap_two(mut a: Vec<u8>, mut b: Vec<u8>) -> u8 ! Alloc {
  a.push(1)
  b.push(2)
  let sv: SpanView = { buf: a[..] }
  read_first(sv)
}

fn main() -> Unit ! Alloc {
  var x: Vec<u8> = Vec.new()
  var y: Vec<u8> = Vec.new()
  let _ = swap_two(&x, &y)
  ()
}
''',
    ),
]

VIEW_NEG_CASES = [
    (
        "overlapping mut arguments (borrow.overlap, B2)",
        "borrow.overlap",
        r'''module s7_view_neg_b2
fn bump_two(mut a: u32, mut b: u32) -> Unit {
  a = a +% 1
  b = b +% 1
}
fn main() -> Unit {
  var x: u32 = 0
  bump_two(&x, &x)
}
''',
    ),
    (
        "store through shared view (borrow.shared-view, V4)",
        "borrow.shared-view",
        r'''module s7_view_neg_shared
import std.slice
fn bad_store(xs: Vec<u8>) -> Unit {
  var sv = xs[..]
  if sv.len > 0 {
    sv[0] = 42
  }
}
fn main() -> Unit { () }
''',
    ),
    (
        "use source while exclusive view is live (borrow.source-in-use, V4)",
        "borrow.source-in-use",
        r'''module s7_view_neg_excl
import std.slice
fn bad_excl(mut xs: Vec<u8>) -> u8 {
  var sv = xs[..]
  let n = xs.len
  if sv.len > 0 {
    sv[0] = 1
  }
  (n as% u8)
}
fn main() -> Unit { () }
''',
    ),
]

CHAINED_BITWISE_SRC = r'''module s7_chained_bitwise
import std.simd

fn chain_or_16(v: Simd<16, u8>) -> u64 {
  (if (v[0] & 0x80) != 0 { (0xf: u64) << 0 } else { 0 }) |
  (if (v[1] & 0x80) != 0 { (0xf: u64) << 4 } else { 0 }) |
  (if (v[2] & 0x80) != 0 { (0xf: u64) << 8 } else { 0 }) |
  (if (v[3] & 0x80) != 0 { (0xf: u64) << 12 } else { 0 }) |
  (if (v[4] & 0x80) != 0 { (0xf: u64) << 16 } else { 0 }) |
  (if (v[5] & 0x80) != 0 { (0xf: u64) << 20 } else { 0 }) |
  (if (v[6] & 0x80) != 0 { (0xf: u64) << 24 } else { 0 }) |
  (if (v[7] & 0x80) != 0 { (0xf: u64) << 28 } else { 0 }) |
  (if (v[8] & 0x80) != 0 { (0xf: u64) << 32 } else { 0 }) |
  (if (v[9] & 0x80) != 0 { (0xf: u64) << 36 } else { 0 }) |
  (if (v[10] & 0x80) != 0 { (0xf: u64) << 40 } else { 0 }) |
  (if (v[11] & 0x80) != 0 { (0xf: u64) << 44 } else { 0 }) |
  (if (v[12] & 0x80) != 0 { (0xf: u64) << 48 } else { 0 }) |
  (if (v[13] & 0x80) != 0 { (0xf: u64) << 52 } else { 0 }) |
  (if (v[14] & 0x80) != 0 { (0xf: u64) << 56 } else { 0 }) |
  (if (v[15] & 0x80) != 0 { (0xf: u64) << 60 } else { 0 })
}

fn chain_wrap_16(x: u32) -> u32 {
  x +% 1 +% 2 +% 3 +% 4 +% 5 +% 6 +% 7 +% 8 +% 9 +% 10 +% 11 +% 12 +% 13 +% 14 +% 15 +% 16
}

fn main() -> Unit {
  let v: Simd<16, u8> = Simd.splat(0x80)
  let _ = chain_or_16(v)
  let _ = chain_wrap_16(1)
  ()
}
'''


def pick_godel() -> str:
    env = os.environ.get("GODEL")
    if env:
        return str(Path(env).resolve())
    for cand in [ROOT / "s2", ROOT / "build" / "s2", ROOT / "bin" / "godel"]:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand.resolve())
    raise RuntimeError("No executable godel compiler found; set GODEL=...")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_cmd(cmd: list[str], timeout: int = 300) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, timeout=timeout)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return p, dt_ms


def main() -> int:
    godel = pick_godel()
    base_godel = os.environ.get("BASE_GODEL")
    if base_godel:
        base_godel = str(Path(base_godel).resolve())
    print("=== Task S7 Multi-Core xel/spck, O(1) XCx/SpCtx SwissTables & Demand-Driven prove Suite ===")
    print(f"  GODEL      = {godel}")
    if base_godel:
        print(f"  BASE_GODEL = {base_godel}")

    # 1. Pure-Godel micro_bench.gl
    print("\n[1/6] Building & running micro_bench.gl (XcSwiss + SpSwiss + leaves_f + xel_par)...")
    with tempfile.TemporaryDirectory(prefix="bench_s7_") as td:
        bin_path = str(Path(td) / "micro_bench")
        p, bms = run_cmd([godel, "build", "--no-cache", "--path", str(ROOT), "tests/bench_xel_spck_speed/micro_bench.gl", "-o", bin_path])
        if p.returncode != 0:
            print(p.stdout + p.stderr, file=sys.stderr)
            raise AssertionError(f"micro_bench build failed (rc={p.returncode})")
        p, rms = run_cmd([bin_path])
        print(f"  build={bms:.1f} ms  run={rms:.1f} ms")
        for line in p.stdout.splitlines():
            print(f"  {line}")
        if p.returncode != 0 or "PASS bench_xel_spck_speed" not in p.stdout:
            print(p.stderr, file=sys.stderr)
            raise AssertionError(f"micro_bench failed (rc={p.returncode})")

    # 2. Zero ! Div, fmt --check, lint --strict, and 100% PROVED+GKERNEL on all 10 owned files
    print(f"\n[2/6] Verifying 0 ! Div, fmt --check, lint --strict, and 100% PROVED+GKERNEL on {len(OWNED_FILES)} owned modules...")
    for rel in OWNED_FILES:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if DIV_RE.search(line):
                raise AssertionError(f"! Div found at {rel}:{lineno}: {line}")
    print(f"  [PASS] 0 ! Div across all {len(OWNED_FILES)} owned files")

    p, _ = run_cmd([godel, "fmt", "--check", *OWNED_FILES])
    if p.returncode != 0:
        print(p.stdout + p.stderr, file=sys.stderr)
        raise AssertionError("fmt --check failed on owned files")
    print("  [PASS] fmt --check: 0 diffs")

    p, _ = run_cmd([godel, "lint", "--strict", *OWNED_FILES])
    if p.returncode != 0:
        print(p.stdout + p.stderr, file=sys.stderr)
        raise AssertionError("lint --strict failed on owned files")
    print("  [PASS] lint --strict: 0 warnings")

    p, pms = run_cmd([
        godel, "prove", "--no-cache", "--strict-slow",
        "--slow-vc-ms", "500", "--max-vc-ms", "2000",
        *OWNED_FILES,
    ], timeout=300)
    out = strip_ansi(p.stdout + p.stderr)
    if p.returncode != 0:
        print(out, file=sys.stderr)
        raise AssertionError(f"strict-slow prove failed (rc={p.returncode})")
    for rel in OWNED_FILES:
        if f"[ok] {rel}" not in out:
            print(out, file=sys.stderr)
            raise AssertionError(f"missing [ok] summary for {rel}")
    print(f"  [PASS] 10/10 modules 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow) in {pms:.1f} ms")

    # 3. View-borrow & exclusivity regression tests (sp_check_view_borrows)
    print(f"\n[3/6] Running {len(VIEW_POS_CASES)} positive + {len(VIEW_NEG_CASES)} negative view-borrow regressions...")
    with tempfile.TemporaryDirectory(prefix="s7_view_") as td:
        for idx, (label, src) in enumerate(VIEW_POS_CASES):
            fp = Path(td) / f"pos_{idx}.gl"
            fp.write_text(src, encoding="utf-8")
            p, _ = run_cmd([godel, "check", "--no-cache", str(fp)])
            if p.returncode != 0:
                print(p.stdout + p.stderr, file=sys.stderr)
                raise AssertionError(f"positive view case failed: {label}")
            print(f"  [PASS] pos: {label}")
        for idx, (label, needle, src) in enumerate(VIEW_NEG_CASES):
            fp = Path(td) / f"neg_{idx}.gl"
            fp.write_text(src, encoding="utf-8")
            p, _ = run_cmd([godel, "check", "--no-cache", str(fp)])
            combined = strip_ansi(p.stdout + p.stderr)
            if p.returncode == 0 or needle not in combined:
                print(f"  expected rc!=0 and substring {needle!r}, got rc={p.returncode}:\n{combined}", file=sys.stderr)
                raise AssertionError(f"negative view case failed: {label}")
            print(f"  [PASS] neg: {label}")

    # 4. 16-way chained bitwise/wrapping elaboration speed regression test
    print("\n[4/6] Verifying O(N) elaboration of 16-way chained bitwise/wrapping expressions...")
    with tempfile.TemporaryDirectory(prefix="s7_chain_") as td:
        fp = Path(td) / "chained.gl"
        fp.write_text(CHAINED_BITWISE_SRC, encoding="utf-8")
        p, dt = run_cmd([godel, "check", "--no-cache", str(fp)])
        if p.returncode != 0:
            print(p.stdout + p.stderr, file=sys.stderr)
            raise AssertionError("chained bitwise check failed")
        if dt > 2000.0:
            raise AssertionError(f"chained 16-way bitwise check regressed to {dt:.1f} ms (> 2000 ms)")
        print(f"  [PASS] 16-way chained bitwise + wrapping checked in {dt:.1f} ms")

    # 5. Demand-driven target-only prove regression tests
    print("\n[5/6] Verifying demand-driven target-only `godel prove` soundness...")
    with tempfile.TemporaryDirectory(prefix="s7_prove_") as td:
        pdir = Path(td) / "s7proj"
        pdir.mkdir()
        (pdir / "helper.gl").write_text(r'''module s7proj.helper

const OFFSET: u32 = 7

spec fn add_off_spec(x: u32) -> Int = (x: Int) + 7

fn helper_add(x: u32) -> u32
  requires hx: x < 1000
  ensures ok: result == x + 7
{
  x + OFFSET
}
''', encoding="utf-8")
        (pdir / "target_ok.gl").write_text(r'''module s7proj.target_ok
import s7proj.helper

fn double_step(x: u32) -> u32
  requires hx: x < 100
  ensures ok: result == x + 14
{
  let y = helper_add(x)
  helper_add(y)
}

theorem check_spec(x: u32)
  requires hx: x < 100
  ensures ok: add_off_spec(x) == (x: Int) + 7
{
  reveal add_off_spec
}
''', encoding="utf-8")
        (pdir / "target_bad_type.gl").write_text(r'''module s7proj.target_bad_type
import s7proj.helper

fn bad_call(x: bool) -> u32 {
  helper_add(x)
}
''', encoding="utf-8")
        (pdir / "target_bad_proof.gl").write_text(r'''module s7proj.target_bad_proof
import s7proj.helper

fn bad_post(x: u32) -> u32
  requires hx: x < 100
  ensures wrong: (result: Int) == (x: Int) + 99
{
  helper_add(x)
}
''', encoding="utf-8")
        p_ok, dt_ok = run_cmd([godel, "prove", "--no-cache", "--path", td, str(pdir / "target_ok.gl")])
        if p_ok.returncode != 0 or "[ok]" not in strip_ansi(p_ok.stdout):
            print(p_ok.stdout + p_ok.stderr, file=sys.stderr)
            raise AssertionError("target_ok.gl failed prove")
        print(f"  [PASS] target_ok.gl PROVED+GKERNEL with cross-module const/spec/fn in {dt_ok:.1f} ms")

        p_bt, _ = run_cmd([godel, "prove", "--no-cache", "--path", td, str(pdir / "target_bad_type.gl")])
        if p_bt.returncode == 0:
            raise AssertionError("target_bad_type.gl unexpectedly passed prove")
        print("  [PASS] target_bad_type.gl rejected at call site")

        p_bp, _ = run_cmd([godel, "prove", "--no-cache", "--path", td, str(pdir / "target_bad_proof.gl")])
        if p_bp.returncode == 0:
            raise AssertionError("target_bad_proof.gl unexpectedly passed prove")
        print("  [PASS] target_bad_proof.gl refuted/rejected")

    # 6. Cold --no-cache end-to-end benchmarks
    print("\n[6/6] Measuring cold --no-cache check / build / prove timings...")
    with tempfile.TemporaryDirectory(prefix="s7_bench_out_") as td:
        out_new = str(Path(td) / "godel_new")
        p_chk, ms_chk = run_cmd([godel, "check", "--no-cache", "godelc/cli/godel.gl"])
        if p_chk.returncode != 0:
            print(p_chk.stdout + p_chk.stderr, file=sys.stderr)
            raise AssertionError("check --no-cache godelc/cli/godel.gl failed")
        p_bld, ms_bld = run_cmd([godel, "build", "--no-cache", "-o", out_new, "godelc/cli/godel.gl"])
        if p_bld.returncode != 0:
            print(p_bld.stdout + p_bld.stderr, file=sys.stderr)
            raise AssertionError("build --no-cache godelc/cli/godel.gl failed")
        p_pf, ms_pf = run_cmd([godel, "prove", "--no-cache", "--filter", "__nonexistent__", "godelc/elab/check/pat.gl"])
        if p_pf.returncode != 0:
            print(p_pf.stdout + p_pf.stderr, file=sys.stderr)
            raise AssertionError("prove --no-cache --filter godelc/elab/check/pat.gl failed")
        p_pr, ms_pr = run_cmd([godel, "prove", "--no-cache", "godelc/elab/check/pat.gl"])
        if "godelc/elab/check/pat.gl:" not in strip_ansi(p_pr.stdout + p_pr.stderr):
            print(p_pr.stdout + p_pr.stderr, file=sys.stderr)
            raise AssertionError("prove --no-cache godelc/elab/check/pat.gl produced no summary")

        print(f"  GODEL check --no-cache godelc/cli/godel.gl            : {ms_chk:.1f} ms")
        print(f"  GODEL build --no-cache godelc/cli/godel.gl            : {ms_bld:.1f} ms")
        print(f"  GODEL prove --no-cache --filter ... godelc/elab/check/pat.gl  : {ms_pf:.1f} ms")
        print(f"  GODEL prove --no-cache godelc/elab/check/pat.gl               : {ms_pr:.1f} ms")

        if base_godel:
            out_base = str(Path(td) / "godel_base")
            _, b_chk = run_cmd([base_godel, "check", "--no-cache", "godelc/cli/godel.gl"])
            _, b_bld = run_cmd([base_godel, "build", "--no-cache", "-o", out_base, "godelc/cli/godel.gl"])
            _, b_pf = run_cmd([base_godel, "prove", "--no-cache", "--filter", "__nonexistent__", "godelc/elab/check/pat.gl"])
            _, b_pr = run_cmd([base_godel, "prove", "--no-cache", "godelc/elab/check/pat.gl"])
            print(f"  BASE  check --no-cache godelc/cli/godel.gl            : {b_chk:.1f} ms  (delta {ms_chk - b_chk:+.1f} ms, {b_chk / ms_chk:.2f}x)")
            print(f"  BASE  build --no-cache godelc/cli/godel.gl            : {b_bld:.1f} ms  (delta {ms_bld - b_bld:+.1f} ms, {b_bld / ms_bld:.2f}x)")
            print(f"  BASE  prove --no-cache --filter ... godelc/elab/check/pat.gl  : {b_pf:.1f} ms  (delta {ms_pf - b_pf:+.1f} ms, {b_pf / ms_pf:.2f}x)")
            print(f"  BASE  prove --no-cache godelc/elab/check/pat.gl               : {b_pr:.1f} ms  (delta {ms_pr - b_pr:+.1f} ms, {b_pr / ms_pr:.2f}x)")

    print("\nALL TASK S7 CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
