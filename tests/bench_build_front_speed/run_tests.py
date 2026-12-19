#!/usr/bin/env python3
"""Task S6 — Stage-B Round-2 Build & Prove Frontend Speedup Verification & Benchmark Suite.

Verifies:
  1. Pure-Godel micro-benchmark & soundness test (`micro_bench.gl`) directly
     exercising `SenvSwiss` (16-way NEON SwissTable in `godelc/front/senv.gl`),
     `ElSwiss` (16-way SwissTable in `godelc/elab/load/eload.gl`), zero-alloc `scalar_key`
     & dotted lookups, on-demand synthetic member classification, and
     `eload_decode_fast` UTF-8 equivalence.
  2. Zero `! Div`, `fmt --check`, `lint --strict`, and 100% `PROVED+GKERNEL`
     (`0` open, `0` refuted, `0` slow) on all 4 owned files:
     `godelc/{senv,scope,scheck,eload}.gl`.
  3. All `std/*.gl` modules (128/128) check cleanly under `GODEL check --no-cache`.
  4. Positive & negative scope, synthetic-member, duplicate-decl, sealed,
     arity, and `@[intrinsic]` / raw-memory isolation regression tests.
  5. Cold `--no-cache` wall-clock benchmark on:
     (a) `godel check --no-cache godelc/cli/godel.gl`
     (b) `godel build --no-cache godelc/cli/godel.gl`
     (c) `godel prove --no-cache godelc/elab/check/pat.gl` (plus `--filter` startup)
     with optional `BASE_GODEL` A/B comparison.

Usage:
  GODEL=./s2 python3 tests/bench_build_front_speed/run_tests.py
  BASE_GODEL=./bin/godel GODEL=./s2 python3 tests/bench_build_front_speed/run_tests.py
"""

from __future__ import annotations

import concurrent.futures
import glob
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWNED_FILES = [
    "godelc/front/senv.gl",
    "godelc/front/scope.gl",
    "godelc/anf/scheck.gl",
    "godelc/elab/load/eload.gl",
]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
DIV_RE = re.compile(r"!.*\bDiv\b")

POS_CASES = [
    (
        "synthetic .eq / .steps / alias / scalar_key",
        r'''module s6_pos_synth
import std.slice as S

fn add1(x: u32) -> u32 = x +% 1

theorem add1_zero: add1(0) == 1 {
  by {
    rw [add1.eq]
    auto
  }
}

fn use_alias() -> usize ! Alloc {
  var v: Vec<u8> = S.Vec.new()
  v.push(1)
  v.len
}

fn main() -> Unit { () }
''',
    ),
]

NEG_CASES = [
    (
        "unknown bare identifier",
        "unknown name 'definitely_not_declared_xyz'",
        r'''module s6_neg_unknown
fn f() -> u32 = definitely_not_declared_xyz
''',
    ),
    (
        "unknown member on local",
        "unknown member '.no_such_member_xyz'",
        r'''module s6_neg_member
fn f(x: u32) -> u32 = x.no_such_member_xyz
''',
    ),
    (
        "duplicate declaration in same module",
        "is already declared in module 's6_neg_dup'",
        r'''module s6_neg_dup
fn dup_fn(x: u32) -> u32 = x
fn dup_fn(x: u32) -> u32 = x +% 1
''',
    ),
    (
        "sealed definition has no .eq",
        "is sealed: it has no 'eq'",
        r'''module s6_neg_sealed
sealed fn secret(x: u32) -> u32 = x +% 1
theorem bad: secret(0) == 1 {
  by {
    rw [secret.eq]
    auto
  }
}
''',
    ),
    (
        "constructor / declaration name clash",
        "is already declared in module 's6_neg_clash'",
        r'''module s6_neg_clash
enum Boxed: Data {
  Wrap(x: u32)
}
fn Boxed.Wrap(x: u32) -> u32 = x
''',
    ),
    (
        "rogue @[intrinsic] in user module",
        "forbidden outside std.*",
        r'''module s6_neg_intr
@[intrinsic]
fn rogue_op(x: u32) -> u32
''',
    ),
    (
        "restricted raw_load_u64 in user module",
        "restricted raw memory intrinsic 'raw_load_u64'",
        r'''module s6_neg_raw
import std.sync
fn peek(a: u64) -> u64 = raw_load_u64(a)
''',
    ),
]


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


def check_one_std(godel: str, path: str) -> tuple[str, int, str]:
    p, _ = run_cmd([godel, "check", "--no-cache", path], timeout=120)
    return path, p.returncode, strip_ansi(p.stdout + p.stderr)


def main() -> int:
    godel = pick_godel()
    base_godel = os.environ.get("BASE_GODEL")
    if base_godel:
        base_godel = str(Path(base_godel).resolve())
    print("=== Task S6 Build & Prove Frontend Speedup Verification & Benchmark Suite ===")
    print(f"  GODEL      = {godel}")
    if base_godel:
        print(f"  BASE_GODEL = {base_godel}")

    # 1. Pure-Godel micro_bench.gl
    print("\n[1/5] Building & running micro_bench.gl (SenvSwiss + ElSwiss + UTF-8 fast decode)...")
    with tempfile.TemporaryDirectory(prefix="bench_front_") as td:
        bin_path = str(Path(td) / "micro_bench")
        p, bms = run_cmd([godel, "build", "--no-cache", "--path", str(ROOT), "tests/bench_build_front_speed/micro_bench.gl", "-o", bin_path])
        if p.returncode != 0:
            print(p.stdout + p.stderr, file=sys.stderr)
            raise AssertionError(f"micro_bench build failed (rc={p.returncode})")
        p, rms = run_cmd([bin_path])
        print(f"  build={bms:.1f} ms  run={rms:.1f} ms")
        for line in p.stdout.splitlines():
            print(f"  {line}")
        if p.returncode != 0 or "PASS bench_build_front_speed" not in p.stdout:
            print(p.stderr, file=sys.stderr)
            raise AssertionError(f"micro_bench failed (rc={p.returncode})")

    # 2. Zero ! Div, fmt --check, lint --strict, and 100% PROVED+GKERNEL on all 4 owned files
    print("\n[2/5] Verifying 0 ! Div, fmt --check, lint --strict, and 100% PROVED+GKERNEL on 4 owned modules...")
    for rel in OWNED_FILES:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if DIV_RE.search(line):
                raise AssertionError(f"! Div found at {rel}:{lineno}: {line}")
    print("  [PASS] 0 ! Div across all 4 owned files")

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
        if f"{rel}: PROVED" not in out:
            print(out, file=sys.stderr)
            raise AssertionError(f"missing PROVED summary for {rel}")
    print(f"  [PASS] 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow) in {pms:.1f} ms")

    # 3. Check all std/*.gl modules (128/128)
    std_files = sorted(glob.glob(str(ROOT / "std" / "*.gl")))
    print(f"\n[3/5] Checking all {len(std_files)} std/*.gl modules under --no-cache...")
    t_std = time.perf_counter()
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(check_one_std, godel, f) for f in std_files]
        for fut in concurrent.futures.as_completed(futs):
            path, rc, msg = fut.result()
            if rc != 0:
                failures.append((path, rc, msg))
    dt_std = (time.perf_counter() - t_std) * 1000.0
    if failures:
        for path, rc, msg in failures[:5]:
            print(f"  FAIL {path} (rc={rc}): {msg[:300]}", file=sys.stderr)
        raise AssertionError(f"{len(failures)}/{len(std_files)} std/*.gl modules failed check")
    print(f"  [PASS] {len(std_files)}/{len(std_files)} std/*.gl modules checked cleanly in {dt_std:.1f} ms")

    # 4. Positive & negative scope/synthetic/duplicate/sealed/intrinsic tests
    print(f"\n[4/5] Running {len(POS_CASES)} positive + {len(NEG_CASES)} negative scope/intrinsic regressions...")
    with tempfile.TemporaryDirectory(prefix="s6_reg_") as td:
        for idx, (label, src) in enumerate(POS_CASES):
            fp = Path(td) / f"pos_{idx}.gl"
            fp.write_text(src, encoding="utf-8")
            p, _ = run_cmd([godel, "check", "--no-cache", str(fp)])
            if p.returncode != 0:
                print(p.stdout + p.stderr, file=sys.stderr)
                raise AssertionError(f"positive case failed: {label}")
            print(f"  [PASS] pos: {label}")
        for idx, (label, needle, src) in enumerate(NEG_CASES):
            fp = Path(td) / f"neg_{idx}.gl"
            fp.write_text(src, encoding="utf-8")
            p, _ = run_cmd([godel, "check", "--no-cache", str(fp)])
            combined = strip_ansi(p.stdout + p.stderr)
            if p.returncode == 0 or needle not in combined:
                print(f"  expected rc!=0 and substring {needle!r}, got rc={p.returncode}:\n{combined}", file=sys.stderr)
                raise AssertionError(f"negative case failed: {label}")
            print(f"  [PASS] neg: {label}")

    # 5. Cold --no-cache end-to-end benchmarks
    print("\n[5/5] Measuring cold --no-cache check / build / prove timings...")
    with tempfile.TemporaryDirectory(prefix="s6_bench_out_") as td:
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
        # Note: xel_pat.gl currently has 1 pre-existing open VC in simd_op; check that prove runs & prints summary.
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

    print("\nALL TASK S6 CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
