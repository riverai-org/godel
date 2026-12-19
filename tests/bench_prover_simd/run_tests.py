#!/usr/bin/env python3
"""Task S1 — Bare-Metal + 128-Bit NEON SIMD Proof-Engine Core Verification & Benchmark Suite.

Covers:
  1. Pure-Godel micro-benchmark & soundness test (`micro_bench.gl`) directly
     exercising Arena hash-consing, 16-way NEON SwissTable E-Graph congruence
     closure + `check_eq_cert`, dense `i64` + NEON `Simd<2, i64>` LIA + exact
     `I128` parity/overflow fallback + `check_lia_cert`, 128-lane bit-parallel
     NEON `Simd<2, u64>` CEX & BV evaluation, and Schwartz-Zippel ring filter.
  2. Strict formatting (`fmt --check`), strict linting (`lint --strict`), and
     100% `PROVED+GKERNEL` (`0` open, `0` refuted, `0` slow, `0` `! Div`)
     formal verification of all 5 owned prover core modules.
  3. Exact VC-count & verdict parity (and optional A/B cold-prove speedup
     measurement when `BASE_GODEL` is set) on `godelc/codegen/a64_enc.gl`,
     `godelc/codegen/wasm32.gl`, `godelc/lin/scalar/opt.gl`, and `godelc/mach/opt/opt.gl`.
  4. Full pass of `tests/prover_ergonomics/run_tests.py` and
     `tests/verif_prover_vc_qol/run_tests.py`.

Usage:
  GODEL=./build/s2 python3 tests/bench_prover_simd/run_tests.py
  BASE_GODEL=./build/base_s2 GODEL=./build/s2 python3 tests/bench_prover_simd/run_tests.py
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
    "godelc/prove/ir.gl",
    "godelc/prove/egraph.gl",
    "godelc/prove/lia.gl",
    "godelc/prove/cex.gl",
    "godelc/prove/seq_bv.gl",
]
HEAVY_FILES = [
    "godelc/codegen/a64_enc.gl",
    "godelc/codegen/wasm32.gl",
    "godelc/lin/scalar/opt.gl",
    "godelc/mach/opt/opt.gl",
]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def pick_godel() -> str:
    env = os.environ.get("GODEL")
    if env:
        return str(Path(env).resolve())
    for cand in [ROOT / "build" / "s2", ROOT / "bin" / "godel"]:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand.resolve())
    raise RuntimeError("No executable godel compiler found; set GODEL=...")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def extract_summary(path_str: str, out: str) -> str:
    prefix = f"{path_str}:"
    for line in strip_ansi(out).splitlines():
        s = line.strip()
        if s.startswith(prefix):
            return re.sub(r", \d+ ms\)", ")", s)
    return ""


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 300) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, env=env, timeout=timeout)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return p, dt_ms


def main() -> int:
    godel = pick_godel()
    base_godel = os.environ.get("BASE_GODEL")
    if base_godel:
        base_godel = str(Path(base_godel).resolve())
    print(f"=== Task S1 Prover SIMD Benchmark & Verification Suite ===")
    print(f"  GODEL      = {godel}")
    if base_godel:
        print(f"  BASE_GODEL = {base_godel}")

    # 1. Build & run micro_bench.gl
    print("\n[1/4] Building & running micro_bench.gl (soundness + subsystem timings)...")
    with tempfile.TemporaryDirectory(prefix="bench_prover_simd_") as td:
        bin_path = str(Path(td) / "micro_bench")
        p, bms = run_cmd([godel, "build", "--path", str(ROOT), "tests/bench_prover_simd/micro_bench.gl", "-o", bin_path])
        if p.returncode != 0:
            print(p.stdout + p.stderr, file=sys.stderr)
            raise AssertionError(f"micro_bench build failed (rc={p.returncode})")
        p, rms = run_cmd([bin_path])
        print(f"  build={bms:.1f} ms  run={rms:.1f} ms")
        for line in p.stdout.splitlines():
            print(f"  {line}")
        if p.returncode != 0 or "PASS bench_prover_simd" not in p.stdout:
            print(p.stderr, file=sys.stderr)
            raise AssertionError(f"micro_bench failed (rc={p.returncode})")

    # 2. fmt --check, lint --strict, and 100% PROVED+GKERNEL on all 5 owned files
    print("\n[2/4] Verifying fmt, lint --strict, and 100% PROVED+GKERNEL on 5 owned modules...")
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
        godel,
        "prove",
        "--no-cache",
        "--strict-slow",
        "--slow-vc-ms",
        "500",
        "--max-vc-ms",
        "2000",
        *OWNED_FILES,
    ])
    if p.returncode != 0:
        print(p.stdout + p.stderr, file=sys.stderr)
        raise AssertionError(f"prove failed on owned files (rc={p.returncode})")
    for f in OWNED_FILES:
        print(f"  [PASS] {extract_summary(f, p.stdout + p.stderr)}")
    print(f"  total owned prove time: {pms:.1f} ms")

    # 3. Heavy compiler module cold-prove verdict parity (+ A/B speedup if BASE_GODEL set)
    print("\n[3/4] Cold-prove verdict parity & timing on heavy real compiler modules...")
    tot_base = 0.0
    tot_new = 0.0
    for f in HEAVY_FILES:
        pn, dn = run_cmd([godel, "prove", "--no-cache", f])
        sn = extract_summary(f, pn.stdout + pn.stderr)
        if not sn:
            raise AssertionError(f"missing summary for {f}")
        tot_new += dn
        if base_godel:
            pb, db = run_cmd([base_godel, "prove", "--no-cache", f])
            sb = extract_summary(f, pb.stdout + pb.stderr)
            tot_base += db
            if pb.returncode != pn.returncode or sb != sn:
                raise AssertionError(f"verdict mismatch on {f}:\n  base=({pb.returncode}, {sb})\n  new =({pn.returncode}, {sn})")
            print(f"  [PARITY OK] {f:22s} base={db:7.1f} ms  new={dn:7.1f} ms  speedup={db / dn:5.2f}x  {sn}")
        else:
            print(f"  [OK] {f:22s} {dn:7.1f} ms  {sn}")
    if base_godel:
        print(f"  TOTAL HEAVY (jobs=auto): base={tot_base:.1f} ms  new={tot_new:.1f} ms  speedup={tot_base / tot_new:.2f}x")

    # 4. Existing regression suites
    print("\n[4/4] Running prover_ergonomics and verif_prover_vc_qol regression suites...")
    env = dict(os.environ)
    env["GODEL"] = godel
    for suite in [
        "tests/prover_ergonomics/run_tests.py",
        "tests/verif_prover_vc_qol/run_tests.py",
    ]:
        p, sms = run_cmd([sys.executable, suite], env=env)
        if p.returncode != 0:
            print(p.stdout + p.stderr, file=sys.stderr)
            raise AssertionError(f"{suite} failed (rc={p.returncode})")
        print(f"  [PASS] {suite} ({sms:.1f} ms)")

    print("\nALL TASK S1 SIMD PROVER CORE TESTS & PARITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
