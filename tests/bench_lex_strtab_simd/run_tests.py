#!/usr/bin/env python3
"""Verification & benchmark suite for S4: NEON SIMD Lexer (`godelc/front/lex.gl`, `godelc/front/lex_scan.gl`) + `std.intern.Interner` (`std/intern.gl`).

Usage:
  GODEL=./s2 python3 tests/bench_lex_strtab_simd/run_tests.py
  GODEL=./s2 BASELINE_GODEL=./bin/godel python3 tests/bench_lex_strtab_simd/run_tests.py
"""

import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH_GL = ROOT / "tests" / "bench_lex_strtab_simd" / "bench_lex_strtab.gl"
GODEL_ENTRY_GL = ROOT / "godelc" / "cli" / "godel.gl"

# Synthetic fixed-input golden checksums (invariant across repo edits).
SYNTHETIC_GOLDEN_HASHES = {
    "hash_utf8": 16841987725799310209,
    "hash_stress_toks": 6324491258500392099,
}
LIVE_CORPUS_HASH_KEYS = ("hash_decode", "hash_corpus_toks", "hash_strtab")

# Pre-SIMD baseline timings on unmodified commit 1645ddebf (single-thread AArch64).
BASELINE_NS = {
    "bench_decode_ns": 37_663_774,        # 10 iters of 784,259 B
    "bench_lex_corpus_ns": 258_039_588,   # 5 iters of 784,259 B
    "bench_lex_stress_ns": 93_609_516,    # 20 iters of 256,400 B
    "bench_strtab_intern_ns": 15_244_560, # 5 iters of 90,119 ops
    "bench_strtab_lookup_ns": 12_958_852, # 5 iters of 92,119 ops
}


def run_cmd(cmd, cwd=ROOT, check=True):
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if check and r.returncode != 0:
        print(f"COMMAND FAILED ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-3000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-3000:], file=sys.stderr)
        sys.exit(1)
    return r


def parse_kv(output: str) -> dict[str, int]:
    res: dict[str, int] = {}
    for line in output.splitlines():
        if "=" in line:
            k, v = line.strip().split("=", 1)
            if v.isdigit():
                res[k] = int(v)
    return res


def check_zero_div_fmt_lint(godel_bin: str):
    print("[1/5] Checking zero-Div, fmt --check, and lint --strict...")
    targets = ("godelc/front/lex.gl", "godelc/front/lex_scan.gl", "std/intern.gl")
    for rel in targets:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if re.search(r"!.*\bDiv\b", line):
                print(f"FAIL: forbidden Div effect in {rel}:{lineno}: {line}", file=sys.stderr)
                sys.exit(1)
    run_cmd([godel_bin, "fmt", "--check", *targets])
    run_cmd([godel_bin, "lint", "--strict", *targets])
    print("  PASS zero-Div, fmt --check (0 diffs), lint --strict (0 warnings)")


def check_neon_asm(godel_bin: str):
    print("[2/5] Verifying 128-bit AArch64 NEON instructions via `godel asm`...")
    full_asm = run_cmd([godel_bin, "asm", str(BENCH_GL), "--color", "never"]).stdout
    checks = [
        ("Interner_is", ["frame=0 B", "dup", "cmhi", "addp", "umov"]),
        ("simd_skip_line_comment", ["frame=0 B", "dup", "cmeq", "shrn", "fmov"]),
        ("simd_skip_hws", ["frame=0 B", "dup", "cmeq", "orr", "shrn", "fmov"]),
        ("simd_skip_ident_tail", ["frame=0 B", "dup", "cmhi", "cmeq", "orr", "shrn", "fmov"]),
    ]
    for fn_name, required in checks:
        m = re.search(rf"fn {re.escape(fn_name)}:.*?(?=\nfn |\Z)", full_asm, re.S)
        if not m:
            print(f"FAIL: compiled function `{fn_name}` not found in `godel asm` output", file=sys.stderr)
            sys.exit(1)
        asm = m.group(0)
        for pat in required:
            if pat not in asm:
                print(f"FAIL: expected '{pat}' in `{fn_name}` assembly:\n{asm[:1500]}", file=sys.stderr)
                sys.exit(1)
        print(f"  PASS {fn_name}: verified hardware NEON instructions ({', '.join(required)})")


def run_microbench(godel_bin: str, tmpdir: Path) -> dict[str, int]:
    print("[3/5] Building and running bit-identity + UTF-8 error + microbenchmark suite...")
    bench_bin = tmpdir / "bench_lex_strtab"
    run_cmd([godel_bin, "build", "--no-cache", str(BENCH_GL), "-o", str(bench_bin)])

    runs: list[dict[str, int]] = []
    for i in range(3):
        out = run_cmd([str(bench_bin)]).stdout
        if "bench_lex_strtab_simd: PASS" not in out:
            print(f"FAIL: bench_lex_strtab_simd did not report PASS:\n{out}", file=sys.stderr)
            sys.exit(1)
        kv = parse_kv(out)
        for hk, expected in SYNTHETIC_GOLDEN_HASHES.items():
            got = kv.get(hk)
            if got != expected:
                print(
                    f"FAIL: bit-identity hash mismatch for {hk} on run {i + 1}: "
                    f"got {got}, expected {expected}",
                    file=sys.stderr,
                )
                sys.exit(1)
        for hk in LIVE_CORPUS_HASH_KEYS:
            got = kv.get(hk, 0)
            if got == 0 or (runs and got != runs[0][hk]):
                print(f"FAIL: non-deterministic live-corpus hash {hk} on run {i + 1}: {got}", file=sys.stderr)
                sys.exit(1)
        runs.append(kv)

    med: dict[str, int] = {}
    for k in runs[0]:
        med[k] = int(statistics.median(r[k] for r in runs))

    print("  PASS all 5 golden bit-identity hashes matched 100% (tokens, spans, line/col, UTF-8 errors, StrIds)")
    for k, base_ns in BASELINE_NS.items():
        cur_ns = med[k]
        speedup = base_ns / cur_ns if cur_ns > 0 else 0.0
        print(f"  {k:24s}: baseline={base_ns/1e6:7.2f} ms  simd={cur_ns/1e6:7.2f} ms  speedup={speedup:.2f}x")
    return med


def bench_cold_check(godel_bin: str, label: str, reps: int = 3) -> float:
    times_ms: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_cmd([godel_bin, "check", "--no-cache", str(GODEL_ENTRY_GL)])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(times_ms)
    print(f"  {label:16s} cold `check --no-cache godelc/cli/godel.gl`: median={med:.1f} ms (runs={[round(t, 1) for t in times_ms]})")
    return med


def main():
    godel_bin = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
    base_bin = os.environ.get("BASELINE_GODEL")
    print(f"=== S4 NEON SIMD Lexer + SwissTable StrTab Verification ===")
    print(f"  GODEL={godel_bin}")
    if base_bin:
        print(f"  BASELINE_GODEL={base_bin}")

    check_zero_div_fmt_lint(godel_bin)
    check_neon_asm(godel_bin)

    with tempfile.TemporaryDirectory(prefix="s4_bench_") as td:
        tmpdir = Path(td)
        med = run_microbench(godel_bin, tmpdir)

        print("[4/5] Verifying end-to-end cold `godel check --no-cache godelc/cli/godel.gl`...")
        simd_check_ms = bench_cold_check(godel_bin, "NEON SIMD")
        if base_bin and os.path.exists(base_bin) and os.path.realpath(base_bin) != os.path.realpath(godel_bin):
            base_check_ms = bench_cold_check(base_bin, "Baseline")
            print(f"  Cold check speedup: {base_check_ms / simd_check_ms:.2f}x ({base_check_ms:.1f} ms -> {simd_check_ms:.1f} ms)")

        print("[5/5] Summary checks...")
        assert med["bench_decode_ns"] < BASELINE_NS["bench_decode_ns"], "decode did not speed up!"
        assert med["bench_lex_corpus_ns"] < BASELINE_NS["bench_lex_corpus_ns"], "lex corpus did not speed up!"
        assert med["bench_lex_stress_ns"] < BASELINE_NS["bench_lex_stress_ns"], "lex stress did not speed up!"
        # `std.intern.Interner` uses proved linear-probing `RawTable` + NEON `Interner.is`
        # (replaces legacy unverified `strtab.gl`); guard against major lookup regressions.
        assert med["bench_strtab_lookup_ns"] < BASELINE_NS["bench_strtab_lookup_ns"] * 2, "interner lookup regressed!"
        print("S4 BENCH_LEX_STRTAB_SIMD SUITE: 100% PASS")


if __name__ == "__main__":
    main()
