#!/usr/bin/env python3
"""Regression & Diagnostic Runner for `d41`..`d48` Allocator, Page-Fault, Slab-Wave,
Multicore `mmap_lock`, and Monotonic-Clock Benchmarks (`tests/pagefault_alloc_bench/`).

Measures and verifies:
  1. Hygiene gate (`0` `! Div`, `0` `axiom`, `0` `sorry`, `godel fmt --check`, `godel lint --strict`).
  2. Formal verification gate (`godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`,
     8/8 `100% PROVED+GKERNEL`).
  3. Build gate: unified zero-trap Godel (`--no-cache --unchecked`) vs Peak-LTO Clang
     (`-O3 -mcpu=native -mtune=native -flto -fomit-frame-pointer -fno-math-errno
      -fno-trapping-math -DNDEBUG -Wall -Wextra -Werror -pthread -lm`).
  4. Interleaved runtime execution: median wall-clock `ms`, median Linux child `ru_minflt`
     minor page faults (`os.wait4`), and 8/8 bit-exact `checksum=<u64>` parity.
  5. Linux `strace -f -c -e trace=mmap,munmap,clock_gettime` syscall counts for both
     Godel and Peak-LTO Clang.
  6. Optional `--strict-pagefaults` gate (default threshold `< 8,000` `ru_minflt` per run,
     ready to enforce once `R2_TRACK_A` allocator/slab/clock upgrades land).

Baseline Measurements (Pre-`R2_TRACK_A`, `./bin/godel` vs Peak-LTO `clang 18.1.3`,
ARM Neoverse-V2 `aarch64-linux`, Linux 7.0.0, median of 3 interleaved runs):
  Benchmark                        |    GL ms |   C ms |   GL/C |  GL flt |  C flt | GL mm+un | C mm+un | GL clk | C clk
  ---------------------------------+----------+--------+--------+---------+--------+----------+---------+--------+------
  d41_vec_growth_churn_512k        |    52.58 |  16.46 |  0.31x |   41906 |    508 |     1207 |      19 |      2 |     0
  d42_compiler_pass_arena_1m       |    55.32 |  18.55 |  0.34x |   33138 |    862 |      723 |      23 |      2 |     0
  d43_hashmap_rehash_storm         |   310.88 | 133.03 |  0.43x |   96939 |   2867 |      804 |      25 |      2 |     0
  d44_streaming_frame_scratch_512k |    98.05 |  62.70 |  0.64x |   53661 |  21626 |     1005 |      45 |      2 |     0
  d45_sawtooth_mixed_large         |   118.39 |  66.44 |  0.56x |   54274 |  25460 |      819 |      35 |      2 |     0
  d46_slab_superblock_wave_64k     |   567.39 | 112.05 |  0.20x |  119835 |  60330 |   238265 |      15 |      2 |     0
  d47_multithread_mmap_lock_8t     |  5966.99 |   8.74 | 0.001x |  149730 |   2506 |     5012 |      60 |      2 |     0
  d48_monotonic_clock_interleave   |    50.03 |   9.84 |  0.20x |    5034 |    105 |      403 |      15 | 200002 |     0
  ---------------------------------+----------+--------+--------+---------+--------+----------+---------+--------+------
  GEOMEAN / TOTAL (8 benchmarks)   |          |        |  0.18x |  554517 | 114264 |   248238 |     237 | 200016 |     0

Usage:
  python3 tests/pagefault_alloc_bench/run_tests.py
  python3 tests/pagefault_alloc_bench/run_tests.py --runs 5 --strict-pagefaults
  python3 tests/pagefault_alloc_bench/run_tests.py --godel /path/to/godel --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = ROOT / "bench" / "diverse40"
ALLOC_DIR = SUITE_DIR / "alloc"
CREF_DIR = SUITE_DIR / "c_ref"
DEFAULT_GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

CLANG_PEAK_FLAGS: List[str] = [
    "-O3",
    "-mcpu=native",
    "-mtune=native",
    "-flto",
    "-fomit-frame-pointer",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-DNDEBUG",
]

BENCHMARKS: List[Tuple[str, str]] = [
    ("d41_vec_growth_churn_512k", "200 rounds x 384..512 KiB Vec push churn"),
    ("d42_compiler_pass_arena_1m", "120 passes x 1.06 MiB 3-table IR churn"),
    ("d43_hashmap_rehash_storm", "100 rounds 4k->65k (1 MiB) rehash storm"),
    ("d44_streaming_frame_scratch_512k", "250 frames x 192..640 KiB sliding window"),
    ("d45_sawtooth_mixed_large", "400 repls across 8-slot 96..1344 KiB ring"),
    ("d46_slab_superblock_wave_64k", "60 waves x 2048x2 KiB (4 MiB / 64x64K slabs)"),
    ("d47_multithread_mmap_lock_8t", "8 threads x 150x(160K+320K) mmap_lock churn"),
    ("d48_monotonic_clock_interleave", "200k clock_ns() + 200x96 KiB scratch"),
]

RESULT_RE = re.compile(r"^RESULT\s+(\S+)\s+checksum=(\d+)\s+ns=(\d+)\s*$")
PROVE_OK_RE = re.compile(
    r"^\[ok\]\s+(bench/diverse40/\S+\.gl)\s+(\d+)\s+verified\s+\((\d+)\s+ms\)"
)
PROVE_LINE_RE = re.compile(
    r"^(bench/diverse40/\S+\.gl):\s+PROVED\s+"
    r"\((\d+)/(\d+)\s+VCs\s+gkernel-checked,.*?(\d+)\s+ms\)"
)
STRACE_ROW_RE = re.compile(
    r"^\s*[\d.]+\s+[\d.]+\s+\d+\s+(\d+)\s+(?:\d+\s+)?(mmap|munmap|clock_gettime)\s*$"
)


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(cmd: Sequence[str], cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(list(cmd), cwd=str(cwd), capture_output=True)
    if check and proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(1)
    return proc


def run_with_rusage(cmd: Sequence[str], cwd: Path = ROOT) -> Tuple[str, int]:
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_bytes = proc.stdout.read()
    err_bytes = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, ru = os.wait4(proc.pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    proc.returncode = rc
    stdout = out_bytes.decode("utf-8", errors="replace")
    stderr = err_bytes.decode("utf-8", errors="replace")
    if rc != 0:
        print(f"FAIL (exit {rc}): {' '.join(cmd)}", file=sys.stderr)
        if stdout:
            print(stdout, file=sys.stderr)
        if stderr:
            print(stderr, file=sys.stderr)
        sys.exit(1)
    return stdout, int(ru.ru_minflt)


def parse_result(output: str, expected_slug: str) -> Tuple[int, int]:
    for line in output.splitlines():
        m = RESULT_RE.match(line.strip())
        if m:
            slug, csum, ns = m.group(1), int(m.group(2)), int(m.group(3))
            if slug != expected_slug:
                raise RuntimeError(f"Slug mismatch: expected {expected_slug}, got {slug}")
            return csum, ns
    raise RuntimeError(f"Missing RESULT line for {expected_slug}:\n{output}")


def measure_strace_counts(bin_path: Path) -> Dict[str, int]:
    counts = {"mmap": 0, "munmap": 0, "clock_gettime": 0}
    if shutil.which("strace") is None:
        return counts
    proc = subprocess.run(
        ["strace", "-f", "-c", "-e", "trace=mmap,munmap,clock_gettime", str(bin_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    for line in proc.stderr.splitlines():
        m = STRACE_ROW_RE.match(line)
        if m:
            counts[m.group(2)] = int(m.group(1))
    return counts


def check_hygiene(gl_files: Sequence[Path]) -> None:
    div_pat = re.compile(r"\bDiv\b")
    axiom_pat = re.compile(r"^\s*axiom\b")
    sorry_pat = re.compile(r"\bsorry\b")
    for p in gl_files:
        text = p.read_text(encoding="utf-8")
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for line in stripped.splitlines():
            code = re.sub(r"//.*", "", line)
            if div_pat.search(code):
                sys.exit(f"FAIL: forbidden `! Div` in {p}: {line}")
            if axiom_pat.search(code):
                sys.exit(f"FAIL: forbidden `axiom` in {p}: {line}")
            if sorry_pat.search(code):
                sys.exit(f"FAIL: forbidden `sorry` in {p}: {line}")


def geomean(vals: Sequence[float]) -> float:
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description="Page-Fault & Allocator Regression Bench Runner (d41..d48)")
    ap.add_argument("--godel", default=DEFAULT_GODEL, help="Path to godel compiler binary")
    ap.add_argument("--runs", type=int, default=3, help="Interleaved timing runs per benchmark (default: 3)")
    ap.add_argument("--no-strace", action="store_true", help="Skip strace syscall count audit")
    ap.add_argument(
        "--strict-pagefaults",
        action="store_true",
        help="Enforce strict minor page-fault ceiling (`godel_minflt < --max-minflt`) on all 8 benchmarks",
    )
    ap.add_argument(
        "--max-minflt",
        type=int,
        default=8000,
        help="Strict ceiling on per-benchmark child `ru_minflt` when `--strict-pagefaults` is set (default: 8000)",
    )
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    gl_files = [ALLOC_DIR / f"{slug}.gl" for slug, _ in BENCHMARKS]
    c_files = [CREF_DIR / f"{slug}.c" for slug, _ in BENCHMARKS]
    rel_gl_paths = [str(p.relative_to(ROOT)) for p in gl_files]

    for p in [*gl_files, *c_files]:
        if not p.exists():
            sys.exit(f"FAIL: missing benchmark source {p}")

    log("=== Page-Fault & Allocator Benchmark Suite (d41..d48) ===")
    godel_ver = run_cmd([args.godel, "version"]).stdout.decode("utf-8", errors="replace").strip()
    clang_ver = run_cmd(["clang", "--version"]).stdout.decode("utf-8", errors="replace").splitlines()[0]
    log(f"Godel: {godel_ver} ({args.godel})")
    log(f"Clang: {clang_ver}")

    # 1. Hygiene
    log("\n[1/5] Hygiene Gate (0 ! Div, 0 axioms, 0 sorry, fmt --check, lint --strict) ...")
    check_hygiene(gl_files)
    run_cmd([args.godel, "fmt", "--check", *rel_gl_paths])
    run_cmd([args.godel, "lint", "--strict", *rel_gl_paths])
    log("  PASS: 8/8 hygiene clean")

    # 2. Formal verification
    log("\n[2/5] Formal Verification Gate (godel prove --no-cache --strict-slow --slow-vc-ms 500) ...")
    t_p0 = time.monotonic()
    prove_proc = run_cmd(
        [
            args.godel,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            *rel_gl_paths,
        ]
    )
    prove_s = time.monotonic() - t_p0
    prove_out = prove_proc.stdout.decode("utf-8", errors="replace")
    proved_map: Dict[str, int] = {}
    for line in prove_out.splitlines():
        s = line.strip()
        m1 = PROVE_OK_RE.match(s)
        if m1:
            proved_map[m1.group(1)] = int(m1.group(2))
        else:
            m2 = PROVE_LINE_RE.match(s)
            if m2 and int(m2.group(2)) == int(m2.group(3)):
                proved_map[m2.group(1)] = int(m2.group(2))
    for rp in rel_gl_paths:
        if rp not in proved_map:
            sys.exit(f"FAIL: missing PROVED confirmation for {rp}")
    log(f"  PASS: 8/8 100% PROVED+GKERNEL ({sum(proved_map.values())} VCs in {prove_s:.2f}s)")

    # 3. Build
    log("\n[3/5] Building 8 zero-trap Godel + 8 Peak-LTO Clang binaries ...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="pagefault_alloc_bench_"))
    try:
        for slug, _ in BENCHMARKS:
            run_cmd(
                [
                    args.godel,
                    "build",
                    "--no-cache",
                    "--unchecked",
                    "-q",
                    str(ALLOC_DIR / f"{slug}.gl"),
                    "-o",
                    str(tmp_dir / f"{slug}_gl"),
                ]
            )
            run_cmd(
                [
                    "clang",
                    *CLANG_PEAK_FLAGS,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(CREF_DIR / f"{slug}.c"),
                    "-pthread",
                    "-lm",
                    "-o",
                    str(tmp_dir / f"{slug}_c"),
                ]
            )
        log("  PASS: Built 8/8 Godel + 8/8 Peak-LTO Clang binaries")

        # 4. Interleaved runtime + ru_minflt + parity
        log(f"\n[4/5] Running 8 benchmarks (interleaved median of {args.runs} runs + os.wait4 ru_minflt) ...")
        rows: List[Dict[str, Any]] = []
        for slug, desc in BENCHMARKS:
            gl_bin = tmp_dir / f"{slug}_gl"
            c_bin = tmp_dir / f"{slug}_c"
            gl_ck: List[int] = []
            c_ck: List[int] = []
            gl_ns: List[int] = []
            c_ns: List[int] = []
            gl_flt: List[int] = []
            c_flt: List[int] = []
            for r in range(args.runs):
                order = [("gl", gl_bin), ("c", c_bin)] if r % 2 == 0 else [("c", c_bin), ("gl", gl_bin)]
                for tag, bp in order:
                    out, minflt = run_with_rusage([str(bp)])
                    ck, ns = parse_result(out, slug)
                    if tag == "gl":
                        gl_ck.append(ck)
                        gl_ns.append(ns)
                        gl_flt.append(minflt)
                    else:
                        c_ck.append(ck)
                        c_ns.append(ns)
                        c_flt.append(minflt)
            if len(set(gl_ck)) != 1 or len(set(c_ck)) != 1 or gl_ck[0] != c_ck[0]:
                sys.exit(f"FAIL: checksum mismatch on {slug}: godel={gl_ck} clang={c_ck}")

            gl_sc = {"mmap": 0, "munmap": 0, "clock_gettime": 0}
            c_sc = {"mmap": 0, "munmap": 0, "clock_gettime": 0}
            if not args.no_strace:
                gl_sc = measure_strace_counts(gl_bin)
                c_sc = measure_strace_counts(c_bin)

            med_gl_ns = int(statistics.median(gl_ns))
            med_c_ns = int(statistics.median(c_ns))
            med_gl_flt = int(statistics.median(gl_flt))
            med_c_flt = int(statistics.median(c_flt))
            ratio = med_c_ns / max(med_gl_ns, 1)
            rows.append(
                {
                    "slug": slug,
                    "description": desc,
                    "vcs": proved_map[str((ALLOC_DIR / f"{slug}.gl").relative_to(ROOT))],
                    "checksum": str(gl_ck[0]),
                    "godel_ms": round(med_gl_ns / 1e6, 3),
                    "clang_ms": round(med_c_ns / 1e6, 3),
                    "ratio_godel_vs_clang": round(ratio, 4),
                    "godel_minflt": med_gl_flt,
                    "clang_minflt": med_c_flt,
                    "godel_syscalls": gl_sc,
                    "clang_syscalls": c_sc,
                }
            )

        # 5. Report table & optional strict page-fault gate
        log("\n[5/5] Results Table (ratio = Clang_ms / Godel_ms; > 1.00x means Godel faster):")
        hdr = (
            f"{'Benchmark':<34s} | {'GL ms':>8s} | {'C ms':>7s} | {'GL/C':>7s} | "
            f"{'GL flt':>8s} | {'C flt':>7s} | {'GL mm+un':>9s} | {'C mm+un':>7s} | {'GL clk':>7s} | {'C clk':>5s}"
        )
        log("  " + hdr)
        log("  " + "-" * len(hdr))
        strict_failures: List[str] = []
        for r in rows:
            gl_mm = r["godel_syscalls"]["mmap"] + r["godel_syscalls"]["munmap"]
            c_mm = r["clang_syscalls"]["mmap"] + r["clang_syscalls"]["munmap"]
            gl_clk = r["godel_syscalls"]["clock_gettime"]
            c_clk = r["clang_syscalls"]["clock_gettime"]
            ratio_str = (
                f"{r['ratio_godel_vs_clang']:.4f}x"
                if r["ratio_godel_vs_clang"] < 0.01
                else f"{r['ratio_godel_vs_clang']:5.2f}x"
            )
            log(
                f"  {r['slug']:<34s} | {r['godel_ms']:8.2f} | {r['clang_ms']:7.2f} | "
                f"{ratio_str:>7s} | {r['godel_minflt']:8d} | {r['clang_minflt']:7d} | "
                f"{gl_mm:9d} | {c_mm:7d} | {gl_clk:7d} | {c_clk:5d}"
            )
            if args.strict_pagefaults and r["godel_minflt"] >= args.max_minflt:
                strict_failures.append(
                    f"{r['slug']}: godel_minflt={r['godel_minflt']} >= {args.max_minflt}"
                )

        gm = geomean([r["ratio_godel_vs_clang"] for r in rows])
        tot_gl_flt = sum(r["godel_minflt"] for r in rows)
        tot_c_flt = sum(r["clang_minflt"] for r in rows)
        tot_gl_mm = sum(r["godel_syscalls"]["mmap"] + r["godel_syscalls"]["munmap"] for r in rows)
        tot_c_mm = sum(r["clang_syscalls"]["mmap"] + r["clang_syscalls"]["munmap"] for r in rows)
        tot_gl_clk = sum(r["godel_syscalls"]["clock_gettime"] for r in rows)
        tot_c_clk = sum(r["clang_syscalls"]["clock_gettime"] for r in rows)
        log("  " + "-" * len(hdr))
        log(
            f"  {'GEOMEAN / TOTAL (8 benchmarks)':<34s} | {'':>8s} | {'':>7s} | "
            f"{gm:6.2f}x | {tot_gl_flt:8d} | {tot_c_flt:7d} | "
            f"{tot_gl_mm:9d} | {tot_c_mm:7d} | {tot_gl_clk:7d} | {tot_c_clk:5d}"
        )
        log("  Checksum Parity: 8/8 BIT-EXACT")

        if args.json is not None:
            payload = {
                "suite": "pagefault_alloc_bench",
                "godel_version": godel_ver,
                "clang_version": clang_ver,
                "runs": args.runs,
                "geomean_godel_vs_clang": round(gm, 4),
                "total_godel_minflt": tot_gl_flt,
                "total_clang_minflt": tot_c_flt,
                "total_godel_mmap_munmap": tot_gl_mm,
                "total_clang_mmap_munmap": tot_c_mm,
                "total_godel_clock_gettime": tot_gl_clk,
                "total_clang_clock_gettime": tot_c_clk,
                "benchmarks": rows,
            }
            args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            log(f"\nWrote {args.json}")

        if strict_failures:
            log("\nFAIL (--strict-pagefaults):")
            for msg in strict_failures:
                log(f"  - {msg}")
            sys.exit(1)

        log("\nPASS: pagefault_alloc_bench (8/8 proved, 8/8 bit-exact parity)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
