#!/usr/bin/env python3
"""Diverse-48 CPU & Allocator Benchmark Suite Verification & Apples-to-Apples Runner.

48 diverse CPU benchmarks split cleanly into three partitions:
  - Part A (Naive-20, `naive/d01..d20_*.gl`): deliberately naive, untuned textbook
    programs (0 manual SIMD, 0 manual unrolling, 0 SWAR tricks) paired 1:1 against
    equally clean textbook C (`c_ref/d01..d20_*.c`).
  - Part B (Idiomatic-20, `idiomatic/d21..d40_*.gl`): idiomatic, user-optimized
    Godel programs (`std.seq`, `Zone<G>`/`ZRef`,
    Perceus `Vec.into_filter_map`, power-of-two `requires`, SoA layout) paired 1:1
    against equally structured idiomatic C (`c_ref/d21..d40_*.c`).
  - Part C (Alloc/Runtime-8, `alloc/d41..d48_*.gl`): allocator, `> 64 KiB` churn,
    64 KiB slab-superblock waves, 8-thread `mmap_lock`, and monotonic-clock
    interleave benchmarks paired 1:1 against Peak-LTO C (`c_ref/d41..d48_*.c`).

Rigor & Quality Gates:
  1. Hygiene Gate:
       - `0` `! Div` effects, `0` `axiom` declarations, `0` `sorry` placeholders
       - `godel fmt --check` -> 0 diffs
       - `godel lint --strict` -> 0 warnings
       - Peak-LTO `clang` compiles all selected `.c` files with `-Wall -Wextra -Werror`
  2. Formal Verification Gate:
       - Single-command batch `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`
       - Asserts N/N `100% PROVED+GKERNEL` (`0` open, `0` refuted, `0` slow)
  3. Interleaved Runtime Benchmarks (Sequential, Median of N Runs, default 5):
       - Single unified zero-trap Godel mode (`godel build --no-cache --unchecked`,
         gated on 100% `gkernel` formal verification) vs Peak-LTO Clang
       - Measures BOTH median wall-clock `ms` AND child `ru_minflt` minor page
         faults (`os.wait4` `rusage.ru_minflt` per child invocation)
       - Parses `RESULT <slug> checksum=<u64> ns=<u64>` and asserts N/N bit-exact
         `checksum=<u64>` parity across every run
       - Reports separate geomeans & minor-fault totals for Naive-20, Idiomatic-20,
         Alloc/Runtime-8, and Combined-48
       - Writes `bench/diverse40/results_diverse40.json`

Usage:
  python3 bench/diverse40/run_diverse40.py
  python3 bench/diverse40/run_diverse40.py --filter d4 --runs 3
  python3 bench/diverse40/run_diverse40.py --part alloc --runs 5
  python3 bench/diverse40/run_diverse40.py --prove-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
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
SUITE_DIR = Path(__file__).resolve().parent
NAIVE_DIR = SUITE_DIR / "naive"
IDIOMATIC_DIR = SUITE_DIR / "idiomatic"
ALLOC_DIR = SUITE_DIR / "alloc"
CREF_DIR = SUITE_DIR / "c_ref"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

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

RESULT_RE = re.compile(r"^RESULT\s+(\S+)\s+checksum=(\d+)\s+ns=(\d+)\s*$")
PROVE_OK_RE = re.compile(
    r"^\[ok\]\s+(bench/diverse40/\S+\.gl)\s+(\d+)\s+verified\s+\((\d+)\s+ms\)"
)
PROVE_LINE_RE = re.compile(
    r"^(bench/diverse40/\S+\.gl):\s+PROVED\s+"
    r"\((\d+)/(\d+)\s+VCs\s+gkernel-checked,.*?(\d+)\s+ms\)"
)

# (slug, part, category, scale, description)
CATALOG: List[Tuple[str, str, str, str, str]] = [
    # Part A — Naive-20 (d01..d20)
    ("d01_seidel_2d_naive", "naive", "PolyBench", "N=256, T=80", "2D Gauss-Seidel 9-point in-place wavefront stencil"),
    ("d02_floyd_warshall_naive", "naive", "PolyBench", "N=256 x 3 rounds", "Textbook triple-loop all-pairs shortest paths (i32)"),
    ("d03_lu_decomp_naive", "naive", "PolyBench", "N=256 x 6 rounds", "Gaussian LU decomposition with variable-trip inner loops (f64)"),
    ("d04_gramschmidt_naive", "naive", "PolyBench", "256x192 x 2 rounds", "Modified Gram-Schmidt QR orthogonalization (f64)"),
    ("d05_adi_stencil_naive", "naive", "PolyBench", "N=256, T=25", "Alternating Direction Implicit (ADI) tridiagonal Thomas sweep"),
    ("d06_pagerank_csr_naive", "naive", "Graph/CoreMark", "N=100k, 12 iters", "Pull-based CSR sparse PageRank indirect gather"),
    ("d07_dijkstra_heap_naive", "naive", "Graph/CoreMark", "N=32k, 6 sources", "Binary min-heap SSSP on weighted sparse CSR graph"),
    ("d08_bfs_frontier_naive", "naive", "Graph/CoreMark", "N=65k, 16 sources", "Top-down queue BFS level-by-level traversal"),
    ("d09_coremark_statemachine_list", "naive", "Graph/CoreMark", "1,200 iters", "CoreMark-style linked-list search/sort + 8-state numeric FSM + 4x4 int matrix"),
    ("d10_dpll_sat_naive", "naive", "SAT/VM/AST", "24 hard 3-SAT (N=40)", "Naive full-clause-scan unit propagation + iterative DPLL backtracking"),
    ("d11_bytecode_vm_naive", "naive", "SAT/VM/AST", "24 opcodes, 3 progs", "24-opcode stack/register bytecode VM running fib + sieve + array sum"),
    ("d12_recursive_ast_eval_naive", "naive", "SAT/VM/AST", "50k AST evals", "Heap-allocated recursive `enum Expr` tree-walk evaluator vs C tagged union"),
    ("d13_biquad_iir_cascade_naive", "naive", "DSP/Comp/Ray/DP", "1M samples x 4 stages", "4-stage cascaded Biquad IIR audio filter (tight FP recurrence)"),
    ("d14_dct8x8_jpeg_naive", "naive", "DSP/Comp/Ray/DP", "8,192 8x8 blocks", "Naive 4-nested 2D 8x8 JPEG DCT + quantization"),
    ("d15_huffman_bitstream_naive", "naive", "DSP/Comp/Ray/DP", "1.2M symbols", "Bit-by-bit canonical Huffman tree decode"),
    ("d16_bvh_raytrace_naive", "naive", "DSP/Comp/Ray/DP", "256 tris, 4x128x128 rays", "AoS 3D BVH AABB slab + Moller-Trumbore ray-triangle tracer"),
    ("d17_smith_waterman_dp_naive", "naive", "DSP/Comp/Ray/DP", "1024x1024 x 8 rounds", "Local DNA sequence alignment 2D Smith-Waterman DP"),
    ("d18_grid_astar_naive", "naive", "DSP/Comp/Ray/DP", "128x128 grid, 640 queries", "2D obstacle-grid A* pathfinding with Manhattan heuristic"),
    ("d19_interval_merge_sort_naive", "naive", "DSP/Comp/Ray/DP", "100k intervals x 2", "Bottom-up merge sort & linear merge of 100k `(start, end)` intervals"),
    ("d20_nqueens_backtrack_naive", "naive", "DSP/Comp/Ray/DP", "N=13 (73,712 sols)", "Textbook array-based recursive N-Queens backtracking"),
    # Part B — Idiomatic-20 (d21..d40)
    ("d21_clickbench_filter_agg_seq", "idiomatic", "Analytics (`std.seq`)", "2M rows x 4 rounds", "ClickBench multi-predicate `.filter().fold2()` + `.zip().map().sum()`"),
    ("d22_clickbench_group_by_seq", "idiomatic", "Analytics (`std.seq`)", "1M rows x 5 rounds", "Power-of-two `requires` hash-table `GROUP BY` + `std.seq` `.fold2()` rollup"),
    ("d23_zone_arena_ast_eval", "idiomatic", "Arenas (`Zone<G>`)", "50k AST evals", "`Zone<AstTag>` + `ZRef<AstTag, Expr>` arena AST vs C flat bump-arena pool"),
    ("d24_myers_bitparallel_edist", "idiomatic", "Bit-Parallel/Codec", "16x262k DNA bases", "64-bit Myers bit-parallel Levenshtein edit distance"),
    ("d25_table_huffman_lut12", "idiomatic", "Bit-Parallel/Codec", "4M symbols", "12-bit table-driven Huffman decode (`requires lut.len == 4096`)"),
    ("d26_fse_ans_decode", "idiomatic", "Bit-Parallel/Codec", "6M symbols", "`zstd`-style 2-way interleaved FSE (tANS) state-table decode (log=11)"),
    ("d27_egraph_union_find", "idiomatic", "Compilers/SAT/NFA", "32k enodes x 10 rounds", "Path-halving Union-Find + power-of-two hashcons e-graph congruence closure"),
    ("d28_pikevm_thompson_nfa", "idiomatic", "Compilers/SAT/NFA", "4M bytes, 32 states", "Thompson NFA PikeVM bitset simulation with `std.seq` `.fold()`"),
    ("d29_sat_2watched_literals", "idiomatic", "Compilers/SAT/NFA", "180 hard 3-SAT (N=44)", "2-watched-literal SAT solver with per-literal watch lists"),
    ("d30_bvh_soa_packet_ray", "idiomatic", "Geometry/Media/Graph", "256 tris, 4x128x128 rays", "SoA BVH + precomputed SoA triangle edges + 4-ray packet traversal"),
    ("d31_monotone_convex_hull", "idiomatic", "Geometry/Media/Graph", "100k pts x 2 rounds", "Andrew's monotone chain 2D convex hull + `std.seq` `.fold2()` area/perim"),
    ("d32_hadamard_satd_8x8", "idiomatic", "Geometry/Media/Graph", "200k 8x8 blocks", "Video codec separable 8x8 Walsh-Hadamard SATD + `std.seq` `.map().sum()`"),
    ("d33_shiloach_vishkin_cc", "idiomatic", "Geometry/Media/Graph", "131k nodes, 524k edges x 4", "Shiloach-Vishkin edge-hooking + pointer-jumping CC + `std.seq` `.fold2()`"),
    ("d34_direction_opt_bfs", "idiomatic", "Geometry/Media/Graph", "N=65k, 16 sources", "Beamer's direction-optimizing BFS (top-down + 64-bit bitmap bottom-up)"),
    ("d35_tiled_floyd_warshall", "idiomatic", "Geometry/Media/Graph", "N=256 (16x16 tiles) x 3", "Venkataraman 3-phase cache-blocked 16x16 tiled Floyd-Warshall + `std.seq`"),
    ("d36_separable_dct8x8_aan", "idiomatic", "Media/Search/Data", "131k 8x8 blocks", "Separable AAN fast 8x8 JPEG DCT + fused quant + `std.seq` `.sum()`"),
    ("d37_bitboard_nqueens", "idiomatic", "Media/Search/Data", "N=14 (365,596 sols)", "Bitboard N-Queens with LSB isolation (`avail & (0 -% avail)`)"),
    ("d38_pratt_bytecode_compiler", "idiomatic", "Media/Search/Data", "120k expressions", "Pratt precedence-climbing parser + flat bytecode compiler + stack VM"),
    ("d39_columnar_rle_bitpack_seq", "idiomatic", "Media/Search/Data", "2M ints x 6 rounds", "Parquet-style RLE + 4-bit bit-pack decode + `std.seq` `.zip().map().sum()`"),
    ("d40_csv_numeric_rollup_seq", "idiomatic", "Media/Search/Data", "300k CSV rows x 3", "Columnar CSV parser + Perceus `Vec.into_filter_map` + `std.seq` `.fold2()`"),
    # Part C — Alloc/Runtime-8 (d41..d48)
    ("d41_vec_growth_churn_512k", "alloc", "Allocator (`>64K`)", "200 rounds x 384..512 KiB", "Dynamic `Vec<u64>` push growth churn with overlapping live previous generation"),
    ("d42_compiler_pass_arena_1m", "alloc", "Allocator (`>64K`)", "120 passes x 1.06 MiB", "Compiler-pass 3-table IR churn (`nodes` 320K + `edges` 256K + `out_ir` 512K)"),
    ("d43_hashmap_rehash_storm", "alloc", "Allocator (`>64K`)", "100 rounds, 4k->65k (1 MiB)", "Open-addressed hash table doubling rehash storm with two live generations"),
    ("d44_streaming_frame_scratch_512k", "alloc", "Allocator (`>64K`)", "250 frames x 192..640 KiB", "Streaming codec variable-size decode + scratch buffers with 2-frame window"),
    ("d45_sawtooth_mixed_large", "alloc", "Allocator (`>64K`)", "400 repls, 8x 96..1344 KiB", "Sawtooth ring of 8 live non-power-of-two large buffers (96..1344 KiB)"),
    ("d46_slab_superblock_wave_64k", "alloc", "Slab (`64K` wave)", "60 waves x 2048x2 KiB (4 MiB)", "`Vec<Vec<u64>>` wave churn of 2,048 x 2 KiB chunks + cross-chunk stencil"),
    ("d47_multithread_mmap_lock_8t", "alloc", "Multicore (`mmap_lock`)", "8 threads x 150x(160K+320K)", "8-thread parallel `Task.with_workers(8)` 160 KiB + 320 KiB churn vs pthreads"),
    ("d48_monotonic_clock_interleave", "alloc", "Clock + Alloc", "200k `clock_ns` + 200x96 KiB", "200,000 monotonic `clock_ns()` queries interleaved with 96 KiB scratch buffers"),
]


def log(msg: str, to_stderr: bool = False) -> None:
    print(msg, file=sys.stderr if to_stderr else sys.stdout, flush=True)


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


def run_cmd_with_rusage(cmd: Sequence[str], cwd: Path = ROOT) -> Tuple[str, int, int]:
    """Run a child executable and collect exact per-child `ru_minflt` via `os.wait4`."""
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
    _, status, rusage = os.wait4(proc.pid, 0)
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
    return stdout, int(rusage.ru_minflt), int(rusage.ru_majflt)


def gl_path_for(slug: str, part: str) -> Path:
    if part == "naive":
        return NAIVE_DIR / f"{slug}.gl"
    if part == "idiomatic":
        return IDIOMATIC_DIR / f"{slug}.gl"
    if part == "alloc":
        return ALLOC_DIR / f"{slug}.gl"
    raise ValueError(f"Unknown part: {part}")


def check_hygiene(gl_files: Sequence[Path]) -> Tuple[int, int, int]:
    div_pat = re.compile(r"\bDiv\b")
    axiom_pat = re.compile(r"^\s*axiom\b")
    sorry_pat = re.compile(r"\bsorry\b")
    div_hits = 0
    axiom_hits = 0
    sorry_hits = 0
    for p in gl_files:
        text = p.read_text(encoding="utf-8")
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for line in stripped.splitlines():
            code = re.sub(r"//.*", "", line)
            if div_pat.search(code):
                print(f"FAIL: forbidden `! Div` in {p}: {line}", file=sys.stderr)
                div_hits += 1
            if axiom_pat.search(code):
                print(f"FAIL: forbidden `axiom` in {p}: {line}", file=sys.stderr)
                axiom_hits += 1
            if sorry_pat.search(code):
                print(f"FAIL: forbidden `sorry` in {p}: {line}", file=sys.stderr)
                sorry_hits += 1
    if div_hits > 0 or axiom_hits > 0 or sorry_hits > 0:
        sys.exit(1)
    return div_hits, axiom_hits, sorry_hits


def parse_prove_output(
    stdout: str, expected_rel_paths: Sequence[str]
) -> Tuple[Dict[str, Dict[str, int]], int]:
    found: Dict[str, Dict[str, int]] = {}
    for line in stdout.splitlines():
        s = line.strip()
        m_ok = PROVE_OK_RE.match(s)
        if m_ok:
            rp, vcs, ms = m_ok.group(1), int(m_ok.group(2)), int(m_ok.group(3))
            found[rp] = {"proved": vcs, "total": vcs, "ms": ms}
            continue
        m = PROVE_LINE_RE.match(s)
        if m:
            rp, proved, total, ms = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            found[rp] = {"proved": proved, "total": total, "ms": ms}
    total_vcs = 0
    for rp in expected_rel_paths:
        if rp not in found:
            print(f"FAIL: missing PROVED summary for {rp}", file=sys.stderr)
            sys.exit(1)
        rec = found[rp]
        if rec["proved"] != rec["total"]:
            print(f"FAIL: incomplete proof for {rp}: {rec['proved']}/{rec['total']}", file=sys.stderr)
            sys.exit(1)
        total_vcs += rec["total"]
    return found, total_vcs


def prove_batch(godel_bin: str, rel_paths: Sequence[str]) -> Tuple[float, Dict[str, Dict[str, int]], int]:
    t0 = time.monotonic()
    proc = run_cmd(
        [
            godel_bin,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            os.environ.get("DIVERSE40_SLOW_VC_MS", "500"),
            "--max-vc-ms",
            "2000",
            *rel_paths,
        ]
    )
    wall_s = time.monotonic() - t0
    stdout = proc.stdout.decode("utf-8", errors="replace")
    per_file, total_vcs = parse_prove_output(stdout, rel_paths)
    return wall_s, per_file, total_vcs


def parse_result_line(output: str, expected_slug: str) -> Tuple[int, int]:
    for line in output.splitlines():
        m = RESULT_RE.match(line.strip())
        if m:
            slug, csum, ns = m.group(1), int(m.group(2)), int(m.group(3))
            if slug != expected_slug:
                raise RuntimeError(f"Slug mismatch: expected {expected_slug}, got {slug}")
            return csum, ns
    raise RuntimeError(f"Missing RESULT line for {expected_slug}:\n{output}")


def run_interleaved_pair(
    bin_gl: Path, bin_c: Path, slug: str, runs: int
) -> Dict[str, Any]:
    gl_ck: List[int] = []
    c_ck: List[int] = []
    gl_ns: List[int] = []
    c_ns: List[int] = []
    gl_minflt: List[int] = []
    c_minflt: List[int] = []
    for r in range(runs):
        order = [("gl", bin_gl), ("c", bin_c)] if r % 2 == 0 else [("c", bin_c), ("gl", bin_gl)]
        for tag, bp in order:
            out, minflt, _ = run_cmd_with_rusage([str(bp)])
            ck, ns = parse_result_line(out, slug)
            if tag == "gl":
                gl_ck.append(ck)
                gl_ns.append(ns)
                gl_minflt.append(minflt)
            else:
                c_ck.append(ck)
                c_ns.append(ns)
                c_minflt.append(minflt)
    if len(set(gl_ck)) != 1 or len(set(c_ck)) != 1:
        raise RuntimeError(f"Non-deterministic checksum for {slug}: godel={gl_ck} clang={c_ck}")
    if gl_ck[0] != c_ck[0]:
        raise RuntimeError(
            f"CHECKSUM MISMATCH for {slug}: godel={gl_ck[0]} clang={c_ck[0]}"
        )
    return {
        "checksum": gl_ck[0],
        "godel_ns": int(statistics.median(gl_ns)),
        "clang_ns": int(statistics.median(c_ns)),
        "godel_minflt": int(statistics.median(gl_minflt)),
        "clang_minflt": int(statistics.median(c_minflt)),
        "godel_runs_ns": gl_ns,
        "clang_runs_ns": c_ns,
        "godel_runs_minflt": gl_minflt,
        "clang_runs_minflt": c_minflt,
    }


def geomean(vals: Sequence[float]) -> float:
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def summarize_group(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ratios = [r["ratio_godel_vs_clang"] for r in rows]
    total_gl_minflt = sum(r["godel_minflt"] for r in rows)
    total_c_minflt = sum(r["clang_minflt"] for r in rows)
    return {
        "count": len(rows),
        "geomean_godel_vs_clang": geomean(ratios),
        "median_godel_vs_clang": statistics.median(ratios),
        "wins_ge_1_00": sum(1 for v in ratios if v >= 1.0),
        "ge_0_90": sum(1 for v in ratios if v >= 0.90),
        "min_godel_vs_clang": min(ratios),
        "max_godel_vs_clang": max(ratios),
        "total_godel_minflt": total_gl_minflt,
        "total_clang_minflt": total_c_minflt,
        "max_godel_minflt": max(r["godel_minflt"] for r in rows),
    }


def parallel_run_cmds(
    cmds: Sequence[Tuple[str, List[str]]], workers: int
) -> Tuple[float, Dict[str, float]]:
    per_item: Dict[str, float] = {}

    def _one(item: Tuple[str, List[str]]) -> Tuple[str, float]:
        key, cmd = item
        t0 = time.monotonic()
        run_cmd(cmd)
        return key, time.monotonic() - t0

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for key, elapsed in ex.map(_one, cmds):
            per_item[key] = elapsed
    return time.monotonic() - t0, per_item


def collect_environment(godel_bin: str) -> Dict[str, Any]:
    godel_ver = run_cmd([godel_bin, "version"]).stdout.decode("utf-8", errors="replace").strip()
    clang_ver = run_cmd(["clang", "--version"]).stdout.decode("utf-8", errors="replace").splitlines()[0]
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "godel_bin": godel_bin,
        "godel_version": godel_ver,
        "godel_mode": "unified zero-trap (gkernel-proved + --unchecked)",
        "clang_version": clang_ver,
        "clang_flags": " ".join(CLANG_PEAK_FLAGS + ["-pthread", "-lm"]),
        "clang_warning_gate": "-Wall -Wextra -Werror",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def filter_catalog(
    pattern: Optional[str], part_filter: str
) -> List[Tuple[str, str, str, str, str]]:
    selected = list(CATALOG)
    if part_filter != "all":
        selected = [row for row in selected if row[1] == part_filter]
    if pattern:
        rx = re.compile(pattern)
        selected = [row for row in selected if rx.search(row[0])]
    if not selected:
        print(f"FAIL: no benchmarks matched --part={part_filter!r} --filter={pattern!r}", file=sys.stderr)
        sys.exit(2)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Diverse-48 CPU & Allocator Benchmark Suite Runner")
    ap.add_argument("--godel", default=GODEL, help="Path to godel binary (default: ./bin/godel)")
    ap.add_argument("--runs", type=int, default=5, help="Interleaved runs per benchmark (default: 5)")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4), help="Parallel build workers")
    ap.add_argument(
        "--filter",
        default=None,
        help="Regex/substring filter on benchmark slug (e.g. --filter 'd4[1-8]' or --filter d4)",
    )
    ap.add_argument(
        "--part",
        choices=["all", "naive", "idiomatic", "alloc"],
        default="all",
        help="Run only one partition (default: all)",
    )
    ap.add_argument("--prove-only", action="store_true", help="Run hygiene + prove gates only")
    ap.add_argument(
        "--json",
        type=Path,
        default=SUITE_DIR / "results_diverse40.json",
        help="Output JSON results path",
    )
    args = ap.parse_args()

    selected = filter_catalog(args.filter, args.part)
    total_n = len(selected)
    gl_files = [gl_path_for(slug, part) for slug, part, _, _, _ in selected]
    c_files = [CREF_DIR / f"{slug}.c" for slug, _, _, _, _ in selected]
    rel_gl_paths = [str(p.relative_to(ROOT)) for p in gl_files]

    for p in [*gl_files, *c_files]:
        if not p.exists():
            print(f"FAIL: missing file {p}", file=sys.stderr)
            sys.exit(1)

    log(f"=== Diverse-48 Benchmark Suite ({total_n} selected | Unified Zero-Trap Godel vs Peak-LTO Clang) ===")
    env = collect_environment(args.godel)
    log(f"Godel: {env['godel_version']} ({env['godel_mode']})")
    log(f"Clang: {env['clang_version']} | flags: {env['clang_flags']}")

    # 1. Hygiene Gate
    log("\n[1/4] Hygiene Gate: 0 ! Div, 0 axioms, 0 sorry, godel fmt --check, godel lint --strict ...")
    div_hits, axiom_hits, sorry_hits = check_hygiene(gl_files)
    run_cmd([args.godel, "fmt", "--check", *rel_gl_paths])
    run_cmd([args.godel, "lint", "--strict", *rel_gl_paths])
    log(
        f"  PASS: {total_n}/{total_n} files clean "
        f"(`{div_hits}` ! Div, `{axiom_hits}` axioms, `{sorry_hits}` sorry, fmt=0 diffs, lint=0 warnings)"
    )

    # 2. Formal Verification Gate
    log("\n[2/4] Formal Verification Gate: godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 ...")
    prove_wall_s, prove_per_file, total_vcs = prove_batch(args.godel, rel_gl_paths)
    log(f"  PASS: {total_n}/{total_n} 100% PROVED+GKERNEL ({total_vcs} VCs in {prove_wall_s:.2f} s wall)")

    if args.prove_only:
        return

    # 3. Build Gate (Unified Zero-Trap Godel + Peak-LTO Clang with -Wall -Wextra -Werror)
    log(f"\n[3/4] Parallel Build ({args.workers} workers): Unified Zero-Trap Godel + Peak-LTO Clang ...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="diverse48_"))
    try:
        gl_cmds = [
            (
                slug,
                [
                    args.godel,
                    "build",
                    "--no-cache",
                    "--unchecked",
                    "-q",
                    str(gl_path_for(slug, part)),
                    "-o",
                    str(tmp_dir / f"{slug}_gl"),
                ],
            )
            for slug, part, _, _, _ in selected
        ]
        c_cmds = [
            (
                slug,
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
                ],
            )
            for slug, _, _, _, _ in selected
        ]
        gl_build_s, gl_build_map = parallel_run_cmds(gl_cmds, args.workers)
        c_build_s, c_build_map = parallel_run_cmds(c_cmds, args.workers)
        log(
            f"  PASS: Built {total_n}/{total_n} binaries "
            f"(Godel {gl_build_s:.2f}s, Peak-LTO Clang -Werror {c_build_s:.2f}s)"
        )

        # 4. Interleaved Runtime Execution, `ru_minflt` Page Faults, & Bit-Exact Parity
        log(
            f"\n[4/4] Running {total_n} benchmarks sequentially "
            f"(interleaved median of {args.runs} runs + per-child os.wait4 ru_minflt) ..."
        )
        results: List[Dict[str, Any]] = []
        for idx, (slug, part, cat, scale, desc) in enumerate(selected, 1):
            rp = str(gl_path_for(slug, part).relative_to(ROOT))
            m = run_interleaved_pair(
                tmp_dir / f"{slug}_gl",
                tmp_dir / f"{slug}_c",
                slug,
                args.runs,
            )
            ratio = m["clang_ns"] / max(m["godel_ns"], 1)
            row = {
                "index": idx,
                "slug": slug,
                "part": part,
                "category": cat,
                "scale": scale,
                "description": desc,
                "vcs": prove_per_file[rp]["total"],
                "prove_ms": prove_per_file[rp]["ms"],
                "godel_build_s": round(gl_build_map[slug], 3),
                "clang_build_s": round(c_build_map[slug], 3),
                "checksum": str(m["checksum"]),
                "godel_ns": m["godel_ns"],
                "clang_ns": m["clang_ns"],
                "godel_ms": round(m["godel_ns"] / 1e6, 3),
                "clang_ms": round(m["clang_ns"] / 1e6, 3),
                "ratio_godel_vs_clang": round(ratio, 4),
                "godel_minflt": m["godel_minflt"],
                "clang_minflt": m["clang_minflt"],
                "godel_runs_ns": m["godel_runs_ns"],
                "clang_runs_ns": m["clang_runs_ns"],
                "godel_runs_minflt": m["godel_runs_minflt"],
                "clang_runs_minflt": m["clang_runs_minflt"],
            }
            results.append(row)
            ratio_str = f"{ratio:.4f}x" if ratio < 0.01 else f"{ratio:5.2f}x"
            log(
                f"  [{idx:02d}/{total_n:02d}] {slug:<34s} ({part:<9s})  "
                f"gl={row['godel_ms']:8.2f}ms (flt={row['godel_minflt']:7d})  "
                f"c={row['clang_ms']:7.2f}ms (flt={row['clang_minflt']:6d})  "
                f"gl/C={ratio_str:>7s}  ck={row['checksum']}"
            )

        summary_groups: Dict[str, Any] = {}
        log("\n=== SUMMARY (ratio = Clang_ns / Godel_ns; > 1.00x means Godel faster) ===")
        for key, label, part_name in [
            ("naive20", "Naive-20 (d01..d20)     ", "naive"),
            ("idiomatic20", "Idiomatic-20 (d21..d40) ", "idiomatic"),
            ("alloc8", "Alloc/Runtime-8 (d41..48)", "alloc"),
        ]:
            part_rows = [r for r in results if r["part"] == part_name]
            if part_rows:
                sm = summarize_group(part_rows)
                summary_groups[key] = sm
                log(
                    f"  {label}: Godel/Clang={sm['geomean_godel_vs_clang']:.4f}x "
                    f"(med {sm['median_godel_vs_clang']:.4f}x, wins={sm['wins_ge_1_00']}/{sm['count']}, "
                    f">=0.90x={sm['ge_0_90']}/{sm['count']}) | "
                    f"minflt sum: GL={sm['total_godel_minflt']:,} vs C={sm['total_clang_minflt']:,}"
                )

        summary_all = summarize_group(results)
        summary_groups["combined"] = summary_all
        log(
            f"  Combined ({total_n:2d} benchmarks) : Godel/Clang={summary_all['geomean_godel_vs_clang']:.4f}x "
            f"(med {summary_all['median_godel_vs_clang']:.4f}x, wins={summary_all['wins_ge_1_00']}/{summary_all['count']}, "
            f">=0.90x={summary_all['ge_0_90']}/{summary_all['count']}) | "
            f"minflt sum: GL={summary_all['total_godel_minflt']:,} vs C={summary_all['total_clang_minflt']:,}"
        )

        payload = {
            "suite": "diverse48",
            "environment": env,
            "filter": args.filter,
            "part": args.part,
            "runs": args.runs,
            "hygiene": {
                "files": total_n,
                "div_effects": div_hits,
                "axioms": axiom_hits,
                "sorry_placeholders": sorry_hits,
                "fmt_clean": True,
                "lint_strict_clean": True,
                "clang_werror_clean": True,
            },
            "verification": {
                "files_proved": total_n,
                "total_vcs": total_vcs,
                "wall_s": round(prove_wall_s, 3),
                "strict_slow_ms": int(os.environ.get("DIVERSE40_SLOW_VC_MS", "500")),
            },
            "build_wall_s": {
                "godel_zero_trap_no_cache": round(gl_build_s, 3),
                "clang_peak_lto": round(c_build_s, 3),
            },
            "summary": summary_groups,
            "benchmarks": results,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        log(f"\nWrote {args.json}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
