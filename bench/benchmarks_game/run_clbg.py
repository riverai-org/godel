#!/usr/bin/env python3
"""Computer Language Benchmarks Game (`CLBG`) 10-Benchmark Verification & Runner.

Benchmark runner for `bench/benchmarks_game/`:
  1. Hygiene Gate:
       - `0` `! Div` effects across all 10 `.gl` files
       - `godel fmt --check` -> 0 diffs
       - `godel lint --strict` -> 0 warnings
  2. Formal Verification Gate:
       - Single-command batch `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`
       - Asserts 10/10 `100% PROVED+GKERNEL` (`0` open, `0` refuted, `0` slow)
  3. Build Timing:
       - Cold `--no-cache` sequential & parallel `godel build`
       - Warm cached sequential & parallel `godel build`
       - `--unchecked` `godel build` and Peak-LTO `clang -O3 -mcpu=native -mtune=native -flto -fomit-frame-pointer -fno-math-errno -fno-trapping-math -DNDEBUG -lm`
  4. Runtime Benchmarks (Sequential, Median of N Runs):
       - Parses `RESULT <slug> checksum=<u64> ns=<u64>`
       - Asserts 10/10 bit-exact `checksum=<u64>` equality across Godel checked,
         Godel `--unchecked`, and Peak-LTO `clang`
       - Writes `bench/benchmarks_game/results_clbg.json`

Usage:
  python3 bench/benchmarks_game/run_clbg.py
  python3 bench/benchmarks_game/run_clbg.py --runs 5 --json bench/benchmarks_game/results_clbg.json
  python3 bench/benchmarks_game/run_clbg.py --prove-only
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
CLBG_DIR = Path(__file__).resolve().parent
CREF_DIR = CLBG_DIR / "c_ref"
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
PROVE_LINE_RE = re.compile(
    r"^(bench/benchmarks_game/\S+\.gl):\s+PROVED\s+"
    r"\((\d+)/(\d+)\s+VCs\s+gkernel-checked,.*?(\d+)\s+ms\)"
)
PROVE_OK_RE = re.compile(
    r"^\[ok\]\s+(bench/benchmarks_game/\S+\.gl)\s+(\d+)\s+verified\s+\((\d+)\s+ms\)"
)

# Canonical 10-benchmark CLBG catalog: (slug, clbg_name, scale, description)
CLBG_CATALOG: List[Tuple[str, str, str, str]] = [
    (
        "clbg01_nbody",
        "n-body",
        "N = 500,000 steps (5 Jovian bodies)",
        "5-body Jovian solar-system symplectic integrator (`offset_momentum`, `advance(0.01)`, `energy()`)",
    ),
    (
        "clbg02_spectral_norm",
        "spectral-norm",
        "N = 500 (10 power iterations)",
        "Infinite matrix `A(i,j)` 10-iteration power method (`eval_AtA_times_u`, `sqrt(vBv/vv)`)",
    ),
    (
        "clbg03_fannkuch_redux",
        "fannkuch-redux",
        "N = 10 (3,628,800 perms)",
        "Pfannkuchen pancake flipping over all `10!` permutations (`checksum=73196`, `max_flips=38`)",
    ),
    (
        "clbg04_mandelbrot",
        "mandelbrot",
        "1,600 x 1,600 (50 iters)",
        "`1600x1600` 50-iter escape-time (`|z|^2 <= 4.0`) bit-packed PBM bitmap hashed via FNV-1a",
    ),
    (
        "clbg05_fasta",
        "fasta",
        "N = 250,000 (~2.54 MiB)",
        "LCG (`IM=139968`) ALU repeat + IUB & Homo sapiens cumulative DNA generator (60-char lines)",
    ),
    (
        "clbg06_reverse_complement",
        "reverse-complement",
        "~2.07 MiB x 15 passes",
        "128-entry case-preserving IUPAC complement table in-place multi-record FASTA reversal",
    ),
    (
        "clbg07_k_nucleotide",
        "k-nucleotide",
        "500,000 bases (k=1,2,3,4,6,12,18)",
        "2-bit DNA k-mer open-addressing hash-table frequency counter over FASTA sequence three",
    ),
    (
        "clbg08_binary_trees",
        "binary-trees",
        "min=4, max=15, stretch=16",
        "Bottom-up recursive heap-allocated binary tree allocation & `item_check` traversal (no arena)",
    ),
    (
        "clbg09_regex_redux",
        "regex-redux",
        "N = 100,000 (~1.02 MiB)",
        "FASTA strip + compiled DFA counting of 9 canonical DNA regexes + 5 sequential substitutions",
    ),
    (
        "clbg10_pidigits",
        "pidigits",
        "N = 1,500 digits of pi",
        "Gibbons unbounded LFT spigot streaming 1,500 digits of pi via pure multi-word `u32` big-int limbs",
    ),
]


def log(msg: str, to_stderr: bool = False) -> None:
    stream = sys.stderr if to_stderr else sys.stdout
    print(msg, file=stream, flush=True)


def run_cmd(
    cmd: Sequence[str],
    cwd: Path = ROOT,
    check: bool = True,
) -> subprocess.CompletedProcess:
    proc = subprocess.run(list(cmd), cwd=str(cwd), capture_output=True)
    if check and proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(1)
    return proc


def check_no_div(gl_files: Sequence[Path]) -> int:
    pat = re.compile(r"\bDiv\b")
    count = 0
    for p in gl_files:
        text = p.read_text(encoding="utf-8")
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for line in stripped.splitlines():
            code = re.sub(r"//.*", "", line)
            if pat.search(code):
                print(f"FAIL: forbidden `! Div` effect in {p}: {line}", file=sys.stderr)
                count += 1
    if count > 0:
        sys.exit(1)
    return count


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
            rp, proved, total, ms = (
                m.group(1),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
            )
            found[rp] = {"proved": proved, "total": total, "ms": ms}
    total_vcs = 0
    for rp in expected_rel_paths:
        if rp not in found:
            print(f"FAIL: missing PROVED summary for {rp} in prove output", file=sys.stderr)
            sys.exit(1)
        rec = found[rp]
        if rec["proved"] != rec["total"]:
            print(
                f"FAIL: incomplete proof for {rp}: {rec['proved']}/{rec['total']}",
                file=sys.stderr,
            )
            sys.exit(1)
        total_vcs += rec["total"]
    return found, total_vcs


def prove_batch(rel_paths: Sequence[str]) -> Tuple[float, Dict[str, Dict[str, int]], int]:
    t0 = time.monotonic()
    proc = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            os.environ.get("CLBG_SLOW_VC_MS", "500"),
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


def run_binary_median(bin_path: Path, slug: str, runs: int) -> Tuple[int, int, List[int]]:
    checksums: List[int] = []
    times_ns: List[int] = []
    for _ in range(runs):
        proc = run_cmd([str(bin_path)])
        out = proc.stdout.decode("utf-8", errors="replace")
        ck, ns = parse_result_line(out, slug)
        checksums.append(ck)
        times_ns.append(ns)
    if len(set(checksums)) != 1:
        raise RuntimeError(f"Non-deterministic checksum for {bin_path}: {checksums}")
    med = int(statistics.median(times_ns))
    return checksums[0], med, times_ns


def geomean(vals: Sequence[float]) -> float:
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def parallel_run_cmds(
    cmds: Sequence[Tuple[str, List[str]]], workers: int
) -> Tuple[float, Dict[str, float]]:
    per_item: Dict[str, float] = {}

    def _one(item: Tuple[str, List[str]]) -> Tuple[str, float]:
        key, cmd = item
        t0 = time.monotonic()
        run_cmd(cmd)
        return key, time.monotonic() - t0

    t_all0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for key, elapsed in ex.map(_one, cmds):
            per_item[key] = elapsed
    return time.monotonic() - t_all0, per_item


def collect_environment() -> Dict[str, Any]:
    godel_ver = run_cmd([GODEL, "version"]).stdout.decode("utf-8", errors="replace").strip()
    clang_ver = "unavailable"
    if shutil.which("clang"):
        clang_ver = (
            run_cmd(["clang", "--version"])
            .stdout.decode("utf-8", errors="replace")
            .splitlines()[0]
            .strip()
        )
    git_head = run_cmd(["git", "rev-parse", "--short", "HEAD"]).stdout.decode("utf-8", errors="replace").strip()
    git_branch = (
        run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        .stdout.decode("utf-8", errors="replace")
        .strip()
    )
    cpu_model = platform.processor() or platform.machine()
    try:
        lscpu = run_cmd(["lscpu"], check=False).stdout.decode("utf-8", errors="replace")
        for ln in lscpu.splitlines():
            if ln.startswith("Model name:"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count() or 1,
        "platform": platform.platform(),
        "godel_version": godel_ver,
        "clang_version": clang_ver,
        "clang_flags": " ".join(CLANG_PEAK_FLAGS + ["-lm"]),
        "git_head": git_head,
        "git_branch": git_branch,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_suite(
    runs: int,
    prove_only: bool,
    jobs: int,
    keep_bins: Optional[Path],
    log_stderr: bool,
) -> Dict[str, Any]:
    gl_files = [CLBG_DIR / f"{slug}.gl" for slug, _, _, _ in CLBG_CATALOG]
    c_files = [CREF_DIR / f"{slug}.c" for slug, _, _, _ in CLBG_CATALOG]
    for p in gl_files + c_files:
        if not p.exists():
            print(f"FAIL: missing benchmark source {p}", file=sys.stderr)
            sys.exit(1)
    rel_gl = [str(p.relative_to(ROOT)) for p in gl_files]

    log(f"=== [CLBG 1/4] Hygiene Gate ({len(CLBG_CATALOG)} files) ===", log_stderr)
    div_cnt = check_no_div(gl_files)
    log(f"  PASS [div ] {div_cnt} `! Div` effects across {len(gl_files)} files", log_stderr)
    run_cmd([GODEL, "fmt", "--check", *rel_gl])
    log(f"  PASS [fmt ] {len(gl_files)}/{len(gl_files)} files canonical (0 diffs)", log_stderr)
    run_cmd([GODEL, "lint", "--strict", *rel_gl])
    log(f"  PASS [lint] {len(gl_files)}/{len(gl_files)} files clean (0 warnings)", log_stderr)

    log(
        f"\n=== [CLBG 2/4] Batch Formal Verification ({len(CLBG_CATALOG)} files, `--no-cache --strict-slow --slow-vc-ms 500`) ===",
        log_stderr,
    )
    batch_wall_s, batch_per_file, total_vcs = prove_batch(rel_gl)
    log(
        f"  PASS [prove] {len(CLBG_CATALOG)}/{len(CLBG_CATALOG)} PROVED+GKERNEL "
        f"({total_vcs}/{total_vcs} VCs, 0 open, 0 refuted, 0 slow, {batch_wall_s:.3f}s single-cmd wall)",
        log_stderr,
    )

    payload: Dict[str, Any] = {
        "suite": "clbg_benchmarks_game",
        "environment": collect_environment(),
        "runs": runs,
        "hygiene": {
            "div_effects": div_cnt,
            "fmt_check_pass": True,
            "lint_strict_pass": True,
        },
        "proof": {
            "files": len(CLBG_CATALOG),
            "proved_files": len(CLBG_CATALOG),
            "total_vcs": total_vcs,
            "open_vcs": 0,
            "refuted_vcs": 0,
            "slow_vcs": 0,
            "single_batch_wall_s": round(batch_wall_s, 3),
            "sum_file_prove_ms": sum(v["ms"] for v in batch_per_file.values()),
        },
    }

    if prove_only:
        payload["benchmarks"] = [
            {
                "index": idx,
                "name": slug,
                "clbg_name": cname,
                "scale": scale,
                "description": desc,
                "vcs": batch_per_file[str((CLBG_DIR / f"{slug}.gl").relative_to(ROOT))]["total"],
                "prove_ms": batch_per_file[str((CLBG_DIR / f"{slug}.gl").relative_to(ROOT))]["ms"],
            }
            for idx, (slug, cname, scale, desc) in enumerate(CLBG_CATALOG, 1)
        ]
        return payload

    if not shutil.which("clang"):
        print("FAIL: clang not found on PATH", file=sys.stderr)
        sys.exit(1)

    if keep_bins is not None:
        keep_bins.mkdir(parents=True, exist_ok=True)
        tmpd = keep_bins
        cleanup_ctx = None
    else:
        cleanup_ctx = tempfile.TemporaryDirectory(prefix="clbg-bench-")
        tmpd = Path(cleanup_ctx.name)

    try:
        log(
            f"\n=== [CLBG 3/4] Build Timing (Sequential + {jobs}-Way Parallel Cold/Warm/Unchecked/Clang) ===",
            log_stderr,
        )
        # 1. Sequential cold (--no-cache) build
        cold_seq_times: Dict[str, float] = {}
        t_cold_seq0 = time.monotonic()
        for (slug, _, _, _), rp in zip(CLBG_CATALOG, rel_gl):
            tb0 = time.monotonic()
            run_cmd([GODEL, "build", "--no-cache", rp, "-o", str(tmpd / f"{slug}_cold_seq")])
            cold_seq_times[slug] = time.monotonic() - tb0
        cold_seq_total_s = time.monotonic() - t_cold_seq0
        log(
            f"  COLD sequential (--no-cache, {len(CLBG_CATALOG)} bins): {cold_seq_total_s:.2f}s "
            f"({cold_seq_total_s * 1000.0 / len(CLBG_CATALOG):.1f} ms/bin)",
            log_stderr,
        )

        # 2. Parallel cold (--no-cache) build
        cold_par_wall_s, _ = parallel_run_cmds(
            [
                (slug, [GODEL, "build", "--no-cache", rp, "-o", str(tmpd / f"{slug}_cold_par")])
                for (slug, _, _, _), rp in zip(CLBG_CATALOG, rel_gl)
            ],
            workers=jobs,
        )
        log(
            f"  COLD parallel ({jobs}w, {len(CLBG_CATALOG)} bins):         {cold_par_wall_s:.2f}s "
            f"({cold_seq_total_s / max(cold_par_wall_s, 1e-6):.2f}x parallel speedup)",
            log_stderr,
        )

        # 3. Prime build cache
        parallel_run_cmds(
            [
                (slug, [GODEL, "build", rp, "-o", str(tmpd / f"{slug}_prime")])
                for (slug, _, _, _), rp in zip(CLBG_CATALOG, rel_gl)
            ],
            workers=jobs,
        )

        # 4. Sequential warm cached build (also produces final checked binaries)
        warm_seq_times: Dict[str, float] = {}
        t_warm_seq0 = time.monotonic()
        for (slug, _, _, _), rp in zip(CLBG_CATALOG, rel_gl):
            tb0 = time.monotonic()
            run_cmd([GODEL, "build", rp, "-o", str(tmpd / f"{slug}_g")])
            warm_seq_times[slug] = time.monotonic() - tb0
        warm_seq_total_s = time.monotonic() - t_warm_seq0
        log(
            f"  WARM sequential (cached, {len(CLBG_CATALOG)} bins):     {warm_seq_total_s:.3f}s "
            f"({warm_seq_total_s * 1000.0 / len(CLBG_CATALOG):.2f} ms/bin, "
            f"{cold_seq_total_s / max(warm_seq_total_s, 1e-6):.1f}x cache speedup)",
            log_stderr,
        )

        # 5. Parallel warm cached build
        warm_par_wall_s, _ = parallel_run_cmds(
            [
                (slug, [GODEL, "build", rp, "-o", str(tmpd / f"{slug}_warm_par")])
                for (slug, _, _, _), rp in zip(CLBG_CATALOG, rel_gl)
            ],
            workers=jobs,
        )
        log(
            f"  WARM parallel ({jobs}w, {len(CLBG_CATALOG)} bins):         {warm_par_wall_s:.3f}s",
            log_stderr,
        )

        # 6. --unchecked and Peak-LTO clang builds
        unc_seq_times: Dict[str, float] = {}
        t_unc0 = time.monotonic()
        for (slug, _, _, _), rp in zip(CLBG_CATALOG, rel_gl):
            tb0 = time.monotonic()
            run_cmd([GODEL, "build", "--unchecked", "--no-cache", rp, "-o", str(tmpd / f"{slug}_u")])
            unc_seq_times[slug] = time.monotonic() - tb0
        unc_seq_total_s = time.monotonic() - t_unc0

        clang_seq_times: Dict[str, float] = {}
        t_c0 = time.monotonic()
        for (slug, _, _, _), cp in zip(CLBG_CATALOG, c_files):
            tb0 = time.monotonic()
            run_cmd(["clang", *CLANG_PEAK_FLAGS, str(cp), "-lm", "-o", str(tmpd / f"{slug}_c")])
            clang_seq_times[slug] = time.monotonic() - tb0
        clang_seq_total_s = time.monotonic() - t_c0
        log(
            f"  UNCHECKED seq ({len(CLBG_CATALOG)} bins): {unc_seq_total_s:.2f}s | "
            f"CLANG Peak-LTO seq ({len(CLBG_CATALOG)} bins): {clang_seq_total_s:.2f}s",
            log_stderr,
        )

        if keep_bins is not None:
            for slug, _, _, _ in CLBG_CATALOG:
                for suf in ("_cold_seq", "_cold_par", "_prime", "_warm_par"):
                    p = tmpd / f"{slug}{suf}"
                    if p.exists():
                        p.unlink()

        log(
            f"\n=== [CLBG 4/4] Runtime Benchmarks (Sequential, Median of {runs} Runs, Exact Checksum Gate) ===",
            log_stderr,
        )
        rows: List[Dict[str, Any]] = []
        for idx, (slug, cname, scale, desc) in enumerate(CLBG_CATALOG, 1):
            rp = str((CLBG_DIR / f"{slug}.gl").relative_to(ROOT))
            ck_g, ns_g, raw_g = run_binary_median(tmpd / f"{slug}_g", slug, runs)
            ck_u, ns_u, raw_u = run_binary_median(tmpd / f"{slug}_u", slug, runs)
            ck_c, ns_c, raw_c = run_binary_median(tmpd / f"{slug}_c", slug, runs)
            if not (ck_g == ck_u == ck_c):
                print(
                    f"FAIL: checksum mismatch on {slug}: checked={ck_g} unchecked={ck_u} clang={ck_c}",
                    file=sys.stderr,
                )
                sys.exit(1)
            ratio_g = ns_c / max(ns_g, 1)
            ratio_u = ns_c / max(ns_u, 1)
            tax_pct = ((ns_g - ns_u) / max(ns_u, 1)) * 100.0
            log(
                f"  [{idx:02d}/{len(CLBG_CATALOG):02d}] {slug:26s} | "
                f"G={ns_g/1e6:7.2f}ms  U={ns_u/1e6:7.2f}ms  C={ns_c/1e6:7.2f}ms | "
                f"G/C={ratio_g:5.2f}x  U/C={ratio_u:5.2f}x | tax={tax_pct:+5.1f}% | ck={ck_g}",
                log_stderr,
            )
            rows.append(
                {
                    "index": idx,
                    "name": slug,
                    "clbg_name": cname,
                    "scale": scale,
                    "description": desc,
                    "vcs": batch_per_file[rp]["total"],
                    "prove_ms": batch_per_file[rp]["ms"],
                    "build_cold_s": round(cold_seq_times[slug], 4),
                    "build_warm_s": round(warm_seq_times[slug], 4),
                    "build_unchecked_s": round(unc_seq_times[slug], 4),
                    "build_clang_s": round(clang_seq_times[slug], 4),
                    "checksum": str(ck_g),
                    "checksum_exact": True,
                    "godel_checked_ns": ns_g,
                    "godel_unchecked_ns": ns_u,
                    "clang_o3_ns": ns_c,
                    "godel_checked_ms": round(ns_g / 1e6, 4),
                    "godel_unchecked_ms": round(ns_u / 1e6, 4),
                    "clang_o3_ms": round(ns_c / 1e6, 4),
                    "godel_checked_runs_ns": raw_g,
                    "godel_unchecked_runs_ns": raw_u,
                    "clang_o3_runs_ns": raw_c,
                    "checked_vs_clang": round(ratio_g, 4),
                    "unchecked_vs_clang": round(ratio_u, 4),
                    "checked_tax_pct": round(tax_pct, 2),
                }
            )
    finally:
        if cleanup_ctx is not None:
            cleanup_ctx.cleanup()

    g_ratios = [r["checked_vs_clang"] for r in rows]
    u_ratios = [r["unchecked_vs_clang"] for r in rows]
    tax_ratios = [r["godel_checked_ns"] / max(r["godel_unchecked_ns"], 1) for r in rows]
    tax_pcts = [r["checked_tax_pct"] for r in rows]

    payload["build"] = {
        "jobs": jobs,
        "cold_seq_total_s": round(cold_seq_total_s, 4),
        "cold_seq_avg_ms": round(cold_seq_total_s * 1000.0 / len(CLBG_CATALOG), 2),
        "cold_par_wall_s": round(cold_par_wall_s, 4),
        "warm_seq_total_s": round(warm_seq_total_s, 4),
        "warm_seq_avg_ms": round(warm_seq_total_s * 1000.0 / len(CLBG_CATALOG), 2),
        "warm_par_wall_s": round(warm_par_wall_s, 4),
        "unchecked_seq_total_s": round(unc_seq_total_s, 4),
        "clang_seq_total_s": round(clang_seq_total_s, 4),
        "cache_speedup_seq": round(cold_seq_total_s / max(warm_seq_total_s, 1e-6), 2),
    }
    payload["summary"] = {
        "count": len(rows),
        "checksum_matches": len(rows),
        "total_vcs": total_vcs,
        "geomean_checked_vs_clang": round(geomean(g_ratios), 4),
        "geomean_unchecked_vs_clang": round(geomean(u_ratios), 4),
        "median_checked_vs_clang": round(statistics.median(g_ratios), 4),
        "median_unchecked_vs_clang": round(statistics.median(u_ratios), 4),
        "geomean_checked_tax_pct": round((geomean(tax_ratios) - 1.0) * 100.0, 2),
        "median_checked_tax_pct": round(statistics.median(tax_pcts), 2),
        "checked_wins_vs_clang": sum(1 for v in g_ratios if v >= 1.0),
        "unchecked_wins_vs_clang": sum(1 for v in u_ratios if v >= 1.0),
        "min_checked_vs_clang": round(min(g_ratios), 4),
        "max_checked_vs_clang": round(max(g_ratios), 4),
        "min_unchecked_vs_clang": round(min(u_ratios), 4),
        "max_unchecked_vs_clang": round(max(u_ratios), 4),
    }
    payload["benchmarks"] = rows

    log(
        f"\n=== [CLBG SUMMARY] 10/10 PROVED+GKERNEL ({total_vcs} VCs, {batch_wall_s:.2f}s) | "
        f"10/10 BIT-EXACT | Geomean Checked/Clang={payload['summary']['geomean_checked_vs_clang']:.4f}x | "
        f"Unchecked/Clang={payload['summary']['geomean_unchecked_vs_clang']:.4f}x | "
        f"Tax={payload['summary']['geomean_checked_tax_pct']:+.2f}% ===",
        log_stderr,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="CLBG 10-benchmark verification & benchmark runner")
    ap.add_argument("--runs", type=int, default=5, help="Measured runs per binary (median reported)")
    ap.add_argument("--jobs", type=int, default=min(10, os.cpu_count() or 4), help="Parallel build workers")
    ap.add_argument("--prove-only", action="store_true", help="Run hygiene and proof gates only")
    ap.add_argument("--keep-bins", type=Path, default=None, help="Keep built binaries in this directory")
    ap.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Write JSON results to PATH (or stdout if omitted)",
    )
    args = ap.parse_args()

    log_stderr = args.json == "-"
    data = run_suite(
        runs=args.runs,
        prove_only=args.prove_only,
        jobs=args.jobs,
        keep_bins=args.keep_bins,
        log_stderr=log_stderr,
    )
    if args.json == "-":
        print(json.dumps(data, indent=2))
    elif args.json is not None:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        log(f"Wrote {out_p}", log_stderr)


if __name__ == "__main__":
    main()
