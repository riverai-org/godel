#!/usr/bin/env python3
"""TechEmpower Framework Benchmarks (TFB) Verification, Build, & Benchmark Runner.

Unified CLI covering all 7 canonical TechEmpower CPU workloads (`tfb01`..`tfb07`):
  1. Hygiene gate: 0 `! Div` effects, `godel fmt --check`, `godel lint --strict`
  2. Single-command batch `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`
     asserting 7/7 `100% PROVED+GKERNEL`, 0 open, 0 refuted, 0 slow VCs
  3. Build timings: cold `--no-cache` (sequential & parallel), warm cached
     (sequential & parallel), `--unchecked`, and Peak-LTO `clang -O3 -mcpu=native -mtune=native -flto -fomit-frame-pointer -fno-math-errno -fno-trapping-math -DNDEBUG -lm`
  4. Median-of-N runtime & requests/sec measurements across Godel checked,
     Godel `--unchecked`, and Peak-LTO `clang`, asserting 7/7 bit-exact
     `checksum=<u64>` parity
  5. Writes machine-readable JSON results (`bench/techempower/results_tfb.json`)

Usage:
  python3 bench/techempower/run_tfb.py
  python3 bench/techempower/run_tfb.py --runs 5 --json bench/techempower/results_tfb.json
  python3 bench/techempower/run_tfb.py --prove-only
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
TFB_DIR = Path(__file__).resolve().parent
CREF_DIR = TFB_DIR / "c_ref"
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
    r"^(bench/techempower/\S+\.gl):\s+PROVED\s+"
    r"\((\d+)/(\d+)\s+VCs\s+gkernel-checked,.*?(\d+)\s+ms\)"
)
PROVE_OK_RE = re.compile(
    r"^\[ok\]\s+(bench/techempower/\S+\.gl)\s+(\d+)\s+verified\s+\((\d+)\s+ms\)"
)

# Canonical catalog of all 7 TechEmpower workloads:
# (slug, tfb_test, requests, ops_label, description)
TFB_CATALOG: List[Tuple[str, str, int, str, str]] = [
    (
        "tfb01_plaintext",
        "Test 6: Plaintext",
        800000,
        "50,000 × 16-deep pipelined HTTP/1.1 requests",
        "16-deep pipelined HTTP/1.1 GET /plaintext parser + Hello, World! wire serializer",
    ),
    (
        "tfb02_json",
        "Test 1: JSON",
        400000,
        "400,000 HTTP/1.1 requests",
        "HTTP/1.1 GET /json parser + RFC 8259 JSON escaper/serializer + dynamic Content-Length framing",
    ),
    (
        "tfb03_db_single",
        "Test 2: Single Query",
        300000,
        "300,000 HTTP/1.1 single-row lookups",
        "10,000-row World hash-indexed store + HTTP/1.1 GET /db lookup + JSON serialization",
    ),
    (
        "tfb04_queries_20",
        "Test 3: Multiple Queries",
        40000,
        "40,000 requests (~780K row lookups, queries=20 + clamps)",
        "HTTP/1.1 GET /queries?queries=<N> TFB-spec clamp + 20-row World lookups + JSON array",
    ),
    (
        "tfb05_fortunes",
        "Test 4: Fortunes",
        60000,
        "60,000 HTML renders (13-row UTF-8 sort + escape)",
        "Official 12+1 Fortunes UTF-8 sort + HTML escaping (& < > \" ') + HTML template framing",
    ),
    (
        "tfb06_updates_20",
        "Test 5: Updates",
        30000,
        "30,000 txns (~580K read+sort+WAL+write-back)",
        "HTTP/1.1 GET /updates?queries=20 read + deadlock-free id sort + WAL + World write-back",
    ),
    (
        "tfb07_cached_worlds",
        "Test 7: Cached Queries",
        15000,
        "15,000 requests (~1.47M LRU lookups, count=100)",
        "8,192-cap O(1) LRU cache (backward-shift HT + backing reload) + 100-row JSON array",
    ),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(cmd: Sequence[str], check: bool = True) -> subprocess.CompletedProcess[bytes]:
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and proc.returncode != 0:
        sys.stderr.write(f"FAIL command ({proc.returncode}): {' '.join(cmd)}\n")
        if proc.stdout:
            sys.stderr.write(proc.stdout.decode("utf-8", errors="replace"))
        if proc.stderr:
            sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
        sys.exit(proc.returncode)
    return proc


def check_no_div(gl_files: Sequence[Path]) -> int:
    pat = re.compile(r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)")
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


def parse_prove_output(stdout: str, expected_rel_paths: Sequence[str]) -> Tuple[Dict[str, Dict[str, int]], int]:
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
            print(f"FAIL: missing PROVED summary for {rp} in prove output", file=sys.stderr)
            sys.exit(1)
        rec = found[rp]
        if rec["proved"] != rec["total"]:
            print(f"FAIL: incomplete proof for {rp}: {rec['proved']}/{rec['total']}", file=sys.stderr)
            sys.exit(1)
        total_vcs += rec["total"]
    return found, total_vcs


def prove_batch(rel_paths: Sequence[str], slow_vc_ms: int, max_vc_ms: int) -> Tuple[float, Dict[str, Dict[str, int]], int]:
    t0 = time.monotonic()
    proc = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            str(slow_vc_ms),
            "--max-vc-ms",
            str(max_vc_ms),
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


def parallel_run_cmds(cmds: Sequence[Tuple[str, List[str]]], workers: int) -> Tuple[float, Dict[str, float]]:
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
        clang_ver = run_cmd(["clang", "--version"]).stdout.decode("utf-8", errors="replace").splitlines()[0].strip()
    git_head = run_cmd(["git", "rev-parse", "--short", "HEAD"]).stdout.decode("utf-8", errors="replace").strip()
    git_branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.decode("utf-8", errors="replace").strip()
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TechEmpower Framework Benchmarks (TFB) for Godel vs Clang -O3.")
    ap.add_argument("--runs", type=int, default=5, help="Measured runs per binary (default: 5)")
    ap.add_argument("--jobs", type=int, default=7, help="Parallel build worker threads (default: 7)")
    ap.add_argument("--slow-vc-ms", type=int, default=500, help="Slow-VC threshold in ms (default: 500)")
    ap.add_argument("--max-vc-ms", type=int, default=2000, help="Max per-VC cap in ms (default: 2000)")
    ap.add_argument("--prove-only", action="store_true", help="Run hygiene + prove gates only")
    ap.add_argument(
        "--json",
        type=Path,
        default=TFB_DIR / "results_tfb.json",
        help="Path to write JSON results (default: bench/techempower/results_tfb.json)",
    )
    ap.add_argument("--keep-bins", type=Path, default=None, help="Optional directory to preserve built binaries")
    args = ap.parse_args()

    gl_files = [TFB_DIR / f"{slug}.gl" for slug, _, _, _, _ in TFB_CATALOG]
    c_files = [CREF_DIR / f"{slug}.c" for slug, _, _, _, _ in TFB_CATALOG]
    for p in gl_files + c_files:
        if not p.exists():
            print(f"FAIL: missing benchmark source {p}", file=sys.stderr)
            sys.exit(1)
    rel_gl = [str(p.relative_to(ROOT)) for p in gl_files]

    env = collect_environment()

    log(f"=== [TFB 1/4] Hygiene Gate ({len(gl_files)} files) ===")
    div_cnt = check_no_div(gl_files)
    log(f"  PASS [div ] {div_cnt} `! Div` effects across {len(gl_files)} files")
    run_cmd([GODEL, "fmt", "--check", *rel_gl])
    log(f"  PASS [fmt ] {len(gl_files)}/{len(gl_files)} files canonical (0 diffs)")
    run_cmd([GODEL, "lint", "--strict", *rel_gl])
    log(f"  PASS [lint] {len(gl_files)}/{len(gl_files)} files clean (0 warnings)")

    log(
        f"\n=== [TFB 2/4] Batch Formal Verification ({len(gl_files)} files, "
        f"`--no-cache --strict-slow --slow-vc-ms {args.slow_vc_ms} --max-vc-ms {args.max_vc_ms}`) ==="
    )
    batch_wall_s, batch_per_file, total_vcs = prove_batch(rel_gl, args.slow_vc_ms, args.max_vc_ms)
    log(
        f"  PASS [prove] {len(gl_files)}/{len(gl_files)} PROVED+GKERNEL "
        f"({total_vcs}/{total_vcs} VCs, 0 open, 0 refuted, 0 slow, {batch_wall_s:.3f}s wall)"
    )

    payload: Dict[str, Any] = {
        "suite": "techempower_tfb7",
        "environment": env,
        "hygiene": {
            "div_effects": div_cnt,
            "fmt_check_pass": True,
            "lint_strict_pass": True,
        },
        "proof": {
            "files": len(gl_files),
            "proved_files": len(gl_files),
            "total_vcs": total_vcs,
            "open_vcs": 0,
            "refuted_vcs": 0,
            "slow_vcs": 0,
            "slow_vc_ms": args.slow_vc_ms,
            "max_vc_ms": args.max_vc_ms,
            "single_batch_wall_s": round(batch_wall_s, 3),
            "sum_file_prove_ms": sum(v["ms"] for v in batch_per_file.values()),
        },
    }

    if args.prove_only:
        payload["benchmarks"] = [
            {
                "name": slug,
                "tfb_test": tfb_test,
                "requests": reqs,
                "ops_label": ops_label,
                "description": desc,
                "vcs": batch_per_file[str((TFB_DIR / f"{slug}.gl").relative_to(ROOT))]["total"],
                "prove_ms": batch_per_file[str((TFB_DIR / f"{slug}.gl").relative_to(ROOT))]["ms"],
            }
            for slug, tfb_test, reqs, ops_label, desc in TFB_CATALOG
        ]
        if args.json:
            args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return

    if not shutil.which("clang"):
        print("FAIL: clang not found on PATH", file=sys.stderr)
        sys.exit(1)

    if args.keep_bins is not None:
        args.keep_bins.mkdir(parents=True, exist_ok=True)
        tmpd = args.keep_bins
        cleanup_ctx = None
    else:
        cleanup_ctx = tempfile.TemporaryDirectory(prefix="godel-tfb-")
        tmpd = Path(cleanup_ctx.name)

    try:
        log(f"\n=== [TFB 3/4] Build Timing (Cold/Warm/Unchecked/Clang, {args.jobs}-way parallel) ===")

        # 1. Cold sequential (--no-cache)
        cold_seq_times: Dict[str, float] = {}
        t0 = time.monotonic()
        for (slug, _, _, _, _), rp in zip(TFB_CATALOG, rel_gl):
            tb0 = time.monotonic()
            run_cmd([GODEL, "build", "--no-cache", rp, "-o", str(tmpd / f"{slug}_cold")])
            cold_seq_times[slug] = time.monotonic() - tb0
        cold_seq_s = time.monotonic() - t0
        log(f"  COLD sequential (--no-cache, 7 bins): {cold_seq_s:.3f}s ({cold_seq_s * 1000.0 / len(TFB_CATALOG):.1f} ms/bin)")

        # 2. Cold parallel (--no-cache)
        cold_par_s, _ = parallel_run_cmds(
            [
                (slug, [GODEL, "build", "--no-cache", rp, "-o", str(tmpd / f"{slug}_cold_par")])
                for (slug, _, _, _, _), rp in zip(TFB_CATALOG, rel_gl)
            ],
            workers=args.jobs,
        )
        log(f"  COLD parallel ({args.jobs}w, 7 bins):          {cold_par_s:.3f}s ({cold_seq_s / max(cold_par_s, 1e-6):.2f}x speedup)")

        # 3. Prime incremental cache
        parallel_run_cmds(
            [
                (slug, [GODEL, "build", rp, "-o", str(tmpd / f"{slug}_prime")])
                for (slug, _, _, _, _), rp in zip(TFB_CATALOG, rel_gl)
            ],
            workers=args.jobs,
        )

        # 4. Warm sequential (cached) — also produces checked binaries
        warm_seq_times: Dict[str, float] = {}
        t0 = time.monotonic()
        for (slug, _, _, _, _), rp in zip(TFB_CATALOG, rel_gl):
            tb0 = time.monotonic()
            run_cmd([GODEL, "build", rp, "-o", str(tmpd / f"{slug}_g")])
            warm_seq_times[slug] = time.monotonic() - tb0
        warm_seq_s = time.monotonic() - t0
        log(
            f"  WARM sequential (cached, 7 bins):     {warm_seq_s:.3f}s "
            f"({warm_seq_s * 1000.0 / len(TFB_CATALOG):.2f} ms/bin, {cold_seq_s / max(warm_seq_s, 1e-6):.1f}x speedup)"
        )

        # 5. Warm parallel (cached)
        warm_par_s, _ = parallel_run_cmds(
            [
                (slug, [GODEL, "build", rp, "-o", str(tmpd / f"{slug}_warm_par")])
                for (slug, _, _, _, _), rp in zip(TFB_CATALOG, rel_gl)
            ],
            workers=args.jobs,
        )
        log(f"  WARM parallel ({args.jobs}w, 7 bins):          {warm_par_s:.3f}s")

        # 6. Unchecked Godel builds
        unc_par_s, unc_times = parallel_run_cmds(
            [
                (slug, [GODEL, "build", "--no-cache", "--unchecked", rp, "-o", str(tmpd / f"{slug}_u")])
                for (slug, _, _, _, _), rp in zip(TFB_CATALOG, rel_gl)
            ],
            workers=args.jobs,
        )
        log(f"  UNCHECKED parallel ({args.jobs}w, 7 bins):     {unc_par_s:.3f}s")

        # 7. Peak-LTO Clang reference builds
        clang_par_s, clang_times = parallel_run_cmds(
            [
                (
                    slug,
                    [
                        "clang",
                        *CLANG_PEAK_FLAGS,
                        str(CREF_DIR / f"{slug}.c"),
                        "-o",
                        str(tmpd / f"{slug}_c"),
                        "-lm",
                    ],
                )
                for slug, _, _, _, _ in TFB_CATALOG
            ],
            workers=args.jobs,
        )
        log(f"  CLANG Peak-LTO ({args.jobs}w, 7 bins):       {clang_par_s:.3f}s")

        log(f"\n=== [TFB 4/4] Runtime Benchmark & Bit-Exact Parity (median of {args.runs} runs) ===")
        bench_rows: List[Dict[str, Any]] = []
        chk_ratios: List[float] = []
        unc_ratios: List[float] = []

        header = (
            f"{'Benchmark':<21} {'VCs':>4} {'Prove':>6} {'Chk(ms)':>8} {'Unc(ms)':>8} {'Clang(ms)':>9} "
            f"{'Chk/C':>6} {'Unc/C':>6} {'Tax':>7} {'Chk req/s':>11} {'Clang req/s':>11}"
        )
        log(header)
        log("-" * len(header))

        for (slug, tfb_test, reqs, ops_label, desc), rp in zip(TFB_CATALOG, rel_gl):
            ck_g, ns_g, runs_g = run_binary_median(tmpd / f"{slug}_g", slug, args.runs)
            ck_u, ns_u, runs_u = run_binary_median(tmpd / f"{slug}_u", slug, args.runs)
            ck_c, ns_c, runs_c = run_binary_median(tmpd / f"{slug}_c", slug, args.runs)

            if not (ck_g == ck_u == ck_c):
                print(
                    f"FAIL: checksum mismatch on {slug}: checked={ck_g} unchecked={ck_u} clang={ck_c}",
                    file=sys.stderr,
                )
                sys.exit(1)

            chk_ms = ns_g / 1e6
            unc_ms = ns_u / 1e6
            clg_ms = ns_c / 1e6
            r_chk = ns_c / max(ns_g, 1)
            r_unc = ns_c / max(ns_u, 1)
            tax_pct = (ns_g / max(ns_u, 1) - 1.0) * 100.0
            chk_rps = reqs / (ns_g / 1e9)
            unc_rps = reqs / (ns_u / 1e9)
            clg_rps = reqs / (ns_c / 1e9)

            chk_ratios.append(r_chk)
            unc_ratios.append(r_unc)

            pf = batch_per_file[rp]
            log(
                f"{slug:<21} {pf['total']:>4} {pf['ms']:>4}ms {chk_ms:>8.2f} {unc_ms:>8.2f} {clg_ms:>9.2f} "
                f"{r_chk:>5.2f}x {r_unc:>5.2f}x {tax_pct:>+6.1f}% {chk_rps:>11,.0f} {clg_rps:>11,.0f}"
            )

            bench_rows.append(
                {
                    "name": slug,
                    "tfb_test": tfb_test,
                    "requests": reqs,
                    "ops_label": ops_label,
                    "description": desc,
                    "vcs": pf["total"],
                    "prove_ms": pf["ms"],
                    "build_cold_s": round(cold_seq_times[slug], 4),
                    "build_warm_s": round(warm_seq_times[slug], 4),
                    "build_unchecked_s": round(unc_times[slug], 4),
                    "build_clang_s": round(clang_times[slug], 4),
                    "checksum": str(ck_g),
                    "parity_exact": True,
                    "checked_ns": ns_g,
                    "unchecked_ns": ns_u,
                    "clang_ns": ns_c,
                    "checked_ms": round(chk_ms, 3),
                    "unchecked_ms": round(unc_ms, 3),
                    "clang_ms": round(clg_ms, 3),
                    "checked_req_s": round(chk_rps, 1),
                    "unchecked_req_s": round(unc_rps, 1),
                    "clang_req_s": round(clg_rps, 1),
                    "checked_vs_clang": round(r_chk, 4),
                    "unchecked_vs_clang": round(r_unc, 4),
                    "checked_tax_pct": round(tax_pct, 2),
                    "checked_runs_ns": runs_g,
                    "unchecked_runs_ns": runs_u,
                    "clang_runs_ns": runs_c,
                }
            )

        gm_chk = geomean(chk_ratios)
        gm_unc = geomean(unc_ratios)
        gm_tax_pct = (gm_unc / max(gm_chk, 1e-12) - 1.0) * 100.0
        log("-" * len(header))
        log(
            f"GEOMEAN (7/7 parity)  Checked/Clang={gm_chk:.4f}x  Unchecked/Clang={gm_unc:.4f}x  "
            f"Checked Tax={gm_tax_pct:+.2f}%"
        )

        payload["build"] = {
            "jobs": args.jobs,
            "cold_seq_total_s": round(cold_seq_s, 3),
            "cold_seq_avg_ms": round(cold_seq_s * 1000.0 / len(TFB_CATALOG), 2),
            "cold_par_wall_s": round(cold_par_s, 3),
            "warm_seq_total_s": round(warm_seq_s, 3),
            "warm_seq_avg_ms": round(warm_seq_s * 1000.0 / len(TFB_CATALOG), 2),
            "warm_par_wall_s": round(warm_par_s, 3),
            "warm_cache_speedup": round(cold_seq_s / max(warm_seq_s, 1e-6), 2),
            "unchecked_par_wall_s": round(unc_par_s, 3),
            "clang_par_wall_s": round(clang_par_s, 3),
        }
        payload["summary"] = {
            "runs": args.runs,
            "parity_passed": len(bench_rows),
            "parity_total": len(bench_rows),
            "geomean_checked_vs_clang": round(gm_chk, 4),
            "geomean_unchecked_vs_clang": round(gm_unc, 4),
            "geomean_checked_tax_pct": round(gm_tax_pct, 2),
        }
        payload["benchmarks"] = bench_rows

        if args.json:
            out_path = args.json.resolve()
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            try:
                shown = str(out_path.relative_to(ROOT))
            except ValueError:
                shown = str(out_path)
            log(f"\nWrote {shown}")
    finally:
        if cleanup_ctx is not None:
            cleanup_ctx.cleanup()


if __name__ == "__main__":
    main()
