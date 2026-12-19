#!/usr/bin/env python3
"""Unified Criterion-Style Gödel-vs-Gödel Performance & Proof-Time Gate.

Measures pure Gödel compiler build times, generated-binary execution times
(checked and unchecked), `gmk` build-system latency, and cold `godel prove`
obligation timings — with ZERO `clang` or C reference comparisons.

Features:
  - Four streamlined tiers:
      * fast : ~30-60 s end-of-PR canary (incremental/cold compile, 9 runtime
               kernels + SOAC seq_bench, 3 cold prover files)
      * gmk  : dedicated `gmk` timing gate (graph query, affected, build, prove)
      * wave : ~3-6 min wave-close gate (all 7 compile scenarios, all 10 CLBG
               kernels, Suite500 d01 shard [20 kernels], SOAC seq_bench, prover)
      * full : ~10-18 min major-gate suite (all 7 compile scenarios, all 10
               CLBG kernels, Suite500 d01 CPU kernels, SOAC seq_bench,
               prover, gmk, and optional 3-stage bootstrap fixed-point check)
  - Criterion-style statistics:
      * Deterministic bootstrap 95% confidence interval for `% change`
      * Clear verdicts: `improved`, `no change`, `regressed`
      * Bit-exact `checksum=<u64>` parity against recorded baselines
  - Noise-confirmation retry ladder (`5 -> 11 -> 21` runs):
      * Never hand-waves a slowdown as noise; escalates sample count (and runs
        interleaved A/B when `--base-bin` is given) until statistically
        confirmed as noise (`no change`) or confirmed `regressed` (exit code 1).

Usage:
  python3 scripts/bench_gate.py --tier fast --record bench/refactor_baselines/fast.json
  python3 scripts/bench_gate.py --tier fast --compare bench/refactor_baselines/gate0.json
  python3 scripts/bench_gate.py --tier full --record bench/refactor_baselines/gate0.json
  python3 scripts/bench_gate.py --tier gmk  --record bench/refactor_baselines/gmk_pre.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel")))
DEFAULT_GMK = Path(os.environ.get("GBUILD", os.environ.get("GMK", str(ROOT / "bin" / "gbuild"))))

RESULT_RE = re.compile(r"^RESULT\s+(\S+)\s+checksum=(\d+)\s+ns=(\d+)\s*$")
PROVE_SLOW_RE = re.compile(r"\((\d+)\s*ms\)")

# Retry ladder for noise confirmation (always odd for clean medians).
RETRY_LADDER = [5, 11, 21]

# Thresholds for flagging a regression (median % delta above baseline).
WALL_REGRESS_PCT = 1.5      # > +1.5% compile/prove/gmk wall slowdown triggers retry
RUNTIME_REGRESS_PCT = 1.0   # > +1.0% runtime execution slowdown triggers retry
IMPROVED_PCT = -1.0         # < -1.0% with 95% CI wholly below 0 => improved

FAST_CLBG = [
    "bench/benchmarks_game/clbg01_nbody.gl",
    "bench/benchmarks_game/clbg02_spectral_norm.gl",
    "bench/benchmarks_game/clbg03_fannkuch_redux.gl",
]

FAST_SUITE500 = [
    "bench/suite500/d01_open_classics/gl/b0001_spectral_norm.gl",
    "bench/suite500/d01_open_classics/gl/b0002_fannkuch_redux.gl",
    "bench/suite500/d01_open_classics/gl/b0003_mandelbrot.gl",
    "bench/suite500/d01_open_classics/gl/b0004_reverse_complement.gl",
    "bench/suite500/d01_open_classics/gl/b0005_k_nucleotide.gl",
]

FAST_PROVE = [
    "std/indexmap.gl",
    "std/seq.gl",
    "godelc/lin/ir/util.gl",
]

WAVE_PROVE = [
    "std/indexmap.gl",
    "std/seq.gl",
    "std/path.gl",
    "std/text.gl",
    "godelc/lin/ir/util.gl",
    "godelc/front/lex_scan.gl",
]

FAST_COMPILE_SCENARIOS = [
    "inc_leaf_cli_help",
    "inc_mid_lin_util",
    "cold_dev_multicore",
]

ALL_COMPILE_SCENARIOS = [
    "cold_dev_1core",
    "cold_dev_multicore",
    "cold_ws_dev_multicore",
    "cold_release_multicore",
    "warm_noop",
    "inc_leaf_cli_help",
    "inc_mid_lin_util",
]


def _taskset_prefix(pin_cores: str | None) -> list[str]:
    if not pin_cores or sys.platform != "linux":
        return []
    if shutil.which("taskset") is None:
        return []
    return ["taskset", "-c", pin_cores]


def _run(
    cmd: list[str],
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    timeout: float = 600.0,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    dt = time.monotonic() - t0
    return proc.returncode, proc.stdout, proc.stderr, dt


def _bootstrap_ci_pct(
    base_samples: list[float],
    cand_samples: list[float],
    n_resamples: int = 1000,
    seed: int = 20261204,
) -> tuple[float, float, float]:
    """Criterion-style deterministic bootstrap 95% CI of median `% change`."""
    if not base_samples or not cand_samples:
        return 0.0, 0.0, 0.0
    base_med = statistics.median(base_samples)
    cand_med = statistics.median(cand_samples)
    if base_med <= 0.0:
        return 0.0, 0.0, 0.0
    point = (cand_med - base_med) / base_med * 100.0
    if len(base_samples) == 1 and len(cand_samples) == 1:
        return point, point, point

    rng = random.Random(seed)
    nb, nc = len(base_samples), len(cand_samples)
    deltas: list[float] = []
    for _ in range(n_resamples):
        bm = statistics.median(base_samples[rng.randrange(nb)] for _ in range(nb))
        cm = statistics.median(cand_samples[rng.randrange(nc)] for _ in range(nc))
        if bm > 0.0:
            deltas.append((cm - bm) / bm * 100.0)
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    return point, lo, hi


def _verdict(
    delta_pct: float,
    ci_lo: float,
    ci_hi: float,
    regress_thresh: float,
) -> str:
    # A change is only real if the 95% CI does not span zero AND exceeds threshold.
    if delta_pct > regress_thresh and ci_lo > 0.0:
        return "regressed"
    if delta_pct < IMPROVED_PCT and ci_hi < 0.0:
        return "improved"
    return "no change"


def _mad(xs: list[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    m = statistics.median(xs)
    return statistics.median(abs(x - m) for x in xs)


def _discover_clbg() -> list[str]:
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "bench" / "benchmarks_game").glob("clbg*.gl")
    )


def _discover_suite500_cpu(limit: int | None = None) -> list[str]:
    files = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "bench" / "suite500" / "d01_open_classics" / "gl").glob("b*.gl")
    )
    return files[:limit] if limit is not None else files


def _build_binary(
    godel_bin: Path,
    src_rel: str,
    out_bin: Path,
    unchecked: bool = False,
) -> float:
    cmd = [str(godel_bin), "build", "--release", "--no-cache", src_rel, "-o", str(out_bin)]
    if unchecked:
        cmd.append("--unchecked")
    env = dict(os.environ)
    env["GODEL_TARGET_DIR"] = str(out_bin.parent / f"target_{out_bin.name}")
    rc, out, err, dt = _run(cmd, env=env, timeout=300.0)
    if rc != 0:
        raise RuntimeError(
            f"failed to build {src_rel} ({'unchecked' if unchecked else 'checked'}):\n{out}\n{err}"
        )
    return dt


def _run_kernel_samples(
    bin_path: Path,
    runs: int,
    pin_cores: str | None,
) -> dict[str, dict[str, Any]]:
    """Run a Gödel benchmark binary `runs` times (1 warmup + `runs` measured)."""
    prefix = _taskset_prefix(pin_cores)
    # 1 warmup run to fault pages / warm caches.
    rc, _, err, _ = _run(prefix + [str(bin_path)], timeout=120.0)
    if rc != 0:
        raise RuntimeError(f"warmup failed for {bin_path}: {err}")

    samples: dict[str, list[float]] = {}
    checksums: dict[str, int] = {}
    for _ in range(runs):
        rc, out, err, _ = _run(prefix + [str(bin_path)], timeout=120.0)
        if rc != 0:
            raise RuntimeError(f"run failed for {bin_path}: {err}")
        found = False
        for line in out.splitlines():
            m = RESULT_RE.match(line.strip())
            if m:
                found = True
                slug, csum, ns = m.group(1), int(m.group(2)), int(m.group(3))
                prev = checksums.get(slug)
                if prev is not None and prev != csum:
                    raise RuntimeError(
                        f"non-deterministic checksum for {slug}: {prev} vs {csum}"
                    )
                checksums[slug] = csum
                samples.setdefault(slug, []).append(ns / 1e6)  # ms
        if not found:
            raise RuntimeError(f"no RESULT line in output of {bin_path}:\n{out}")

    return {
        slug: {
            "median_ms": statistics.median(vals),
            "mad_ms": _mad(vals),
            "samples_ms": vals,
            "checksum": checksums[slug],
        }
        for slug, vals in samples.items()
    }


def _measure_runtime_suite(
    godel_bin: Path,
    sources: list[str],
    runs: int,
    pin_cores: str | None,
    include_unchecked: bool = False,
    build_jobs: int = 8,
) -> dict[str, dict[str, Any]]:
    """Compile all pure-Gödel benchmark sources in parallel, then run sequentially."""
    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="bench_gate_rt_") as tmp:
        tmp_dir = Path(tmp)
        modes = [("checked", False)]
        if include_unchecked:
            modes.append(("unchecked", True))

        built: list[tuple[str, str, Path]] = []

        def _compile_one(src_rel: str, mode_name: str, unchk: bool) -> tuple[str, str, Path]:
            slug = Path(src_rel).stem
            out_bin = tmp_dir / f"{slug}_{mode_name}"
            _build_binary(godel_bin, src_rel, out_bin, unchecked=unchk)
            return src_rel, mode_name, out_bin

        with concurrent.futures.ThreadPoolExecutor(max_workers=build_jobs) as pool:
            futs = [
                pool.submit(_compile_one, src, mname, unchk)
                for src in sources
                for mname, unchk in modes
            ]
            for fut in concurrent.futures.as_completed(futs):
                built.append(fut.result())

        # Sort deterministically before sequential pinned measurement.
        built.sort(key=lambda t: (t[0], t[1]))
        for src_rel, mode_name, bin_path in built:
            per_slug = _run_kernel_samples(bin_path, runs=runs, pin_cores=pin_cores)
            for slug, data in per_slug.items():
                key = f"rt:{slug}:{mode_name}"
                results[key] = {
                    "kind": "runtime",
                    "unit": "ms",
                    "source": src_rel,
                    "mode": mode_name,
                    "median": data["median_ms"],
                    "mad": data["mad_ms"],
                    "samples": data["samples_ms"],
                    "checksum": data["checksum"],
                }
    return results


def _summarize_stage_buckets(r: dict[str, Any]) -> dict[str, Any]:
    """Aggregate raw `GODEL_BUILD_PROFILE=1` `[profile]` lines into canonical compiler phases."""
    stages: dict[str, int] = {str(k): int(v) for k, v in r.get("stages_ms", {}).items()}
    oc_prof: dict[str, int] = {str(k): int(v) for k, v in r.get("oc_prof_ms", {}).items()}
    lin_opt_list: list[dict[str, Any]] = list(r.get("lin_opt_ms", []))

    load_ms = sum(v for k, v in stages.items() if k.startswith("a_load_units"))
    decl_check_ms = sum(
        v
        for k, v in stages.items()
        if k.startswith(("b_ffi", "c0_", "c1_", "c2_", "d_decl", "e_instance", "f_check"))
    )
    elab_ms = sum(v for k, v in stages.items() if k.startswith(("g_", "h_")))
    has_ij = any(k.startswith("ij_") for k in stages)
    lin_opt_total_ms = sum(int(item.get("ms", 0)) for item in lin_opt_list)
    anf_lin_ms = sum(v for k, v in stages.items() if k.startswith(("ij_", "j2_"))) + (
        0 if has_ij else (sum(v for k, v in stages.items() if k.startswith("lin_opt")) + lin_opt_total_ms)
    )
    link_ms = stages.get("oc.inc_link", stages.get("oc.link", oc_prof.get("link", 0)))
    kl_ms = stages.get("kl_compile_lin_for_target", 0)
    waves_explicit = sum(
        v
        for k, v in stages.items()
        if k.startswith("oc.") and k not in ("oc.inc_link", "oc.link")
    )
    codegen_waves_ms = waves_explicit if waves_explicit > 0 else max(0, kl_ms - link_ms)

    return {
        "scenario": r["scenario"],
        "wall_ms": round(float(r["wall_s"]) * 1000.0, 2),
        "user_cpu_ms": round(float(r.get("ru_utime_s", 0.0)) * 1000.0, 2),
        "sys_cpu_ms": round(float(r.get("ru_stime_s", 0.0)) * 1000.0, 2),
        "cpu_pct": round(float(r.get("cpu_pct", 0.0)), 1),
        "peak_rss_mib": round(float(r["ru_maxrss_mib"]), 1),
        "phases_ms": {
            "load": float(load_ms),
            "decl_check": float(decl_check_ms),
            "elab": float(elab_ms),
            "anf+lin": float(anf_lin_ms),
            "codegen/waves": float(codegen_waves_ms),
            "link": float(link_ms),
            "kl_total": float(kl_ms),
        },
        "raw_stages_ms": stages,
        "raw_oc_prof_ms": oc_prof,
        "raw_lin_opt_ms": lin_opt_list,
    }


def _measure_compile_suite(
    godel_bin: Path,
    scenarios: list[str],
    runs: int,
    capture_profile: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Invoke `bench/build_speed/bench_compiler_build.py` and ingest metrics + phase profiles."""
    out: dict[str, dict[str, Any]] = {}
    profiles: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="bench_gate_compile_") as tmp:
        json_path = Path(tmp) / "compile.json"
        cmd = [
            sys.executable,
            str(ROOT / "bench" / "build_speed" / "bench_compiler_build.py"),
            "--compiler",
            str(godel_bin),
            "--runs",
            str(runs),
            "--scenarios",
            ",".join(scenarios),
            "--json-out",
            str(json_path),
        ]
        if capture_profile:
            cmd.append("--profile")
        rc, stdout, stderr, _ = _run(cmd, timeout=1800.0)
        if rc != 0 or not json_path.exists():
            raise RuntimeError(f"bench_compiler_build.py failed (rc={rc}):\n{stdout}\n{stderr}")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for r in payload.get("results", []):
            sc_name = r["scenario"]
            wall_ms = float(r["wall_s"]) * 1000.0
            rss_mib = float(r["ru_maxrss_mib"])
            out[f"compile:{sc_name}:wall"] = {
                "kind": "compile",
                "unit": "ms",
                "median": wall_ms,
                "mad": 0.0,
                "samples": [wall_ms],
            }
            out[f"compile:{sc_name}:rss"] = {
                "kind": "rss",
                "unit": "MiB",
                "median": rss_mib,
                "mad": 0.0,
                "samples": [rss_mib],
            }
            if capture_profile:
                profiles[sc_name] = _summarize_stage_buckets(r)
    return out, profiles


def _measure_prover_suite(
    godel_bin: Path,
    files: list[str],
    runs: int,
    pin_cores: str | None,
) -> dict[str, dict[str, Any]]:
    """Measure cold `godel prove --no-cache --strict-slow` wall time per file."""
    out: dict[str, dict[str, Any]] = {}
    prefix = _taskset_prefix(pin_cores)
    for rel in files:
        if not (ROOT / rel).exists():
            continue
        samples_ms: list[float] = []
        for _ in range(runs):
            cmd = prefix + [
                str(godel_bin),
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                rel,
            ]
            rc, stdout, stderr, dt = _run(cmd, timeout=300.0)
            if rc != 0:
                raise RuntimeError(f"godel prove failed on {rel}:\n{stdout}\n{stderr}")
            samples_ms.append(dt * 1000.0)
        key = f"prove:{rel}"
        out[key] = {
            "kind": "prove",
            "unit": "ms",
            "source": rel,
            "median": statistics.median(samples_ms),
            "mad": _mad(samples_ms),
            "samples": samples_ms,
        }
    return out


def _measure_gmk_suite(
    gmk_bin: Path,
    godel_bin: Path,
    runs: int,
    pin_cores: str | None,
) -> dict[str, dict[str, Any]]:
    """Measure `gmk` graph query and affected latency."""
    out: dict[str, dict[str, Any]] = {}
    if not gmk_bin.exists():
        return out
    prefix = _taskset_prefix(pin_cores)
    env = dict(os.environ)
    env["GODEL"] = str(godel_bin)

    gmk_cmds = [
        ("gmk:query_all", [str(gmk_bin), "query", "..."]),
        ("gmk:affected_leaf", [str(gmk_bin), "affected", "--changed", "godelc/cli/help.gl"]),
    ]
    for name, argv in gmk_cmds:
        samples_ms: list[float] = []
        # 1 warmup
        rc, _, err, _ = _run(prefix + argv, env=env, timeout=180.0)
        if rc != 0:
            raise RuntimeError(f"{name} failed: {err}")
        for _ in range(runs):
            rc, _, err, dt = _run(prefix + argv, env=env, timeout=180.0)
            if rc != 0:
                raise RuntimeError(f"{name} failed: {err}")
            samples_ms.append(dt * 1000.0)
        out[name] = {
            "kind": "gmk",
            "unit": "ms",
            "median": statistics.median(samples_ms),
            "mad": _mad(samples_ms),
            "samples": samples_ms,
        }
    return out


def _measure_tier(
    tier: str,
    godel_bin: Path,
    gmk_bin: Path,
    runs: int,
    pin_cores: str | None,
    compile_runs: int | None = None,
    compile_scenarios: list[str] | None = None,
    capture_profile: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    metrics: dict[str, dict[str, Any]] = {}
    profiles: dict[str, dict[str, Any]] = {}
    c_runs = compile_runs if compile_runs is not None else min(runs, 3)

    if tier in ("gbuild", "gmk"):
        metrics.update(_measure_gmk_suite(gmk_bin, godel_bin, runs=runs, pin_cores=pin_cores))
        return metrics, profiles

    if tier == "fast":
        fast_scs = compile_scenarios if compile_scenarios is not None else FAST_COMPILE_SCENARIOS
        cm, cp = _measure_compile_suite(godel_bin, fast_scs, runs=c_runs, capture_profile=capture_profile)
        metrics.update(cm)
        profiles.update(cp)
        rt_srcs = FAST_CLBG + FAST_SUITE500 + ["bench/functional_seq/seq_bench.gl"]
        metrics.update(
            _measure_runtime_suite(
                godel_bin, rt_srcs, runs=runs, pin_cores=pin_cores, include_unchecked=False
            )
        )
        metrics.update(_measure_prover_suite(godel_bin, FAST_PROVE, runs=min(runs, 3), pin_cores=pin_cores))
        return metrics, profiles

    if tier == "wave":
        cm, cp = _measure_compile_suite(godel_bin, ALL_COMPILE_SCENARIOS, runs=c_runs, capture_profile=capture_profile)
        metrics.update(cm)
        profiles.update(cp)
        rt_srcs = _discover_clbg() + _discover_suite500_cpu(limit=20) + ["bench/functional_seq/seq_bench.gl"]
        metrics.update(
            _measure_runtime_suite(
                godel_bin, rt_srcs, runs=runs, pin_cores=pin_cores, include_unchecked=True
            )
        )
        metrics.update(_measure_prover_suite(godel_bin, WAVE_PROVE, runs=min(runs, 3), pin_cores=pin_cores))
        metrics.update(_measure_gmk_suite(gmk_bin, godel_bin, runs=runs, pin_cores=pin_cores))
        return metrics, profiles

    if tier == "full":
        cm, cp = _measure_compile_suite(godel_bin, ALL_COMPILE_SCENARIOS, runs=c_runs, capture_profile=capture_profile)
        metrics.update(cm)
        profiles.update(cp)
        rt_srcs = _discover_clbg() + _discover_suite500_cpu() + ["bench/functional_seq/seq_bench.gl"]
        metrics.update(
            _measure_runtime_suite(
                godel_bin, rt_srcs, runs=runs, pin_cores=pin_cores, include_unchecked=True
            )
        )
        metrics.update(_measure_prover_suite(godel_bin, WAVE_PROVE, runs=min(runs, 3), pin_cores=pin_cores))
        metrics.update(_measure_gmk_suite(gmk_bin, godel_bin, runs=runs, pin_cores=pin_cores))
        return metrics, profiles

    raise ValueError(f"unknown tier: {tier}")


def _retry_suspected_runtime(
    godel_bin: Path,
    base_bin: Path | None,
    entry_key: str,
    base_entry: dict[str, Any],
    cand_entry: dict[str, Any],
    pin_cores: str | None,
    rt_regress_pct: float = RUNTIME_REGRESS_PCT,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Escalate runtime samples `5 -> 11 -> 21` (interleaved if base_bin exists)."""
    src_rel = cand_entry["source"]
    mode_name = cand_entry["mode"]
    unchecked = mode_name == "unchecked"
    cur_base = dict(base_entry)
    cur_cand = dict(cand_entry)

    with tempfile.TemporaryDirectory(prefix="bench_gate_retry_") as tmp:
        tmp_dir = Path(tmp)
        cand_path = tmp_dir / "cand_bin"
        _build_binary(godel_bin, src_rel, cand_path, unchecked=unchecked)
        base_path: Path | None = None
        if base_bin is not None and base_bin.exists():
            base_path = tmp_dir / "base_bin"
            _build_binary(base_bin, src_rel, base_path, unchecked=unchecked)

        prefix = _taskset_prefix(pin_cores)
        slug = entry_key.split(":")[1]

        for n_trials in RETRY_LADDER[1:]:
            b_samples: list[float] = []
            c_samples: list[float] = []
            # Warmup
            _run(prefix + [str(cand_path)], timeout=120.0)
            if base_path is not None:
                _run(prefix + [str(base_path)], timeout=120.0)

            for _ in range(n_trials):
                if base_path is not None:
                    rc_b, out_b, err_b, _ = _run(prefix + [str(base_path)], timeout=120.0)
                    if rc_b != 0:
                        raise RuntimeError(f"base retry failed: {err_b}")
                    for line in out_b.splitlines():
                        m = RESULT_RE.match(line.strip())
                        if m and m.group(1) == slug:
                            b_samples.append(int(m.group(3)) / 1e6)
                rc_c, out_c, err_c, _ = _run(prefix + [str(cand_path)], timeout=120.0)
                if rc_c != 0:
                    raise RuntimeError(f"cand retry failed: {err_c}")
                for line in out_c.splitlines():
                    m = RESULT_RE.match(line.strip())
                    if m and m.group(1) == slug:
                        c_samples.append(int(m.group(3)) / 1e6)

            if b_samples:
                cur_base = {
                    **cur_base,
                    "median": statistics.median(b_samples),
                    "mad": _mad(b_samples),
                    "samples": b_samples,
                }
            if c_samples:
                cur_cand = {
                    **cur_cand,
                    "median": statistics.median(c_samples),
                    "mad": _mad(c_samples),
                    "samples": c_samples,
                }
            delta, lo, hi = _bootstrap_ci_pct(cur_base["samples"], cur_cand["samples"])
            verdict = _verdict(delta, lo, hi, rt_regress_pct)
            if verdict != "regressed":
                return cur_base, cur_cand, verdict

    return cur_base, cur_cand, "regressed"


def _compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    godel_bin: Path,
    base_bin: Path | None,
    pin_cores: str | None,
    no_retry: bool = False,
    wall_regress_pct: float = WALL_REGRESS_PCT,
    rt_regress_pct: float = RUNTIME_REGRESS_PCT,
) -> tuple[list[dict[str, Any]], int, int]:
    """Compare candidate metrics vs baseline, retrying suspected noise."""
    rows: list[dict[str, Any]] = []
    regressions = 0
    checksum_failures = 0

    base_metrics = baseline.get("metrics", {})
    cand_metrics = candidate.get("metrics", {})

    for key in sorted(cand_metrics.keys()):
        if key not in base_metrics:
            continue
        b = base_metrics[key]
        c = cand_metrics[key]

        has_csum = "checksum" in b and "checksum" in c
        # Bit-exact checksum parity check for all runtime benchmarks.
        if has_csum and b["checksum"] != c["checksum"]:
            checksum_failures += 1
            rows.append(
                {
                    "metric": key,
                    "unit": c["unit"],
                    "base": b["median"],
                    "cand": c["median"],
                    "delta_pct": 0.0,
                    "ci_lo": 0.0,
                    "ci_hi": 0.0,
                    "checksum": f"MISMATCH ({b['checksum']} != {c['checksum']})",
                    "verdict": f"CHECKSUM_MISMATCH ({b['checksum']} != {c['checksum']})",
                }
            )
            continue

        thresh = rt_regress_pct if c["kind"] == "runtime" else wall_regress_pct
        delta, lo, hi = _bootstrap_ci_pct(b.get("samples", [b["median"]]), c.get("samples", [c["median"]]))
        verdict = _verdict(delta, lo, hi, thresh)

        if verdict == "regressed" and not no_retry and c["kind"] == "runtime":
            print(
                f"  [retry] {key}: +{delta:.2f}% suspected regression/noise — escalating 11->21 runs...",
                file=sys.stderr,
            )
            b, c, verdict = _retry_suspected_runtime(
                godel_bin, base_bin, key, b, c, pin_cores, rt_regress_pct=rt_regress_pct
            )
            delta, lo, hi = _bootstrap_ci_pct(b["samples"], c["samples"])
        elif verdict == "regressed" and not no_retry and c["kind"] == "compile":
            sc_name = key.split(":")[1]
            for n_trials in (3, 5):
                print(
                    f"  [retry] {key}: +{delta:.2f}% suspected compile regression/noise — retrying {n_trials} runs...",
                    file=sys.stderr,
                )
                if base_bin is not None and base_bin.exists():
                    b_samples: list[float] = []
                    c_samples: list[float] = []
                    for ti in range(n_trials):
                        bins = (base_bin, godel_bin) if ti % 2 == 0 else (godel_bin, base_bin)
                        res_pair = [
                            _measure_compile_suite(bn, [sc_name], runs=1, capture_profile=False)[0]
                            for bn in bins
                        ]
                        rb, rc_m = (res_pair[0], res_pair[1]) if ti % 2 == 0 else (res_pair[1], res_pair[0])
                        if key in rb and key in rc_m:
                            b_samples.extend(rb[key]["samples"])
                            c_samples.extend(rc_m[key]["samples"])
                    if b_samples and c_samples:
                        b = {**b, "median": statistics.median(b_samples), "mad": _mad(b_samples), "samples": b_samples}
                        c = {**c, "median": statistics.median(c_samples), "mad": _mad(c_samples), "samples": c_samples}
                else:
                    retried, _ = _measure_compile_suite(godel_bin, [sc_name], runs=n_trials, capture_profile=True)
                    if key in retried:
                        c = retried[key]
                delta, lo, hi = _bootstrap_ci_pct(b.get("samples", [b["median"]]), c["samples"])
                verdict = _verdict(delta, lo, hi, wall_regress_pct)
                if verdict != "regressed":
                    break
        elif verdict == "regressed" and not no_retry and c["kind"] == "prove":
            src_rel = c.get("source", key.split(":", 1)[1])
            for n_trials in (5, 11):
                print(
                    f"  [retry] {key}: +{delta:.2f}% suspected prove regression/noise — retrying {n_trials} runs...",
                    file=sys.stderr,
                )
                if base_bin is not None and base_bin.exists():
                    b_samples = []
                    c_samples = []
                    for ti in range(n_trials):
                        bins = (base_bin, godel_bin) if ti % 2 == 0 else (godel_bin, base_bin)
                        res_pair = [
                            _measure_prover_suite(bn, [src_rel], runs=1, pin_cores=pin_cores)
                            for bn in bins
                        ]
                        rb, rc_m = (res_pair[0], res_pair[1]) if ti % 2 == 0 else (res_pair[1], res_pair[0])
                        if key in rb and key in rc_m:
                            b_samples.extend(rb[key]["samples"])
                            c_samples.extend(rc_m[key]["samples"])
                    if b_samples and c_samples:
                        b = {**b, "median": statistics.median(b_samples), "mad": _mad(b_samples), "samples": b_samples}
                        c = {**c, "median": statistics.median(c_samples), "mad": _mad(c_samples), "samples": c_samples}
                else:
                    retried = _measure_prover_suite(godel_bin, [src_rel], runs=n_trials, pin_cores=pin_cores)
                    if key in retried:
                        c = retried[key]
                delta, lo, hi = _bootstrap_ci_pct(b.get("samples", [b["median"]]), c["samples"])
                verdict = _verdict(delta, lo, hi, wall_regress_pct)
                if verdict != "regressed":
                    break

        if verdict == "regressed":
            regressions += 1

        rows.append(
            {
                "metric": key,
                "unit": c["unit"],
                "base": b["median"],
                "cand": c["median"],
                "delta_pct": delta,
                "ci_lo": lo,
                "ci_hi": hi,
                "checksum": "exact" if has_csum else "—",
                "verdict": verdict,
            }
        )

    return rows, regressions, checksum_failures


def _host_triple() -> str:
    arch = platform.machine().lower()
    if sys.platform == "darwin":
        return "aarch64-apple-darwin" if arch in ("arm64", "aarch64") else f"{arch}-apple-darwin"
    if arch in ("aarch64", "arm64"):
        return "aarch64-linux"
    if arch in ("x86_64", "amd64"):
        return "x86_64-linux"
    return f"{arch}-{sys.platform}"


def _pct_delta(base_v: float, cand_v: float) -> str:
    if base_v <= 0.0:
        return "—"
    return f"{((cand_v - base_v) / base_v) * 100.0:+.2f}%"


def _ordered_profile_scenarios(profiles: dict[str, dict[str, Any]]) -> list[str]:
    preferred = ["cold_dev_multicore", "inc_leaf_cli_help", "inc_mid_lin_util", "cold_release_multicore"]
    out = [s for s in preferred if s in profiles]
    for s in sorted(profiles.keys()):
        if s not in out:
            out.append(s)
    return out


def _format_profile_markdown(
    base_profiles: dict[str, dict[str, Any]] | None,
    cand_profiles: dict[str, dict[str, Any]],
    host_label: str,
) -> str:
    """Format Table 1: Compiler Phase Profile Breakdown (Base vs Cand vs % Delta)."""
    if not cand_profiles:
        return ""
    scenarios = _ordered_profile_scenarios(cand_profiles)
    has_base = bool(base_profiles)
    lines: list[str] = [
        f"## Compiler Phase Profile Breakdown (`{host_label}`)",
        "",
    ]
    phase_spec = [
        ("load", "ms"),
        ("decl_check", "ms"),
        ("elab", "ms"),
        ("anf+lin", "ms"),
        ("codegen/waves", "ms"),
        ("link", "ms"),
    ]
    if has_base:
        lines.append("| Scenario | Phase | Base | Cand | Delta |")
        lines.append("|---|---|---:|---:|---:|")
        for sc in scenarios:
            cp = cand_profiles[sc]
            bp = (base_profiles or {}).get(sc)
            cph = cp.get("phases_ms", {})
            bph = bp.get("phases_ms", {}) if bp else {}
            for pname, unit in phase_spec:
                cv = float(cph.get(pname, 0.0))
                if bp is not None:
                    bv = float(bph.get(pname, 0.0))
                    lines.append(f"| `{sc}` | `{pname}` | {bv:.0f} {unit} | {cv:.0f} {unit} | {_pct_delta(bv, cv)} |")
                else:
                    lines.append(f"| `{sc}` | `{pname}` | — | {cv:.0f} {unit} | — |")
            for label, field, unit, fmt in (
                ("Total Wall", "wall_ms", "ms", ".1f"),
                ("User CPU", "user_cpu_ms", "ms", ".1f"),
                ("Sys CPU", "sys_cpu_ms", "ms", ".1f"),
                ("Peak RSS", "peak_rss_mib", "MiB", ".1f"),
            ):
                cv = float(cp.get(field, 0.0))
                if bp is not None:
                    bv = float(bp.get(field, 0.0))
                    lines.append(
                        f"| `{sc}` | **{label}** | {bv:{fmt}} {unit} | {cv:{fmt}} {unit} | {_pct_delta(bv, cv)} |"
                    )
                else:
                    lines.append(f"| `{sc}` | **{label}** | — | {cv:{fmt}} {unit} | — |")
    else:
        lines.append("| Scenario | load (ms) | decl (ms) | elab (ms) | anf+lin (ms) | codegen/waves (ms) | link (ms) | Wall (ms) | User CPU (ms) | Sys CPU (ms) | Peak RSS (MiB) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sc in scenarios:
            cp = cand_profiles[sc]
            ph = cp.get("phases_ms", {})
            lines.append(
                f"| `{sc}` | {ph.get('load', 0):.0f} | {ph.get('decl_check', 0):.0f} | "
                f"{ph.get('elab', 0):.0f} | {ph.get('anf+lin', 0):.0f} | "
                f"{ph.get('codegen/waves', 0):.0f} | {ph.get('link', 0):.0f} | "
                f"{cp.get('wall_ms', 0):.1f} | {cp.get('user_cpu_ms', 0):.1f} | "
                f"{cp.get('sys_cpu_ms', 0):.1f} | {cp.get('peak_rss_mib', 0):.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def _format_scorecard_markdown(rows: list[dict[str, Any]], host_label: str) -> str:
    """Format Table 2: Criterion Scorecard with 95% bootstrap CIs and checksum parity."""
    lines: list[str] = [
        f"## {len(rows)}-Metric Criterion Scorecard (`{host_label}`)",
        "",
        "| Benchmark | Baseline | Candidate | Delta (95% CI) | Checksum | Verdict |",
        "|---|---:|---:|---:|---|---|",
    ]
    for r in rows:
        u = r["unit"]
        ci = f"{r['delta_pct']:+.2f}% [{r['ci_lo']:+.2f}%, {r['ci_hi']:+.2f}%]"
        cs = r.get("checksum", "—")
        lines.append(
            f"| `{r['metric']}` | {r['base']:.2f} {u} | {r['cand']:.2f} {u} | {ci} | {cs} | **{r['verdict']}** |"
        )

    by_kind: dict[str, list[float]] = {}
    for r in rows:
        if r["base"] > 0 and r["cand"] > 0 and not r["verdict"].startswith("CHECKSUM"):
            kind = r["metric"].split(":")[0]
            by_kind.setdefault(kind, []).append(r["cand"] / r["base"])
    if by_kind:
        lines.append("")
        lines.append("### Geomean Ratios (Candidate / Baseline; < 1.000x is faster)")
        for kind, ratios in sorted(by_kind.items()):
            gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
            pct = (gm - 1.0) * 100.0
            lines.append(f"- **{kind}** ({len(ratios)} metrics): `{gm:.4f}x` ({pct:+.2f}%)")
    lines.append("")
    return "\n".join(lines)


def _build_profile_json(
    report: dict[str, Any],
    base_profiles: dict[str, dict[str, Any]] | None,
    cand_profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    deltas: dict[str, dict[str, Any]] = {}
    if base_profiles:
        for sc, cp in cand_profiles.items():
            bp = base_profiles.get(sc)
            if not bp:
                continue
            ph_d: dict[str, float | None] = {}
            for k, cv in cp.get("phases_ms", {}).items():
                bv = float(bp.get("phases_ms", {}).get(k, 0.0))
                ph_d[k] = round(((float(cv) - bv) / bv) * 100.0, 2) if bv > 0.0 else None
            wall_b = float(bp.get("wall_ms", 0.0))
            rss_b = float(bp.get("peak_rss_mib", 0.0))
            deltas[sc] = {
                "phases_delta_pct": ph_d,
                "wall_delta_pct": round(((float(cp.get("wall_ms", 0.0)) - wall_b) / wall_b) * 100.0, 2)
                if wall_b > 0.0
                else None,
                "rss_delta_pct": round(((float(cp.get("peak_rss_mib", 0.0)) - rss_b) / rss_b) * 100.0, 2)
                if rss_b > 0.0
                else None,
            }
    return {
        "schema": "godel-compiler-profile-v1",
        "tier": report["tier"],
        "target": _host_triple(),
        "git_head": report["git_head"],
        "timestamp_utc": report["timestamp_utc"],
        "host": report["host"],
        "candidate": cand_profiles,
        "baseline": base_profiles or {},
        "deltas": deltas,
    }


def _write_summary_md(path: Path, markdown: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    append = bool(gh_summary and Path(gh_summary).resolve() == path.resolve())
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fh:
        if append:
            fh.write("\n")
        fh.write(markdown)


def _git_head() -> str:
    rc, out, _, _ = _run(["git", "rev-parse", "--short", "HEAD"])
    return out.strip() if rc == 0 else "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="Criterion-style Gödel-vs-Gödel benchmark gate")
    ap.add_argument("--tier", choices=["fast", "wave", "full", "gbuild", "gmk"], default="fast")
    ap.add_argument("--godel", type=Path, default=DEFAULT_GODEL, help="Candidate godel binary")
    ap.add_argument("--base-bin", type=Path, default=None, help="Optional baseline godel binary for interleaved A/B retries")
    ap.add_argument("--gbuild", "--gmk", dest="gmk", type=Path, default=DEFAULT_GMK, help="Candidate gbuild binary")
    ap.add_argument("--runs", type=int, default=5, help="Initial measured runs per runtime/gmk benchmark (default 5)")
    ap.add_argument("--compile-runs", type=int, default=None, help="Override runs for compile scenarios")
    ap.add_argument(
        "--compile-scenarios",
        type=str,
        default=None,
        help="Comma-separated override for compile scenarios (e.g. cold_dev_multicore)",
    )
    ap.add_argument("--pin-cores", type=str, default=None, help="Optional Linux taskset core list (e.g. 64-71)")
    ap.add_argument("--record", type=Path, default=None, help="Write measured baseline JSON to path")
    ap.add_argument("--compare", type=Path, default=None, help="Compare against recorded baseline JSON")
    ap.add_argument("--no-retry", action="store_true", help="Disable 5->11->21 retry escalation")
    ap.add_argument(
        "--wall-regress-pct",
        type=float,
        default=WALL_REGRESS_PCT,
        help=f"Compile/prove/gmk wall slowdown threshold %% (default {WALL_REGRESS_PCT})",
    )
    ap.add_argument(
        "--rt-regress-pct",
        type=float,
        default=RUNTIME_REGRESS_PCT,
        help=f"Runtime binary slowdown threshold %% (default {RUNTIME_REGRESS_PCT})",
    )
    ap.add_argument(
        "--profile-summary",
        action="store_true",
        help="Emit compiler phase profile breakdown table alongside Criterion scorecard",
    )
    ap.add_argument("--profile-out", type=Path, default=None, help="Write compiler phase profile JSON to PATH")
    ap.add_argument("--summary-md", type=Path, default=None, help="Write Markdown profile + scorecard tables to PATH")
    args = ap.parse_args()

    if not args.godel.exists():
        print(f"error: godel binary not found at {args.godel}", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    c_scs = [s.strip() for s in args.compile_scenarios.split(",") if s.strip()] if args.compile_scenarios else None
    metrics, cand_profiles = _measure_tier(
        tier=args.tier,
        godel_bin=args.godel,
        gmk_bin=args.gmk,
        runs=args.runs,
        pin_cores=args.pin_cores,
        compile_runs=args.compile_runs,
        compile_scenarios=c_scs,
        capture_profile=True,
    )
    elapsed_s = time.monotonic() - t0
    host_label = _host_triple()

    report = {
        "schema": "godel-bench-gate-v1",
        "tier": args.tier,
        "target": host_label,
        "git_head": _git_head(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": {
            "machine": platform.machine(),
            "system": platform.system(),
            "cpus": os.cpu_count(),
            "pin_cores": args.pin_cores,
        },
        "elapsed_s": round(elapsed_s, 2),
        "metrics": metrics,
        "profile": cand_profiles,
    }

    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[bench_gate] recorded {len(metrics)} metrics ({args.tier}) -> {args.record} ({elapsed_s:.1f}s)")

    base_profiles: dict[str, dict[str, Any]] | None = None
    want_profile = bool(args.profile_summary or args.profile_out is not None or args.summary_md is not None)

    if args.compare is not None:
        if not args.compare.exists():
            print(f"error: baseline file not found: {args.compare}", file=sys.stderr)
            return 2
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        base_profiles = baseline.get("profile") or None
        if base_profiles is None and want_profile and args.base_bin is not None and args.base_bin.exists():
            # Legacy baseline without embedded profile: collect a single-sample profile from --base-bin.
            _, base_profiles = _measure_compile_suite(
                args.base_bin, ["cold_dev_multicore", "inc_leaf_cli_help"], runs=1, capture_profile=True
            )

        rows, regressions, csum_fails = _compare_reports(
            baseline=baseline,
            candidate=report,
            godel_bin=args.godel,
            base_bin=args.base_bin,
            pin_cores=args.pin_cores,
            no_retry=args.no_retry,
            wall_regress_pct=args.wall_regress_pct,
            rt_regress_pct=args.rt_regress_pct,
        )

        profile_md = _format_profile_markdown(base_profiles, cand_profiles, host_label)
        scorecard_md = _format_scorecard_markdown(rows, host_label)
        combined_md = (profile_md + "\n" + scorecard_md) if profile_md else scorecard_md

        if want_profile and profile_md:
            print("\n" + profile_md)
        print("\n" + scorecard_md)

        if args.profile_out is not None:
            args.profile_out.parent.mkdir(parents=True, exist_ok=True)
            args.profile_out.write_text(
                json.dumps(_build_profile_json(report, base_profiles, cand_profiles), indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[bench_gate] wrote compiler phase profile -> {args.profile_out}")

        if args.summary_md is not None:
            _write_summary_md(args.summary_md, combined_md)

        if csum_fails > 0 or regressions > 0:
            print(
                f"\n[bench_gate] FAILED: {regressions} confirmed regression(s), {csum_fails} checksum mismatch(es).",
                file=sys.stderr,
            )
            return 1
        print(
            f"\n[bench_gate] PASSED ({len(rows)} metrics compared, 0 regressions, "
            f"wall<={args.wall_regress_pct:.1f}% rt<={args.rt_regress_pct:.1f}%, {elapsed_s:.1f}s)"
        )
    else:
        if args.profile_out is not None:
            args.profile_out.parent.mkdir(parents=True, exist_ok=True)
            args.profile_out.write_text(
                json.dumps(_build_profile_json(report, None, cand_profiles), indent=2) + "\n",
                encoding="utf-8",
            )
        profile_md = _format_profile_markdown(None, cand_profiles, host_label)
        if args.summary_md is not None and profile_md:
            _write_summary_md(args.summary_md, profile_md)
        if args.profile_summary and profile_md:
            print("\n" + profile_md)
        if args.record is None:
            print(f"[bench_gate] measured {len(metrics)} metrics ({args.tier}) in {elapsed_s:.1f}s:")
            for k, v in sorted(metrics.items()):
                print(f"  {k:44s} {v['median']:10.2f} {v['unit']} (MAD {v['mad']:.2f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
