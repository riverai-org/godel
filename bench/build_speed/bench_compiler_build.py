#!/usr/bin/env python3
"""Permanent, Reproducible Gödel Compiler Self-Build Benchmark Suite.

Measures wall time, user/system CPU time, effective core utilization (CPU%),
peak RSS (`ru_maxrss`), minor/major page faults, and optional per-stage
`GODEL_BUILD_PROFILE=1` breakdowns across realistic developer scenarios:

  1. cold_dev_1core         - Cold `godel build godelc/cli/godel.gl` pinned to 1 core
                              (`taskset -c 0` on Linux, modeling single-core Darwin)
  2. cold_dev_multicore     - Cold `godel build godelc/cli/godel.gl` (default multi-core)
  3. cold_ws_dev_multicore  - Cold `godel build -p godelc` (workspace dev fast path)
  4. cold_release_multicore - Cold `godel build --release godelc/cli/godel.gl`
  5. warm_noop              - Warm no-op `godel build godelc/cli/godel.gl`
  6. inc_leaf_cli_help      - 1-file edit in leaf `godelc/cli/help.gl` -> rebuild
  7. inc_mid_lin_util       - 1-file edit in mid-DAG `godelc/lin/ir/util.gl` -> rebuild

All caches (`GODEL_TARGET_DIR`) and mutated workspace copies live exclusively in
`$TMPDIR` and are cleaned up on exit so the repository stays pristine.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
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
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPILER = REPO_ROOT / "bin" / "godel"

ALL_SCENARIOS = [
    "cold_dev_1core",
    "cold_dev_multicore",
    "cold_ws_dev_multicore",
    "cold_release_multicore",
    "warm_noop",
    "inc_leaf_cli_help",
    "inc_mid_lin_util",
]

PROFILE_LINE_RE = re.compile(
    r"^\[(profile|oc_prof|lin_opt|lin_opt_dirty)\]\s+(.+?):\s+(\d+)\s+ms(?:\s+\(([^)]*)\))?$"
)
SLOW_FN_RE = re.compile(
    r"^\[slow_fn\]\s+(\S+)\s+tot=(\d+)ms\s+opt=(\d+)ms\s+ra=(\d+)ms\s+emit=(\d+)ms\s+nv=(\d+)\s+nb=(\d+)\s+ni=(\d+)$"
)
SLOW_LOWER_RE = re.compile(r"^\[slow_lower\]\s+(\S+)\s+lower=(\d+)ms$")


@dataclasses.dataclass
class RunMetrics:
    scenario: str
    description: str
    cmd: list[str]
    wall_s: float
    ru_utime_s: float
    ru_stime_s: float
    cpu_pct: float
    ru_maxrss_mib: float
    ru_minflt: int
    ru_majflt: int
    exit_code: int
    out_bytes: int = 0
    stages_ms: dict[str, int] = dataclasses.field(default_factory=dict)
    oc_prof_ms: dict[str, int] = dataclasses.field(default_factory=dict)
    lin_opt_ms: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    slow_fns: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    notes: str = ""


def _maxrss_to_mib(raw_maxrss: int) -> float:
    # Linux reports ru_maxrss in KiB; macOS/Darwin reports bytes.
    if sys.platform == "darwin":
        return raw_maxrss / (1024.0 * 1024.0)
    return raw_maxrss / 1024.0


def _parse_profile_output(text: str) -> tuple[dict[str, int], dict[str, int], list[dict[str, Any]], list[dict[str, Any]]]:
    stages: dict[str, int] = {}
    oc_prof: dict[str, int] = {}
    lin_opt: list[dict[str, Any]] = []
    slow_fns: list[dict[str, Any]] = []

    for line in text.splitlines():
        m = PROFILE_LINE_RE.match(line.strip())
        if m:
            kind, label, ms_s, extra = m.group(1), m.group(2), m.group(3), m.group(4) or ""
            ms = int(ms_s)
            if kind == "profile":
                stages[label] = ms
            elif kind == "oc_prof":
                oc_prof[label] = ms
            else:
                lin_opt.append({"kind": kind, "label": label, "ms": ms, "extra": extra})
            continue
        sm = SLOW_FN_RE.match(line.strip())
        if sm:
            slow_fns.append(
                {
                    "name": sm.group(1),
                    "tot_ms": int(sm.group(2)),
                    "opt_ms": int(sm.group(3)),
                    "ra_ms": int(sm.group(4)),
                    "emit_ms": int(sm.group(5)),
                    "nv": int(sm.group(6)),
                    "nb": int(sm.group(7)),
                    "ni": int(sm.group(8)),
                }
            )
            continue
        lm = SLOW_LOWER_RE.match(line.strip())
        if lm:
            slow_fns.append({"name": lm.group(1), "lower_ms": int(lm.group(2))})

    slow_fns.sort(key=lambda x: x.get("tot_ms", x.get("lower_ms", 0)), reverse=True)
    return stages, oc_prof, lin_opt, slow_fns


def run_measured(
    scenario: str,
    description: str,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    out_artifact: Path | None = None,
    notes: str = "",
) -> RunMetrics:
    """Spawn `cmd` directly and measure exact wall + wait4 rusage metrics."""
    with tempfile.TemporaryFile(mode="w+b") as out_f:
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=out_f,
            stderr=subprocess.STDOUT,
        )
        _, status, rusage = os.wait4(proc.pid, 0)
        wall_s = time.monotonic() - t0
        if os.WIFEXITED(status):
            exit_code = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            exit_code = -os.WTERMSIG(status)
        else:
            exit_code = 1
        proc.returncode = exit_code
        out_f.seek(0)
        combined = out_f.read().decode("utf-8", errors="replace")

    utime = rusage.ru_utime
    stime = rusage.ru_stime
    cpu_pct = ((utime + stime) / wall_s * 100.0) if wall_s > 0 else 0.0
    maxrss_mib = _maxrss_to_mib(rusage.ru_maxrss)
    stages, oc_prof, lin_opt, slow_fns = _parse_profile_output(combined)
    out_bytes = out_artifact.stat().st_size if (out_artifact and out_artifact.exists()) else 0

    if exit_code != 0:
        tail = "\n".join(combined.splitlines()[-25:])
        notes = (notes + " | " if notes else "") + f"FAILED(rc={exit_code}): {tail}"

    return RunMetrics(
        scenario=scenario,
        description=description,
        cmd=cmd,
        wall_s=round(wall_s, 3),
        ru_utime_s=round(utime, 3),
        ru_stime_s=round(stime, 3),
        cpu_pct=round(cpu_pct, 1),
        ru_maxrss_mib=round(maxrss_mib, 1),
        ru_minflt=rusage.ru_minflt,
        ru_majflt=rusage.ru_majflt,
        exit_code=exit_code,
        out_bytes=out_bytes,
        stages_ms=stages,
        oc_prof_ms=oc_prof,
        lin_opt_ms=lin_opt,
        slow_fns=slow_fns,
        notes=notes,
    )


def _copy_workspace(src_root: Path, dst_ws: Path) -> None:
    dst_ws.mkdir(parents=True, exist_ok=True)
    for item in ("build.gl", "deploy", "godelc", "std", "gkernel", "gbuild", "pkg"):
        s = src_root / item
        d = dst_ws / item
        if s.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True)
        elif s.is_file():
            shutil.copy2(s, d)


def _needs_prefix_bridge(compiler: Path, tmp_root: Path) -> bool:
    """Return True when `compiler` is a pre-prefix-strip seed (e.g. bootstrap-seed-v8)
    whose compiled `is_audited_godelc_raw_module` rejects `godelc.lin.scalar.opt`."""
    if not (REPO_ROOT / "godelc" / "lin" / "scalar" / "opt.gl").is_file():
        return False
    probe = tmp_root / "probe_prefix_seed.gl"
    probe.write_text(
        "module godelc.lin.scalar.opt\n"
        "import std.sync.{raw_load_u64}\n"
        "pub fn _probe(p: u64) -> u64 = raw_load_u64(p)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(compiler), "check", "--no-cache", str(probe)],
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode != 0


def _stage_prefix_bridge_workspace(src_root: Path, dst_ws: Path) -> None:
    """Stage a temporary bridged workspace via `--make-prefix-bridge` plus workspace
    manifests and sibling packages so pre-prefix-strip baseline binaries compile cleanly."""
    proc = subprocess.run(
        [
            sys.executable,
            str(src_root / "scripts" / "reorganize_godelc_stages.py"),
            "--make-prefix-bridge",
            str(dst_ws),
        ],
        cwd=str(src_root),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"--make-prefix-bridge failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
        )
    for rel in ("build.gl", "godelc/build.gl", "deploy", "gbuild", "pkg"):
        s = src_root / rel
        d = dst_ws / rel
        if s.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True)
        elif s.is_file():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)


def _mutate_cli_help(ws: Path, tag: str) -> None:
    """Mutate one user-visible string literal in leaf module `godelc/cli/help.gl`."""
    p = ws / "godelc" / "cli" / "help.gl"
    text = p.read_text(encoding="utf-8")
    needle = 'ansi_bold(o, color, "Usage:")'
    repl = f'ansi_bold(o, color, "Usage[{tag}]:")'
    if needle not in text:
        raise RuntimeError(f"Expected anchor {needle!r} not found in {p}")
    p.write_text(text.replace(needle, repl, 1), encoding="utf-8")


def _mutate_lin_util(ws: Path, tag: str) -> None:
    """Mutate one helper literal in mid-DAG `godelc/lin/ir/util.gl` (imported by 20+ passes)."""
    p = ws / "godelc" / "lin" / "ir" / "util.gl"
    text = p.read_text(encoding="utf-8")
    for needle, repl in (
        ('lin_fresh_var_named(&vars, "v", ty)', f'lin_fresh_var_named(&vars, "v_{tag}", ty)'),
        ('vars.elems.push({ name: s_of("v"), ty })', f'vars.elems.push({{ name: s_of("v_{tag}"), ty }})'),
    ):
        if needle in text:
            p.write_text(text.replace(needle, repl, 1), encoding="utf-8")
            return
    raise RuntimeError(f"Expected anchor not found in {p}")


def _base_env(target_dir: Path, profile: bool, ws_root: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["GODEL_TARGET_DIR"] = str(target_dir)
    if ws_root is not None:
        env["GODEL_ROOT"] = str(ws_root)
    if profile:
        env["GODEL_BUILD_PROFILE"] = "1"
    else:
        env.pop("GODEL_BUILD_PROFILE", None)
    return env


def _median_run(runs: list[RunMetrics]) -> RunMetrics:
    if len(runs) == 1:
        return runs[0]
    ordered = sorted(runs, key=lambda r: r.wall_s)
    med = ordered[len(ordered) // 2]
    walls = ", ".join(f"{r.wall_s:.2f}s" for r in runs)
    med.notes = (med.notes + " | " if med.notes else "") + f"median of {len(runs)} runs: [{walls}]"
    return med


def run_benchmark(
    compiler: Path,
    scenarios: list[str],
    runs: int,
    profile: bool,
    keep_tmp: bool,
) -> dict[str, Any]:
    tmp_root = Path(tempfile.mkdtemp(prefix="godel_build_speed_"))
    results: list[RunMetrics] = []
    has_taskset = shutil.which("taskset") is not None

    try:
        use_prefix_bridge = _needs_prefix_bridge(compiler, tmp_root)
        if use_prefix_bridge:
            ws_root = tmp_root / "prefix_bridge_ws"
            print(
                "[setup] Pre-prefix-strip compiler detected; staging temporary --make-prefix-bridge workspace...",
                file=sys.stderr,
                flush=True,
            )
            _stage_prefix_bridge_workspace(REPO_ROOT, ws_root)
        else:
            ws_root = REPO_ROOT

        # Shared warm cache for warm_noop if cold_dev_multicore already ran, else warm it once.
        warm_target = tmp_root / "target_warm_single"
        warm_out = tmp_root / "godel_warm_out"
        warm_populated = False

        # Shared isolated workspace copy for 1-file incremental edit scenarios.
        inc_ws = tmp_root / "inc_ws"
        inc_target = tmp_root / "target_inc_ws"
        inc_out = tmp_root / "godel_inc_out"
        inc_populated = False

        def ensure_inc_warm() -> None:
            nonlocal inc_populated
            if inc_populated:
                return
            _copy_workspace(ws_root, inc_ws)
            env = _base_env(inc_target, profile=False, ws_root=inc_ws)
            cmd = [str(compiler), "build", "godelc/cli/godel.gl", "--root", str(inc_ws), "-o", str(inc_out)]
            print("[setup] Populating warm cache in $TMPDIR workspace for incremental edit scenarios...", file=sys.stderr, flush=True)
            m = run_measured("setup_inc_warm", "Warmup inc workspace", cmd, inc_ws, env, inc_out)
            if m.exit_code != 0:
                raise RuntimeError(f"Warmup incremental build failed: {m.notes}")
            print(f"[setup] Warmup complete in {m.wall_s:.2f}s", file=sys.stderr, flush=True)
            inc_populated = True

        for sc in scenarios:
            print(f"[bench] Running scenario: {sc} ...", file=sys.stderr, flush=True)
            sc_runs: list[RunMetrics] = []

            if sc == "cold_dev_1core":
                for r in range(runs):
                    tdir = tmp_root / f"target_cold_dev_1c_{r}"
                    outp = tmp_root / f"out_cold_dev_1c_{r}"
                    base_cmd = [str(compiler), "build", "godelc/cli/godel.gl", "-o", str(outp)]
                    if has_taskset:
                        cmd = ["taskset", "-c", "0"] + base_cmd
                        note = "pinned to 1 CPU via taskset -c 0 (models Darwin single-core)"
                    else:
                        cmd = base_cmd
                        note = "taskset unavailable; running natively"
                    sc_runs.append(
                        run_measured(
                            sc,
                            "Cold dev `godel build godelc/cli/godel.gl` (1-core)",
                            cmd,
                            ws_root,
                            _base_env(tdir, profile, ws_root=ws_root),
                            outp,
                            notes=note,
                        )
                    )

            elif sc == "cold_dev_multicore":
                for r in range(runs):
                    tdir = warm_target if r == 0 else tmp_root / f"target_cold_dev_mc_{r}"
                    outp = warm_out if r == 0 else tmp_root / f"out_cold_dev_mc_{r}"
                    cmd = [str(compiler), "build", "godelc/cli/godel.gl", "-o", str(outp)]
                    m = run_measured(
                        sc,
                        "Cold dev `godel build godelc/cli/godel.gl` (multi-core)",
                        cmd,
                        ws_root,
                        _base_env(tdir, profile, ws_root=ws_root),
                        outp,
                    )
                    if r == 0 and m.exit_code == 0:
                        warm_populated = True
                    sc_runs.append(m)

            elif sc == "cold_ws_dev_multicore":
                for r in range(runs):
                    tdir = tmp_root / f"target_cold_ws_dev_{r}"
                    cmd = [str(compiler), "build", "-p", "godelc"]
                    outp = tdir / "debug" / "godel"
                    sc_runs.append(
                        run_measured(
                            sc,
                            "Cold workspace dev `godel build -p godelc` (fast dev path)",
                            cmd,
                            ws_root,
                            _base_env(tdir, profile, ws_root=ws_root),
                            outp,
                            notes="uses cli_compile_lin_dev_a64 (use_fast_dev=true)",
                        )
                    )

            elif sc == "cold_release_multicore":
                for r in range(runs):
                    tdir = tmp_root / f"target_cold_rel_mc_{r}"
                    outp = tmp_root / f"out_cold_rel_mc_{r}"
                    cmd = [str(compiler), "build", "--release", "godelc/cli/godel.gl", "-o", str(outp)]
                    sc_runs.append(
                        run_measured(
                            sc,
                            "Cold release `godel build --release godelc/cli/godel.gl`",
                            cmd,
                            ws_root,
                            _base_env(tdir, profile, ws_root=ws_root),
                            outp,
                        )
                    )

            elif sc == "warm_noop":
                if not warm_populated:
                    print("[setup] Populating warm cache for warm_noop...", file=sys.stderr, flush=True)
                    setup_cmd = [str(compiler), "build", "godelc/cli/godel.gl", "-o", str(warm_out)]
                    sm = run_measured("setup_warm", "Warmup", setup_cmd, ws_root, _base_env(warm_target, False, ws_root=ws_root), warm_out)
                    if sm.exit_code != 0:
                        raise RuntimeError(f"Warmup build failed: {sm.notes}")
                    warm_populated = True
                for _ in range(runs):
                    cmd = [str(compiler), "build", "godelc/cli/godel.gl", "-o", str(warm_out)]
                    sc_runs.append(
                        run_measured(
                            sc,
                            "Warm no-op `godel build godelc/cli/godel.gl`",
                            cmd,
                            ws_root,
                            _base_env(warm_target, profile, ws_root=ws_root),
                            warm_out,
                        )
                    )

            elif sc == "inc_leaf_cli_help":
                ensure_inc_warm()
                orig_help = (inc_ws / "godelc" / "cli" / "help.gl").read_text(encoding="utf-8")
                try:
                    for r in range(runs):
                        (inc_ws / "godelc" / "cli" / "help.gl").write_text(orig_help, encoding="utf-8")
                        _mutate_cli_help(inc_ws, f"r{r}_{int(time.time())}")
                        cmd = [str(compiler), "build", "godelc/cli/godel.gl", "--root", str(inc_ws), "-o", str(inc_out)]
                        sc_runs.append(
                            run_measured(
                                sc,
                                "1-file leaf edit (`godelc/cli/help.gl`) rebuild",
                                cmd,
                                inc_ws,
                                _base_env(inc_target, profile, ws_root=inc_ws),
                                inc_out,
                            )
                        )
                finally:
                    (inc_ws / "godelc" / "cli" / "help.gl").write_text(orig_help, encoding="utf-8")

            elif sc == "inc_mid_lin_util":
                ensure_inc_warm()
                orig_lu = (inc_ws / "godelc" / "lin" / "ir" / "util.gl").read_text(encoding="utf-8")
                try:
                    for r in range(runs):
                        (inc_ws / "godelc" / "lin" / "ir" / "util.gl").write_text(orig_lu, encoding="utf-8")
                        _mutate_lin_util(inc_ws, f"r{r}_{int(time.time())}")
                        cmd = [str(compiler), "build", "godelc/cli/godel.gl", "--root", str(inc_ws), "-o", str(inc_out)]
                        sc_runs.append(
                            run_measured(
                                sc,
                                "1-file mid-DAG edit (`godelc/lin/ir/util.gl`) rebuild",
                                cmd,
                                inc_ws,
                                _base_env(inc_target, profile, ws_root=inc_ws),
                                inc_out,
                            )
                        )
                finally:
                    (inc_ws / "godelc" / "lin" / "ir" / "util.gl").write_text(orig_lu, encoding="utf-8")

            else:
                raise ValueError(f"Unknown scenario: {sc}")

            med = _median_run(sc_runs)
            results.append(med)
            print(
                f"[bench]   -> {sc}: wall={med.wall_s:.3f}s user={med.ru_utime_s:.2f}s "
                f"sys={med.ru_stime_s:.2f}s cpu={med.cpu_pct:.1f}% rss={med.ru_maxrss_mib:.1f}MiB "
                f"minflt={med.ru_minflt} rc={med.exit_code}",
                file=sys.stderr,
                flush=True,
            )

        git_sha = ""
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"], cwd=str(REPO_ROOT), text=True
            ).strip()
        except Exception:
            pass

        payload: dict[str, Any] = {
            "meta": {
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "git_sha": git_sha,
                "compiler": Path(compiler).name,
                "host": os.environ.get("GODEL_BENCH_HOST_LABEL", f"{platform.system().lower()}-{platform.machine().lower()}"),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
                "runs_per_scenario": runs,
                "profile_enabled": profile,
                "prefix_bridge_used": use_prefix_bridge,
            },
            "results": [dataclasses.asdict(r) for r in results],
        }
        return payload
    finally:
        if keep_tmp:
            print(f"[bench] Preserved temp dir: {tmp_root}", file=sys.stderr)
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)


def format_markdown(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines: list[str] = [
        "# Gödel Compiler Self-Build Speed Scoreboard",
        "",
        f"- **Date (UTC):** `{meta['timestamp_utc']}`",
        f"- **Git SHA:** `{meta['git_sha']}`",
        f"- **Host:** `{meta['machine']}` (`{meta['cpu_count']}` CPUs) — `{meta['platform']}`",
        f"- **Compiler:** `{meta['compiler']}`",
        "",
        "| Scenario | Wall (s) | User (s) | Sys (s) | CPU % | Peak RSS (MiB) | Minor Faults | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in payload["results"]:
        status = "OK" if r["exit_code"] == 0 else f"ERR({r['exit_code']})"
        lines.append(
            f"| `{r['scenario']}` | **{r['wall_s']:.3f}** | {r['ru_utime_s']:.2f} | "
            f"{r['ru_stime_s']:.2f} | {r['cpu_pct']:.1f}% | {r['ru_maxrss_mib']:.1f} | "
            f"{r['ru_minflt']:,} | {status} |"
        )

    # Add stage breakdown table if profile was enabled and captured
    prof_rows = [r for r in payload["results"] if r.get("stages_ms")]
    if prof_rows:
        lines.extend(["", "## Per-Stage Breakdown (`GODEL_BUILD_PROFILE=1`, wall ms)", ""])
        all_keys: list[str] = []
        for r in prof_rows:
            for k in r["stages_ms"]:
                if k not in all_keys:
                    all_keys.append(k)
        header = "| Stage | " + " | ".join(f"`{r['scenario']}`" for r in prof_rows) + " |"
        sep = "|---|" + "|".join("---:" for _ in prof_rows) + "|"
        lines.extend([header, sep])
        for k in all_keys:
            vals = " | ".join(f"{r['stages_ms'].get(k, 0):,}" for r in prof_rows)
            lines.append(f"| `{k}` | {vals} |")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Gödel compiler self-build speed across developer scenarios.")
    ap.add_argument(
        "--compiler",
        type=Path,
        default=DEFAULT_COMPILER,
        help="Path to godel compiler binary (default: ./bin/godel)",
    )
    ap.add_argument(
        "--scenarios",
        type=str,
        default="all",
        help=f"Comma-separated list of scenarios or 'all'. Choices: {', '.join(ALL_SCENARIOS)}",
    )
    ap.add_argument("--runs", type=int, default=1, help="Runs per scenario (reports median wall time)")
    ap.add_argument("--profile", action="store_true", help="Set GODEL_BUILD_PROFILE=1 and capture stage timings")
    ap.add_argument("--json-out", type=Path, default=None, help="Write JSON scoreboard to file")
    ap.add_argument("--md-out", type=Path, default=None, help="Write Markdown scoreboard to file")
    ap.add_argument("--keep-tmp", action="store_true", help="Do not delete temporary GODEL_TARGET_DIR/ws dirs")
    args = ap.parse_args()

    compiler = args.compiler.resolve()
    if not compiler.exists():
        print(f"error: compiler binary not found at {compiler}", file=sys.stderr)
        return 2

    if args.scenarios == "all":
        scenarios = list(ALL_SCENARIOS)
    else:
        scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
        bad = [s for s in scenarios if s not in ALL_SCENARIOS]
        if bad:
            print(f"error: unknown scenario(s): {bad}; valid: {ALL_SCENARIOS}", file=sys.stderr)
            return 2

    payload = run_benchmark(
        compiler=compiler,
        scenarios=scenarios,
        runs=max(1, args.runs),
        profile=args.profile,
        keep_tmp=args.keep_tmp,
    )

    md = format_markdown(payload)
    print(md)

    if args.json_out:
        if str(args.json_out) == "-":
            print(json.dumps(payload, indent=2))
        else:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")

    any_fail = any(r["exit_code"] != 0 for r in payload["results"])
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
