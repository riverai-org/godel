# Gödel Compiler Self-Build Speed Benchmark (`bench/build_speed/`)

Permanent, reproducible benchmark suite measuring end-to-end compiler self-build
speed for `godelc/cli/godel.gl` across realistic developer workflows.

## Scenarios

| Scenario | Command / Setup | What It Measures |
|---|---|---|
| `cold_dev_1core` | `taskset -c 0 godel build godelc/cli/godel.gl` (cold `GODEL_TARGET_DIR`) | Single-core cold build (models current single-core Darwin behavior until `rt.thread_spawn` is implemented on macOS) |
| `cold_dev_multicore` | `godel build godelc/cli/godel.gl` (cold `GODEL_TARGET_DIR`) | Default multi-core single-file dev build |
| `cold_ws_dev_multicore` | `godel build -p godelc` (cold `GODEL_TARGET_DIR`) | Workspace dev fast path (`cli_compile_lin_dev_a64`, `use_fast_dev=true`) |
| `cold_release_multicore` | `godel build --release godelc/cli/godel.gl` (cold `GODEL_TARGET_DIR`) | Full release self-build with all LinIR + MachIR optimizations |
| `warm_noop` | `godel build godelc/cli/godel.gl` (warm `GODEL_TARGET_DIR`) | Whole-build `dep` / `GBLD01` cache hit latency |
| `inc_leaf_cli_help` | Isolated `$TMPDIR` copy; mutate 1 string literal in `godelc/cli/help.gl` -> rebuild | 1-file leaf-module edit inner loop |
| `inc_mid_lin_util` | Isolated `$TMPDIR` copy; mutate 1 helper literal in `godelc/lin/ir/util.gl` -> rebuild | 1-file mid-DAG edit inner loop (imported by 20+ LinIR passes) |

All `GODEL_TARGET_DIR` caches and mutated workspace copies live in `$TMPDIR` and
are removed automatically on exit (pass `--keep-tmp` to inspect them).

## Usage

```bash
# Run the full 7-scenario scoreboard with GODEL_BUILD_PROFILE=1 stage timings
python3 bench/build_speed/bench_compiler_build.py \
  --compiler ./bin/godel \
  --profile \
  --json-out "$TMPDIR/build_speed.json" \
  --md-out "$TMPDIR/build_speed.md"

# Run a subset of scenarios (e.g., fast dev + incremental loop)
python3 bench/build_speed/bench_compiler_build.py \
  --scenarios cold_ws_dev_multicore,warm_noop,inc_leaf_cli_help,inc_mid_lin_util \
  --profile

# Multi-run median measurement
python3 bench/build_speed/bench_compiler_build.py \
  --scenarios cold_dev_multicore,cold_ws_dev_multicore,warm_noop \
  --runs 3 --profile
```

### Metrics Captured

Each scenario spawns the compiler directly and collects exact kernel accounting
via `os.wait4(pid, 0)`:

- `wall_s`: monotonic wall-clock seconds
- `ru_utime_s` / `ru_stime_s`: user and kernel CPU seconds
- `cpu_pct`: `(ru_utime_s + ru_stime_s) / wall_s * 100`
- `ru_maxrss_mib`: peak resident set size in MiB (normalized across Linux KiB and macOS bytes)
- `ru_minflt` / `ru_majflt`: minor and major page faults
- `stages_ms`: parsed `[profile]` stage timings when `--profile` (`GODEL_BUILD_PROFILE=1`) is enabled

## Current Baseline (`aarch64-linux`, ARM Neoverse-V2, `1.57M` LOC)

Host: `aarch64` Linux (`72` CPUs, ARM Neoverse-V2, `./bin/godel` compiling `1,569,989` LOC across `godelc/`, `std/`, and `gkernel/`):

| Scenario | Wall (s) | User (s) | Sys (s) | CPU % | Peak RSS (MiB) | Minor Faults |
|---|---:|---:|---:|---:|---:|---:|
| `cold_dev_multicore` | **17.177** | 91.50 | 4.74 | 560.3% | 5,690.1 | 2,048,765 |
| `cold_ws_dev_multicore` | **19.746** | 94.92 | 6.17 | 512.0% | 7,337.5 | 2,587,698 |
| `cold_release_multicore` | **59.471** | 455.57 | 6.04 | 776.2% | 6,801.3 | 2,662,569 |
| `inc_leaf_cli_help` | **1.827** | 4.11 | 1.56 | 310.4% | 2,079.4 | 669,276 |
| `warm_noop` | **0.033** | 0.02 | 0.01 | 99.4% | 16.0 | 1,647 |
