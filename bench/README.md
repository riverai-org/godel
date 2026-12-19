# `bench/` — Pure-Gödel Benchmark Suites

This directory contains self-hosted Gödel (`.gl`) CPU, GPU, and standard-library benchmarks.

## Featured Suites

| Path | Description |
|---|---|
| [`suite500/`](suite500/README.md) | **Suite500:** 500 paired `.gl` vs `.c` benchmarks across 20 domains (`1.0676×` ARM64 / `1.0759×` Zen 4 vs Peak-LTO Clang) |
| [`gb300/`](gb300/README.md) | **GB300 Suite:** 120 NVIDIA Blackwell (`sm_103a`) GPU kernels and multi-stage pipelines vs upstream open-source libraries |
| [`benchmarks_game/`](benchmarks_game/README.md) | Classic Computer Language Benchmarks Game workloads |
| [`diverse40/`](diverse40/README.md) | 40 diverse algorithm & systems benchmarks |
| [`techempower/`](techempower/README.md) | Web & serialization benchmarks |
| [`stdlib_vs_external/`](stdlib_vs_external/) · [`functional_seq/`](functional_seq/) | Standard-library codec and `std.seq` pipeline benchmarks |
| [`godel/`](godel/) | Standalone `.gl` microbenchmarks (`chacha20`, `fusion`, `msort`, `packet`, `rbtree`, `spsc`) |
| [`build_speed/`](build_speed/) | Compiler build-speed benchmarks |

For the quad-protocol HTTP server (`HTTP/1.1` + `h2c` + `TLS 1.3 h2/h1` + `QUIC v1/HTTP/3`) benchmarks, see [`demos/httpd/`](../demos/httpd/README.md).

## Quick Start

```sh
# Run Suite500 benchmarks (or filter to a subset):
python3 bench/suite500/run_suite500.py --help

# Build and run a standalone microbenchmark:
./bin/godel build bench/godel/full/chacha20_block_ref.gl -o /tmp/chacha20_block_ref
/tmp/chacha20_block_ref
```
