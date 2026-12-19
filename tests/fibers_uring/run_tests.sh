#!/usr/bin/env bash
set -euo pipefail

GODEL="${1:-./bin/godel}"

for f in \
  tests/fibers_uring/test_par_speedup.gdl \
  tests/fibers_uring/test_10k_fibers.gdl \
  tests/fibers_uring/test_net_fiber_echo.gdl \
  tests/fibers_uring/test_fuzz_sched.gdl; do
  echo "=== $f ==="
  "$GODEL" check --no-cache "$f"
  "$GODEL" run --backend a64 "$f"
done
echo "All fibers_uring tests passed!"
