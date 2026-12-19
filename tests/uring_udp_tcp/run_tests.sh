#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

GODEL="${1:-${GODEL:-$ROOT/bin/godel}}"

echo "=== [1/5] Proving std/http/scan_simd.gl (100% gkernel-checked, 0 open obligations) ==="
"$GODEL" prove --no-cache std/http/scan_simd.gl

echo "=== [2/5] Running std/http/scan_simd.gl unit tests & impl equivalence checks ==="
"$GODEL" test std/http/scan_simd.gl
"$GODEL" check --no-cache --verify-impls --cases 200 std/http/scan_simd.gl

echo "=== [3/5] Checking std/net_fiber.gl & existing fibers_uring regression test ==="
"$GODEL" check --no-cache std/net_fiber.gl
"$GODEL" run --backend a64 tests/fibers_uring/test_net_fiber_echo.gl

echo "=== [4/5] Running native multicore Task.scope + FiberNet UDP+TCP io_uring & fallback suite ==="
"$GODEL" check --no-cache tests/uring_udp_tcp/test_concurrent_udp_tcp.gl
"$GODEL" run --backend a64 tests/uring_udp_tcp/test_concurrent_udp_tcp.gl
"$GODEL" check --no-cache tests/uring_udp_tcp/test_uring_batch_and_fallback.gl
"$GODEL" run --backend a64 tests/uring_udp_tcp/test_uring_batch_and_fallback.gl

echo "=== [5/5] Running verified 4 KB HTTP/1.1, HTTP/2 & QUIC scanner throughput benchmark ==="
"$GODEL" check --no-cache tests/uring_udp_tcp/bench_http_scan.gl
"$GODEL" run --backend a64 tests/uring_udp_tcp/bench_http_scan.gl

echo "=== ALL H4a URING UDP+TCP & FAST SCANNER TESTS PASSED ==="
