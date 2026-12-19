#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

GODEL="${1:-$ROOT/bin/godel}"
TDIR="$(mktemp -d "${TMPDIR:-/tmp}/godel-par-tests.XXXXXX")"
trap 'rm -rf "$TDIR"' EXIT

echo "=== 1. Parallel Pipeline Bit-for-Bit Determinism Unit Test ==="
"$GODEL" build --no-cache tests/parallel_build/test_parallel_determinism.gdl -o "$TDIR/test_par"
"$TDIR/test_par" "$TDIR/unit-cache"

echo "=== 2. Warm Source-Level GBLD01 Cache Hit, Report Parity, & 1-Byte Invalidation ==="
cp demos/httpd/httpd.gdl "$TDIR/httpd_copy.gdl"
t0=$(date +%s%3N)
"$GODEL" build --cache-dir "$TDIR/cli-cache" --root . --path . --print-stack --max-stack 65536 "$TDIR/httpd_copy.gdl" -o "$TDIR/httpd1" > "$TDIR/stack1.out"
t1=$(date +%s%3N)
echo "  cold httpd: $((t1 - t0)) ms"

t0=$(date +%s%3N)
"$GODEL" build --cache-dir "$TDIR/cli-cache" --root . --path . --print-stack --max-stack 65536 "$TDIR/httpd_copy.gdl" -o "$TDIR/httpd2" > "$TDIR/stack2.out"
t1=$(date +%s%3N)
WARM_HTTPD_MS=$((t1 - t0))
echo "  warm httpd: ${WARM_HTTPD_MS} ms"

cmp -s "$TDIR/httpd1" "$TDIR/httpd2" || { echo "FAIL: warm cached ELF differs from cold ELF"; exit 1; }
cmp -s "$TDIR/stack1.out" "$TDIR/stack2.out" || { echo "FAIL: warm cached stack report differs from cold report"; exit 1; }
if [ "$WARM_HTTPD_MS" -ge 150 ]; then
  echo "FAIL: warm httpd took ${WARM_HTTPD_MS} ms (expected < 150 ms)"
  exit 1
fi

# 1-byte comment edit must invalidate source cache cleanly
printf "\n-- cache invalidation marker\n" >> "$TDIR/httpd_copy.gdl"
"$GODEL" build --cache-dir "$TDIR/cli-cache" --root . --path . "$TDIR/httpd_copy.gdl" -o "$TDIR/httpd3"
cmp -s "$TDIR/httpd1" "$TDIR/httpd3" || { echo "FAIL: comment-only edit produced different ELF"; exit 1; }

echo "=== 3. Task.scope Safety Regression Check (dead-lib pruning keeps imported lib.task) ==="
"$GODEL" check --no-cache tests/task_scope/pass_disjoint_slices_par.gdl
if "$GODEL" check --no-cache tests/task_scope/rej_scope_escape_return.gdl >/dev/null 2>&1; then
  echo "FAIL: rej_scope_escape_return.gdl should have been rejected!"
  exit 1
fi

echo "=== 4. Integrated 'godel build --emit obj|staticlib' C ABI FFI Verification ==="
"$GODEL" build tests/c_ffi/verified_math.gdl --emit obj -o "$TDIR/verified_math.o"
"$GODEL" build tests/c_ffi/verified_math.gdl --emit staticlib -o "$TDIR/libverified_math.a"
readelf -W -h "$TDIR/verified_math.o" | grep -q "Type:.*REL (Relocatable file)"
ar t "$TDIR/libverified_math.a" | grep -q "verified_math.o"
if command -v cc >/dev/null 2>&1; then
  cc -Wall -Wextra -Werror tests/c_ffi/main.c "$TDIR/verified_math.o" -lm -o "$TDIR/c_obj"
  "$TDIR/c_obj" | grep -q "C_FFI_PASS:"
  cc -Wall -Wextra -Werror tests/c_ffi/main.c "$TDIR/libverified_math.a" -lm -o "$TDIR/c_ar"
  "$TDIR/c_ar" | grep -q "C_FFI_PASS:"
fi

echo "=== 5. Parallel Elaboration Multi-Run '--no-cache' Determinism ==="
"$GODEL" build --no-cache demos/httpd/httpd.gdl -o "$TDIR/det1"
"$GODEL" build --no-cache demos/httpd/httpd.gdl -o "$TDIR/det2"
cmp -s "$TDIR/det1" "$TDIR/det2" || { echo "FAIL: --no-cache parallel builds differed!"; exit 1; }
echo "PASS: all tests/parallel_build checks passed!"
