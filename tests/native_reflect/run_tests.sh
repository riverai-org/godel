#!/usr/bin/env bash
set -euo pipefail

GODEL="${1:-./bin/godel}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/native-reflect-test.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "=== 1. Check module & test files ==="
"$GODEL" check --no-cache gkernel/kernel/native_reflect.gdl
"$GODEL" check --no-cache tests/native_reflect/test_positive.gdl
"$GODEL" check --no-cache tests/native_reflect/test_refusal.gdl
"$GODEL" check --no-cache tests/native_reflect/bench_reflect.gdl

echo "=== 2. Native AArch64 W^X Verified Reflection Suites ==="
"$GODEL" build tests/native_reflect/test_positive.gdl -o "$WORK/test_positive"
"$GODEL" build tests/native_reflect/test_refusal.gdl -o "$WORK/test_refusal"
"$GODEL" build tests/native_reflect/bench_reflect.gdl -o "$WORK/bench_reflect"
"$WORK/test_positive"
"$WORK/test_refusal"
"$WORK/bench_reflect"

echo "=== 3. Interpreter Fallback Verification (--backend interp) ==="
"$GODEL" run --backend interp tests/native_reflect/test_positive.gdl
"$GODEL" run --backend interp tests/native_reflect/test_refusal.gdl
"$GODEL" run --backend interp tests/native_reflect/bench_reflect.gdl

echo "All native_reflect suites passed!"
