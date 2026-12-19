#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

GODEL="${1:-$ROOT/bin/godel}"
if [ ! -x "$GODEL" ]; then
  echo "error: godel binary not found at $GODEL" >&2
  exit 2
fi

PASS=0
FAIL=0

echo "========================================================================="
echo "  Godel Concurrency v2 Verification & Multicore Stress Suite (Task K1)"
echo "  Binary: $GODEL"
echo "========================================================================="

echo ""
echo "=== 1. Library check & unit tests (lib/sync.gdl, lib/task.gdl, lib/linear_token.gdl) ==="
for libf in lib/sync.gdl lib/task.gdl lib/linear_token.gdl; do
  "$GODEL" check --no-cache "$libf"
  "$GODEL" test "$libf"
  PASS=$((PASS + 1))
done

echo ""
echo "=== 2. godel prove --no-cache Formal Verification (100% gkernel-checked) ==="
PROVE_OK=(
  tests/concurrency_v2/prove_inv_mutex.gdl
  tests/concurrency_v2/prove_ranked_mutex_ok.gdl
  tests/concurrency_v2/prove_quota_pool.gdl
)
for pf in "${PROVE_OK[@]}"; do
  echo "--- prove: $pf ---"
  out="$("$GODEL" prove --no-cache "$pf" 2>&1)"
  printf '%s\n' "$out"
  if ! printf '%s\n' "$out" | grep -qE "^\[ok\] ${pf}[[:space:]]+[0-9]+ verified"; then
    echo "FAIL: $pf did not achieve 100% gkernel-checked PROVED!" >&2
    FAIL=$((FAIL + 1))
  else
    PASS=$((PASS + 1))
  fi
done

echo ""
echo "=== 3. godel prove --no-cache Negative Proof Test (AB-BA Deadlock Refusal) ==="
ABBA_FILE="tests/concurrency_v2/prove_ranked_mutex_abba_fail.gdl"
set +e
abba_out="$("$GODEL" prove --no-cache "$ABBA_FILE" 2>&1)"
abba_rc=$?
set -e
if [ "$abba_rc" -eq 0 ]; then
  echo "FAIL: $ABBA_FILE was unexpectedly proved (AB-BA deadlock order MUST be refused!)" >&2
  FAIL=$((FAIL + 1))
elif ! printf '%s\n' "$abba_out" | grep -q "assert.pre.RankedTok.acquire"; then
  echo "FAIL: $ABBA_FILE failed, but did not report RankedTok.acquire precondition violation:" >&2
  printf '%s\n' "$abba_out" >&2
  FAIL=$((FAIL + 1))
else
  echo "PASS (refused AB-BA lock order): $ABBA_FILE"
  printf '%s\n' "$abba_out" | grep -E "error\[prove\]|FAILED" | head -n 3
  PASS=$((PASS + 1))
fi

echo ""
echo "=== 4. Compile-Fail Negative Safety Tests (rej_*.gdl) ==="
for rf in tests/concurrency_v2/rej_*.gdl; do
  want="$(head -n 1 "$rf" | sed -n 's/^-- reject: //p')"
  set +e
  out="$("$GODEL" check --no-cache "$rf" 2>&1)"
  rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    echo "FAIL: $rf was accepted (expected rejection containing '$want')" >&2
    FAIL=$((FAIL + 1))
  elif [ -n "$want" ] && ! printf '%s' "$out" | grep -qF "$want"; then
    echo "FAIL: $rf rejected, but output did not contain '$want':" >&2
    printf '%s\n' "$out" >&2
    FAIL=$((FAIL + 1))
  else
    echo "PASS (rejected): $rf"
    printf '  %s\n' "$(printf '%s\n' "$out" | head -n 2 | tr '\n' ' ')"
    PASS=$((PASS + 1))
  fi
done

echo ""
echo "=== 5. Native 8-Core AArch64 Combinator & Multicore Stress Tests ==="
for tf in \
  tests/concurrency_v2/test_combinators.gdl \
  tests/concurrency_v2/test_stress_8core.gdl; do
  echo "--- $tf ---"
  "$GODEL" check --no-cache "$tf"
  "$GODEL" run --backend a64 "$tf"
  PASS=$((PASS + 1))
done

echo ""
echo "=== 6. Existing Concurrency Regression Suites ==="
bash tests/task_scope/run_tests.sh "$GODEL"
bash tests/fibers_uring/run_tests.sh "$GODEL"
PASS=$((PASS + 2))

echo ""
echo "========================================================================="
echo "  Concurrency v2 Summary: $PASS passed, $FAIL failed"
echo "========================================================================="
[ "$FAIL" -eq 0 ]
