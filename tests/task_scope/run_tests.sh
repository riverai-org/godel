#!/usr/bin/env bash
set -euo pipefail

GODEL="${1:-./bin/godel}"
PASS=0
FAIL=0

echo "=== Positive tests (check + run interp + run a64) ==="
for f in tests/task_scope/pass_*.gdl; do
  echo "--- $f ---"
  "$GODEL" check --no-cache "$f"
  "$GODEL" run --backend interp "$f"
  "$GODEL" run --backend a64 "$f"
  PASS=$((PASS + 1))
done

echo ""
echo "=== Negative (compile_fail) tests ==="
for f in tests/task_scope/rej_*.gdl; do
  want="$(head -n 1 "$f" | sed -n 's/^-- reject: //p')"
  set +e
  out="$("$GODEL" check --no-cache "$f" 2>&1)"
  rc=$?
  set -e
  if [ "$rc" -eq 0 ]; then
    echo "FAIL: $f was accepted (expected rejection containing '$want')" >&2
    FAIL=$((FAIL + 1))
  elif [ -n "$want" ] && ! printf '%s' "$out" | grep -qF "$want"; then
    echo "FAIL: $f rejected, but output did not contain '$want':" >&2
    printf '%s\n' "$out" >&2
    FAIL=$((FAIL + 1))
  else
    echo "PASS (rejected): $f"
    printf '  %s\n' "$(printf '%s\n' "$out" | head -n 2 | tr '\n' ' ')"
    PASS=$((PASS + 1))
  fi
done

echo ""
echo "Summary: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
