#!/bin/sh
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GODEL="${GODEL:-$ROOT/bin/godel}"
W=$(mktemp -d "${TMPDIR:-/tmp}/lawful_v1.XXXXXX")
trap 'rm -rf "$W"' EXIT
fail=0
pass=0

echo "=== 1. Verify lib/lawful.gdl (0 open, 0 errors, default + rust frontend) ==="
GODEL_LEAN_DIR="$W/lib_lawful" "$GODEL" check "$ROOT/lib/lawful.gdl" --lean --no-cache > "$W/lib_lawful.log" 2>&1
rc=$?
line=$(grep '^godel check: [0-9]* of [0-9]* contracts proved' "$W/lib_lawful.log" | tail -1)
p=$(echo "$line" | sed -n 's/^godel check: \([0-9]*\) of \([0-9]*\) contracts proved, 0 open, 0 errors.*/\1 \2/p')
set -- $p
if [ $rc -ne 0 ] || [ $# -ne 2 ] || [ "$1" != "$2" ]; then
  echo "FAIL lib/lawful.gdl (rc=$rc): ${line:-no verdict}"
  tail -30 "$W/lib_lawful.log"
  fail=$((fail + 1))
else
  echo "PASS lib/lawful.gdl: $line"
  pass=$((pass + 1))
fi

echo "=== 2. Verify tests/lawful_v1/lawful_v1_proofs.gdl (with proof { ... } under GODEL_FRONT=rust) ==="
GODEL_FRONT=rust GODEL_LEAN_DIR="$W/proofs" "$GODEL" check "$ROOT/tests/lawful_v1/lawful_v1_proofs.gdl" --lean > "$W/proofs.log" 2>&1
rc=$?
line=$(grep '^godel check: [0-9]* of [0-9]* contracts proved' "$W/proofs.log" | tail -1)
p=$(echo "$line" | sed -n 's/^godel check: \([0-9]*\) of \([0-9]*\) contracts proved, 0 open, 0 errors.*/\1 \2/p')
set -- $p
if [ $rc -ne 0 ] || [ $# -ne 2 ] || [ "$1" != "$2" ]; then
  echo "FAIL lawful_v1_proofs (rc=$rc): ${line:-no verdict}"
  tail -30 "$W/proofs.log"
  fail=$((fail + 1))
else
  echo "PASS lawful_v1_proofs: $line"
  pass=$((pass + 1))
fi

echo "=== 3. Negative compile-time rejection tests: raw NaN-bearing f64 ==="
for f in \
  "$ROOT/tests/lawful_v1/reject/rej_f64_lawful_eq.gdl" \
  "$ROOT/tests/lawful_v1/reject/rej_f64_lawful_ord.gdl" \
  "$ROOT/tests/lawful_v1/reject/rej_f64_lawful_hash.gdl" \
  "$ROOT/tests/lawful_v1/reject/rej_f64_ord.gdl"
do
  b=$(basename "$f" .gdl)
  "$GODEL" check "$f" > "$W/$b.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "PASS reject $b: $(grep -i 'error' "$W/$b.log" | head -1)"
    pass=$((pass + 1))
  else
    echo "FAIL reject $b: unexpectedly accepted!"
    cat "$W/$b.log"
    fail=$((fail + 1))
  fi
done

echo "=== 4. Negative law-proof rejection test: broken LawfulEq instance ==="
GODEL_LEAN_DIR="$W/bad_law" "$GODEL" check "$ROOT/tests/lawful_v1/reject/rej_broken_law.gdl" --lean --no-cache > "$W/bad_law.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "PASS reject rej_broken_law: rejected as expected (rc=$rc)"
  pass=$((pass + 1))
else
  echo "FAIL reject rej_broken_law: unexpectedly accepted!"
  cat "$W/bad_law.log"
  fail=$((fail + 1))
fi

echo "=== Summary: $pass passed, $fail failed ==="
[ $fail -eq 0 ]
