#!/bin/sh
set -u
export GODEL_FRONT=rust
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GODEL="${GODEL:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/w3/proof-lang/target/debug/godel}"
W=$(mktemp -d "${TMPDIR:-/tmp}/proof_v1.XXXXXX")
trap 'rm -rf "$W"' EXIT
fail=0
pass=0

echo "=== 1. Positive end-to-end verification tests ==="
for f in \
  "$ROOT/tests/proof_v1/sum_formula.gdl" \
  "$ROOT/tests/proof_v1/walk.gdl" \
  "$ROOT/tests/proof_v1/bsearch_and_frames.gdl" \
  "$ROOT/tests/proof_v1/callbacks_and_effects.gdl" \
  "$ROOT/tests/proof_v1/str_slice_coercion.gdl"
do
  b=$(basename "$f" .gdl)
  GODEL_LEAN_DIR="$W/$b" "$GODEL" check "$f" --lean --no-cache > "$W/$b.log" 2>&1
  rc=$?
  line=$(grep '^godel check: [0-9]* of [0-9]* contracts proved' "$W/$b.log" | tail -1)
  p=$(echo "$line" | sed -n 's/^godel check: \([0-9]*\) of \([0-9]*\) contracts proved, 0 open, 0 errors.*/\1 \2/p')
  th=$(echo "$line" | sed -n 's/.*, \([0-9]*\) of \([0-9]*\) theorems proved.*/\1 \2/p')
  thok=1
  if [ -n "$th" ]; then set -- $th; [ "$1" = "$2" ] || thok=0; fi
  set -- $p
  if [ $rc -ne 0 ] || [ $# -ne 2 ] || [ "$1" != "$2" ] || [ $thok -eq 0 ]; then
    echo "FAIL positive $b (rc=$rc): ${line:-no verdict}"
    tail -30 "$W/$b.log"
    fail=$((fail + 1))
  else
    echo "PASS positive $b: $line"
    pass=$((pass + 1))
  fi
done

echo "=== 2. Bit-Identical Strip Property (proof { ... } erases to 0 Core/Lin instructions) ==="
cat > "$W/with_proof.gdl" <<'EOF'
spec sum_to (n : Nat) : Nat :=
  if n = 0 then 0 else n + sum_to (n - 1)
theorem sum_formula (n : Nat)
    ensures 2 * sum_to n = n * (n + 1)
    decreases n :=
  if n = 0 then reveal sum_to
  else
    reveal sum_to
    sum_formula (n - 1)
def fast_sum (n : u64) : u64
    requires n <= 4294967295
    ensures result = sum_to n :=
  proof {
    let g := n + 1
    sum_formula n
  }
  n * (n + 1) / 2
def main ! IO := print_u64 (fast_sum 10)
EOF
cat > "$W/stripped.gdl" <<'EOF'
def fast_sum (n : u64) : u64 :=
  n * (n + 1) / 2
def main ! IO := print_u64 (fast_sum 10)
EOF
"$GODEL" lean --core-gdl -o "$W/with_proof.core" "$W/with_proof.gdl" > "$W/strip1.log" 2>&1
r1=$?
"$GODEL" lean --core-gdl -o "$W/stripped.core" "$W/stripped.gdl" > "$W/strip2.log" 2>&1
r2=$?
if [ $r1 -eq 0 ] && [ $r2 -eq 0 ]; then
  sed 's/line := [0-9]*/line := 0/g; s/with_proof\.gdl/PROG.gdl/g' "$W/with_proof.core" > "$W/a.core"
  sed 's/line := [0-9]*/line := 0/g; s/stripped\.gdl/PROG.gdl/g' "$W/stripped.core" > "$W/b.core"
  if diff -u "$W/a.core" "$W/b.core" > "$W/strip.diff"; then
    echo "PASS bit-identical-strip: Core IR is byte-for-byte identical with and without proof { ... }"
    pass=$((pass + 1))
  else
    echo "FAIL bit-identical-strip"
    head -30 "$W/strip.diff"
    fail=$((fail + 1))
  fi
else
  echo "FAIL bit-identical-strip (r1=$r1 r2=$r2)"
  cat "$W/strip1.log" "$W/strip2.log" | head -30
  fail=$((fail + 1))
fi

echo "=== 3. Two-way firewall compile-error rejections ==="
for f in \
  "$ROOT/tests/proof_v1/firewall_reject/rej_mut_in_proof.gdl" \
  "$ROOT/tests/proof_v1/firewall_reject/rej_slice_mut_in_proof.gdl" \
  "$ROOT/tests/proof_v1/firewall_reject/rej_io_in_proof.gdl" \
  "$ROOT/tests/proof_v1/firewall_reject/rej_alloc_in_proof.gdl" \
  "$ROOT/tests/proof_v1/firewall_reject/rej_bare_thm_call.gdl" \
  "$ROOT/tests/proof_v1/firewall_reject/rej_bare_spec_call.gdl" \
  "$ROOT/tests/proof_v1/firewall_reject/rej_bare_reveal.gdl"
do
  b=$(basename "$f" .gdl)
  "$GODEL" check "$f" > "$W/$b.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ] && grep -qi 'proof {' "$W/$b.log"; then
    echo "PASS firewall-reject $b: $(grep -i 'error' "$W/$b.log" | head -1)"
    pass=$((pass + 1))
  else
    echo "FAIL firewall-reject $b (rc=$rc):"
    cat "$W/$b.log"
    fail=$((fail + 1))
  fi
done

echo "=== 4. Semantic rejection tests (bad callback & bad effect handler) ==="
for f in \
  "$ROOT/tests/proof_v1/firewall_reject/rej_bad_callback.gdl" \
  "$ROOT/tests/proof_v1/firewall_reject/rej_bad_effect_handler.gdl"
do
  b=$(basename "$f" .gdl)
  GODEL_LEAN_DIR="$W/$b" "$GODEL" check "$f" --lean --no-cache > "$W/$b.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "PASS semantic-reject $b: rejected as expected (rc=$rc)"
    pass=$((pass + 1))
  else
    echo "FAIL semantic-reject $b: unexpectedly passed!"
    cat "$W/$b.log"
    fail=$((fail + 1))
  fi
done

echo "=== Summary: $pass passed, $fail failed ==="
[ $fail -eq 0 ]
