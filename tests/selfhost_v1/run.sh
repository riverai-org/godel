#!/bin/sh
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GODEL="${GODEL:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/w4/selfhost-lang/godel-stage2}"
W=$(mktemp -d "${TMPDIR:-/tmp}/selfhost_v1.XXXXXX")
trap 'rm -rf "$W"' EXIT
fail=0
pass=0

check_pos() {
  f="$1"
  want_out="$2"
  b=$(basename "$f" .gdl)
  if ! "$GODEL" fmt --check "$f" > "$W/$b.fmt.log" 2>&1; then
    echo "FAIL fmt --check $b:"
    cat "$W/$b.fmt.log"
    fail=$((fail + 1))
    return
  fi
  if ! "$GODEL" check "$f" > "$W/$b.chk.log" 2>&1; then
    echo "FAIL check $b:"
    cat "$W/$b.chk.log"
    fail=$((fail + 1))
    return
  fi
  if ! "$GODEL" build "$f" -o "$W/$b.bin" > "$W/$b.bld.log" 2>&1; then
    echo "FAIL build $b:"
    cat "$W/$b.bld.log"
    fail=$((fail + 1))
    return
  fi
  got=$("$W/$b.bin" 2>&1)
  rc=$?
  if [ "$rc" -ne 0 ] || [ "$got" != "$want_out" ]; then
    echo "FAIL run $b (rc=$rc): got '$got', want '$want_out'"
    fail=$((fail + 1))
    return
  fi
  echo "PASS pos $b (fmt + check + build + run = '$got')"
  pass=$((pass + 1))
}

echo "=== 1. Positive end-to-end tests (fmt --check, check, build, execute) ==="
check_pos "$ROOT/tests/selfhost_v1/sum_formula.gdl" "505036"
check_pos "$ROOT/tests/selfhost_v1/walk.gdl" "2026"
check_pos "$ROOT/tests/selfhost_v1/bsearch.gdl" "27"
check_pos "$ROOT/tests/selfhost_v1/callbacks_and_effects.gdl" "20010201"
check_pos "$ROOT/tests/selfhost_v1/str_slice_coercion.gdl" "221041041"
check_pos "$ROOT/tests/selfhost_v1/repr_c_wire.gdl" "241711179403647"

echo "=== 2. Bit-Identical Strip Property (proof { ... } & theorem erase to 0 Lin/ELF bytes) ==="
cat > "$W/strip_cmp.gdl" <<'EOF'
module test.selfhost_v1.strip_cmp

spec sum_to (n : Nat) : Nat :=
  if n = 0 then 0 else n + sum_to (n - 1)

theorem sum_formula (n : Nat)
    ensures 2 * sum_to n = n * (n + 1)
    decreases n :=
  if n = 0 then
    reveal sum_to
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
"$GODEL" emit-lin --no-check-ids "$W/strip_cmp.gdl" > "$W/with_proof.lin" 2> "$W/strip1.err"
r1=$?
"$GODEL" build "$W/strip_cmp.gdl" -o "$W/with_proof.elf" > "$W/elf1.err" 2>&1
r3=$?
cat > "$W/strip_cmp.gdl" <<'EOF'
module test.selfhost_v1.strip_cmp













def fast_sum (n : u64) : u64
    :=





  n * (n + 1) / 2

def main ! IO := print_u64 (fast_sum 10)
EOF
"$GODEL" emit-lin --no-check-ids "$W/strip_cmp.gdl" > "$W/stripped.lin" 2> "$W/strip2.err"
r2=$?
"$GODEL" build "$W/strip_cmp.gdl" -o "$W/stripped.elf" > "$W/elf2.err" 2>&1
r4=$?
if [ $r1 -eq 0 ] && [ $r2 -eq 0 ] && [ $r3 -eq 0 ] && [ $r4 -eq 0 ] \
   && cmp -s "$W/with_proof.lin" "$W/stripped.lin" \
   && cmp -s "$W/with_proof.elf" "$W/stripped.elf"; then
  echo "PASS bit-identical-strip (Lin + AArch64 ELF byte-for-byte identical: $(sha256sum "$W/with_proof.elf" | awk '{print $1}'))"
  pass=$((pass + 1))
else
  echo "FAIL bit-identical-strip (r1=$r1 r2=$r2 r3=$r3 r4=$r4)"
  diff -u "$W/with_proof.lin" "$W/stripped.lin" | head -30
  cat "$W/strip1.err" "$W/strip2.err" "$W/elf1.err" "$W/elf2.err" | head -30
  fail=$((fail + 1))
fi

check_rej() {
  f="$1"
  pat="$2"
  b=$(basename "$f" .gdl)
  "$GODEL" check "$f" > "$W/$b.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ] && grep -qi "$pat" "$W/$b.log"; then
    echo "PASS reject $b: $(grep -i "$pat" "$W/$b.log" | head -1)"
    pass=$((pass + 1))
  else
    echo "FAIL reject $b (rc=$rc, want '$pat'):"
    cat "$W/$b.log"
    fail=$((fail + 1))
  fi
}

echo "=== 3. Firewall, repr(C) & Contract Rejection Tests ==="
check_rej "$ROOT/tests/selfhost_v1/reject/rej_bare_thm_call.gdl" "wrap in 'proof { ... }'"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_bare_reveal.gdl" "wrap in 'proof { ... }'"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_mut_in_proof.gdl" "cannot mutate"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_slice_mut_in_proof.gdl" "cannot mutate"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_io_in_proof.gdl" "proof {"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_alloc_in_proof.gdl" "Alloc"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_repr_c_padding.gdl" "implicit padding"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_repr_c_trailing_pad.gdl" "trailing implicit padding"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_repr_c_bool_field.gdl" "invalid bit patterns"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_repr_c_missing_attr.gdl" "repr(C)"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_effect_op_bad_ensures.gdl" "proposition"
check_rej "$ROOT/tests/selfhost_v1/reject/rej_callback_bad_refinement.gdl" "proposition"

echo "=== Summary: $pass passed, $fail failed ==="
[ $fail -eq 0 ]
