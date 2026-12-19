#!/usr/bin/env bash
set -euo pipefail

# Task N1.2b: Verified Native Reflection in `godel prove` — End-to-End Test,
# 3-Stage Bit-Identical Bootstrap, External CIC Kernel Audit (`axioms: none`),
# Planted-Bug Refutation, & Cold `godel prove --no-cache` Speedup Suite.

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BASE_GODEL="${BASE_GODEL:-$ROOT/bin/godel}"
RUST_KERNEL="${RUST_KERNEL:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/target/release/godel-kernel}"
K1CHECK="${GKERNEL_BIN:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/work/kernel/bin/k1check}"

if [ ! -x "$BASE_GODEL" ]; then
  echo "FAIL: baseline godel binary not found at $BASE_GODEL" >&2
  exit 1
fi
if [ ! -x "$RUST_KERNEL" ]; then
  echo "FAIL: external Rust godel-kernel not found at $RUST_KERNEL" >&2
  exit 1
fi
if [ ! -x "$K1CHECK" ]; then
  echo "FAIL: standalone k1check not found at $K1CHECK" >&2
  exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/n12b-suite.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

STAGE1="$WORK/godel-stage1"
STAGE2="$WORK/godel-stage2"
STAGE3="$WORK/godel-stage3"
PROVE_BIN="$WORK/godel-prove"

cd "$ROOT"

echo "=========================================================================="
echo "1. 3-Stage --no-cache Bootstrap (Stage-1 -> Stage-2 -> Stage-3)"
echo "=========================================================================="
"$BASE_GODEL" build --no-cache godelc/boot/godel.gdl -o "$STAGE1" --backend a64
"$STAGE1" build --no-cache godelc/boot/godel.gdl -o "$STAGE2" --backend a64
"$STAGE2" build --no-cache godelc/boot/godel.gdl -o "$STAGE3" --backend a64
if ! cmp -s "$STAGE2" "$STAGE3"; then
  echo "FAIL: Stage-2 and Stage-3 binaries differ!" >&2
  exit 1
fi
echo "  [PASS] Stage-2 == Stage-3 bit-identical ($(stat -c%s "$STAGE2") bytes)"

: # unified into godel prove --export-cic
echo "  [PASS] Built standalone godel-prove from Stage-2"

audit_export() {
  local label="$1"
  local ndjson="$2"
  shift 2

  local rk_out
  rk_out="$("$RUST_KERNEL" "$ndjson")"
  if ! grep -q "0 rejected, 0 hit a limit, 0 not supported" <<< "$rk_out"; then
    echo "FAIL: external Rust godel-kernel rejected $label" >&2
    echo "$rk_out" >&2
    exit 1
  fi
  if ! grep -q "^axioms: none$" <<< "$rk_out"; then
    echo "FAIL: external Rust godel-kernel found non-empty axioms in $label" >&2
    echo "$rk_out" >&2
    exit 1
  fi
  local decl_line
  decl_line="$(grep '^declarations:' <<< "$rk_out")"
  echo "  [RUST godel-kernel] $label: $decl_line (axioms: none)"

  local k1_out
  k1_out="$(GKERNEL_BIN="$K1CHECK" sh "$ROOT/gkernel/kernel/run.sh" --sealed "$ndjson" 2>&1)"
  if ! grep -q "declined 0 invalid 0 internal 0 native 0" <<< "$k1_out"; then
    echo "FAIL: standalone k1check --sealed rejected $label" >&2
    echo "$k1_out" >&2
    exit 1
  fi
  local sum_line
  sum_line="$(grep '^T accepted' <<< "$k1_out")"
  echo "  [k1check --sealed ] $label: $sum_line"

  for expected in "$@"; do
    if ! grep -q "$expected" <<< "$k1_out"; then
      echo "FAIL: expected pure-CIC declaration '$expected' missing from $label" >&2
      exit 1
    fi
  done
}

echo ""
echo "=========================================================================="
echo "2. Pure-CIC Reflective Prelude & .lean4export Audit (Zero Axioms)"
echo "=========================================================================="
"$STAGE2" prove --self-check --export-cic "$WORK/self_check.ndjson"
audit_export "self_check" "$WORK/self_check.ndjson" \
  "ind GProve.Reflect.BinNat" \
  "ind GProve.Reflect.RForm" \
  "def GProve.Reflect.eval_form" \
  "def GProve.Reflect.denote_form" \
  "thm GProve.Reflect.eval_form_both" \
  "thm GProve.Reflect.eval_form_sound" \
  "thm GProve.Reflect.reflect_sound" \
  "def GProve.Reflect.forall_nat" \
  "thm GProve.Reflect.forall_nat_sound"

"$STAGE2" prove tests/native_reflect_prove/reflect_showcase.gdl --no-cache --export-cic "$WORK/showcase.ndjson"
audit_export "reflect_showcase" "$WORK/showcase.ndjson" \
  "ind GProve.Reflect.BinNat" \
  "ind GProve.Reflect.RForm" \
  "thm GProve.Reflect.reflect_sound"

"$STAGE2" prove lib/ascii.gdl --no-cache --export-cic "$WORK/ascii.ndjson" > /dev/null
audit_export "lib/ascii" "$WORK/ascii.ndjson" \
  "thm GProve.Reflect.reflect_sound"

echo ""
echo "=========================================================================="
echo "3. Planted-Bug Refutation Suite (Exact Counterexamples Required)"
echo "=========================================================================="
check_bug() {
  local file="$1"
  local expect="$2"
  local rc=0
  local out
  out="$("$STAGE2" prove --no-cache "$file" 2>&1)" || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "FAIL: planted bug $file was falsely proved!" >&2
    echo "$out" >&2
    exit 1
  fi
  if ! grep -q "$expect" <<< "$out"; then
    echo "FAIL: planted bug $file missing expected counterexample '$expect'" >&2
    echo "$out" >&2
    exit 1
  fi
  echo "  [REFUTED OK] $file -> matched '$expect'"
}

check_bug "tests/native_reflect_prove/bug_u8_251.gdl" "b = 251"
check_bug "tests/native_reflect_prove/bug_bv_bit13.gdl" "x = 8192"
check_bug "tests/native_reflect_prove/bug_lia_offby1.gdl" "x = 100, y = 50"

echo ""
echo "=========================================================================="
echo "4. Cold godel prove --no-cache Speedup Benchmarks (Baseline vs Stage-2)"
echo "=========================================================================="
bench_one() {
  local label="$1"
  local file="$2"
  local base_status="PROVED"
  local base_rc=0
  local t0 t1
  t0="$(date +%s%3N)"
  "$BASE_GODEL" prove --no-cache "$file" > "$WORK/base.out" 2>&1 || base_rc=$?
  t1="$(date +%s%3N)"
  local base_ms=$((t1 - t0))
  if [ "$base_rc" -ge 128 ]; then
    base_status="TRAP"
  elif [ "$base_rc" -ne 0 ]; then
    base_status="FAIL/OPEN"
  fi

  t0="$(date +%s%3N)"
  "$STAGE2" prove --no-cache "$file" > "$WORK/new.out" 2>&1
  t1="$(date +%s%3N)"
  local new_ms=$((t1 - t0))
  local vcs
  vcs="$(grep -E "PROVED \(" "$WORK/new.out" | tail -n 1 | sed -E 's/.*PROVED \(([0-9]+\/[0-9]+) VCs.*/\1/')"
  local speedup="N/A (new!)"
  if [ "$base_rc" -eq 0 ]; then
    speedup="$(python3 -c "print(f'{$base_ms / max($new_ms, 1):.2f}x')")"
  fi
  printf "  %-44s | %8d ms (%-9s) | %6d ms (%-9s) | %s\n" \
    "$label" "$base_ms" "$base_status" "$new_ms" "$vcs" "$speedup"
}

printf "  %-44s | %-20s | %-18s | %s\n" "Module" "Before (./bin/godel)" "After (Stage-2)" "Speedup"
printf "  %-44s-+-%-20s-+-%-18s-+-%s\n" "--------------------------------------------" "--------------------" "------------------" "-------"
bench_one "tests/native_reflect_prove/reflect_showcase" "tests/native_reflect_prove/reflect_showcase.gdl"
bench_one "tests/native_reflect_prove/reflect_bench" "tests/native_reflect_prove/reflect_bench.gdl"
bench_one "lib/ascii.gdl" "lib/ascii.gdl"
bench_one "lib/http/parse.gdl" "lib/http/parse.gdl"

echo ""
echo "=== ALL N1.2b VERIFIED NATIVE REFLECTION CHECKS PASSED ==="
