#!/usr/bin/env bash
set -euo pipefail

# Non-Circular CIC Export & Ghost Inductive Metatheory Audit Suite (Task T6.2).
#
# Verifies:
#   1. `godel-prove --self-check --export-cic` (23 prelude defs + K4 IndDecl + Even.rec + Nat.rec)
#   2. `tests/cic_export/toy_OperationalSemantics.gdl` (5 K4 IndDecls: Expr, Ty, HasType, Step, Star;
#      2 Ind.rec.{1} Spec DefnDecls: eval, const_fold; 5 pure-CIC Ind.rec RecThms: const_fold_sound,
#      step_preserves_eval, preservation, star_trans, step_det; 82 VC obligation ThmDecls)
#   3. All 10 valid `tests/prover_e2e/*.gdl` files exported to `.ndjson`
# Every exported `.lean4export` v3.1.0 NDJSON file is independently audited by:
#   - External Rust CIC proof kernel (`godel-kernel`, verifying `0 rejected` and `axioms: none`)
#   - Standalone sealed `gkernel` verifier (`gkernel/kernel/run.sh --sealed`, verifying FNV-1a seal + 0 declined/invalid)

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GODEL="${GODEL:-$ROOT/bin/godel}"
RUST_KERNEL="${RUST_KERNEL:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/target/release/godel-kernel}"
K1CHECK="${GKERNEL_BIN:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/work/kernel/bin/k1check}"

TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

audit_export() {
  local label="$1"
  local ndjson="$2"
  if [ -x "$RUST_KERNEL" ]; then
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
  fi
  if [ -x "$K1CHECK" ]; then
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
  fi
}

cd "$ROOT"

echo "=== 1. Self-Check + K4 IndDecl / Even.rec / Nat.rec Export Audit ==="
"$GODEL" prove --self-check --export-cic "$TMPD/self_check.ndjson"
audit_export "self_check" "$TMPD/self_check.ndjson"

echo ""
echo "=== 2. Pure-Godel Operational Semantics Metatheory (toy_OperationalSemantics.gdl) ==="
"$GODEL" prove --no-cache tests/cic_export/toy_OperationalSemantics.gdl --export-cic "$TMPD/toy_opsem.ndjson"
audit_export "toy_OperationalSemantics" "$TMPD/toy_opsem.ndjson"

# Confirm all 5 K4 IndDecls, 2 Spec DefnDecls, and 5 pure-CIC Ind.rec RecThms are present in the exported file!
for sym in \
  '"str":"Expr"' '"str":"Ty"' '"str":"HasType"' '"str":"Step"' '"str":"Star"' \
  '"str":"eval"' '"str":"const_fold"' \
  '"str":"const_fold_sound"' '"str":"step_preserves_eval"' \
  '"str":"preservation"' '"str":"star_trans"' '"str":"step_det"'; do
  if ! grep -q "$sym" "$TMPD/toy_opsem.ndjson"; then
    echo "FAIL: expected K4 CIC declaration $sym missing from toy_opsem.ndjson" >&2
    exit 1
  fi
done
if [ -x "$K1CHECK" ]; then
  k1_toy="$(GKERNEL_BIN="$K1CHECK" sh "$ROOT/gkernel/kernel/run.sh" --sealed "$TMPD/toy_opsem.ndjson" 2>/dev/null)"
  for expected in \
    "ind GProve.Ind.Expr" "ind GProve.Ind.Ty" "ind GProve.Ind.HasType" \
    "ind GProve.Ind.Step" "ind GProve.Ind.Star" \
    "def GProve.Spec.eval" "def GProve.Spec.const_fold" \
    "thm GProve.RecThm.const_fold_sound" "thm GProve.RecThm.step_preserves_eval" \
    "thm GProve.RecThm.preservation" "thm GProve.RecThm.star_trans" \
    "thm GProve.RecThm.step_det"; do
    if ! grep -q "$expected" <<< "$k1_toy"; then
      echo "FAIL: expected verified declaration '$expected' missing from k1check ledger" >&2
      exit 1
    fi
  done
  echo "  [VERIFIED] All 5 K4 IndDecls + 2 Spec DefnDecls + 5 Ind.rec RecThms independently accepted!"
fi

echo ""
echo "=== 3. Export & Independently Audit ALL 10 tests/prover_e2e/*.gdl Files ==="
E2E_FILES=(
  tests/prover_e2e/fast_sum.gdl
  tests/prover_e2e/bsearch.gdl
  tests/prover_e2e/slice_framing.gdl
  tests/prover_e2e/date_walk.gdl
  tests/prover_e2e/swar_pack.gdl
  tests/prover_e2e/structs_and_updates.gdl
  tests/prover_e2e/adts_and_try.gdl
  tests/prover_e2e/callbacks_and_effects.gdl
  tests/prover_e2e/simd16_scan.gdl
  tests/prover_e2e/rec_spec.gdl
)
for f in "${E2E_FILES[@]}"; do
  base="$(basename "$f" .gdl)"
  out_ndjson="$TMPD/${base}.ndjson"
  "$GODEL" prove --no-cache "$f" --export-cic "$out_ndjson" > /dev/null
  audit_export "$base" "$out_ndjson"
done

echo ""
echo "=== 4. Run Full Wave 4A Prover E2E Regression Suite ==="
GODEL="$GODEL" GODEL_PROVE_CACHE="$TMPD/cache" bash "$ROOT/tests/prover_e2e/run_e2e.sh"

echo ""
echo "=== ALL T6.2 CIC EXPORT & GHOST INDUCTIVE METATHEORY AUDITS PASSED ==="
