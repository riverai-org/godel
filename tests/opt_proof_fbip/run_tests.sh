#!/usr/bin/env bash
set -euo pipefail

GODEL="${1:-./bin/godel}"
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
cd "$ROOT"

echo "=== [1/7] Equivalence: interp vs a64 vs a64 --unchecked ==="
OUT_INTERP="$("$GODEL" run --backend interp "$DIR/test_proof_fbip_equiv.gdl")"
OUT_A64="$("$GODEL" run --backend a64 "$DIR/test_proof_fbip_equiv.gdl")"
OUT_UNC="$("$GODEL" run --backend a64 --unchecked "$DIR/test_proof_fbip_equiv.gdl")"
echo "  interp:    $OUT_INTERP"
echo "  a64:       $OUT_A64"
echo "  unchecked: $OUT_UNC"
[[ "$OUT_INTERP" == OK* ]] || { echo "FAIL: interp did not print OK"; exit 1; }
[[ "$OUT_INTERP" == "$OUT_A64" ]] || { echo "FAIL: interp != a64"; exit 1; }
[[ "$OUT_A64" == "$OUT_UNC" ]] || { echo "FAIL: a64 != unchecked"; exit 1; }

echo "=== [2/7] Recursive own Box Tree FBIP equivalence (a64 vs unchecked) ==="
TREE_A64="$("$GODEL" run --backend a64 "$DIR/test_fbip_tree.gdl")"
TREE_UNC="$("$GODEL" run --backend a64 --unchecked "$DIR/test_fbip_tree.gdl")"
echo "  a64:       $TREE_A64"
echo "  unchecked: $TREE_UNC"
[[ "$TREE_A64" == OK* ]] || { echo "FAIL: tree a64 failed"; exit 1; }
[[ "$TREE_UNC" == OK* ]] || { echo "FAIL: tree unchecked failed"; exit 1; }
SUM_A64="$(echo "$TREE_A64" | awk '{print $3}')"
SUM_UNC="$(echo "$TREE_UNC" | awk '{print $3}')"
[[ "$SUM_A64" == "$SUM_UNC" ]] || { echo "FAIL: tree sum mismatch: $SUM_A64 vs $SUM_UNC"; exit 1; }

echo "=== [3/7] Assembly inspection (godel asm --unchecked) ==="
check_asm() {
  local file="$1"
  local fn="$2"
  local must_have="$3"
  local must_not="$4"
  local asm
  asm="$("$GODEL" asm --unchecked --color never --fn "$fn" "$file")"
  if [[ -n "$must_have" ]]; then
    echo "$asm" | grep -Eq "$must_have" || {
      echo "FAIL: $fn missing pattern /$must_have/"
      echo "$asm"
      exit 1
    }
  fi
  if [[ -n "$must_not" ]]; then
    if echo "$asm" | grep -Eq "$must_not"; then
      echo "FAIL: $fn unexpectedly matched /$must_not/"
      echo "$asm"
      exit 1
    fi
  fi
  echo "  PASS asm: $fn"
}

# (a) Cross-fn inlined rol32/ror64 -> single-instruction ror (0 bl calls!)
check_asm "$DIR/test_proof_fbip_equiv.gdl" chacha_qr_step "ror[[:space:]]+w[0-9]+, w[0-9]+, #16" "bl[[:space:]]"
check_asm "$DIR/test_proof_fbip_equiv.gdl" sha256_mix64 "ror[[:space:]]+x[0-9]+, x[0-9]+, #19" "bl[[:space:]]"
check_asm "$DIR/test_proof_fbip_equiv.gdl" rot32_xor "ror[[:space:]]+w0, w0, #19" "lsl|lsr"
check_asm "$DIR/test_proof_fbip_equiv.gdl" rot64_add "ror[[:space:]]+x0, x0, #23" "lsl|lsr"
check_asm "$DIR/test_proof_fbip_equiv.gdl" var_ror32 "ror[[:space:]]+w[0-9]+, w[0-9]+, w[0-9]+" ""

# (b) (x >> 5) & 0x7f -> single-instruction ubfx
check_asm "$DIR/test_proof_fbip_equiv.gdl" ubfx64_5_7 "ubfx[[:space:]]+x0, x0, #5, #7" "lsr|and"
check_asm "$DIR/test_proof_fbip_equiv.gdl" ubfx32_9_11 "ubfx[[:space:]]+w0, w0, #9, #11" "lsr|and"
check_asm "$DIR/test_proof_fbip_equiv.gdl" ubfx64_shl_shr "ubfx[[:space:]]+x0, x0, #8, #44" "lsl|lsr"

# (c) a & ~b / a | ~b / a ^ ~b -> bic / orn / eon (0 mvn!)
check_asm "$DIR/test_proof_fbip_equiv.gdl" bit_bic64 "bic[[:space:]]+x0, x0, x1" "mvn"
check_asm "$DIR/test_proof_fbip_equiv.gdl" bit_bic64_comm "bic[[:space:]]+x0, x0, x1" "mvn"
check_asm "$DIR/test_proof_fbip_equiv.gdl" bit_orn64 "orn[[:space:]]+x0, x0, x1" "mvn"
check_asm "$DIR/test_proof_fbip_equiv.gdl" bit_eon64 "eon[[:space:]]+x0, x0, x1" "mvn"

# (d) Pure CSE (exact 1 bl), Pure LICM (bl hoisted before loop + stp/ldp pre/post-index), Pure DCE (0 bl)
CSE_ASM="$("$GODEL" asm --unchecked --color never --fn pure_cse_twice "$DIR/test_proof_fbip_equiv.gdl")"
BL_CNT="$(echo "$CSE_ASM" | grep -c "bl[[:space:]]" || true)"
[[ "$BL_CNT" -eq 1 ]] || { echo "FAIL: pure_cse_twice expected 1 bl, got $BL_CNT"; echo "$CSE_ASM"; exit 1; }
echo "  PASS asm: pure_cse_twice (1 bl call)"

LICM_ASM="$("$GODEL" asm --unchecked --color never --fn pure_licm_loop "$DIR/test_proof_fbip_equiv.gdl")"
echo "$LICM_ASM" | grep -Eq "stp[[:space:]]+x30, x19, \[sp, #-32\]!" || { echo "FAIL: missing pre-index stp"; echo "$LICM_ASM"; exit 1; }
echo "$LICM_ASM" | grep -Eq "ldp[[:space:]]+x30, x19, \[sp\], #32" || { echo "FAIL: missing post-index ldp"; echo "$LICM_ASM"; exit 1; }
# Verify bl <pure_heavy> appears BEFORE the loop cmp instruction
BL_LINE="$(echo "$LICM_ASM" | grep -n "bl[[:space:]].*pure_heavy" | head -n1 | cut -d: -f1)"
CMP_LINE="$(echo "$LICM_ASM" | grep -n "cmp[[:space:]]" | head -n1 | cut -d: -f1)"
[[ -n "$BL_LINE" && -n "$CMP_LINE" && "$BL_LINE" -lt "$CMP_LINE" ]] || { echo "FAIL: pure_heavy not hoisted before loop"; echo "$LICM_ASM"; exit 1; }
echo "  PASS asm: pure_licm_loop (hoisted bl + pre/post-index stp/ldp)"

check_asm "$DIR/test_proof_fbip_equiv.gdl" pure_dead_call "add[[:space:]]+x0, x0, #42" "bl[[:space:]]"

# (e) Runtime power-of-two mod & div -> zero udiv!
check_asm "$DIR/test_proof_fbip_equiv.gdl" ring_mod64 "and[[:space:]]+x0, x0, x[0-9]+" "udiv"
check_asm "$DIR/test_proof_fbip_equiv.gdl" ring_div64 "lsr[[:space:]]+x0, x0, x1" "udiv"

# (f) Verified Perceus / FBIP -> ZERO rt.alloc and ZERO rt.free in map_tree, inc_box, drop_then_rebox!
check_asm "$DIR/test_fbip_tree.gdl" map_tree "bl[[:space:]].*map_tree" "rt\.alloc|rt\.free"
check_asm "$DIR/test_proof_fbip_equiv.gdl" inc_box "str[[:space:]]+x[0-9]+, \[x0\]" "rt\.alloc|rt\.free|bl[[:space:]]"
check_asm "$DIR/test_proof_fbip_equiv.gdl" drop_then_rebox "str[[:space:]]+x[0-9]+, \[x0\]" "rt\.alloc|rt\.free|bl[[:space:]]"

echo "=== [4/7] Constant-time verification (--verify-ct on demos/aead_tunnel/main.gdl) ==="
TMPBIN="$(mktemp "${TMPDIR:-/tmp}/o2_aead_XXXX")"
CT_OUT="$("$GODEL" build --no-cache --verify-ct demos/aead_tunnel/main.gdl -o "$TMPBIN" 2>&1)"
echo "$CT_OUT"
rm -f "$TMPBIN"
CT_PASS_CNT="$(echo "$CT_OUT" | grep -cE "^(\[ok\] ct[[:space:]]+|ct: PASS )" || true)"
[[ "$CT_PASS_CNT" -eq 6 ]] || { echo "FAIL: expected 6/6 CT roots PASS, got $CT_PASS_CNT"; exit 1; }
echo "  PASS: $CT_PASS_CNT/6 CT roots verified"

echo "=== [5/7] demos/httpd/httpd.gdl -- selftest ==="
HTTPD_BIN="$(mktemp "${TMPDIR:-/tmp}/o2_httpd_XXXX")"
"$GODEL" build --no-cache demos/httpd/httpd.gdl -o "$HTTPD_BIN"
"$HTTPD_BIN" selftest
rm -f "$HTTPD_BIN"

echo "=== [6/7] O1 regression tests (tests/opt_asm) ==="
O1_INT="$("$GODEL" run --backend interp tests/opt_asm/test_opt_equiv.gdl)"
O1_UNC="$("$GODEL" run --backend a64 --unchecked tests/opt_asm/test_opt_equiv.gdl)"
[[ "$O1_INT" == "$O1_UNC" ]] || { echo "FAIL: O1 equiv mismatch"; exit 1; }
echo "  PASS tests/opt_asm/test_opt_equiv.gdl"

echo "=== [7/7] Native AArch64 ns/op benchmarks ==="
"$GODEL" run --backend a64 --unchecked "$DIR/bench_o2.gdl"
echo "ALL O2 PROOF/FBIP/BIT-TWIDDLE TESTS PASSED!"
