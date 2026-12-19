#!/usr/bin/env bash
set -euo pipefail

GODEL="${1:-${GODEL:-./bin/godel}}"
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
cd "$ROOT"

TMPD="$(mktemp -d "${TMPDIR:-/tmp}/opt_f1_test.XXXXXX")"
trap 'rm -rf "$TMPD"' EXIT

echo "=== [1/4] Bit-exact equivalence: interp == a64_chk == a64_unchk ==="
"$GODEL" run --backend interp "$DIR/test_f1_fusion.gl" > "$TMPD/interp.out"
"$GODEL" build --no-cache "$DIR/test_f1_fusion.gl" -o "$TMPD/chk"
"$GODEL" build --no-cache --unchecked "$DIR/test_f1_fusion.gl" -o "$TMPD/unchk"
"$TMPD/chk" > "$TMPD/chk.out"
"$TMPD/unchk" > "$TMPD/unchk.out"
diff -u "$TMPD/interp.out" "$TMPD/chk.out"
diff -u "$TMPD/interp.out" "$TMPD/unchk.out"
echo "  PASS: interp == a64_chk == a64_unchk"

echo "=== [2/4] Checked-mode OOB trap preservation ==="
"$GODEL" build --no-cache "$DIR/test_f1_oob_trap.gl" -o "$TMPD/oob"
set +e
"$TMPD/oob" >/dev/null 2>&1
RC=$?
set -e
if [ "$RC" -eq 0 ]; then
  echo "FAIL: expected non-zero trap exit code on OOB test"
  exit 1
fi
echo "  PASS: OOB trapped cleanly (rc=$RC)"

echo "=== [3/4] ARM64 ASM fusion, forwarding, & deforestation assertions ==="
check_asm_no() {
  local fn="$1" forbidden="$2"
  local asm
  asm="$("$GODEL" asm --color never --fn "$fn" "$DIR/test_f1_fusion.gl")"
  if echo "$asm" | grep -Eq "$forbidden"; then
    echo "FAIL: $fn unexpectedly matched /$forbidden/"
    echo "$asm"
    exit 1
  fi
  echo "  PASS asm ($fn): 0 matches for /$forbidden/"
}

check_asm_no deforest_2stage "rt\.alloc|rt\.free|Vec_filled"
check_asm_no deforest_3stage "rt\.alloc|rt\.free|Vec_filled"
check_asm_no nested_block_prod_cons "ldrh"
check_asm_no vec_filled_overwrite_multi "Vec_filled"

echo "=== [4/4] Hygiene & formal proof of test_f1_fusion.gl ==="
"$GODEL" fmt --check "$DIR/test_f1_fusion.gl" "$DIR/test_f1_oob_trap.gl"
"$GODEL" lint --strict "$DIR/test_f1_fusion.gl" "$DIR/test_f1_oob_trap.gl"
"$GODEL" prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 "$DIR/test_f1_fusion.gl"
echo "ALL F1 LOOP FUSION TESTS PASSED!"
