#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/godel-targets-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

GODEL="${GODEL:-$ROOT/bin/godel}"

TESTS=(
  test_arith_rec
  test_structs_match
  test_vec_slice_str
  test_floats
  test_prover_kernel
)

echo ""
echo "=== [2/5] Compiling & executing WebAssembly (wasm32-wasi) in Node.js V8 ==="
for t in "${TESTS[@]}"; do
  SRC="tests/targets/${t}.gdl"
  WASM="$WORK/${t}.wasm"
  NATIVE_OUT="$WORK/${t}.native.out"
  WASM_OUT="$WORK/${t}.wasm.out"

  "$GODEL" run --backend a64 "$SRC" > "$NATIVE_OUT"
  "$GODEL" build "$SRC" --target wasm32-wasi -o "$WASM"
  node tests/targets/run_wasm.mjs "$WASM" > "$WASM_OUT"

  if ! diff -u "$NATIVE_OUT" "$WASM_OUT"; then
    echo "FAIL: wasm32-wasi output mismatch for $t!"
    exit 1
  fi
  SZ=$(wc -c < "$WASM")
  echo "PASS [wasm32-wasi] $t ($SZ B) -> $(tr '\n' ' ' < "$WASM_OUT")"
done

echo ""
echo "=== [3/5] Testing WASI CLI args, clock_ms, and dynamic memory.grow (>3.2 MiB heap) ==="
HEAP_WASM="$WORK/test_wasi_heap_args.wasm"
HEAP_NATIVE="$WORK/test_wasi_heap_args.native.out"
HEAP_OUT="$WORK/test_wasi_heap_args.wasm.out"
"$GODEL" run --backend a64 tests/targets/test_wasi_heap_args.gdl -- hello wasm32 2025 > "$HEAP_NATIVE"
"$GODEL" build tests/targets/test_wasi_heap_args.gdl --target wasm32-wasi -o "$HEAP_WASM"
node tests/targets/run_wasm.mjs "$HEAP_WASM" --args hello wasm32 2025 > "$HEAP_OUT"
diff -u "$HEAP_NATIVE" "$HEAP_OUT"
echo "PASS [wasm32-wasi] test_wasi_heap_args ($(wc -c < "$HEAP_WASM") B) -> $(tr '\n' ' ' < "$HEAP_OUT")"

echo ""
echo "=== [4/5] Testing freestanding WebAssembly + direct JS export calls ==="
FREE_WASM="$WORK/test_arith_rec.free.wasm"
"$GODEL" build tests/targets/test_arith_rec.gdl --target wasm32-freestanding -o "$FREE_WASM"
ADD_RES=$(node tests/targets/run_wasm.mjs "$FREE_WASM" --freestanding --call add_i64 20 22)
FIB_RES=$(node tests/targets/run_wasm.mjs "$FREE_WASM" --freestanding --call fib 12)
ACK_RES=$(node tests/targets/run_wasm.mjs "$FREE_WASM" --freestanding --call ack 3 3)
LOOP_RES=$(node tests/targets/run_wasm.mjs "$FREE_WASM" --freestanding --call sum_loop 20)
test "$ADD_RES" = "42" || { echo "FAIL add_i64: got $ADD_RES"; exit 1; }
test "$FIB_RES" = "144" || { echo "FAIL fib(12): got $FIB_RES"; exit 1; }
test "$ACK_RES" = "61" || { echo "FAIL ack(3,3): got $ACK_RES"; exit 1; }
test "$LOOP_RES" = "75" || { echo "FAIL sum_loop(20): got $LOOP_RES"; exit 1; }
echo "PASS [wasm32-freestanding] direct exports: add_i64(20,22)=$ADD_RES, fib(12)=$FIB_RES, ack(3,3)=$ACK_RES, sum_loop(20)=$LOOP_RES"

echo ""
echo "=== [5/5] Compiling & validating Apple Silicon macOS Mach-O 64 (arm64-apple-darwin) ==="
for t in "${TESTS[@]}" test_wasi_heap_args; do
  SRC="tests/targets/${t}.gdl"
  MACHO="$WORK/${t}.macho64"
  "$GODEL" build "$SRC" --target arm64-apple-darwin --ident "com.godel.${t}" -o "$MACHO"
  python3 tests/targets/verify_macho64.py "$MACHO"
done

# Negative test: flipping 1 byte inside __text must fail SHA-256 CodeDirectory verification!
TAMPER="$WORK/tampered.macho64"
cp "$WORK/test_prover_kernel.macho64" "$TAMPER"
python3 -c '
p = "'"$TAMPER"'"
b = bytearray(open(p, "rb").read())
b[0x404] ^= 0x01
open(p, "wb").write(b)
'
if python3 tests/targets/verify_macho64.py "$TAMPER" 2>/dev/null; then
  echo "FAIL: verify_macho64.py failed to reject tampered Mach-O binary!"
  exit 1
fi
echo "PASS [macho64] tamper check: 1-bit flip in __text rejected by CodeDirectory SHA-256 validator"

echo ""
echo "=== ALL MULTI-TARGET TESTS PASSED (wasm32-wasi, wasm32-freestanding, arm64-apple-darwin Mach-O 64) ==="
