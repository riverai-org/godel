#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

GODEL="${1:-$ROOT/bin/godel}"
TMPD="$(mktemp -d "${TMPDIR:-/tmp}/godel-c-ffi.XXXXXX")"
trap 'rm -rf "$TMPD"' EXIT

echo "=== Godel C ABI FFI & Relocatable .o / .a Staticlib End-to-End Test ==="

# 1. Typecheck & machine-prove verified_math.gl with gkernel
echo "[1/6] Checking and proving tests/c_ffi/verified_math.gl..."
"$GODEL" check --no-cache tests/c_ffi/verified_math.gl
"$GODEL" prove --no-cache tests/c_ffi/verified_math.gl

# 2. Emit both relocatable .o and static archive .a
echo "[2/6] Emitting verified_math.o (--emit obj) and libverified_math.a (--emit staticlib)..."
"$GODEL" build --no-cache tests/c_ffi/verified_math.gl --emit obj -o "$TMPD/verified_math.o"
"$GODEL" build --no-cache tests/c_ffi/verified_math.gl --emit staticlib -o "$TMPD/libverified_math.a"

ls -lh "$TMPD/verified_math.o" "$TMPD/libverified_math.a"

# 3. Inspect ELF64 ET_REL object & GNU ar archive with binutils
echo "[3/6] Inspecting ELF64 .o headers, sections, symbols, relocations, and GNU ar index..."
readelf -W -h -S -s -r "$TMPD/verified_math.o" > "$TMPD/readelf.out"
grep -q "Type:.*REL (Relocatable file)" "$TMPD/readelf.out"
grep -q "Machine:.*AArch64" "$TMPD/readelf.out"
grep -q "GLOBAL.*verified_add_mul" "$TMPD/readelf.out"
grep -q "GLOBAL.*godel_custom_mix" "$TMPD/readelf.out"
grep -q "LOCAL.*crc32c_step" "$TMPD/readelf.out"
grep -q "LOCAL.*rt.trap" "$TMPD/readelf.out"
grep -q "UND c_callback" "$TMPD/readelf.out"
grep -q "UND c_host_fma" "$TMPD/readelf.out"
grep -q "R_AARCH64_CALL26" "$TMPD/readelf.out"
grep -q "R_AARCH64_JUMP26.*rt.trap" "$TMPD/readelf.out"
grep -q "R_AARCH64_ADR_PREL_PG_HI21" "$TMPD/readelf.out"
grep -q "R_AARCH64_ADD_ABS_LO12_NC" "$TMPD/readelf.out"

ar t "$TMPD/libverified_math.a" > "$TMPD/ar_t.out"
grep -q "verified_math.o" "$TMPD/ar_t.out"
nm -s "$TMPD/libverified_math.a" > "$TMPD/nm_s.out"
grep -q "verified_add_mul in verified_math.o" "$TMPD/nm_s.out"
grep -q "godel_custom_mix in verified_math.o" "$TMPD/nm_s.out"

# 4. Link and run real C host against BOTH .o and .a static library
echo "[4/6] Linking & executing C host against verified_math.o..."
cc -Wall -Wextra -Werror tests/c_ffi/main.c "$TMPD/verified_math.o" -lm -o "$TMPD/c_host_obj"
"$TMPD/c_host_obj" | tee "$TMPD/run_obj.out"
grep -q "C_FFI_PASS:" "$TMPD/run_obj.out"

echo "[5/6] Linking & executing C host against libverified_math.a..."
cc -Wall -Wextra -Werror tests/c_ffi/main.c "$TMPD/libverified_math.a" -lm -o "$TMPD/c_host_ar"
"$TMPD/c_host_ar" | tee "$TMPD/run_ar.out"
grep -q "C_FFI_PASS:" "$TMPD/run_ar.out"

# 5. Negative compile-time capability-gate checks
echo "[6/6] Verifying compile-time rejection of missing '! FFI' and sealed handler..."
if "$GODEL" build --no-cache tests/c_ffi/rej_extern_missing_ffi.gl --emit obj -o "$TMPD/bad1.o" > "$TMPD/rej1.out" 2>&1; then
  echo "FAIL: expected rej_extern_missing_ffi.gl to be rejected!" >&2
  exit 1
fi
cat "$TMPD/rej1.out"
grep -q "error\[ffi.missing-capability\]: @\[extern_c\] declaration 'forbidden_c_call' must declare effect '! FFI'" "$TMPD/rej1.out"

if "$GODEL" check --no-cache tests/c_ffi/rej_extern_missing_ffi.gl > "$TMPD/rej1_chk.out" 2>&1; then
  echo "FAIL: expected godel check to reject rej_extern_missing_ffi.gl!" >&2
  exit 1
fi
grep -q "error\[ffi.missing-capability\]" "$TMPD/rej1_chk.out"

if "$GODEL" build --no-cache tests/c_ffi/rej_caller_missing_ffi.gl --emit obj -o "$TMPD/bad2.o" > "$TMPD/rej2.out" 2>&1; then
  echo "FAIL: expected rej_caller_missing_ffi.gl to be rejected!" >&2
  exit 1
fi
cat "$TMPD/rej2.out"
grep -q "performs the effect \`FFI\`" "$TMPD/rej2.out"

if "$GODEL" build --no-cache tests/c_ffi/rej_handle_ffi.gl --emit obj -o "$TMPD/bad3.o" > "$TMPD/rej3.out" 2>&1; then
  echo "FAIL: expected rej_handle_ffi.gl to be rejected!" >&2
  exit 1
fi
cat "$TMPD/rej3.out"

echo "=== ALL C ABI FFI TESTS PASSED ==="
