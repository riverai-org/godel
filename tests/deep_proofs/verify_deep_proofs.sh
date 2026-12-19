#!/usr/bin/env bash
set -euo pipefail

# Task W2.8 Verification Gate:
#   1. Canonical formatting (`godel fmt --check` -> 0 would change)
#   2. 100% PROVED+GKERNEL (`godel prove --no-cache`, 0 open, 0 refuted, 0 axioms)
#      across all 8 upgraded/new modules:
#        - godelc/verify/enc_verified.gl
#        - std/chacha20.gl
#        - std/aes_gcm.gl
#        - std/quic/crypto.gl
#        - std/quic/varint.gl
#        - std/http/h2/frame.gl
#        - std/codec.gl
#        - demos/llm_infer/main.gl
#   3. Strict trust scorecard (`godel audit --strict demos/llm_infer/main.gl`)
#   4. External CIC dual-kernel audit (`godel-kernel` + `k1check --sealed`)
#      on `godelc/verify/enc_verified.gl` (`0 rejected, axioms: none`)
#   5. Machine-level constant-time audit (`--verify-ct`) on `std/chacha20.gl`
#      and `std/aes_gcm.gl` (`0` CT regressions)
#   6. Unit tests (`godel test`) across all verified modules

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

GODEL="${GODEL:-$ROOT/bin/godel}"
RUST_KERNEL="${RUST_KERNEL:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/target/release/godel-kernel}"
K1CHECK="${GKERNEL_BIN:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/work/kernel/bin/k1check}"

FILES=(
  godelc/verify/enc_verified.gl
  std/chacha20.gl
  std/aes_gcm.gl
  std/quic/crypto.gl
  std/quic/varint.gl
  std/http/h2/frame.gl
  std/codec.gl
  demos/llm_infer/main.gl
)

TMPD="$(mktemp -d "${TMPDIR:-/tmp}/w2_8_deep_proofs_XXXX")"
trap 'rm -rf "$TMPD"' EXIT

echo "=== [1/6] Canonical Formatting Check (godel fmt --check) ==="
"$GODEL" fmt --check "${FILES[@]}"

echo ""
echo "=== [2/6] Full Cold gkernel Proof Verification (godel prove --no-cache) ==="
for f in "${FILES[@]}"; do
  echo "--- Proving $f ---"
  if [ "$f" = "godelc/verify/enc_verified.gl" ]; then
    "$GODEL" prove --no-cache "$f" --export-cic "$TMPD/enc_verified.ndjson"
  else
    "$GODEL" prove --no-cache "$f"
  fi
done

echo ""
echo "=== [3/6] Strict Audit Gate (demos/llm_infer/main.gl) ==="
"$GODEL" audit --strict demos/llm_infer/main.gl

echo ""
echo "=== [4/6] External Dual-Kernel CIC Audit (godelc/verify/enc_verified.gl) ==="
if [ ! -x "$RUST_KERNEL" ]; then
  echo "FAIL: external Rust godel-kernel not found at $RUST_KERNEL" >&2
  exit 1
fi
rk_out="$("$RUST_KERNEL" "$TMPD/enc_verified.ndjson")"
echo "$rk_out"
if ! grep -q "0 rejected, 0 hit a limit, 0 not supported" <<< "$rk_out"; then
  echo "FAIL: external Rust godel-kernel rejected enc_verified.ndjson" >&2
  exit 1
fi
if ! grep -q "^axioms: none$" <<< "$rk_out"; then
  echo "FAIL: external Rust godel-kernel found non-empty axioms in enc_verified.ndjson" >&2
  exit 1
fi

if [ ! -x "$K1CHECK" ]; then
  echo "FAIL: standalone k1check not found at $K1CHECK" >&2
  exit 1
fi
k1_out="$(GKERNEL_BIN="$K1CHECK" sh "$ROOT/gkernel/kernel/run.sh" --sealed "$TMPD/enc_verified.ndjson" 2>&1)"
echo "$k1_out" | tail -n 5
if ! grep -q "declined 0 invalid 0 internal 0 native 0" <<< "$k1_out"; then
  echo "FAIL: standalone k1check --sealed rejected enc_verified.ndjson" >&2
  exit 1
fi

echo ""
echo "=== [5/6] Constant-Time Verification (--verify-ct on ChaCha20 & AES-GCM) ==="
"$GODEL" build tests/stdlib_crypto_math/ct_gate.gl --verify-ct --print-stack -o "$TMPD/ct_chacha"
"$TMPD/ct_chacha"
"$GODEL" build tests/tls13/ct_gate.gl --verify-ct --print-stack -o "$TMPD/ct_aes"
"$TMPD/ct_aes"

echo ""
echo "=== [6/6] Unit Tests & Flagship Selftest ==="
"$GODEL" test \
  godelc/verify/enc_verified.gl \
  std/chacha20.gl \
  std/aes_gcm.gl \
  std/quic/crypto.gl \
  std/quic/varint.gl \
  std/codec.gl \
  tests/stdlib_collections_json/test_json_codec.gl
"$GODEL" build demos/llm_infer/main.gl -o "$TMPD/llm_infer"
"$TMPD/llm_infer" selftest

echo ""
echo "=== ALL W2.8 DEEP PROOF VERIFICATION GATES PASSED (0 open, 0 refuted, 0 axioms, 0 CT regressions) ==="
