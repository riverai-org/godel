#!/usr/bin/env bash
# Native Godel 1.0 in-process prover (`./bin/godel prove` -> `gkernel`) verification
# across migrated `examples/*.gdl` and `lib/http/*.gdl` modules.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

GODEL="${1:-$ROOT/bin/godel}"
if [[ ! -x "$GODEL" ]]; then
  echo "FAIL: godel binary not found or not executable: $GODEL" >&2
  exit 1
fi

# 1. Verify zero legacy Lean sidecar proof dirs/files and zero `proof ... => by` in lib/http/
if compgen -G "lib/http/*.proof" >/dev/null || compgen -G "lib/http/*.proof.lean" >/dev/null; then
  echo "FAIL: legacy lib/http/*.proof* Lean sidecars still exist!" >&2
  exit 1
fi
if grep -rnE '^proof$|=> by|import std\.tactics' lib/http/*.gdl examples/fill.gdl examples/msort.gdl examples/chacha20.gdl; then
  echo "FAIL: legacy tactic footers or std.tactics imports still present!" >&2
  exit 1
fi

FILES=(
  examples/fill.gdl
  examples/msort.gdl
  examples/chacha20.gdl
  lib/http/support.gdl
  lib/http/write.gdl
  lib/http/spec.gdl
  lib/http/date.gdl
  lib/http/scan_simd.gdl
  lib/http/head.gdl
  lib/http/parse.gdl
  lib/http/conn.gdl
)

TMP_OUT="$(mktemp -d "${TMPDIR:-/tmp}/prove-http.XXXXXX")"
trap 'rm -rf "$TMP_OUT"' EXIT

TOTAL_VCS=0
TOTAL_MS=0

echo "=========================================================================="
echo "Godel 1.0 Native Prover (gkernel-checked) — HTTP & Examples Suite"
echo "Binary: $GODEL"
echo "=========================================================================="
printf "%-28s  %12s  %10s  %s\n" "Module" "VCs" "Time" "Status"
printf "%-28s  %12s  %10s  %s\n" "----------------------------" "------------" "----------" "----------------"

for f in "${FILES[@]}"; do
  out="$TMP_OUT/$(basename "$f").out"
  if ! "$GODEL" prove --no-cache "$f" > "$out" 2>&1; then
    echo "FAIL: $GODEL prove --no-cache $f failed:" >&2
    tail -n 30 "$out" >&2
    exit 1
  fi
  summary="$(grep -E "^${f}: PROVED \(" "$out" | tail -n 1 || true)"
  if [[ -z "$summary" ]]; then
    echo "FAIL: missing PROVED summary for $f:" >&2
    tail -n 20 "$out" >&2
    exit 1
  fi
  # Parse: `<file>: PROVED (N/N VCs gkernel-checked, ... , M ms)`
  vc_pair="$(echo "$summary" | sed -E 's/.*PROVED \(([0-9]+\/[0-9]+) VCs gkernel-checked.*/\1/')"
  vc_lhs="${vc_pair%/*}"
  vc_rhs="${vc_pair#*/}"
  ms="$(echo "$summary" | sed -E 's/.*, ([0-9]+) ms\)$/\1/')"
  if [[ "$vc_lhs" != "$vc_rhs" ]]; then
    echo "FAIL: incomplete gkernel check on $f ($vc_pair): $summary" >&2
    exit 1
  fi
  TOTAL_VCS=$((TOTAL_VCS + vc_lhs))
  TOTAL_MS=$((TOTAL_MS + ms))
  printf "%-28s  %12s  %8d ms  PROVED+GKERNEL\n" "$f" "$vc_pair" "$ms"
done

printf "%-28s  %12s  %10s  %s\n" "----------------------------" "------------" "----------" "----------------"
printf "%-28s  %12s  %8d ms  ALL %d/%d PASS\n" "TOTAL" "${TOTAL_VCS}/${TOTAL_VCS}" "$TOTAL_MS" "${#FILES[@]}" "${#FILES[@]}"
echo "=========================================================================="
