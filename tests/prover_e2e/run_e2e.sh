#!/usr/bin/env bash
set -euo pipefail

# End-to-end verification & incremental-cache test suite for Wave 4A
# (`godel-prove` standalone pure-Godel AArch64 binary).

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="${GODEL_PROVE_BIN:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/w4/prover-bridge/godel-prove}"
CACHE_DIR="${GODEL_PROVE_CACHE:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/w4/prover-bridge/.godel-cache/prove}"

if [ ! -x "$BIN" ]; then
  echo "error: godel-prove binary not found at $BIN (set GODEL_PROVE_BIN)" >&2
  exit 2
fi

rm -rf "$CACHE_DIR"
mkdir -p "$CACHE_DIR"

# Helper: run godel-prove with --emit-cache and materialize CACHE_PUT records into CACHE_DIR.
run_and_store_cache() {
  local errf
  errf="$(mktemp)"
  local rc=0
  "$BIN" "$@" --cache-dir "$CACHE_DIR" --emit-cache 2>"$errf" || rc=$?
  python3 - "$CACHE_DIR" "$errf" << 'PY'
import base64, os, sys
cdir, errf = sys.argv[1], sys.argv[2]
with open(errf, "rb") as f:
    for line in f:
        if line.startswith(b"\x01CACHE_PUT\x02"):
            parts = line[1:].rstrip(b"\n").split(b"\x02")
            if len(parts) == 3:
                name = parts[1].decode("utf-8")
                data = base64.b64decode(parts[2])
                tmp = os.path.join(cdir, name + ".tmp")
                dst = os.path.join(cdir, name)
                with open(tmp, "wb") as out:
                    out.write(data)
                os.replace(tmp, dst)
        else:
            sys.stderr.buffer.write(line)
PY
  rm -f "$errf"
  return $rc
}

cd "$ROOT"

echo "=== 1. gkernel In-Process Self-Check (23 CIC prelude defs + forged proof rejection) ==="
"$BIN" --self-check

VALID_FILES=(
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

echo ""
echo "=== 2. Cold Verification (zero cache -> eload + xel + spck + prover_vc + prover_auto + gkernel) ==="
for f in "${VALID_FILES[@]}"; do
  run_and_store_cache "$f"
done

echo ""
echo "=== 3. Warm Verification (SHA-256 .godel-cache/prove/ hit, zero re-proving) ==="
for f in "${VALID_FILES[@]}"; do
  out="$("$BIN" "$f" --cache-dir "$CACHE_DIR")"
  echo "$out"
  if ! grep -q "file-cache hit" <<< "$out"; then
    echo "FAIL: expected file-cache hit for $f" >&2
    exit 1
  fi
done

echo ""
echo "=== 4. Incremental 1-Function-Edit Per-SCC Cache Test (edit double_inc only) ==="
INC_FILE="$(mktemp ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/w4/prover-bridge/inc_fast_sum_XXXXXX.gdl)"
trap 'rm -f "$INC_FILE"' EXIT
cp tests/prover_e2e/fast_sum.gdl "$INC_FILE"
# Populate SCC cache for the copy.
run_and_store_cache "$INC_FILE" > /dev/null
# Edit ONLY `double_inc`'s body (unchanged `sum_to`, `sum_formula`, `fast_sum`).
sed -i 's/2 \* x + 1/x + x + 1/' "$INC_FILE"
inc_out="$(run_and_store_cache "$INC_FILE")"
echo "$inc_out"
if ! grep -q '^\[CACHED\] sum_formula ' <<< "$inc_out"; then
  echo "FAIL: expected sum_formula to be [CACHED]" >&2
  exit 1
fi
if ! grep -q '^\[CACHED\] fast_sum ' <<< "$inc_out"; then
  echo "FAIL: expected fast_sum to be [CACHED]" >&2
  exit 1
fi
if ! grep -q '^\[PROVED+GKERNEL\] double_inc ' <<< "$inc_out"; then
  echo "FAIL: expected double_inc to be re-proved as [PROVED+GKERNEL]" >&2
  exit 1
fi

echo ""
echo "=== 5. Buggy .gdl Files -> Exact file:line:col Minimal Counterexamples ==="
BUG_FILES=(
  "tests/prover_e2e/bug_overflow.gdl:4:3"
  "tests/prover_e2e/bug_oob.gdl:6:3"
  "tests/prover_e2e/bug_postcond.gdl:4:21"
)
for entry in "${BUG_FILES[@]}"; do
  f="${entry%%:*}"
  loc="${entry#*:}"
  rc=0
  out="$("$BIN" "$f" --no-cache)" || rc=$?
  echo "$out"
  if [ "$rc" -eq 0 ]; then
    echo "FAIL: expected non-zero exit for buggy file $f" >&2
    exit 1
  fi
  if ! grep -q "${f}:${loc}: counterexample" <<< "$out"; then
    echo "FAIL: expected exact counterexample location ${f}:${loc} for $f" >&2
    exit 1
  fi
done

echo ""
echo "=== ALL WAVE 4A E2E CHECKS PASSED ==="
