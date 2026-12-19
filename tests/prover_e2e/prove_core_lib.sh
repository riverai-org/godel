#!/usr/bin/env bash
set -euo pipefail

# End-to-end verification suite for migrated core `lib/*.gdl` modules (Task T1.2).
# Confirms:
#   1. Zero legacy `import std.tactics`, zero `^proof$` footers, zero `:= by` / `=> by`
#      tactic blocks, and zero non-HTTP sidecar `.lean` files across all 30 core `lib/*.gdl` modules.
#   2. `./bin/godel check` passes across all checkable core `lib/*.gdl` modules.
#   3. `./bin/godel prove` passes 100% `gkernel`-verified (0 refuted, 0 open) on fully
#      proved core `lib/*.gdl` modules (`lib/ascii.gdl`, `lib/chacha20.gdl`).
#   4. `./bin/godel fmt --check` confirms 100% canonical formatting across all 30 core modules.
#   5. `./bin/godel test` passes every built-in test suite across the migrated core modules.

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GODEL="${GODEL_BIN:-$ROOT/bin/godel}"

if [ ! -x "$GODEL" ]; then
  echo "error: godel binary not found at $GODEL" >&2
  exit 2
fi

cd "$ROOT"

CORE_ALL=(
  lib/array_buf.gdl
  lib/ascii.gdl
  lib/bits.gdl
  lib/buf.gdl
  lib/bytes.gdl
  lib/chacha20.gdl
  lib/chan.gdl
  lib/conc.gdl
  lib/digits.gdl
  lib/dyadic.gdl
  lib/env.gdl
  lib/float.gdl
  lib/float_interval.gdl
  lib/fresh.gdl
  lib/idx.gdl
  lib/indexmap.gdl
  lib/int.gdl
  lib/lawful.gdl
  lib/list.gdl
  lib/pool.gdl
  lib/rat.gdl
  lib/secret.gdl
  lib/seq.gdl
  lib/slice.gdl
  lib/sort.gdl
  lib/swar.gdl
  lib/text.gdl
  lib/utf8.gdl
  lib/vec.gdl
  lib/wire.gdl
)

# `lib/buf.gdl` is documented as stage-0-unsupported (view stored in struct field); all other 29 check cleanly.
CORE_CHECK=(
  lib/array_buf.gdl
  lib/ascii.gdl
  lib/bits.gdl
  lib/bytes.gdl
  lib/chacha20.gdl
  lib/chan.gdl
  lib/conc.gdl
  lib/digits.gdl
  lib/dyadic.gdl
  lib/env.gdl
  lib/float.gdl
  lib/float_interval.gdl
  lib/fresh.gdl
  lib/idx.gdl
  lib/indexmap.gdl
  lib/int.gdl
  lib/lawful.gdl
  lib/list.gdl
  lib/pool.gdl
  lib/rat.gdl
  lib/secret.gdl
  lib/seq.gdl
  lib/slice.gdl
  lib/sort.gdl
  lib/swar.gdl
  lib/text.gdl
  lib/utf8.gdl
  lib/vec.gdl
  lib/wire.gdl
)

# Core modules verified 100% PROVED+GKERNEL (0 refuted, 0 open) by `./bin/godel prove`.
CORE_PROVE=(
  lib/ascii.gdl
  lib/chacha20.gdl
)

CORE_TEST=(
  lib/chacha20.gdl
  lib/chan.gdl
  lib/conc.gdl
  lib/dyadic.gdl
  lib/float.gdl
  lib/float_interval.gdl
  lib/rat.gdl
  lib/secret.gdl
  lib/swar.gdl
  lib/wire.gdl
)

echo "=== 1. Audit Core lib/*.gdl for Zero Legacy Tactics / Footers / Sidecar .lean ==="
python3 - "${CORE_ALL[@]}" << 'PY'
import re, sys

bad = 0
for p in sys.argv[1:]:
    for idx, line in enumerate(open(p), 1):
        code = line.split("--")[0]
        if "import std.tactics" in code:
            print(f"FAIL: legacy `import std.tactics` at {p}:{idx}", file=sys.stderr)
            bad += 1
        if re.match(r"^proof\b", code):
            print(f"FAIL: legacy `proof` footer at {p}:{idx}", file=sys.stderr)
            bad += 1
        if re.search(r":=\s*by\b|=>\s*by\b|\(by\s", code):
            print(f"FAIL: legacy `by` tactic block at {p}:{idx}: {line.rstrip()}", file=sys.stderr)
            bad += 1

if bad:
    sys.exit(1)
print(f"ok: {len(sys.argv) - 1} core lib modules have 0 `import std.tactics`, 0 `proof` footers, 0 `:= by`/`=> by` blocks")
PY

non_http_lean="$(git ls-files 'lib/*.lean' 'lib/**/*.lean' | grep -v '^lib/http/' || true)"
if [ -n "$non_http_lean" ]; then
  echo "FAIL: unexpected non-HTTP .lean files under lib/:" >&2
  echo "$non_http_lean" >&2
  exit 1
fi
echo "ok: 0 non-HTTP .lean sidecar files under lib/"

echo ""
echo "=== 2. Type-, Ownership-, Effect-, and Contract-Check Core lib/*.gdl (29 modules) ==="
for f in "${CORE_CHECK[@]}"; do
  "$GODEL" check "$f"
done

echo ""
echo '=== 3. In-Process gkernel Proof Verification (`godel prove`) ==='
for f in "${CORE_PROVE[@]}"; do
  "$GODEL" prove --no-cache "$f"
done

echo ""
echo '=== 4. Canonical Formatting Verification (`godel fmt --check`) ==='
"$GODEL" fmt --check "${CORE_ALL[@]}"

echo ""
echo '=== 5. Built-In Core Library Unit Tests (`godel test`) ==='
for f in "${CORE_TEST[@]}"; do
  "$GODEL" test "$f"
done

echo ""
echo "=== ALL CORE LIB PROOF MIGRATION CHECKS PASSED ==="
