#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec python3 "$ROOT/tests/inc_build/test_inc_build.py" "${1:-$ROOT/bin/godel}"
