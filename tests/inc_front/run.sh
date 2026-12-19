#!/bin/sh
# Deterministic 65-case incremental vs cold diagnostic parity, multi-module
# Salsa early-cutoff, and --pcore-direct ANF Program Core parity harness.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
exec python3 "$ROOT/tests/inc_front/inc_parity.py" "$@"
