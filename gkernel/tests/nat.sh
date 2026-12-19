#!/bin/sh
# The checks of gkernel/nat.gdl, in the order of notes/status/gk-nat.md.
#
#   gkernel/tests/nat.sh          differential test on interp, c, a64 and against num-bigint; contracts
#   gkernel/tests/nat.sh bench    the same and the timings, checked and unchecked
#   gkernel/tests/nat.sh prove    `godel prove` on the library (needs Lean; 2 to 5 minutes)
#
# Everything is written under ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/ (nat/run-PID is removed at the end).
set -e
cd "$(dirname "$0")/../.."
G=${GODEL:-$(cd "$(dirname "$0")/../.." && pwd)/compiler/target/release/godel}
case "${1:-test}" in
  test)
    timeout 3600 python3 gkernel/tests/nat.py --godel "$G" --contracts 400 -v
    ;;
  bench)
    timeout 3600 python3 gkernel/tests/nat.py --godel "$G" --backends c,a64 --bench
    timeout 3600 python3 gkernel/tests/nat.py --godel "$G" --backends c,a64 --bench --unchecked --no-rust
    ;;
  prove)
    timeout 3600 "$G" prove gkernel/nat.gdl --out ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/nat-prove --allow-open -v \
      > ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/nat/prove.log 2>&1 || true
    sed -n 1,21p ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/nat-prove/report.txt | cut -c1-400
    echo "open in gkernel/nat.gdl: $(grep -cE '^  gkernel/nat.gdl:[0-9]+:[0-9]+  ' ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/nat-prove/report.txt)," \
         "in lib/order.gdl: $(grep -cE '^  lib/order.gdl:' ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/nat-prove/report.txt)"
    ;;
  *)
    echo "usage: nat.sh [test|bench|prove]" >&2
    exit 2
    ;;
esac
