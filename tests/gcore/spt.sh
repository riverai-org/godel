#!/bin/sh
# Usage: sh tests/gcore/spt.sh PROGRAM.gdl [SLOT]  (from the repository root)
# The specializer (godelc/spec.gdl) against the elaborator's instances, per program: the
# generic definitions and instances of `godel lean --gcore-gdl` (GCORE_GODEL, default the
# compiler's own), each instance specialized and compared with the elaborator's Program Core.
# Writes under SPT_BASE/gc/rSLOT (default build/gc/rSLOT); the report is its `out`.
ROOT=$(pwd)
G=${GODEL:-compiler/target/release/godel}
case "$G" in /*) ;; *) G="$ROOT/$G" ;; esac
X=${GCORE_GODEL:-$G}
p=$1; k=${2:-0}
B=${SPT_BASE:-build}
d=$B/gc/r$k; mkdir -p $d
ns=gc.r$k
$X lean --gcore-gdl --ns $ns.export -o $d/export.gdl $p >/dev/null 2>$d/err || { echo "refused-export $p $(tail -1 $d/err | cut -c1-100)"; exit 0; }
sed "s/^module build.gc.spt/module $ns.spt/; s/build.gc.export/$ns.export/" tests/gcore/spt.gdl.in > $d/spt.gdl
(cd $B && GODEL_PATH="$ROOT" $G build gc/r$k/spt.gdl -o gc/r$k/spt --backend ${SPT_BACKEND:-a64}) >$d/err 2>&1 || { echo "build-fail $p $(grep -m 3 error $d/err | tr '\n' ' ' | cut -c1-300)"; exit 0; }
$d/spt > $d/out 2>&1 || { echo "run-fail $p $(tail -2 $d/out | tr '\n' ' ')"; exit 0; }
echo "result $p $(grep "^wf " $d/out) $(tail -1 $d/out)"
