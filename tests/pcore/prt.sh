#!/bin/sh
# Usage: sh tests/pcore/prt.sh PROGRAM.gdl [SLOT]  (from the repository root; writes under build/pc)
# leangen's --pcore-gdl through godelc/stmt.gdl against --core-gdl, per program (scratch tool)
G=${GODEL:-compiler/target/release/godel}
p=$1; k=${2:-0}
d=build/pc/r$k; mkdir -p $d
ns=build.pc.r$k
$G lean --core-gdl --ns $ns.core_program -o $d/core_program.gdl $p >/dev/null 2>$d/err || { echo "refused-core $p $(tail -1 $d/err | cut -c1-100)"; exit 0; }
$G lean --pcore-gdl --ns $ns.pcore_program -o $d/pcore_program.gdl $p >/dev/null 2>$d/err || { echo "refused-pcore $p $(tail -1 $d/err | cut -c1-100)"; exit 0; }
sed -i 's/^def program (u : Unit) : PProgram ! Alloc :=/def pprogram (u : Unit) : PProgram ! Alloc :=/; s/core_part_/pcore_part_/g' $d/pcore_program.gdl
sed "s/^module build.pc.prt/module $ns.prt/; s/build.pc.core_program/$ns.core_program/; s/build.pc.pcore_program/$ns.pcore_program/" tests/pcore/prt.gdl.in > $d/prt.gdl
$G build $d/prt.gdl -o /tmp/prt$k --backend a64 >$d/err 2>&1 || { echo "build-fail $p $(head -3 $d/err | tr '\n' ' ' | cut -c1-160)"; exit 0; }
out=$(/tmp/prt$k 2>&1) || { echo "run-fail $p"; exit 0; }
echo "result $p $(echo "$out" | tr '\n' ' ')"
