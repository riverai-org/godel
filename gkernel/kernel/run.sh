#!/bin/sh
# run.sh [k1check options] FILE.ndjson [LIMIT]: the kernel on an export, WITH THE STACK ITS INPUT CAN NEED.
#   GKERNEL_BIN  the built driver (default: $GKERNEL_WORK/kernel/bin/k1check, where gkernel/tests/kernel.sh
#                builds it: `godel build gkernel/kernel/k1check.gdl -o BIN --backend a64`)
# The kernel's walks recurse to the depth of the term. The native runtime gives a program a stack of its
# own, 1 GiB unless GODEL_STACK_KB says otherwise (LIN.md 8.6; read once at start, so the program cannot
# ask for itself: its caller does, and this is the kernel's caller).
# THE NUMBER: 2 KiB for every line of the file, at least the default 1 GiB, at most the runtime's 64 GiB.
#   why: a term nested n deep takes n records of the export, so the lines of the file bound the depth of
#   anything in it; the walks use about 1.2 KB of stack a level (measured 22 Nov 2026: 2,000,000 nested
#   binders, 3.6 GB at the peak). The mapping costs memory only where it is touched, so a file of ordinary
#   terms pays nothing, and a runaway recursion on a file of n lines ends at 2n KiB.
here=$(cd "$(dirname "$0")" && pwd)
bin=${GKERNEL_BIN:-${GKERNEL_WORK:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/work}/kernel/bin/k1check}
[ -x "$bin" ] || { echo "run.sh: no built driver at $bin (sh gkernel/tests/kernel.sh build)" >&2; exit 3; }
file=""
for a in "$@"; do case "$a" in --*) ;; *) [ -f "$a" ] && [ -z "$file" ] && file=$a ;; esac; done
[ -n "$file" ] || { echo "usage: run.sh [--sealed] [--progress] [--max-nat-size=N] FILE.ndjson [LIMIT]" >&2; exit 3; }
lines=$(wc -l < "$file")
kb=$((lines * 2))
[ "$kb" -lt 1048576 ] && kb=1048576
[ "$kb" -gt 67108864 ] && kb=67108864
opts=""; rest=""
for a in "$@"; do case "$a" in --*) opts="$opts $a" ;; *) rest="$rest $a" ;; esac; done
GODEL_STACK_KB=$kb exec "$bin" $opts "$here/data/prelude.ndjson" "$here/data/pins.script" $rest
