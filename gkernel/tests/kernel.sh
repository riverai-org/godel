#!/bin/sh
# kernel.sh [check|build|built|bounds|all]: standing test of the pure-Godel proof kernel (gkernel/kernel).
#
#   check     type-check every main program of gkernel/kernel/*.gl
#   build     type-check every file of gkernel/kernel/*.gl and build k1check & k1jobs on a64
#   built     run the built kernel on the 80 refusal exports in gkernel/tests/kernel/built/
#             both with --no-vm (exact line-for-line match) and with the reduction machine (vm.gl)
#   bounds    verify resource limits on gkernel/tests/levelbound/big_level.ndjson
#   all       build, built, bounds
#
# Environment:
#   GODEL          path to the godel compiler binary (resolved via scripts/find_godel.sh by default)
#   GKERNEL_WORK   scratch directory for builds and outputs (default ${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/work)
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
. "$ROOT/scripts/find_godel.sh"
WORK=${GKERNEL_WORK:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/work}/kernel
export GKERNEL_WORK=${GKERNEL_WORK:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/gkernel/work}
T=$ROOT/gkernel/tests/kernel
mkdir -p "$WORK/bin" "$WORK/out"
mode=${1:-all}
fail=0

build() {
    cd "$ROOT" || exit 2
    n=$(ls gkernel/kernel/*.gl | wc -l)
    timeout 900 "$GODEL" build gkernel/kernel/k1check.gl -o "$WORK/bin/k1check" --backend a64 > "$WORK/out/build.log" 2>&1 &
    p1=$!
    timeout 900 "$GODEL" build gkernel/kernel/k1jobs.gl -o "$WORK/bin/k1jobs" --backend a64 > "$WORK/out/build-jobs.log" 2>&1 &
    p2=$!
    if timeout 600 "$GODEL" check gkernel/kernel/*.gl > "$WORK/out/check.log" 2>&1; then bad=0
    else bad=$(grep -c '^FAIL' "$WORK/out/check.log"); [ "$bad" -gt 0 ] || bad=1
        echo "kernel build: gkernel/kernel does not type check:"; grep -E 'error|FAIL|^ +[0-9]+:' "$WORK/out/check.log" | head -n 8
    fi
    echo "kernel build: $n files of gkernel/kernel type checked, $bad refused"
    if wait $p1; then echo "kernel build: the driver builds (a64): $WORK/bin/k1check"
    else echo "kernel build: THE DRIVER DOES NOT BUILD:"; tail -n 5 "$WORK/out/build.log"; fail=1; fi
    if wait $p2; then echo "kernel build: the job stream's driver builds (a64): $WORK/bin/k1jobs"
    else echo "kernel build: THE JOB STREAM'S DRIVER DOES NOT BUILD:"; tail -n 5 "$WORK/out/build-jobs.log"; fail=1; fi
    [ "$bad" -eq 0 ] || fail=1
}

# compare DIR OPT REFS WHAT: every DIR/*.ndjson that has a reference, through the kernel
compare() {
    dir=$1; opt=$2; refs=$3; what=$4
    n=0; same=0
    for f in "$dir"/*.ndjson; do
        b=$(basename "$f" .ndjson)
        [ -s "$refs/$b.twin" ] || continue
        n=$((n + 1))
        x=""; case "$b" in nat_size_limit_*) x="--max-nat-size=16" ;; esac
        timeout 600 sh "$ROOT/gkernel/kernel/run.sh" --no-vm $opt $x "$f" > "$WORK/out/$b.out" 2> "$WORK/out/$b.err"; st=$?
        want=$(cat "$refs/$b.status" 2>/dev/null || echo missing)
        timeout 600 sh "$ROOT/gkernel/kernel/run.sh" $opt $x "$f" > "$WORK/out/$b.vm" 2> "$WORK/out/$b.vm.err"; stv=$?
        if [ -s "$WORK/out/$b.out" ] && cmp -s "$refs/$b.twin" "$WORK/out/$b.out" && [ "$st" = "$want" ]; then
            if [ "$stv" = "$want" ] && [ "$(verdicts "$refs/$b.twin")" = "$(verdicts "$WORK/out/$b.vm")" ]; then
                same=$((same + 1))
            else
                echo "kernel $what: $b WITH THE MACHINE has other verdicts than the reference (exit $stv, reference $want):"
                verdicts "$refs/$b.twin" > "$WORK/out/$b.twin.v"; verdicts "$WORK/out/$b.vm" > "$WORK/out/$b.vm.v"
                diff "$WORK/out/$b.twin.v" "$WORK/out/$b.vm.v" | head -n 4
            fi
        else
            echo "kernel $what: $b DIFFERS from the reference (exit $st, reference $want); first difference:"
            diff "$refs/$b.twin" "$WORK/out/$b.out" | head -n 4
        fi
    done
    lines=$(cat "$refs"/*.twin 2>/dev/null | wc -l)
    echo "kernel $what: $n exports compared with the reference ($lines reference lines), $same identical in every line and exit status (--no-vm) and in every verdict with the machine"
    [ "$n" -gt 0 ] && [ "$same" -eq "$n" ] || fail=1
}

verdicts() {
    awk '$1 == "D" { print $1, $2, $3, $4, $(NF-19); next } $1 != "H" && $1 != "R" && $1 != "P" { print }' "$1"
}

bounds() {
    f="$T/../levelbound/big_level.ndjson"
    timeout 120 sh "$ROOT/gkernel/kernel/run.sh" "$f" > "$WORK/out/big_level.out" 2>&1
    if grep -q '^M [0-9]* resource limit: a universe level of more than 2^32 nodes$' "$WORK/out/big_level.out" \
        && grep -q '^T accepted [0-9]* declined 1 invalid 0 internal 0' "$WORK/out/big_level.out"; then
        echo "kernel bounds: big_level.ndjson refused (a universe level of 2^100 nodes)"
    else
        echo "kernel bounds: big_level.ndjson not refused as a resource limit:"; tail -n 3 "$WORK/out/big_level.out"; fail=1
    fi
}

case "$mode" in
check)
    cd "$ROOT" || exit 2
    progs=$(grep -l '^fn main' gkernel/kernel/*.gl)
    if timeout 600 "$GODEL" check $progs > "$WORK/out/check.log" 2>&1; then
        echo "kernel check: $(echo $progs | wc -w) programs of gkernel/kernel type check ($(grep -c '^ok ' "$WORK/out/check.log") units)"
    else
        echo "kernel check: REFUSED:"; grep -E 'error|FAIL|^ +[0-9]+:' "$WORK/out/check.log" | head -n 6; fail=1
    fi ;;
build) build ;;
built) compare "$T/built" "" "$T/built" built ;;
bounds) bounds ;;
all)
    build
    [ "$fail" -eq 0 ] && compare "$T/built" "" "$T/built" built
    [ "$fail" -eq 0 ] && bounds ;;
*) echo "usage: kernel.sh [check|build|built|bounds|all]" >&2; exit 2 ;;
esac
[ "$fail" -eq 0 ] && echo "kernel $mode: OK" || echo "kernel $mode: FAILED"
exit $fail
