#!/bin/bash
# cmp.sh REF OUT [CLASSES] [NDECL]: the lines of the given classes (default HRPD) of the reference and of
# the output must be the same, both files must exist, and the number of D lines must be positive (and
# NDECL if given). Prints one line; exit 0 only if identical. (A bare `cmp <(grep ..) <(grep ..)` says
# "identical" for two missing files.)
ref=$1; out=$2; cls=${3:-HRPD}; want=$4
[ -s "$ref" ] || { echo "cmp.sh: no reference $ref"; exit 2; }
[ -s "$out" ] || { echo "cmp.sh: no output $out"; exit 2; }
nr=$(grep -c '^[DJ] ' "$ref"); no=$(grep -c '^[DJ] ' "$out")
[ "$nr" -gt 0 ] && [ "$nr" = "$no" ] || { echo "cmp.sh: D lines $nr in the reference, $no in the output"; exit 1; }
[ -z "$want" ] || [ "$nr" = "$want" ] || { echo "cmp.sh: $nr D lines, $want expected"; exit 1; }
if cmp -s <(grep "^[$cls] " "$ref") <(grep "^[$cls] " "$out"); then
  echo "identical in the lines $cls: $nr D lines, $(grep -c "^[$cls] " "$out") lines compared, $(grep -c '^M ' "$out") M lines in the output"
else
  echo "DIFFERENT: first difference:"; diff <(grep "^[$cls] " "$ref") <(grep "^[$cls] " "$out") | head -4; exit 1
fi
