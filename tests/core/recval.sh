#!/bin/sh
# Value forms of recursive functions (leangen: `F.val rk ..`, structural on the fuel `rk`): the model of
# tests/core/recval.gdl elaborates, and its value forms compute the expected values (by `decide`, so the
# kernel evaluates them). Usage: sh tests/core/recval.sh   (ROOT, GODEL default to the tree's)
set -eu
ROOT=${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
GODEL=${GODEL:-$ROOT/compiler/target/release/godel}
export PATH=$HOME/.elan/bin:$PATH
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
LP=$(cd "$ROOT/lean/shallow" && lake build GodelShallow >/dev/null 2>&1 && lake env printenv LEAN_PATH)
( cd "$ROOT" && GODEL_LEAN_FROM=core GODEL_LEAN_VAL=1 "$GODEL" lean tests/core/recval.gdl -o "$W/Recval.lean" ) > "$W/emit.log" 2>&1 ||
  { echo "recval: godel lean refuses tests/core/recval.gdl: $(tail -n 3 "$W/emit.log")"; exit 1; }
if grep -q '^-- no value form' "$W/Recval.lean"; then
  echo "recval: a function has no value form: $(grep -m 3 '^-- no value form' "$W/Recval.lean")"; exit 1
fi
( cd "$W" && LEAN_PATH=$LP timeout 600 lean -o Recval.olean Recval.lean ) > "$W/model.log" 2>&1 ||
  { echo "recval: LEAN REFUSES the model: $(grep -m 3 error "$W/model.log")"; exit 1; }
cat > "$W/Test.lean" <<'EOF'
import Recval
open Model.tests.core.recval
-- the mutual pair, entered with fuel above the measure
example : Rec.is_even.val 11 10 = true := by decide
example : Rec.is_odd.val 8 7 = true := by decide
example : Rec.is_even.val 6 5 = false := by decide
-- a caller enters the pair with the measure + 1
example : Rec.parity.val 9 = 1 := by decide
example : Rec.parity.val 12 = 0 := by decide
-- self-recursion on what is left of a list, entered by a caller
example : Rec.total.val [1, 2, 3, 4] = 10 := by decide
example : Rec.total.val [] = 0 := by decide
-- a loop that calls back into its group, through the function parameter its call fills
example : Rec.tri.val 5 4 = 7 := by decide
example : Rec.tri_of.val 3 = 4 := by decide
example : Rec.tri_one.val 4 3 = 3 := by decide
-- structural recursion entered with the size of its argument (G7)
example : RTree.gsize (.RNode .RLeaf 7 (.RNode .RLeaf 2 .RLeaf)) = 5 := by decide
example : Rec.tsum_of.val (.RNode .RLeaf 7 (.RNode .RLeaf 2 .RLeaf)) = 9 := by decide
EOF
( cd "$W" && LEAN_PATH=$LP:$W timeout 600 lean Test.lean ) > "$W/test.log" 2>&1 ||
  { echo "recval: a value is wrong: $(grep -m 3 error "$W/test.log")"; exit 1; }
echo "recval: the recursive value forms elaborate and compute (12 examples)"
