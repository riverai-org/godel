#!/bin/sh
# Frame lemmas (leangen/src/frame.rs): tests/frames/state.gdl's model and its frames file check in
# Lean, with the lemmas the write sets call for, and a caller's goal closes by `simp` with them.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
G=${GODEL:-$ROOT/compiler/target/release/godel}
W=${FRAMES_WORK:-$ROOT/build/frames}
rm -rf "$W"; mkdir -p "$W/Model"
( cd "$ROOT" && GODEL_LEAN_FRAMES=all GODEL_LEAN_FROM=core GODEL_LEAN_VAL=1 "$G" lean tests/frames/state.gdl -o "$W/Model/state.lean" ) > "$W/emit.log" 2>&1 ||
  { echo "frames: godel lean failed: $(tail -n 3 "$W/emit.log")"; exit 1; }
# the write sets: hit writes hits, miss writes misses and log, walk what hit writes, even/odd what
# miss writes, both everything
want="St.hit.frame_misses St.hit.frame_log St.walk.frame_misses St.walk.frame_log St.miss.frame_hits St.even.frame_hits St.odd.frame_hits"
got=$(grep -o '^@\[simp\] theorem St\.[a-z_.]*' "$W/Model/state_frames.lean" | sed 's/^@\[simp\] theorem //' | tr '\n' ' ' | sed 's/ $//')
[ "$got" = "$want" ] || { echo "frames: lemmas $got, want $want"; exit 1; }
cat > "$W/Use.lean" <<'L'
import Model.state_frames
open Model.tests.frames.state
example (rk : Nat) (s : St) (n : Nat) : ((St.walk.val rk s n).2.log = s.log) ∧ ((St.even.val rk (St.walk.val rk s n).2 n).2.hits = (St.walk.val rk s n).2.hits) := by simp
L
LP=$(cd "$ROOT/lean/shallow" && lake env printenv LEAN_PATH)
cd "$W"
for m in state state_frames; do
  LEAN_PATH=$LP:$W timeout 600 lean -o "Model/$m.olean" "Model/$m.lean" > "$m.log" 2>&1 ||
    { echo "frames: Lean refuses Model/$m.lean: $(grep -m 3 error "$m.log")"; exit 1; }
done
LEAN_PATH=$LP:$W timeout 600 lean Use.lean > use.log 2>&1 || { echo "frames: a caller's goal does not close: $(grep -m 3 error use.log)"; exit 1; }
echo "frames: $(echo "$want" | wc -w) frame lemmas of tests/frames/state.gdl check in Lean, and a caller's goal closes by simp"
