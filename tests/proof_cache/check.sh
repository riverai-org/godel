#!/bin/sh
# The proof cache of `godel check --lean` (leangen): a second run reports every contract as cached; a
# change to a callee's body proves the callee AND its caller again; `--no-cache` proves everything.
# Run from the repository root: sh tests/proof_cache/check.sh  (writes under build/proof_cache).
set -u
G=${GODEL:-compiler/target/release/godel}
W=${CHECK_OUT:-build}/proof_cache
rm -rf "$W"; mkdir -p "$W/lean"
cp tests/proof_cache/prog.gdl "$W/prog.gdl"
run() { env -u CHECK_OUT GODEL_LEAN_DIR="$W/lean" "$G" check "$W/prog.gdl" --lean "$@" 2>&1; }
fail=0
o1=$(run); echo "$o1" | grep -q "^godel check: 2 of 2 contracts proved, 0 open" || { echo "proof_cache: first run: $(echo "$o1" | tail -1)"; fail=1; }
o2=$(run); echo "$o2" | grep -q "2 of 2 contracts proved (2 from the cache), 0 open" || { echo "proof_cache: second run not cached: $(echo "$o2" | tail -1)"; fail=1; }
echo "$o2" | grep -q "^twice: proved (cached, " || { echo "proof_cache: no 'proved (cached, H)' line"; fail=1; }
# the callee's body changes (its contract still holds): under assume-guarantee, `inc` is re-proved while `twice` stays cached
sed -i 's/^  x + 1$/  x + 2/' "$W/prog.gdl"
o3=$(run); echo "$o3" | grep -q "2 of 2 contracts proved (1 from the cache), 0 open" || { echo "proof_cache: after a callee body edit, expected 1 cached: $(echo "$o3" | tail -1)"; fail=1; }
echo "$o3" | grep -q "^twice: proved (cached, " || { echo "proof_cache: caller did not stay cached on callee body edit"; fail=1; }
# the callee's contract changes: both callee and caller are proved again (nothing cached)
sed -i 's/result <= x + 2/result <= x + 3/' "$W/prog.gdl"
o3b=$(run); echo "$o3b" | grep -q "2 of 2 contracts proved, 0 open" || { echo "proof_cache: after a callee contract change, not both proved again: $(echo "$o3b" | tail -1)"; fail=1; }
echo "$o3b" | grep -q "proved (cached" && { echo "proof_cache: a cached verdict survived a callee contract change"; fail=1; }
o4=$(run --no-cache); echo "$o4" | grep -q "2 of 2 contracts proved, 0 open" || { echo "proof_cache: --no-cache: $(echo "$o4" | tail -1)"; fail=1; }
# two functions with the same key, one open: the open one is not reported as cached
cp tests/proof_cache/same_key.gdl "$W/same_key.gdl"
runk() { env -u CHECK_OUT GODEL_LEAN_DIR="$W/lean_k" "$G" check "$W/same_key.gdl" --lean 2>&1; }
k1=$(runk); echo "$k1" | grep -q "^godel check: 1 of 2 contracts proved, 1 open" || { echo "proof_cache: same key, first run: $(echo "$k1" | tail -1)"; fail=1; }
k2=$(runk); echo "$k2" | grep -q "1 of 2 contracts proved (1 from the cache), 1 open" || { echo "proof_cache: same key, the open contract took the proved one's verdict: $(echo "$k2" | grep '^godel check')"; fail=1; }
# a proved and a false contract whose functions reach the same declarations (group.gdl; `group`, which
# uses the false one, is open too): both stay open on the second run (their fingerprints differ: each has its own name and text)
cp tests/proof_cache/group.gdl "$W/group.gdl"
rung() { env -u CHECK_OUT GODEL_LEAN_DIR="$W/lean" "$G" check "$W/group.gdl" --lean 2>&1; }
g1=$(rung); echo "$g1" | grep -q "^godel check: 1 of 3 contracts proved, 2 open" || { echo "proof_cache: group.gdl first run: $(echo "$g1" | tail -1)"; fail=1; }
g2=$(rung); echo "$g2" | grep -q "^godel check: 1 of 3 contracts proved (1 from the cache), 2 open" || { echo "proof_cache: group.gdl second run differs from the first (a cached proof taken for an open contract?): $(echo "$g2" | tail -1)"; fail=1; }
# `--explain`: `group` is proved except for its open callee `wrong`, and says so
g3=$(env -u CHECK_OUT GODEL_LEAN_DIR="$W/lean" "$G" check "$W/group.gdl" --lean --no-cache --explain 2>&1)
echo "$g3" | grep -q "^    group -> wrong$" || { echo "proof_cache: --explain does not name the chain group -> wrong: $(echo "$g3" | grep 'of these')"; fail=1; }
echo "$g2" | grep -q "^wrong: proved (cached" && { echo "proof_cache: \`wrong\` (false) reported as proved from the cache"; fail=1; }
[ $fail = 0 ] && echo "proof_cache: cached on a second run, a callee change re-proves its caller, --no-cache re-proves, a false contract beside a proved one stays open, a verdict is its function's: ok"
exit $fail
