#!/usr/bin/env bash
set -euo pipefail

GODEL="${1:-${GODEL_SCRATCH:-${TMPDIR:-/tmp}/godel-scratch}/w4/replay-doctest/godel-stage2}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/godel-replay-doc.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

# Generate a temporary Rust-style `///` doc-comment fixture to verify `///` extraction
TRIPLE_GDL="$TMP_DIR/triple_slash_doc.gdl"
cat >"$TRIPLE_GDL" <<'EOF'
/// Triple-slash doc-test examples.
///
/// ```godel
/// def triple (x : u32) : u32 := x + x + x
///
/// test "triple works" :=
///   assert triple 14 = 42
/// ```
///
/// Invalid example checked with `compile_fail`:
///
/// ```godel compile_fail
/// def wrong_ret : u32 := false
/// ```
///
/// Ignored example:
///
/// ```godel ignore
/// not godel code at all
/// ```
def helper_val : u32 := 42
EOF

echo "=== 1. godel doc (listing mode) ==="
"$GODEL" doc tests/replay_doc/passing_guide.md tests/replay_doc/documented_lib.gdl tests/replay_doc/line_doc.gdl "$TRIPLE_GDL"

echo "=== 2. godel doc --check (passing Markdown + .gdl /-! /-- --- /// + real README.md) ==="
"$GODEL" doc --check \
  tests/replay_doc/passing_guide.md \
  tests/replay_doc/documented_lib.gdl \
  tests/replay_doc/line_doc.gdl \
  "$TRIPLE_GDL" \
  README.md | tee "$TMP_DIR/doc_pass.out"
grep -q "\[ok\] 2 doc-tests passed" "$TMP_DIR/doc_pass.out"

echo "=== 3. godel doc --check (broken Markdown diagnostics & exact line remapping) ==="
set +e
"$GODEL" doc --check tests/replay_doc/broken_guide.md >"$TMP_DIR/doc_fail.out" 2>"$TMP_DIR/doc_fail.err"
RC_BROKEN=$?
set -e
cat "$TMP_DIR/doc_fail.out"
cat "$TMP_DIR/doc_fail.err" >&2
if [ "$RC_BROKEN" -eq 0 ]; then
  echo "ERROR: expected broken_guide.md to fail!" >&2
  exit 1
fi
grep -q "\[fail\] 0 passed, 3 failed" "$TMP_DIR/doc_fail.err"
grep -q "tests/replay_doc/broken_guide.md:7:" "$TMP_DIR/doc_fail.err"
grep -q "tests/replay_doc/broken_guide.md:13: compile_fail block compiled without error" "$TMP_DIR/doc_fail.err"
grep -q "tests/replay_doc/broken_guide.md:22:" "$TMP_DIR/doc_fail.err"

echo "=== 4. godel record + delete input & dir + sleep + godel replay (normal run) ==="
SUB_DIR="$TMP_DIR/ephemeral_dir"
mkdir -p "$SUB_DIR"
IN_OK="$SUB_DIR/secret_payload.txt"
printf 'hello-deterministic-world!' > "$IN_OK"
TRACE_OK="$TMP_DIR/ok.gtrc"

"$GODEL" record "$TRACE_OK" tests/replay_doc/clock_file_app.gdl "$IN_OK" ok "$SUB_DIR" >"$TMP_DIR/rec_ok.out" 2>"$TMP_DIR/rec_ok.err"
echo "Recorded stdout: $(cat "$TMP_DIR/rec_ok.out")"
grep -q "body=hello-deterministic-world!" "$TMP_DIR/rec_ok.out"
grep -q "dirlen=" "$TMP_DIR/rec_ok.out"

# Verify binary magic header GTRC01
MAGIC="$(head -c 6 "$TRACE_OK")"
if [ "$MAGIC" != "GTRC01" ]; then
  echo "ERROR: expected GTRC01 magic, got '$MAGIC'" >&2
  exit 1
fi

# Delete BOTH the temporary input file AND directory, and advance wall + monotonic clock!
rm -rf "$SUB_DIR"
sleep 1

"$GODEL" replay "$TRACE_OK" tests/replay_doc/clock_file_app.gdl >"$TMP_DIR/rep_ok.out" 2>"$TMP_DIR/rep_ok.err"
echo "Replayed stdout: $(cat "$TMP_DIR/rep_ok.out")"
diff -u "$TMP_DIR/rec_ok.out" "$TMP_DIR/rep_ok.out"
diff -u "$TMP_DIR/rec_ok.err" "$TMP_DIR/rep_ok.err"

echo "=== 5. godel replay --inspect (normal run) ==="
"$GODEL" replay --inspect "$TRACE_OK" | tee "$TMP_DIR/inspect_ok.out"
grep -q "GTRC01 trace: tests/replay_doc/clock_file_app.gdl" "$TMP_DIR/inspect_ok.out"
grep -q "clock_ms()" "$TMP_DIR/inspect_ok.out"
grep -q "clock_unix()" "$TMP_DIR/inspect_ok.out"
grep -q "file_size(" "$TMP_DIR/inspect_ok.out"
grep -q "read_file(" "$TMP_DIR/inspect_ok.out"
grep -q "dir_list(" "$TMP_DIR/inspect_ok.out"
grep -q "status: 0" "$TMP_DIR/inspect_ok.out"

echo "=== 6. godel record + delete input + godel replay (checked trap reproduction) ==="
IN_TRAP="$TMP_DIR/trap_payload.txt"
printf 'trigger-oob-trap' > "$IN_TRAP"
TRACE_TRAP="$TMP_DIR/trap.gtrc"

set +e
"$GODEL" record "$TRACE_TRAP" tests/replay_doc/clock_file_app.gdl "$IN_TRAP" trap >"$TMP_DIR/rec_trap.out" 2>"$TMP_DIR/rec_trap.err"
RC_REC_TRAP=$?
set -e
echo "Recorded trap rc=$RC_REC_TRAP stdout=$(cat "$TMP_DIR/rec_trap.out") stderr=$(cat "$TMP_DIR/rec_trap.err")"
if [ "$RC_REC_TRAP" -ne 134 ]; then
  echo "ERROR: expected trap exit code 134, got $RC_REC_TRAP" >&2
  exit 1
fi
grep -q "trap: tests/replay_doc/clock_file_app.gdl:56:" "$TMP_DIR/rec_trap.err"
grep -q "index out of bounds" "$TMP_DIR/rec_trap.err"

rm -f "$IN_TRAP"
sleep 1

set +e
"$GODEL" replay "$TRACE_TRAP" tests/replay_doc/clock_file_app.gdl >"$TMP_DIR/rep_trap.out" 2>"$TMP_DIR/rep_trap.err"
RC_REP_TRAP=$?
set -e
echo "Replayed trap rc=$RC_REP_TRAP stdout=$(cat "$TMP_DIR/rep_trap.out") stderr=$(cat "$TMP_DIR/rep_trap.err")"
if [ "$RC_REP_TRAP" -ne 134 ]; then
  echo "ERROR: expected replayed trap exit code 134, got $RC_REP_TRAP" >&2
  exit 1
fi
diff -u "$TMP_DIR/rec_trap.out" "$TMP_DIR/rep_trap.out"
diff -u "$TMP_DIR/rec_trap.err" "$TMP_DIR/rep_trap.err"

echo "=== 7. godel replay --inspect (trap run) ==="
"$GODEL" replay --inspect "$TRACE_TRAP" | tee "$TMP_DIR/inspect_trap.out"
grep -q "status: 134" "$TMP_DIR/inspect_trap.out"
grep -q "index out of bounds" "$TMP_DIR/inspect_trap.out"

echo "=== ALL REPLAY & DOC-TEST CHECKS PASSED! ==="
