# Gödel Conformance & Feature Test Suites (`tests/`)

This directory contains the language conformance suite (`run/`, `trap/`, `reject/`),
formal soundness regression tests (`soundness_regressions/`), and subsystem feature
and integration test suites for the self-hosted `.gl` compiler, `gkernel`, `std/`,
and `gbuild/`.

## Conformance Suite Layout

- `tests/run/*.gl` — Programs that must compile, print `<name>.expected`, and exit `0`.
- `tests/trap/*.gl` — Programs that must trap in checked mode with the declared trap class (`bounds`, `overflow`, `division by zero`, `narrow`, `shift`, `length mismatch`, `overlap`).
- `tests/reject/*.gl` — Programs the compiler must reject with the expected diagnostic class.
- `tests/oracle/*.py` — Reference Python oracles used to generate `.expected` outputs.
- `tests/run_tests.py` — Conformance test runner.

### File Directives

Conformance `.gl` tests may include directive comments at the top of the file:

- `// exit: N` — Expected non-zero exit status `N`.
- `// trap: CLASS` — Expected checked-mode trap message class.
- `// lib` — Support module imported by tests (not executed directly).
- `// at: LINE:COL` — Expected diagnostic source location for a `reject/` test.
- `// stack: KB` — Run with a bounded stack size (`GODEL_STACK_KB`).
- `// within: SECONDS` — Per-test timeout override.
- `// needs: loopback` — Requires local loopback networking (skip with `GODEL_TESTS_WITHOUT=loopback`).

Optional sidecar files next to `NAME.gl`: `NAME.expected` (exact stdout), `NAME.args`
(one CLI argument per line), and `NAME.stdin` (stdin bytes).

## Running Tests

```sh
# Run colocated `test "..."` unit tests on any module:
./bin/godel test std/vec.gl

# Run the conformance suite:
python3 tests/run_tests.py ./bin/godel --backend a64

# Run CLI golden snapshot tests:
# See tests/ux_trycmd/README.md

# Run C ABI FFI & relocatable .o / .a staticlib tests:
bash tests/c_ffi/run_c_ffi_test.sh ./bin/godel

# Run documentation, std.md sync, and editor configuration checks:
python3 tests/dx_lsp_docs/run_tests.py ./bin/godel
```
