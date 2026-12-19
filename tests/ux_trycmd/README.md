# Godel UX `trycmd` + `rustc`-`ui` Black-Box Test Suite (`tests/ux_trycmd/`)

Zero-dependency Python + `.gl` black-box regression and DX-readiness harness guarding Godel's CLI UX, PTY/stream discipline, `lexopt` flag grammar, negative soundness (`prove_must_fail/`), golden UI diagnostic snapshots, and living Markdown documentation.

## Quick Start

```sh
# Fast parallel CI gate (must pass 100% on ./bin/godel)
python3 tests/ux_trycmd/run_ux_suite.py --gate --godel ./bin/godel

# Full DX_1..6 acceptance matrix (shows exact PASS vs PENDING breakdown for DX_1..6)
python3 tests/ux_trycmd/run_ux_suite.py --full-dx --godel ./bin/godel

# Re-bless golden UI diagnostic .stderr snapshots after intentional diagnostic improvements
python3 tests/ux_trycmd/run_ux_suite.py --gate --bless --godel ./bin/godel

# Machine-readable JSON report
python3 tests/ux_trycmd/run_ux_suite.py --full-dx --json
```

## Suite Modules

1. `test_cleanroom_path.py` — Isolated `$TMPDIR`, standalone copied `godel` binary on `$PATH`, isolated `HOME`, `< 50 ms` `--version` / `--help`, `init -> fmt -> lint -> check -> test -> prove -> build -> run -- args`, subdirectory workspace discovery (`pkg/src/`), and `DX_5` stdlib ergonomics.
2. `test_pty_streams.py` — Real `pty.openpty()` tests: never dump `\x7fELF` to a PTY, Cargo bold-green `\x1b[1;32m` with zero `\x1b[1;34m`/`\x1b[1;36m`, `NO_COLOR=1` / `--color=never` / `TERM=dumb` zero ANSI, `godel run` pure `stdout`, and `--json` validity.
3. `test_lexopt_flags.py` — `--color=never` vs `--color never` parity, `-q`/`-v`, unknown flag/subcommand typo suggestions (`rc == 2`), `--` argument separator, and conflicting flag rejection (`fmt -w --check`).
4. `test_prove_must_fail.py` + `cases/prove_must_fail/*.gl` — Negative soundness corpus verifying every buggy `.gl` file fails `godel prove --no-cache` (`rc != 0`, never vacuously proved) and checks high counterexample generation.
5. `test_ui_diagnostics.py` + `cases/ui_diagnostics/*.gl` + `.stderr` — `rustc` `tests/ui`-style golden snapshot tests (with `--bless`) for Rust-ism typos, type mismatch, borrowed-return move, loop move, and unconsumed linear values.
6. `test_living_docs.py` — Extracts fenced `godel`/`gl` snippets from `README.md` and verifies valid blocks pass `godel check` (and `godel prove` when tagged `<!-- godel-check: prove -->`).
