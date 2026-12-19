#!/usr/bin/env python3
"""Area 3: `lexopt` Flag Grammar & Exit-Code Matrix.

Tests CLI option parsing grammar, exit codes, typo suggestions, and conflicts:
  - `--color=never` vs `--color never` parity (top-level & subcommands)
  - `-q` / `-v` behavior across `check`, `prove`, `build`
  - Unknown flag & subcommand typo suggestions (`rc == 2`)
  - `--` argument separator forwarding `--help`/`-V`/`--unknown` to user code
  - Forward DX_3 checks: conflicting flags (`fmt -w --check` -> `rc == 2`) & `--opt=val` typo suggestion
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Callable, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import (  # noqa: E402
    CaseResult,
    SuiteConfig,
    clean_env,
    has_ansi,
    run_case,
    run_pipe,
    strip_ansi,
)

SUITE = "lexopt_flags"

ECHO_GL = """module lexopt_echo
import std.io

fn main() ! IO {
  let n = arg_count()
  for i in 0..n {
    if i > 0 { print_str("|") }
    print_str(arg(i))
  }
  print_nl()
}
"""


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def collect_tasks(cfg: SuiteConfig) -> List[Callable[[], CaseResult]]:
    def t_color_eq_vs_space_parity() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-lex-color-") as td:
            src = Path(td) / "ok.gl"
            src.write_text(ECHO_GL, encoding="utf-8")
            env = clean_env()

            rc1, out1, err1, _ = run_pipe([str(cfg.godel_bin), "--color=never", "--help"], cwd=cfg.repo_root, env=env)
            rc2, out2, err2, _ = run_pipe([str(cfg.godel_bin), "--color", "never", "--help"], cwd=cfg.repo_root, env=env)
            _assert(rc1 == 0 and rc2 == 0 and out1 == out2 and err1 == err2 == b"",
                    f"--color=never vs --color never diverged on --help: rc=({rc1},{rc2})")
            _assert(not has_ansi(out1.decode("utf-8", "replace")), "--color=never emitted ANSI")

            rc3, out3, err3, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--no-cache", "--color=never", str(src)],
                cwd=cfg.repo_root,
                env=env,
            )
            rc4, out4, err4, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--no-cache", "--color", "never", str(src)],
                cwd=cfg.repo_root,
                env=env,
            )
            _assert(rc3 == 0 and rc4 == 0 and out3 == out4 and err3 == err4 == b"",
                    f"--color=never vs --color never diverged on check: rc=({rc3},{rc4})")

            # Invalid value -> rc == 2
            rc_bad, _, err_bad, _ = run_pipe([str(cfg.godel_bin), "--color=rainbow", "--help"], cwd=cfg.repo_root, env=env)
            _assert(rc_bad == 2, f"--color=rainbow expected rc=2, got {rc_bad}")
            _assert(b"invalid value 'rainbow'" in err_bad, f"unexpected error: {err_bad!r}")
            return "--color=never == --color never, invalid -> rc=2"

    def t_quiet_and_verbose_matrix() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-lex-qv-") as td:
            src = Path(td) / "ok.gl"
            out_bin = Path(td) / "ok_bin"
            src.write_text(ECHO_GL, encoding="utf-8")
            env = clean_env()

            for argv in [
                ["check", "--no-cache", "-q", str(src)],
                ["prove", "--no-cache", "-q", str(src)],
                ["build", "--no-cache", "-q", str(src), "-o", str(out_bin)],
            ]:
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + argv, cwd=cfg.repo_root, env=env)
                _assert(rc == 0 and out == b"" and err == b"",
                        f"{argv[0]} -q expected silent rc=0, got rc={rc} out={out!r} err={err!r}")

            for argv in [
                ["check", "--no-cache", "-v", str(src)],
                ["prove", "--no-cache", "-v", str(src)],
                ["build", "--no-cache", "-v", str(src), "-o", str(out_bin)],
            ]:
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + argv, cwd=cfg.repo_root, env=env)
                plain = strip_ansi(out.decode("utf-8", "replace"))
                _assert(rc == 0 and "[ok]" in plain and err == b"",
                        f"{argv[0]} -v expected [ok], got rc={rc} out={plain!r} err={err!r}")
            return "-q silent & -v [ok] across check/prove/build"

    def t_unknown_flag_typo_suggestions_rc2() -> str:
        env = clean_env()
        cases = [
            (["--colro", "always"], "unknown option '--colro'", "'--color'"),
            (["chek", "foo.gl"], "unknown subcommand 'chek'", "'check'"),
            (["bild", "foo.gl"], "unknown subcommand 'bild'", "'build'"),
            (["check", "--proev", "foo.gl"], "unknown option '--proev'", "'--prove'"),
            (["fmt", "--chek", "foo.gl"], "unknown option '--chek'", "'--check'"),
            (["build", "--verify-t", "foo.gl"], "unknown option '--verify-t'", "'--verify-ct'"),
            (["build", "foo.gl", "-o"], "requires a value", "godel build --help"),
            ([], "Usage: godel", "Options:"),
        ]
        for argv, want_err, want_hint in cases:
            rc, _, err, _ = run_pipe([str(cfg.godel_bin)] + argv, cwd=cfg.repo_root, env=env)
            plain = strip_ansi(err.decode("utf-8", "replace"))
            _assert(rc == 2, f"{argv}: expected rc=2, got {rc} err={plain!r}")
            _assert(want_err in plain, f"{argv}: missing {want_err!r} in {plain!r}")
            _assert(want_hint in plain, f"{argv}: missing hint {want_hint!r} in {plain!r}")
        return f"{len(cases)} typo/usage exit-2 cases ok"

    def t_double_dash_separator() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-lex-dd-") as td:
            src = Path(td) / "echo.gl"
            src.write_text(ECHO_GL, encoding="utf-8")
            env = clean_env()
            rc, out, err, _ = run_pipe(
                [str(cfg.godel_bin), "run", str(src), "--", "--help", "-V", "--unknown", "--color=always"],
                cwd=cfg.repo_root,
                env=env,
            )
            _assert(rc == 0, f"`run -- ...` failed: rc={rc} err={err!r}")
            _assert(
                out == b"--help|-V|--unknown|--color=always\n" and err == b"",
                f"`--` separator did not forward flags verbatim: out={out!r} err={err!r}",
            )
            return "`--` forwards --help/-V/--unknown verbatim"

    def t_dx3_conflicting_fmt_flags_rc2() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-dx3-conflict-") as td:
            src = Path(td) / "unfmt.gl"
            orig = "module unfmt\nfn f()->u32{1+2}\n"
            src.write_text(orig, encoding="utf-8")
            env = clean_env()
            for combo in [["fmt", "-w", "--check", str(src)], ["fmt", "--check", "-w", str(src)]]:
                rc, _, err, _ = run_pipe([str(cfg.godel_bin)] + combo, cwd=cfg.repo_root, env=env)
                _assert(
                    rc == 2,
                    f"DX_3: conflicting flags `{' '.join(combo[:3])}` must fail with rc=2 "
                    f"(got rc={rc}, err={err.decode('utf-8', 'replace').strip()!r})",
                )
                _assert(
                    src.read_text(encoding="utf-8") == orig,
                    f"DX_3: conflicting `{' '.join(combo[:3])}` must not modify file on disk",
                )
            return "fmt -w --check rejected with rc=2 (file untouched)"

    def t_dx3_eq_flag_typo_suggestion() -> str:
        env = clean_env()
        rc, _, err, _ = run_pipe(
            [str(cfg.godel_bin), "build", "--colr=never", "foo.gl"],
            cwd=cfg.repo_root,
            env=env,
        )
        plain = strip_ansi(err.decode("utf-8", "replace"))
        _assert(rc == 2, f"expected rc=2, got {rc}")
        _assert(
            "'--color'" in plain,
            f"DX_3: unknown `--opt=val` flag `--colr=never` should suggest `'--color'`, got: {plain!r}",
        )
        return "--colr=never suggests '--color'"

    def t_jobs_flag_matrix_and_zero_rejection() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-lex-jobs-") as td:
            src = Path(td) / "ok.gl"
            out_j1 = Path(td) / "ok_j1"
            out_j2 = Path(td) / "ok_j2"
            out_j4 = Path(td) / "ok_j4"
            src.write_text(ECHO_GL, encoding="utf-8")
            env = clean_env()

            # Valid -j / --jobs spellings across build, run, check, prove, lint, test, fmt
            valid_cmds = [
                ["build", "--no-cache", "-j", "1", str(src), "-o", str(out_j1)],
                ["build", "--no-cache", "--jobs", "2", str(src), "-o", str(out_j2)],
                ["build", "--no-cache", "--jobs=4", str(src), "-o", str(out_j4)],
                ["build", "--no-cache", "-j2", str(src), "-o", str(out_j2)],
                ["-j", "2", "check", "--no-cache", str(src)],
                ["run", "--no-cache", "-j", "1", str(src), "--", "hi"],
                ["check", "--no-cache", "--jobs=2", str(src)],
                ["prove", "--no-cache", "-j", "1", str(src)],
                ["prove", "--no-cache", "--jobs=2", str(src)],
                ["lint", "--jobs", "2", str(src)],
                ["lint", "-j1", str(src)],
                ["test", "--no-cache", "--jobs=2", str(src)],
                ["fmt", "--check", "-j", "2", str(src)],
            ]
            for argv in valid_cmds:
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + argv, cwd=cfg.repo_root, env=env)
                _assert(
                    rc == 0,
                    f"jobs cmd {argv} failed: rc={rc} out={out!r} err={err!r}",
                )

            # Bit-identical binaries across -j 1, --jobs 2, --jobs=4
            b1 = out_j1.read_bytes()
            b2 = out_j2.read_bytes()
            b4 = out_j4.read_bytes()
            _assert(b1 == b2 == b4 and len(b1) > 0, "binaries differed across -j 1 / --jobs 2 / --jobs=4")

            # $GODEL_JOBS respected when CLI flag omitted
            env_jobs = dict(env)
            env_jobs["GODEL_JOBS"] = "2"
            rc_env, _, err_env, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--no-cache", str(src)],
                cwd=cfg.repo_root,
                env=env_jobs,
            )
            _assert(rc_env == 0, f"GODEL_JOBS=2 failed: rc={rc_env} err={err_env!r}")

            # Zero must be rejected with rc=2 and crisp diagnostic across subcommands
            zero_cmds = [
                ["build", "--jobs", "0", str(src)],
                ["build", "--jobs=0", str(src)],
                ["build", "-j", "0", str(src)],
                ["build", "-j0", str(src)],
                ["run", "--jobs", "0", str(src)],
                ["check", "--jobs", "0", str(src)],
                ["prove", "--jobs=0", str(src)],
                ["lint", "-j", "0", str(src)],
                ["test", "--jobs", "0", str(src)],
                ["fmt", "--jobs", "0", "--check", str(src)],
                ["--jobs", "0", "check", str(src)],
            ]
            for argv in zero_cmds:
                rc, _, err, _ = run_pipe([str(cfg.godel_bin)] + argv, cwd=cfg.repo_root, env=env)
                plain = strip_ansi(err.decode("utf-8", "replace"))
                _assert(rc == 2, f"{argv}: expected rc=2, got rc={rc} err={plain!r}")
                _assert(
                    "--jobs must be >= 1" in plain,
                    f"{argv}: expected '--jobs must be >= 1' in stderr, got: {plain!r}",
                )
            return f"{len(valid_cmds)} valid + {len(zero_cmds)} zero-reject jobs cases ok (bit-identical)"

    specs = [
        ("color_eq_vs_space_parity", "DX_3", True, t_color_eq_vs_space_parity),
        ("quiet_and_verbose_matrix", "DX_3", True, t_quiet_and_verbose_matrix),
        ("unknown_flag_typo_suggestions_rc2", "DX_3", True, t_unknown_flag_typo_suggestions_rc2),
        ("double_dash_separator", "DX_3", True, t_double_dash_separator),
        ("dx3_fmt_conflicting_w_check_rc2", "DX_3", False, t_dx3_conflicting_fmt_flags_rc2),
        ("dx3_eq_flag_typo_suggestion", "DX_3", False, t_dx3_eq_flag_typo_suggestion),
        ("jobs_flag_matrix_and_zero_rejection", "DX_3", True, t_jobs_flag_matrix_and_zero_rejection),
    ]
    return [
        (lambda n=name, d=dx, g=gate, f=fn: run_case(SUITE, n, d, g, f, cfg))
        for name, dx, gate, fn in specs
    ]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    godel = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "bin" / "godel"
    cfg = SuiteConfig(repo_root=root, godel_bin=godel.resolve(), mode="full-dx")
    ok = True
    for task in collect_tasks(cfg):
        r = task()
        tag = "PASS" if r.ok else ("PEND" if not r.gate else "FAIL")
        print(f"[{tag}] {r.suite}::{r.name} ({r.dx}, {r.duration_ms:.0f}ms) {r.detail}")
        if not r.ok and r.gate:
            ok = False
    sys.exit(0 if ok else 1)
