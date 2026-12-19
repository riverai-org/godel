#!/usr/bin/env python3
"""End-to-end smoke test for Godel CLI UX, --help pages, TTY color control,
fuzzy Levenshtein suggestions, and rustc-style source-snippet diagnostics.

Usage: python3 tests/cli_ux_smoke.py [./bin/godel]
"""
import json
import os
import pty
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "bin", "godel")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def has_ansi(s: str) -> bool:
    return "\x1b[" in s


def run_pipe(args, env=None):
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    if env:
        e.update(env)
    return subprocess.run(
        [GODEL] + args,
        cwd=ROOT,
        env=e,
        capture_output=True,
        text=True,
    )


def run_pty(args, env=None):
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e["TERM"] = "xterm-256color"
    if env:
        e.update(env)
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen(
            [GODEL] + args,
            cwd=ROOT,
            env=e,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        chunks = []
        while True:
            try:
                data = os.read(master, 4096)
                if not data:
                    break
                chunks.append(data)
            except OSError:
                break
        rc = proc.wait()
        return rc, b"".join(chunks).decode("utf-8", "replace")
    finally:
        os.close(master)


def check(cond, msg):
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def test_help_and_version():
    # Top-level --help / -h / help -> exit 0, categorized sections
    for argv in [["--help"], ["-h"], ["help"], ["--color", "always", "--help"], ["--color=always", "-h"]]:
        r = run_pipe(argv)
        check(r.returncode == 0, f"{argv}: expected rc=0, got {r.returncode}")
        plain = strip_ansi(r.stdout)
        for sec in ["Godel", "Usage:", "Build & Run:", "Hardware & RTL:", "Verify & Test:", "Inspect & Tooling:", "Options:", "Examples:"]:
            check(sec in plain, f"{argv}: missing section {sec!r}")
        if "always" in " ".join(argv):
            check(has_ansi(r.stdout), f"{argv}: expected ANSI styling")
            for bad_sgr in ["\x1b[1;32m", "\x1b[1;34m", "\x1b[1;36m", "\x1b[36m"]:
                check(bad_sgr not in r.stdout, f"{argv}: help should use bold white/dim, not {bad_sgr!r}")
        else:
            check(not has_ansi(r.stdout), f"{argv}: unexpected ANSI on pipe")

    # No args -> exit 2, help on stderr
    r0 = run_pipe([])
    check(r0.returncode == 2, f"no-args: expected rc=2, got {r0.returncode}")
    check("Usage:" in r0.stderr and not has_ansi(r0.stderr), "no-args: expected plain help on stderr")

    # Version flags
    for argv in [["--version"], ["-V"], ["version"], ["--color", "always", "--version"]]:
        r = run_pipe(argv)
        check(r.returncode == 0, f"{argv}: expected rc=0, got {r.returncode}")
        check("godel " in strip_ansi(r.stdout), f"{argv}: missing version banner")

    # Dedicated per-subcommand --help / -h / `help <cmd>` for EVERY subcommand
    subcommands = [
        "build", "run", "check", "prove", "test",
        "fmt", "doc", "record", "replay", "emit-lin",
        "synth", "sim", "formal",
    ]
    for sub in subcommands:
        for argv in [[sub, "--help"], [sub, "-h"], [sub, "--color", "always", "--help"], ["help", sub]]:
            r = run_pipe(argv)
            check(r.returncode == 0, f"{argv}: expected rc=0, got {r.returncode} stderr={r.stderr!r}")
            plain = strip_ansi(r.stdout)
            check(f"Usage: godel {sub}" in plain, f"{argv}: missing Usage line for {sub}")
            check("Examples:" in plain, f"{argv}: missing Examples for {sub}")
            if "always" in argv:
                check(has_ansi(r.stdout), f"{argv}: expected ANSI colors")
            else:
                check(not has_ansi(r.stdout), f"{argv}: unexpected ANSI on pipe")

    print("  [PASS] top-level & all 11 per-subcommand --help / version pages")


def test_tty_and_color_policy():
    rc, out = run_pty(["--help"])
    check(rc == 0 and has_ansi(out), "PTY auto should emit ANSI colors")

    rc, out = run_pty(["--help"], env={"NO_COLOR": "1"})
    check(rc == 0 and not has_ansi(out), "PTY with NO_COLOR=1 should disable ANSI colors")

    rc, out = run_pty(["--help"], env={"TERM": "dumb"})
    check(rc == 0 and not has_ansi(out), "PTY with TERM=dumb should disable ANSI colors")

    rc, out = run_pty(["--color", "never", "--help"])
    check(rc == 0 and not has_ansi(out), "PTY with --color never should disable ANSI colors")

    r_bad = run_pipe(["--color", "rainbow", "--help"])
    check(r_bad.returncode == 2, "invalid --color should exit 2")
    check("invalid value 'rainbow'" in r_bad.stderr, f"unexpected msg: {r_bad.stderr!r}")

    print("  [PASS] TTY auto-detection, NO_COLOR, TERM=dumb, --color auto|always|never")


def test_fuzzy_suggestions():
    cases = [
        (["chek", "foo.gdl"], "unknown subcommand 'chek'", "a similar subcommand exists: 'check'"),
        (["--color", "always", "bild"], "unknown subcommand 'bild'", "a similar subcommand exists: 'build'"),
        (["prov", "foo.gdl"], "unknown subcommand 'prov'", "a similar subcommand exists: 'prove'"),
        (["forml", "foo.gdl"], "unknown subcommand 'forml'", "a similar subcommand exists: 'formal'"),
        (["sim", "--cycls", "10", "foo.gdl"], "unknown option '--cycls'", "a similar option exists: '--cycles'"),
        (["formal", "--framse", "16", "foo.gdl"], "unknown option '--framse'", "a similar option exists: '--frames'"),
        (["emti-lin", "foo.gdl"], "unknown subcommand 'emti-lin'", "a similar subcommand exists: 'emit-lin'"),
        (["check", "--proev", "foo.gdl"], "unknown option '--proev'", "a similar option exists: '--prove'"),
        (["build", "--verify-t", "foo.gdl"], "unknown option '--verify-t'", "a similar option exists: '--verify-ct'"),
        (["fmt", "--chek", "foo.gdl"], "unknown option '--chek'", "a similar option exists: '--check'"),
        (["--colro", "always"], "unknown option '--colro'", "a similar option exists: '--color'"),
        # Trailing unknown flags AFTER filename on every subcommand (including `run`)
        (["run", "demos/float_demo/float_showcase.gdl", "--bla"], "unknown option '--bla' for 'godel run'", "pass '-- --bla'"),
        (["check", "demos/float_demo/float_showcase.gdl", "--bla"], "unknown option '--bla' for 'godel check'", "godel check --help"),
        (["build", "demos/float_demo/float_showcase.gdl", "--bla"], "unknown option '--bla' for 'godel build'", "godel build --help"),
        (["prove", "tests/prover_e2e/fast_sum.gdl", "--bla"], "unknown option '--bla' for 'godel prove'", "godel prove --help"),
        # Unicode em-dash / en-dash after filename (`—bla`, `–bla`)
        (["check", "demos/float_demo/float_showcase.gdl", "—bla"], "unexpected argument '—bla'", "use ASCII hyphens: '--bla'"),
        (["run", "demos/float_demo/float_showcase.gdl", "—bla"], "unexpected argument '—bla'", "use ASCII hyphens: '--bla'"),
        (["build", "demos/float_demo/float_showcase.gdl", "–bla"], "unexpected argument '–bla'", "use ASCII hyphens: '--bla'"),
        # Cross-subcommand invalid options, missing option values, invalid integers, extra positionals
        (["check", "demos/float_demo/float_showcase.gdl", "--html"], "unknown option '--html' for 'godel check'", "godel check --help"),
        (["build", "demos/float_demo/float_showcase.gdl", "-o"], "option '-o' requires a value", "godel build --help"),
        (["fuzz", "demos/float_demo/float_showcase.gdl", "--runs", "abc"], "invalid integer value 'abc' for '--runs'", "non-negative integer"),
        (["build", "a.gdl", "b.gdl"], "unexpected argument 'b.gdl' for 'godel build'", "godel build --help"),
        (["run", "a.gdl", "extra_arg"], "unexpected argument 'extra_arg' for 'godel run'", "use '--' before arguments"),
    ]
    for argv, want_err, want_help in cases:
        r = run_pipe(argv)
        check(r.returncode == 2, f"{argv}: expected rc=2, got {r.returncode}")
        plain = strip_ansi(r.stderr)
        check(want_err in plain, f"{argv}: expected {want_err!r} in {plain!r}")
        check(want_help in plain, f"{argv}: expected {want_help!r} in {plain!r}")
        if "--color" in argv and "always" in argv:
            check(has_ansi(r.stderr), f"{argv}: expected ANSI colors on stderr")

    print("  [PASS] fuzzy Levenshtein suggestions for subcommands & flags")


def test_diagnostics_and_badges():
    with tempfile.TemporaryDirectory(prefix="godel-cli-ux-") as td:
        move_gl = os.path.join(td, "move.gl")
        open(move_gl, "w").write(
            "module bad_move\n"
            "fn foo(own v: Vec<u32>) -> usize {\n"
            "  let a = v\n"
            "  let b = v\n"
            "  a.len + b.len\n"
            "}\n"
        )
        r = run_pipe(["check", "--no-cache", "--color", "always", move_gl])
        check(r.returncode == 1, "move.gl should fail check")
        check(has_ansi(r.stderr), "move.gl --color always should emit ANSI")
        plain = strip_ansi(r.stderr)
        check("error: `v` is moved here after it was already moved" in plain, plain)
        check(f"--> {move_gl}:4:3" in plain, plain)
        check("3 |   let a = v" in plain, plain)
        check("--- note: `v` is first moved here" in plain, plain)
        check("4 |   let b = v" in plain, plain)
        check("^^^" in plain, plain)
        check("= help:" in plain, plain)

        # Plain pipe mode: zero ANSI, still has snippet and location
        r_plain = run_pipe(["check", "--no-cache", move_gl])
        check(r_plain.returncode == 1 and not has_ansi(r_plain.stderr), "pipe mode must have zero ANSI")
        check(f"--> {move_gl}:4:3" in r_plain.stderr, r_plain.stderr)

        # JSON output on check failure
        r_chk_jerr = run_pipe(["check", "--no-cache", "--json", move_gl])
        check(r_chk_jerr.returncode == 1 and r_chk_jerr.stderr == "", r_chk_jerr.stderr)
        jerr = json.loads(r_chk_jerr.stdout)
        check(jerr["ok"] is False and len(jerr["errors"]) >= 1, jerr)

        # Type / Ord f64 error with exact span and std.float FiniteF64 help
        r_f64 = run_pipe(["check", "--no-cache", "--color", "always", "tests/lawful_v1/reject/rej_f64_ord.gl"])
        check(r_f64.returncode == 1 and has_ansi(r_f64.stderr), "rej_f64_ord should fail with color")
        p_f64 = strip_ansi(r_f64.stderr)
        check("--> tests/lawful_v1/reject/rej_f64_ord.gl:7:29" in p_f64, p_f64)
        check("FiniteF64" in p_f64 and "std.float" in p_f64, p_f64)

        # 5-error cap + --all flag
        r_cap = run_pipe(["check", "--no-cache", "examples/fifo_order.gl"])
        check(r_cap.returncode == 1, "fifo_order should fail check")
        check("pass --all to show all" in r_cap.stderr, r_cap.stderr)
        r_all = run_pipe(["check", "--no-cache", "--all", "examples/fifo_order.gl"])
        check(r_all.returncode == 1 and "pass --all to show all" not in r_all.stderr, r_all.stderr)

        # Prover refutation goes to stderr with clean counterexample + failing + [fail]
        r_ov = run_pipe(["prove", "--no-cache", "--color", "always", "tests/prover_e2e/bug_overflow.gl"])
        check(r_ov.returncode == 1 and r_ov.stdout == "" and has_ansi(r_ov.stderr), f"stdout={r_ov.stdout!r} stderr={r_ov.stderr!r}")
        p_ov = strip_ansi(r_ov.stderr)
        check("error[prove]: obligation `range.add` refuted" in p_ov, p_ov)
        check("--> tests/prover_e2e/bug_overflow.gl:" in p_ov, p_ov)
        check("^^^^^" in p_ov, p_ov)
        check("= counterexample: a = 1, b = 255" in p_ov, p_ov)
        check("= failing:" in p_ov, p_ov)
        check("[fail] tests/prover_e2e/bug_overflow.gl" in p_ov, p_ov)
        check("\x1b[1;31m[fail]\x1b[0m" in r_ov.stderr, r_ov.stderr)

        r_post = run_pipe(["prove", "--no-cache", "--color", "always", "tests/prover_e2e/bug_postcond.gl"])
        check(r_post.returncode == 1 and has_ansi(r_post.stderr), r_post.stderr)
        p_post = strip_ansi(r_post.stderr)
        check("= counterexample: x = 1, hi = 0" in p_post, p_post)

        # Unix silence on check, lint, fmt --check, build (both TTY color & pipe)
        for cmd_args in [
            ["check", "--no-cache", "--color", "always", "tests/prover_e2e/fast_sum.gl"],
            ["check", "--no-cache", "tests/prover_e2e/fast_sum.gl"],
            ["lint", "--color", "always", "tests/prover_e2e/fast_sum.gl"],
            ["fmt", "--check", "--color", "always", "tests/prover_e2e/fast_sum.gl"],
        ]:
            res = run_pipe(cmd_args)
            check(res.returncode == 0 and res.stdout == "" and res.stderr == "", f"{cmd_args}: expected silent ok, got stdout={res.stdout!r} stderr={res.stderr!r}")

        # -v prints green bold [ok] on check, lint, fmt --check, build
        r_chk_v = run_pipe(["check", "--no-cache", "-v", "--color", "always", "tests/prover_e2e/fast_sum.gl"])
        check(r_chk_v.returncode == 0 and "\x1b[1;32m[ok]\x1b[0m" in r_chk_v.stdout, r_chk_v.stdout)

        # --json on check, lint, fmt --check, prove, audit
        for cmd_args in [
            ["check", "--no-cache", "--json", "tests/prover_e2e/fast_sum.gl"],
            ["lint", "--json", "tests/prover_e2e/fast_sum.gl"],
            ["fmt", "--check", "--json", "tests/prover_e2e/fast_sum.gl"],
            ["prove", "--no-cache", "--json", "tests/prover_e2e/fast_sum.gl"],
            ["audit", "--json", "tests/prover_e2e/fast_sum.gl"],
        ]:
            res = run_pipe(cmd_args)
            check(res.returncode == 0 and not has_ansi(res.stdout), f"{cmd_args}: rc={res.returncode} out={res.stdout!r}")
            doc = json.loads(res.stdout)
            check(doc["ok"] is True, f"{cmd_args}: {doc}")

        # prove prints crisp green bold [ok] <file> <N> verified, zero VERIFIED+GKERNEL / PROVED+GKERNEL
        r_prv_c = run_pipe(["prove", "--no-cache", "--color", "always", "tests/prover_e2e/fast_sum.gl"])
        check(r_prv_c.returncode == 0 and "\x1b[1;32m[ok]\x1b[0m" in r_prv_c.stdout, r_prv_c.stdout)
        p_prv = strip_ansi(r_prv_c.stdout)
        check(p_prv.startswith("[ok] tests/prover_e2e/fast_sum.gl  7 verified"), p_prv)
        check("GKERNEL" not in p_prv and "gkernel" not in p_prv, p_prv)
        check(len(p_prv.strip().splitlines()) == 1, f"expected 1-line prove output, got: {p_prv!r}")

        # prove -v shows per-function breakdown, prove -q is silent
        r_prv_v = run_pipe(["prove", "--no-cache", "-v", "tests/prover_e2e/fast_sum.gl"])
        check(r_prv_v.returncode == 0 and "sum_formula" in r_prv_v.stdout and "fast_sum" in r_prv_v.stdout, r_prv_v.stdout)
        r_prv_q = run_pipe(["prove", "--no-cache", "-q", "tests/prover_e2e/fast_sum.gl"])
        check(r_prv_q.returncode == 0 and r_prv_q.stdout == "", r_prv_q.stdout)

        # godel build emits per-module [ok] <path> <N> function(s) (<ms> ms) by default;
        # -q is silent, godelc (via argv[0]) is Unix-silent by default, and -v includes out_bin.
        out_bin = os.path.join(td, "hello_bin")
        hello_gl = os.path.join(td, "hello.gl")
        open(hello_gl, "w").write("module hello\nimport std.io\nfn main() ! IO {\n  print_str(\"hi\\n\")\n}\n")
        r_bld_c = run_pipe(["build", "--no-cache", "--color", "always", hello_gl, "-o", out_bin])
        p_bld = strip_ansi(r_bld_c.stdout)
        check(
            r_bld_c.returncode == 0
            and "\x1b[1;32m[ok]\x1b[0m" in r_bld_c.stdout
            and "hello.gl" in p_bld
            and "function" in p_bld
            and "ms)" in p_bld
            and r_bld_c.stderr == "",
            f"godel build should emit per-module [ok] with fn count & ms, got stdout={r_bld_c.stdout!r} stderr={r_bld_c.stderr!r}",
        )

        r_bld_q = run_pipe(["build", "--no-cache", "-q", hello_gl, "-o", out_bin])
        check(
            r_bld_q.returncode == 0 and r_bld_q.stdout == "" and r_bld_q.stderr == "",
            f"godel build -q should be silent, got stdout={r_bld_q.stdout!r} stderr={r_bld_q.stderr!r}",
        )

        godelc_link = os.path.join(td, "godelc")
        os.symlink(os.path.abspath(GODEL), godelc_link)
        r_godelc = subprocess.run(
            [godelc_link, "build", "--no-cache", hello_gl, "-o", out_bin],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        check(
            r_godelc.returncode == 0 and r_godelc.stdout == "" and r_godelc.stderr == "",
            f"godelc build should be Unix-silent by default, got stdout={r_godelc.stdout!r} stderr={r_godelc.stderr!r}",
        )

        r_bld_v = run_pipe(["build", "--no-cache", "-v", "--color", "always", hello_gl, "-o", out_bin])
        check(r_bld_v.returncode == 0 and "\x1b[1;32m[ok]\x1b[0m" in r_bld_v.stdout and out_bin in strip_ansi(r_bld_v.stdout), r_bld_v.stdout)

    print("  [PASS] rustc-style diagnostics, 5-error cap, Unix silence, green [ok] badges, and --json")


def main():
    print(f"=== Godel CLI UX Smoke Suite ({GODEL}) ===")
    test_help_and_version()
    test_tty_and_color_policy()
    test_fuzzy_suggestions()
    test_diagnostics_and_badges()
    print("=== ALL CLI UX SMOKE TESTS PASSED ===")


if __name__ == "__main__":
    main()
