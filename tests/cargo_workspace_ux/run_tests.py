#!/usr/bin/env python3
"""End-to-end test suite for Cargo-aligned Workspaces & Packages (Godel.toml),
bare zero-arg `godel build|check|prove|test|lint|fmt`, `-p`/`--package`,
`--workspace`, fast dep-list check/test caches, and real-TTY Cargo progress bar
with sticky warnings.

Usage: python3 tests/cargo_workspace_ux/run_tests.py [./bin/godel]
"""

import json
import os
import pty
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "bin", "godel"))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def check(cond, msg):
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run_pipe(args, cwd=ROOT, env=None):
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e["GODEL_ROOT"] = ROOT
    if env:
        e.update(env)
    return subprocess.run(
        [GODEL] + args,
        cwd=cwd,
        env=e,
        capture_output=True,
        text=True,
    )


def run_pty(args, cwd=ROOT, env=None):
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e["TERM"] = "xterm-256color"
    e["GODEL_ROOT"] = ROOT
    if env:
        e.update(env)
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen(
            [GODEL] + args,
            cwd=cwd,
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


def test_repo_workspace_manifests():
    # Verify all 4 repo manifests exist
    for rel in ["Godel.toml", "std/Godel.toml", "gkernel/Godel.toml", "godelc/Godel.toml"]:
        check(os.path.isfile(os.path.join(ROOT, rel)), f"missing {rel}")

    # `godel check -p std -p gkernel` at repo root
    r = run_pipe(["check", "-p", "std", "-p", "gkernel"])
    check(r.returncode == 0, f"check -p std -p gkernel failed: out={r.stdout!r} err={r.stderr!r}")
    check("\r" not in r.stdout and "\x1b[2K" not in r.stdout, f"pipe output must not contain TTY escapes: {r.stdout!r}")
    check("std" in r.stdout and "gkernel" in r.stdout and "Finished" in r.stdout, f"unexpected output: {r.stdout!r}")

    # Warm `godel check -p gkernel` hits fast dep-list cache
    t0 = time.monotonic()
    r_warm = run_pipe(["check", "-p", "gkernel"])
    dt_ms = (time.monotonic() - t0) * 1000.0
    check(r_warm.returncode == 0, f"warm check -p gkernel failed: {r_warm.stderr!r}")
    check("cached" in r_warm.stdout, f"expected cached hit in warm check -p gkernel, got: {r_warm.stdout!r}")

    # Running bare `godel check` inside gkernel/ checks only gkernel
    r_sub = run_pipe(["check"], cwd=os.path.join(ROOT, "gkernel"))
    check(r_sub.returncode == 0, f"bare check in gkernel/ failed: out={r_sub.stdout!r} err={r_sub.stderr!r}")
    check("gkernel" in r_sub.stdout and "1 package" in r_sub.stdout, f"expected 1 package (gkernel), got: {r_sub.stdout!r}")

    # Unknown package spec gives Cargo-style error listing available members
    r_bad = run_pipe(["check", "-p", "nonexistent"])
    check(r_bad.returncode == 2, f"expected rc=2 for unknown -p, got {r_bad.returncode}")
    check("nonexistent" in r_bad.stderr and "std" in r_bad.stderr and "gkernel" in r_bad.stderr and "godelc" in r_bad.stderr, r_bad.stderr)

    # `godel build -p gkernel` (library target) succeeds cleanly
    r_lib = run_pipe(["build", "-p", "gkernel"])
    check(r_lib.returncode == 0, f"build -p gkernel failed: out={r_lib.stdout!r} err={r_lib.stderr!r}")
    check("gkernel" in r_lib.stdout and "Finished" in r_lib.stdout, r_lib.stdout)

    # `godel prove -p gkernel` succeeds cleanly
    r_prv = run_pipe(["prove", "-p", "gkernel"])
    check(r_prv.returncode == 0, f"prove -p gkernel failed: out={r_prv.stdout!r} err={r_prv.stderr!r}")
    check("46 verified" in r_prv.stdout and "Finished proved" in r_prv.stdout, r_prv.stdout)

    # Bare `godel lint -p godelc` works with 0 positional args
    r_lint = run_pipe(["lint", "--strict", "-p", "godelc"])
    check(r_lint.returncode == 0, f"lint --strict -p godelc failed: out={r_lint.stdout!r} err={r_lint.stderr!r}")

    # Bare `godel fmt --check -p gkernel` works with 0 positional args
    r_fmt = run_pipe(["fmt", "--check", "-p", "gkernel"])
    check(r_fmt.returncode == 0, f"fmt --check -p gkernel failed: out={r_fmt.stdout!r} err={r_fmt.stderr!r}")

    print(f"  [PASS] repo workspace (Godel.toml: std, gkernel, godelc; warm check={dt_ms:.1f} ms)")


def create_synthetic_workspace(td, with_warning=False):
    with open(os.path.join(td, "Godel.toml"), "w") as f:
        f.write(
            "[workspace]\n"
            "members = [\n"
            "  \"corelib\",\n"
            "  \"app\",\n"
            "]\n"
        )
    os.makedirs(os.path.join(td, "corelib", "src"), exist_ok=True)
    with open(os.path.join(td, "corelib", "Godel.toml"), "w") as f:
        f.write(
            "[package]\n"
            "name = \"corelib\"\n"
            "version = \"0.2.0\"\n"
            "proved = true\n\n"
            "[lib]\n"
            "path = \"src/corelib.gl\"\n"
        )
    with open(os.path.join(td, "corelib", "src", "corelib.gl"), "w") as f:
        f.write(
            "module corelib\n\n"
            "fn add_bounded(a: u32, b: u32) -> u32\n"
            "  requires a <= 1000 and b <= 1000\n"
            "  ensures result == a + b\n"
            "{\n"
            "  a + b\n"
            "}\n\n"
            "test \"corelib_add\" {\n"
            "  assert(add_bounded(20, 22) == 42)\n"
            "}\n"
        )
    os.makedirs(os.path.join(td, "app", "src"), exist_ok=True)
    with open(os.path.join(td, "app", "Godel.toml"), "w") as f:
        f.write(
            "[package]\n"
            "name = \"app\"\n"
            "version = \"0.3.0\"\n\n"
            "[[bin]]\n"
            "name = \"myapp\"\n"
            "path = \"src/main.gl\"\n\n"
            "[dependencies]\n"
            "corelib = { path = \"../corelib\", proved = true }\n"
        )
    warn_expr = (
        "  let bits: u32 = 3\n"
        "  let odd: bool = bits & 1 == 1\n"
        "  if odd { print_str(\"WS_OK_42\\n\") }\n"
        if with_warning
        else "  print_str(\"WS_OK_42\\n\")\n"
    )
    with open(os.path.join(td, "app", "src", "main.gl"), "w") as f:
        f.write(
            "module app\n"
            "import std.io\n"
            "import corelib\n\n"
            "fn compute_answer() -> u32\n"
            "  ensures result == 42\n"
            "{\n"
            "  add_bounded(19, 23)\n"
            "}\n\n"
            "fn main() ! IO {\n"
            "  let v = compute_answer()\n"
            "  if v == 42 {\n"
            + warn_expr
            + "  }\n"
            "}\n\n"
            "test \"app_answer\" {\n"
            "  assert(compute_answer() == 42)\n"
            "}\n"
        )


def test_synthetic_workspace_commands():
    with tempfile.TemporaryDirectory(prefix="godel-ws-ux-") as td:
        create_synthetic_workspace(td, with_warning=False)

        # 1. Bare `godel build` at workspace root builds both corelib & app -> target/debug/myapp
        r_bld = run_pipe(["build", "--no-cache"], cwd=td)
        check(r_bld.returncode == 0, f"bare workspace build failed:\nout={r_bld.stdout}\nerr={r_bld.stderr}")
        check("\r" not in r_bld.stdout and "\x1b[2K" not in r_bld.stdout, f"pipe build had TTY escapes: {r_bld.stdout!r}")
        check("corelib" in r_bld.stdout and "Finished" in r_bld.stdout, r_bld.stdout)
        out_bin = os.path.join(td, "target", "debug", "myapp")
        check(os.path.isfile(out_bin), f"expected binary at {out_bin}")
        r_run = subprocess.run([out_bin], capture_output=True, text=True)
        check(r_run.returncode == 0 and r_run.stdout.strip() == "WS_OK_42", f"run failed: rc={r_run.returncode} out={r_run.stdout!r}")

        # 2. `--out-dir` writes binary to custom dir
        custom_dir = os.path.join(td, "dist")
        r_od = run_pipe(["build", "--no-cache", "-p", "app", "--out-dir", custom_dir], cwd=td)
        check(r_od.returncode == 0, f"build --out-dir failed: {r_od.stderr!r}")
        check(os.path.isfile(os.path.join(custom_dir, "myapp")), "missing dist/myapp")

        # 3. Inside member `app/`, bare `godel build` builds only `app`; `--workspace` builds both
        r_sub = run_pipe(["build", "--no-cache"], cwd=os.path.join(td, "app"))
        check(r_sub.returncode == 0 and "1 package" in r_sub.stdout, f"sub build: {r_sub.stdout!r} {r_sub.stderr!r}")
        r_all = run_pipe(["build", "--no-cache", "--workspace"], cwd=os.path.join(td, "app"))
        check(r_all.returncode == 0 and "2 packages" in r_all.stdout, f"sub --workspace build: {r_all.stdout!r} {r_all.stderr!r}")

        # 4. Bare `godel prove` proves the entire workspace (both corelib & app)
        r_prv = run_pipe(["prove", "--no-cache"], cwd=td)
        check(r_prv.returncode == 0, f"bare workspace prove failed:\nout={r_prv.stdout}\nerr={r_prv.stderr}")
        check("\r" not in r_prv.stdout and "\x1b[2K" not in r_prv.stdout, f"pipe prove had TTY escapes: {r_prv.stdout!r}")
        check("corelib/src/corelib.gl" in r_prv.stdout and "app/src/main.gl" in r_prv.stdout and "Finished proved" in r_prv.stdout, r_prv.stdout)

        # 5. Bare `godel test` runs tests across workspace, and second run hits .godel-cache/test/!
        r_t1 = run_pipe(["test"], cwd=td)
        check(r_t1.returncode == 0, f"bare workspace test 1 failed:\nout={r_t1.stdout}\nerr={r_t1.stderr}")
        r_t2 = run_pipe(["test"], cwd=td)
        check(r_t2.returncode == 0 and "(cached)" in r_t2.stdout, f"warm workspace test expected (cached): {r_t2.stdout!r}")

        # 6. Soundness check: 1-byte same-size edit invalidates check/test cache!
        lib_gl = os.path.join(td, "corelib", "src", "corelib.gl")
        orig_lib = open(lib_gl).read()
        mut_lib = orig_lib.replace("== 42", "== 43")
        check(len(orig_lib) == len(mut_lib), "mutation must be same byte length")
        open(lib_gl, "w").write(mut_lib)
        r_t3 = run_pipe(["test"], cwd=td)
        check(r_t3.returncode != 0, f"1-byte same-size edit MUST invalidate test cache! out={r_t3.stdout!r} err={r_t3.stderr!r}")
        open(lib_gl, "w").write(orig_lib)

        # 7. Bare `godel lint`, bare `godel fmt -w`, and bare `godel fmt --check` discover workspace files
        r_ln = run_pipe(["lint", "--strict"], cwd=td)
        check(r_ln.returncode == 0, f"bare workspace lint failed: {r_ln.stderr!r}")
        r_fw = run_pipe(["fmt", "-w"], cwd=td)
        check(r_fw.returncode == 0, f"bare workspace fmt -w failed: {r_fw.stderr!r}")
        r_fm = run_pipe(["fmt", "--check"], cwd=td)
        check(r_fm.returncode == 0, f"bare workspace fmt --check failed: {r_fm.stderr!r}")

        # 8. `godel pkg lock` / `godel pkg verify` work with capital `Godel.toml` + `Godel.lock`
        r_lk = run_pipe(["pkg", "lock"], cwd=os.path.join(td, "app"))
        check(r_lk.returncode == 0, f"pkg lock on Godel.toml failed: out={r_lk.stdout!r} err={r_lk.stderr!r}")
        check(os.path.isfile(os.path.join(td, "app", "Godel.lock")), "expected Godel.lock for Godel.toml")
        r_vf = run_pipe(["pkg", "verify"], cwd=os.path.join(td, "app"))
        check(r_vf.returncode == 0, f"pkg verify on Godel.lock failed: out={r_vf.stdout!r} err={r_vf.stderr!r}")

        # 9. `godelc` symlink remains Unix-silent by default
        godelc_link = os.path.join(td, "godelc")
        os.symlink(GODEL, godelc_link)
        r_gc = subprocess.run(
            [godelc_link, "build", "--no-cache"],
            cwd=td,
            env={**os.environ, "GODEL_ROOT": ROOT},
            capture_output=True,
            text=True,
        )
        check(r_gc.returncode == 0 and r_gc.stdout == "" and r_gc.stderr == "", f"godelc workspace build must be silent: out={r_gc.stdout!r} err={r_gc.stderr!r}")

    print("  [PASS] synthetic multi-package Cargo workspace (build/check/prove/test/lint/fmt/pkg/out-dir/cache soundness)")


def test_real_tty_progress_bar_and_sticky_warnings():
    with tempfile.TemporaryDirectory(prefix="godel-pty-bar-") as td:
        create_synthetic_workspace(td, with_warning=True)

        # 1. Real PTY `godel build --no-cache` with a sticky precedence warning!
        rc, raw = run_pty(["build", "--no-cache"], cwd=td)
        plain = strip_ansi(raw)
        check(rc == 0, f"PTY build failed rc={rc}:\n{plain}")
        # Verify transient progress bar rendered with `\r\x1b[2K` and `[===>  ]` / `[===]`
        check("\r\x1b[2K" in raw, f"expected transient \\r\\x1b[2K bar control in PTY output: {raw!r}")
        check("Building [" in plain, f"expected Cargo `Building [...]` bar in PTY output:\n{plain}")
        check(("=" in plain or ">" in plain), f"expected progress fill chars in PTY output:\n{plain}")
        # Verify warning appeared permanently ABOVE the final Finished line!
        w_idx = plain.find("warning[precedence]")
        f_idx = plain.find("Finished checked target(s)")
        check(w_idx >= 0, f"expected sticky warning[precedence] in PTY output:\n{plain}")
        check(f_idx > w_idx, f"sticky warning must appear BEFORE final Finished summary (w={w_idx}, f={f_idx}):\n{plain}")
        check("1 warning" in plain, f"expected warning count in Finished line:\n{plain}")
        # Verify binary was produced and works
        out_bin = os.path.join(td, "target", "debug", "myapp")
        check(os.path.isfile(out_bin), f"missing {out_bin}")

        # 2. Real PTY `godel prove --no-cache --slow-vc-ms 1` shows Proving bar + sticky slow warning if any
        rc_p, raw_p = run_pty(["prove", "--no-cache", "--slow-vc-ms", "1"], cwd=td)
        plain_p = strip_ansi(raw_p)
        check(rc_p == 0, f"PTY prove failed rc={rc_p}:\n{plain_p}")
        check("\r\x1b[2K" in raw_p, f"expected \\r\\x1b[2K in PTY prove output: {raw_p!r}")
        check("Proving [" in plain_p, f"expected Cargo `Proving [...]` bar in PTY prove output:\n{plain_p}")
        check("Finished proved target(s)" in plain_p, f"expected Finished proved summary:\n{plain_p}")
        if "warning[prove-slow]" in plain_p:
            check(
                plain_p.find("warning[prove-slow]") < plain_p.find("Finished proved target(s)"),
                f"sticky prove-slow warning must stay above Finished summary:\n{plain_p}",
            )

        # 3. PTY with NO_COLOR=1 disables ANSI & transient progress bar escapes
        rc_nc, raw_nc = run_pty(["check"], cwd=td, env={"NO_COLOR": "1"})
        check(rc_nc == 0, f"PTY NO_COLOR check failed rc={rc_nc}")
        check("\x1b[2K" not in raw_nc, f"NO_COLOR=1 must disable transient progress bar: {raw_nc!r}")

        # 4. PTY with -q is completely quiet (no bar, no Finished)
        rc_q, raw_q = run_pty(["check", "-q"], cwd=td)
        check(rc_q == 0 and raw_q == "", f"PTY check -q must be silent, got {raw_q!r}")

    print("  [PASS] real-TTY (pty.openpty) Cargo progress bar (`Building`/`Proving`) + sticky warnings + NO_COLOR/-q")


def main():
    print(f"=== Cargo Workspace & TTY Progress Bar Suite ({GODEL}) ===")
    test_repo_workspace_manifests()
    test_synthetic_workspace_commands()
    test_real_tty_progress_bar_and_sticky_warnings()
    print("=== ALL CARGO WORKSPACE & PROGRESS BAR TESTS PASSED ===")


if __name__ == "__main__":
    main()
