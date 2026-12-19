#!/usr/bin/env python3
"""Area 1: Clean-Room Standalone `$PATH`, Isolated `HOME`, & Subdirectory Discovery.

Verifies Godel's newcomer cold-start experience in a fresh `$TMPDIR` with a
standalone copied `godel` binary on `$PATH` and isolated `HOME`:
  - `godel --version` & `godel --help` latency (< 50 ms)
  - `init` -> `fmt` -> `lint` -> `check` -> `test` -> `prove` -> `build` -> `run -- args`
  - Subdirectory workspace discovery (`pkg/src/`)
  - Forward DX_1 checks (preformatted `init`, zero-`--root` standalone sysroot)
  - Forward DX_5 checks (`std.seq` idiomatic pipeline + prelude `println`)
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Callable, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import (  # noqa: E402
    CaseResult,
    SuiteConfig,
    make_cleanroom_env,
    run_case,
    run_pipe,
)

SUITE = "cleanroom_path"

ECHO_MAIN_GL = """module demo_pkg
import std.io
import std.seq

fn dot_pair(xs: Slice<u64>, ys: Slice<u64>) -> u64 =
  xs.zip(ys).map((a, b) => a *% b).sum()

fn clamp_u32(x: u32, lo: u32, hi: u32) -> u32
  requires lo <= hi
  ensures lo <= result and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

test "clamp_u32 keeps bounds" {
  assert(clamp_u32(9, 0, 5) == 5)
  assert(clamp_u32(2, 0, 5) == 2)
}

fn main() ! IO {
  let n = arg_count()
  for i in 0..n {
    if i > 0 { print_str(" ") }
    print_str(arg(i))
  }
  print_nl()
}
"""


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def collect_tasks(cfg: SuiteConfig) -> List[Callable[[], CaseResult]]:
    def t_version_and_help_latency() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-cr-fast-") as td:
            _, _, work, env = make_cleanroom_env(cfg.godel_bin, Path(td))
            # Warm one call to avoid cold page-fault jitter from freshly copied binary
            run_pipe(["godel", "--version"], cwd=work, env=env)

            rc_v, out_v, err_v, ms_v = run_pipe(["godel", "--version"], cwd=work, env=env)
            _assert(rc_v == 0, f"--version rc={rc_v} err={err_v!r}")
            _assert(b"godel " in out_v, f"--version missing banner: {out_v!r}")
            _assert(err_v == b"", f"--version stderr not empty: {err_v!r}")
            _assert(ms_v < 50.0, f"--version too slow: {ms_v:.1f} ms >= 50 ms")

            rc_h, out_h, err_h, ms_h = run_pipe(["godel", "--help"], cwd=work, env=env)
            _assert(rc_h == 0, f"--help rc={rc_h} err={err_h!r}")
            _assert(b"Usage: godel" in out_h, f"--help missing Usage: {out_h[:120]!r}")
            _assert(err_h == b"", f"--help stderr not empty: {err_h!r}")
            _assert(ms_h < 50.0, f"--help too slow: {ms_h:.1f} ms >= 50 ms")
            return f"version={ms_v:.1f}ms help={ms_h:.1f}ms"

    def t_init_and_full_lifecycle_with_root() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-cr-life-") as td:
            _, _, work, env = make_cleanroom_env(cfg.godel_bin, Path(td))
            rc, out, err, _ = run_pipe(["godel", "init", "demo_pkg"], cwd=work, env=env)
            _assert(rc == 0, f"init failed: rc={rc} out={out!r} err={err!r}")
            pkg = work / "demo_pkg"
            _assert((pkg / "build.gl").is_file(), "init did not create build.gl")
            _assert(not (pkg / "Godel.toml").exists(), "init must not create legacy Godel.toml")
            _assert((pkg / "src" / "main.gl").is_file(), "init did not create src/main.gl")

            # Replace main.gl with an idiomatic std.seq + contract + test + argv program
            (pkg / "src" / "main.gl").write_text(ECHO_MAIN_GL, encoding="utf-8")

            root_s = str(cfg.repo_root)
            steps = [
                (["godel", "fmt", "-w"], "fmt -w"),
                (["godel", "fmt", "--check"], "fmt --check"),
                (["godel", "lint", "--strict"], "lint --strict"),
                (["godel", "check", "--root", root_s], "check"),
                (["godel", "test", "--root", root_s], "test"),
                (["godel", "prove", "--no-cache", "--root", root_s], "prove"),
                (["godel", "build", "--root", root_s], "build"),
            ]
            for argv, label in steps:
                rc, out, err, _ = run_pipe(argv, cwd=pkg, env=env)
                _assert(rc == 0, f"{label} failed: rc={rc} out={out!r} err={err!r}")

            built_bin = pkg / "target" / "debug" / "demo_pkg"
            _assert(built_bin.is_file(), f"expected built binary at {built_bin}")
            rc_exec, out_exec, err_exec, _ = run_pipe([str(built_bin), "alpha", "beta", "--flag"], cwd=pkg, env=env)
            _assert(rc_exec == 0 and out_exec == b"alpha beta --flag\n" and err_exec == b"",
                    f"built binary failed: rc={rc_exec} out={out_exec!r} err={err_exec!r}")

            rc_run, out_run, err_run, _ = run_pipe(
                ["godel", "run", "--root", root_s, "src/main.gl", "--", "alpha", "beta", "--flag"],
                cwd=pkg,
                env=env,
            )
            _assert(rc_run == 0 and out_run == b"alpha beta --flag\n" and err_run == b"",
                    f"godel run -- args failed: rc={rc_run} out={out_run!r} err={err_run!r}")
            return "init->fmt->lint->check->test->prove->build->run ok"

    def t_subdir_discovery_with_root() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-cr-sub-") as td:
            _, _, work, env = make_cleanroom_env(cfg.godel_bin, Path(td))
            rc, _, err, _ = run_pipe(["godel", "init", "sub_pkg"], cwd=work, env=env)
            _assert(rc == 0, f"init failed: {err!r}")
            pkg = work / "sub_pkg"
            subdir = pkg / "src"
            run_pipe(["godel", "fmt", "-w"], cwd=pkg, env=env)

            root_s = str(cfg.repo_root)
            for argv in [
                ["godel", "fmt", "--check"],
                ["godel", "lint"],
                ["godel", "check", "--root", root_s],
                ["godel", "test", "--root", root_s],
                ["godel", "prove", "--no-cache", "--root", root_s],
                ["godel", "build", "--root", root_s],
            ]:
                rc, out, err, _ = run_pipe(argv, cwd=subdir, env=env)
                _assert(rc == 0, f"subdir {argv} failed: rc={rc} out={out!r} err={err!r}")
            _assert((pkg / "target" / "debug" / "sub_pkg").is_file(),
                    "subdir build did not write package target/debug/sub_pkg")
            return "pkg/src/ discovery ok"

    def t_dx1_init_preformatted() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-dx1-fmt-") as td:
            _, _, work, env = make_cleanroom_env(cfg.godel_bin, Path(td))
            rc, _, err, _ = run_pipe(["godel", "init", "fresh_pkg"], cwd=work, env=env)
            _assert(rc == 0, f"init failed: {err!r}")
            pkg = work / "fresh_pkg"
            rc_f, out_f, err_f, _ = run_pipe(["godel", "fmt", "--check"], cwd=pkg, env=env)
            _assert(
                rc_f == 0,
                f"DX_1: freshly scaffolded `godel init` must already pass `godel fmt --check` "
                f"(got rc={rc_f}, err={err_f.decode('utf-8', 'replace').strip()!r})",
            )
            return "init output already canonical"

    def t_dx1_standalone_zero_root_lifecycle() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-dx1-noroot-") as td:
            _, _, work, env = make_cleanroom_env(cfg.godel_bin, Path(td))
            rc, _, err, _ = run_pipe(["godel", "init", "solo_pkg"], cwd=work, env=env)
            _assert(rc == 0, f"init failed: {err!r}")
            pkg = work / "solo_pkg"
            (pkg / "src" / "main.gl").write_text(ECHO_MAIN_GL, encoding="utf-8")
            run_pipe(["godel", "fmt", "-w"], cwd=pkg, env=env)

            for argv in [
                ["godel", "check"],
                ["godel", "test"],
                ["godel", "prove", "--no-cache"],
                ["godel", "build"],
                ["godel", "run", "--", "hello", "world"],
            ]:
                rc, out, err, _ = run_pipe(argv, cwd=pkg, env=env)
                _assert(
                    rc == 0,
                    f"DX_1 standalone (no --root) `{ ' '.join(argv) }` failed: "
                    f"rc={rc} err={err.decode('utf-8', 'replace').strip()!r}",
                )
                if argv[1] == "run":
                    _assert(out == b"hello world\n", f"expected 'hello world\\n', got {out!r}")
            return "standalone zero-root lifecycle ok"

    def t_dx1_standalone_subdir_zero_root() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-dx1-sub-") as td:
            _, _, work, env = make_cleanroom_env(cfg.godel_bin, Path(td))
            rc, _, err, _ = run_pipe(["godel", "init", "nested_pkg"], cwd=work, env=env)
            _assert(rc == 0, f"init failed: {err!r}")
            subdir = work / "nested_pkg" / "src"
            for argv in [["godel", "check"], ["godel", "build"]]:
                rc, _, err, _ = run_pipe(argv, cwd=subdir, env=env)
                _assert(
                    rc == 0,
                    f"DX_1 standalone subdir `{ ' '.join(argv) }` failed: "
                    f"rc={rc} err={err.decode('utf-8', 'replace').strip()!r}",
                )
            return "standalone subdir discovery ok"

    def t_dx5_stdlib_ergo_gate() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-dx5-gate-") as td:
            src = Path(td) / "seq_ergo.gl"
            src.write_text(
                "module seq_ergo\n"
                "import std.seq\n"
                "import std.format\n\n"
                "fn sum_squares(n: usize) -> usize =\n"
                "  (0..n).map(i => i *% i).sum()\n\n"
                "fn main() ! IO {\n"
                "  println(f\"{sum_squares(5)}\")\n"
                "}\n",
                encoding="utf-8",
            )
            rc, out, err, _ = run_pipe(
                [str(cfg.godel_bin), "run", str(src)],
                cwd=cfg.repo_root,
            )
            _assert(rc == 0 and out == b"30\n" and err == b"",
                    f"std.seq + println(f...) failed: rc={rc} out={out!r} err={err!r}")
            return "std.seq + f-string println ok"

    def t_dx5_prelude_println_plain_str() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-dx5-println-") as td:
            src = Path(td) / "hello_prelude.gl"
            src.write_text(
                "module hello_prelude\n\n"
                "fn main() ! IO {\n"
                "  println(\"hello\")\n"
                "}\n",
                encoding="utf-8",
            )
            rc, out, err, _ = run_pipe(
                [str(cfg.godel_bin), "run", str(src)],
                cwd=cfg.repo_root,
            )
            _assert(
                rc == 0 and out == b"hello\n",
                f"DX_5: `println(\"hello\")` should work in prelude without `import std.format`: "
                f"rc={rc} err={err.decode('utf-8', 'replace').strip()[:160]!r}",
            )
            return "prelude println(\"hello\") ok"

    specs = [
        ("version_and_help_under_50ms", "DX_1", True, t_version_and_help_latency),
        ("init_to_run_lifecycle_with_root", "DX_1", True, t_init_and_full_lifecycle_with_root),
        ("subdir_discovery_with_root", "DX_1", True, t_subdir_discovery_with_root),
        ("dx1_init_is_preformatted", "DX_1", False, t_dx1_init_preformatted),
        ("dx1_standalone_zero_root_lifecycle", "DX_1", False, t_dx1_standalone_zero_root_lifecycle),
        ("dx1_standalone_subdir_zero_root", "DX_1", False, t_dx1_standalone_subdir_zero_root),
        ("dx5_seq_and_format_ergo", "DX_5", True, t_dx5_stdlib_ergo_gate),
        ("dx5_prelude_println_no_import", "DX_5", False, t_dx5_prelude_println_plain_str),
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
