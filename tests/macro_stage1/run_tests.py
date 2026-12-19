#!/usr/bin/env python3
"""Stage-1 Macro Verification Suite (`tests/macro_stage1/run_tests.py`).

Verifies the unified regular AST `macro` system, Linux `cli_load_units_check_one_lean`
(`godel check`/`build`/`run`/`test`/`prove`), `godelc/elab/load/macro_expand.gl`, and
`deriving(WireCodec)` without deleted `code_arena`/`std.meta`/`std.gpu_jit` modules.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

OWNED_GL_FILES = [
    "godelc/elab/load/macro_expand.gl",
    "godelc/front/parse_derive_show.gl",
    "godelc/cli/scc_rmeta.gl",
]


def run_cmd(cmd: List[str], cwd: Path = ROOT, expect_ok: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    if expect_ok and proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        sys.exit(1)
    return proc


def step1_hygiene_fmt_lint_prove() -> None:
    print("=== [1/3] Hygiene, Format, Strict Lint, Stage Layout, & Formal Proofs ===")
    me_src = (ROOT / "godelc/elab/load/macro_expand.gl").read_text(encoding="utf-8")
    me_code = re.sub(r"/\*.*?\*/", "", me_src, flags=re.S)
    me_code = re.sub(r"//.*", "", me_code)
    assert "! Div" not in me_code and ", Div" not in me_code, "macro_expand.gl must have 0 ! Div"
    assert not re.search(r"\bsorry\b", me_code), "macro_expand.gl must have 0 sorry"
    assert not re.search(r"^\s*axiom\b", me_code, re.M), "macro_expand.gl must have 0 axioms"
    assert not (ROOT / "godelc/elab/code_arena.gl").exists(), "code_arena.gl must stay deleted"
    assert not (ROOT / "godelc/elab/code_arena_scope.gl").exists(), "code_arena_scope.gl must stay deleted"
    assert not (ROOT / "godelc/elab/code_arena_syn.gl").exists(), "code_arena_syn.gl must stay deleted"
    print("  PASS [hygiene] macro_expand.gl: 0 ! Div, 0 sorry, 0 axioms; code_arena* deleted")

    run_cmd([GODEL, "fmt", "--check", *OWNED_GL_FILES])
    print(f"  PASS [fmt    ] {len(OWNED_GL_FILES)} modules canonical")

    run_cmd([GODEL, "lint", "--strict", "--idiom", "--doc", *OWNED_GL_FILES])
    print(f"  PASS [lint   ] {len(OWNED_GL_FILES)} modules strict-idiom-doc clean")

    p_stage = run_cmd([sys.executable, "scripts/reorganize_godelc_stages.py", "--check"])
    print(f"  PASS [stages ] {p_stage.stdout.strip().splitlines()[0]}")

    p_prove = run_cmd(
        [GODEL, "prove", "--strict-slow", "--slow-obligation-ms", "500", *OWNED_GL_FILES]
    )
    for ln in p_prove.stdout.strip().splitlines():
        if ln.strip():
            print(f"  PASS [prove  ] {ln.strip()}")


def step2_unit_tests() -> None:
    print("=== [2/3] Colocated Unit Tests ===")
    p_test = run_cmd([GODEL, "test", *OWNED_GL_FILES])
    for ln in p_test.stdout.strip().splitlines():
        if ln.strip():
            print(f"  PASS [test   ] {ln.strip()}")


STANDALONE_CLI_GL = r'''//! Standalone CLI smoke test for check/build/run/test/prove with unified macros.
module cli_macro_smoke
import std.io.{IO, print_str}

macro add_two(v) = v + 2u64

macro gen_pair_consts(items) {
  for (nm, val) in items {
    pub fn ident_concat!(k_, nm)() -> u64
      ensures result == val
    = val
  }
}

gen_pair_consts!([(a, 10u64), (b, 20u64)])

struct Wrap<T> {
  inner: T
}

macro gen_wrap_get() {
  pub fn get(own self) -> T = self.inner
}

impl<T> Wrap<T> {
  gen_wrap_get!()
}

fn verified_calc(x: u64) -> u64
  requires x <= 1000u64
  ensures result == x + 32u64
{
  add_two!(x) + k_a() + k_b()
}

fn main() -> Unit ! {IO, Alloc} {
  let w = Wrap { inner: verified_calc(10u64) }
  assert_eq!/*comment*/(w.get(), 42u64)
  print_str("CLI_MACRO_SMOKE_OK\n")
}

test "standalone macro smoke" {
  let w = Wrap { inner: verified_calc(10u64) }
  assert_eq!(w.get(), 42u64)
}
'''


def step3_standalone_cli_modes() -> None:
    print("=== [3/3] Standalone CLI check / build / run / test / prove ===")
    with tempfile.TemporaryDirectory(prefix="godel_macro_s1_") as td:
        p = Path(td) / "cli_macro_smoke.gl"
        bin_p = Path(td) / "cli_macro_smoke"
        p.write_text(STANDALONE_CLI_GL, encoding="utf-8")

        run_cmd([GODEL, "check", str(p)])
        print("  PASS [check  ] standalone macro file passed godel check")

        run_cmd([GODEL, "build", str(p), "-o", str(bin_p)])
        p_bin = run_cmd([str(bin_p)])
        assert "CLI_MACRO_SMOKE_OK" in p_bin.stdout, f"unexpected output: {p_bin.stdout}"
        print("  PASS [build  ] standalone macro binary built & ran")

        p_run = run_cmd([GODEL, "run", str(p)])
        assert "CLI_MACRO_SMOKE_OK" in p_run.stdout, f"unexpected run output: {p_run.stdout}"
        print("  PASS [run    ] standalone macro file passed godel run")

        run_cmd([GODEL, "test", str(p)])
        print("  PASS [test   ] standalone macro file passed godel test")

        run_cmd([GODEL, "prove", "--strict-slow", "--slow-obligation-ms", "500", str(p)])
        print("  PASS [prove  ] standalone macro file passed godel prove")


def main() -> None:
    global GODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=GODEL)
    args = ap.parse_args()
    GODEL = args.godel
    step1_hygiene_fmt_lint_prove()
    step2_unit_tests()
    step3_standalone_cli_modes()
    print("\nALL MACRO_STAGE_1 UNIFIED MACRO TESTS PASSED!")


if __name__ == "__main__":
    main()
