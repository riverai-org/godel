#!/usr/bin/env python3
"""Verification & parity test suite for C2 Great Subtraction."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_c2_subtraction.gl"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

OWNED_FILES = [
    "godelc/lin/scalar/range_fp_loop_opt.gl",
    "godelc/lin/mem/mut_inline_fmt.gl",
    "godelc/lin/scalar/intfmt_rev_tbl.gl",
    "godelc/lin/scalar/ivsr_fastmod.gl",
    "godelc/lin/scalar/popcnt_exp_varint.gl",
]


def run_cmd(cmd: list[str], timeout: float = 300.0) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    print(f"[C2] Compiler: {GODEL}")
    all_files = OWNED_FILES + [str(TEST_GL)]
    for path in all_files:
        txt = (ROOT / path if not os.path.isabs(path) else pathlib.Path(path)).read_text()
        if "! Div" in txt:
            print(f"FAIL: `! Div` found in {path}", file=sys.stderr)
            return 1
    print("  PASS 0 `! Div` across all 6 owned compiler files + test")

    for step, cmd in [
        ("fmt --check", [GODEL, "fmt", "--check"] + all_files),
        ("lint --strict", [GODEL, "lint", "--strict"] + all_files),
        (
            "prove --no-cache --strict-slow",
            [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500"] + all_files,
        ),
    ]:
        rc, out, err = run_cmd(cmd)
        if rc != 0:
            print(f"FAIL {step}:\n{out}\n{err}", file=sys.stderr)
            return 1
        print(f"  PASS {step}")

    with tempfile.TemporaryDirectory(prefix="c2_sub_") as td:
        td_p = pathlib.Path(td)
        rc, out_lin, err = run_cmd([GODEL, "run", "--backend", "interp", str(TEST_GL)])
        if rc != 0:
            print(f"FAIL linrun:\n{out_lin}\n{err}", file=sys.stderr)
            return 1
        ref = out_lin.strip()
        if not ref.startswith("C2_SUBTRACTION_OK hash="):
            print(f"FAIL unexpected output: {ref!r}", file=sys.stderr)
            return 1

        for name, flags in [
            ("a64_chk", ["build", "--no-cache"]),
            ("a64_unchk", ["build", "--no-cache", "--unchecked"]),
        ]:
            bin_p = td_p / f"c2_{name}"
            rc, out, err = run_cmd([GODEL] + flags + [str(TEST_GL), "-o", str(bin_p)])
            if rc != 0:
                print(f"FAIL build {name}:\n{out}\n{err}", file=sys.stderr)
                return 1
            rc, out, err = run_cmd([str(bin_p)])
            if rc != 0:
                print(f"FAIL run {name}:\n{out}\n{err}", file=sys.stderr)
                return 1
            if out.strip() != ref:
                print(f"FAIL parity {name}: {out.strip()!r} != {ref!r}", file=sys.stderr)
                return 1
        print(f"  PASS bit-exact parity (linrun == checked == unchecked): {ref}")

    print("[C2] ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
