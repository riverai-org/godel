#!/usr/bin/env python3
"""Verification & assembly audit runner for Iteration 18 (`ITER_18_SLP_VEC`)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_iter18.gl"
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run_cmd(cmd: list[str], timeout: float = 180.0) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
    )
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    print(f"[ITER18_SLP] Compiler: {GODEL}")
    for step, cmd in [
        ("fmt --check", [GODEL, "fmt", "--check", str(TEST_GL)]),
        ("lint --strict", [GODEL, "lint", "--strict", str(TEST_GL)]),
        (
            "prove --no-cache --strict-slow",
            [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(TEST_GL)],
        ),
    ]:
        rc, out, err = run_cmd(cmd)
        if rc != 0:
            print(f"FAIL {step}:\n{out}\n{err}", file=sys.stderr)
            return 1
        print(f"  PASS {step}")

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        outs: dict[str, str] = {}

        rc, out, err = run_cmd([GODEL, "run", "--backend", "interp", str(TEST_GL)])
        if rc != 0:
            print(f"FAIL linrun:\n{out}\n{err}", file=sys.stderr)
            return 1
        outs["linrun"] = out.strip()

        chk_bin = td_p / "iter18_a64_chk"
        for eng, flags, runner in [
            ("a64_chk", ["build", "--no-cache"], None),
            ("a64_unchk", ["build", "--no-cache", "--unchecked"], None),
            ("x86_64", ["build", "--no-cache", "--target", "x86_64-linux"], ["qemu-x86_64"]),
            ("wasm32", ["build", "--no-cache", "--target", "wasm32-wasi"], ["node", "--no-warnings", str(WASM_RUNNER)]),
        ]:
            bin_p = td_p / f"iter18_{eng}"
            rc, out, err = run_cmd([GODEL] + flags + [str(TEST_GL), "-o", str(bin_p)])
            if rc != 0:
                print(f"FAIL build {eng}:\n{out}\n{err}", file=sys.stderr)
                return 1
            exec_cmd = (runner or []) + [str(bin_p)]
            rc, out, err = run_cmd(exec_cmd)
            if rc != 0:
                print(f"FAIL run {eng}:\n{out}\n{err}", file=sys.stderr)
                return 1
            outs[eng] = out.strip()

        ref = outs["linrun"]
        if not ref.startswith("ITER18_SLP_OK hash="):
            print(f"FAIL unexpected output: {ref}", file=sys.stderr)
            return 1
        for eng, val in outs.items():
            if val != ref:
                print(f"FAIL mismatch {eng}: {val!r} != {ref!r}", file=sys.stderr)
                return 1
        print(f"  PASS 5-engine bit-exact parity ({ref})")

        # Live AArch64 NEON instruction audit via objdump -d
        rc, dis, err = run_cmd(["objdump", "-d", str(chk_bin)])
        if rc != 0:
            print(f"FAIL objdump:\n{err}", file=sys.stderr)
            return 1
        for pat in [".2d", ".4s", "fmla\t"]:
            if pat not in dis:
                print(f"FAIL audit: expected NEON pattern {pat!r} in built AArch64 binary", file=sys.stderr)
                return 1
        n_2d = dis.count(".2d")
        n_4s = dis.count(".4s")
        n_fmla = dis.count("fmla\t")
        print(f"  PASS AArch64 NEON audit (.2d={n_2d}, .4s={n_4s}, fmla={n_fmla})")

    print("[ITER18_SLP] ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
