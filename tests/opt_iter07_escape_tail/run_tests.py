#!/usr/bin/env python3
"""Verification, 5-engine differential, & assembly audit runner for Iteration 07."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_iter07.gl"
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run_cmd(cmd: list[str], timeout: float = 180.0) -> tuple[int, str, str]:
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
    print(f"[ITER_07] Compiler: {GODEL}")
    # 1. Hygiene & formal proof
    src_text = TEST_GL.read_text()
    if "! Div" in src_text:
        print("FAIL: `! Div` found in test_iter07.gl", file=sys.stderr)
        return 1
    print("  PASS 0 `! Div`")

    for step, cmd in [
        ("fmt --check", [GODEL, "fmt", "--check", str(TEST_GL)]),
        ("lint --strict", [GODEL, "lint", "--strict", str(TEST_GL)]),
        (
            "prove --no-cache --strict-slow",
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                str(TEST_GL),
            ],
        ),
    ]:
        rc, out, err = run_cmd(cmd)
        if rc != 0:
            print(f"FAIL {step}:\n{out}\n{err}", file=sys.stderr)
            return 1
        print(f"  PASS {step}")

    # 2. 5-engine bit-exact differential test
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        outs: dict[str, str] = {}

        rc, out, err = run_cmd([GODEL, "run", "--backend", "interp", str(TEST_GL)])
        if rc != 0:
            print(f"FAIL linrun:\n{out}\n{err}", file=sys.stderr)
            return 1
        outs["linrun"] = out.strip()

        for eng, flags, runner in [
            ("a64_chk", ["build", "--no-cache"], None),
            ("a64_unchk", ["build", "--no-cache", "--unchecked"], None),
            ("x86_64", ["build", "--no-cache", "--target", "x86_64-linux"], ["qemu-x86_64"]),
            ("wasm32", ["build", "--no-cache", "--target", "wasm32-wasi"], ["node", "--no-warnings", str(WASM_RUNNER)]),
        ]:
            bin_p = td_p / f"iter07_{eng}"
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
        if not ref.startswith("ITER07_TEST_OK hash="):
            print(f"FAIL unexpected output: {ref}", file=sys.stderr)
            return 1
        for eng, val in outs.items():
            if val != ref:
                print(f"FAIL mismatch {eng}: {val!r} != {ref!r}", file=sys.stderr)
                return 1
        print(f"  PASS 5-engine bit-exact parity ({ref})")

    # 3. Assembly audit via `godel asm`
    simd_checks = [
        ("write_html_escaped", ["cmeq", "shrn", "rbit"], []),
        ("write_json_str", ["cmeq", "cmhi", "shrn"], []),
        ("decode_percent_range", ["cmeq", "shrn"], []),
        ("escape_html_inline", ["cmeq", "shrn"], []),
        ("strip_ws_inline", ["cmeq", "shrn"], []),
        ("compact_in_place", ["ldrb", "strb"], ["cmeq", "shrn"]),
    ]
    for fn_name, must_have, must_not in simd_checks:
        rc, out, err = run_cmd([GODEL, "asm", str(TEST_GL), "--fn", fn_name])
        if rc != 0:
            print(f"FAIL asm {fn_name}:\n{out}\n{err}", file=sys.stderr)
            return 1
        for pat in must_have:
            if pat not in out:
                print(f"FAIL asm {fn_name}: missing expected {pat!r}\n{out}", file=sys.stderr)
                return 1
        for pat in must_not:
            if pat in out:
                print(f"FAIL asm {fn_name}: unexpected {pat!r}\n{out}", file=sys.stderr)
                return 1
        print(f"  PASS asm audit (escape NEON): {fn_name}")

    tail_checks = [
        ("item_check", 1),
        ("sum_tree_u64", 1),
        ("xor_tree", 1),
        ("or_tree", 1),
        ("and_tree", 1),
        ("mul_tree", 1),
        ("sub_tree_nonassoc", 2),
    ]
    for fn_name, expected_calls in tail_checks:
        rc, out, err = run_cmd([GODEL, "asm", str(TEST_GL), "--fn", fn_name])
        if rc != 0:
            print(f"FAIL asm {fn_name}:\n{out}\n{err}", file=sys.stderr)
            return 1
        call_cnt = out.count(f"bl      <{fn_name}>")
        if call_cnt != expected_calls:
            print(
                f"FAIL asm {fn_name}: expected {expected_calls} self-call(s), found {call_cnt}\n{out}",
                file=sys.stderr,
            )
            return 1
        print(f"  PASS asm audit (assoc tail-loop): {fn_name} ({call_cnt} self-call)")

    print("[ITER_07] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
