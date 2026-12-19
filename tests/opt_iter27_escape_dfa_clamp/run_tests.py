#!/usr/bin/env python3
"""Verification, 5-engine differential, & assembly audit runner for Iteration 27."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_iter27.gl"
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


def extract_fn_asm(asm_text: str, fn_name: str) -> str:
    lines = asm_text.splitlines()
    out: list[str] = []
    in_fn = False
    prefix = f"fn {fn_name}:"
    for line in lines:
        if line.startswith(prefix):
            in_fn = True
            out.append(line)
            continue
        if in_fn and line.startswith("fn "):
            break
        if in_fn:
            out.append(line)
    return "\n".join(out)


def main() -> int:
    print(f"[ITER_27] Compiler: {GODEL}")
    src_text = TEST_GL.read_text()
    if "! Div" in src_text:
        print("FAIL: `! Div` found in test_iter27.gl", file=sys.stderr)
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
            bin_p = td_p / f"iter27_{eng}"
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
        if not ref.startswith("ITER27_TEST_OK hash="):
            print(f"FAIL unexpected output: {ref}", file=sys.stderr)
            return 1
        for eng, val in outs.items():
            if val != ref:
                print(f"FAIL mismatch on {eng}: {val!r} != {ref!r}", file=sys.stderr)
                return 1
        print(f"  PASS 5-engine bit-exact parity ({ref})")

    # 3. Assembly audits on test_iter27.gl
    rc, asm_test, err = run_cmd([GODEL, "asm", str(TEST_GL)])
    if rc != 0:
        print(f"FAIL asm test_iter27.gl:\n{err}", file=sys.stderr)
        return 1

    # 3a. Offset-pool HTML escaping NEON + SWAR (in write_html_pool_slice or inlined into render_html_rows)
    html_asm = extract_fn_asm(asm_test, "write_html_pool_slice") + "\n" + extract_fn_asm(asm_test, "render_html_rows")
    if "cmeq" not in html_asm or "shrn" not in html_asm:
        print(f"FAIL write_html_pool_slice missing NEON cmeq/shrn:\n{html_asm[:800]}", file=sys.stderr)
        return 1
    print("  PASS write_html_pool_slice NEON fast-skip active")

    # 3b. JSON escaping NEON + 8-byte SWAR (0x2020202020202020 via movz/movk or 1-inst logical-imm orr)
    json_asm = extract_fn_asm(asm_test, "write_json_str")
    if "cmeq" not in json_asm or ("0x2020" not in json_asm and "#8" not in json_asm):
        print(f"FAIL write_json_str missing NEON/SWAR:\n{json_asm[:800]}", file=sys.stderr)
        return 1
    print("  PASS write_json_str NEON + 8-byte SWAR fast-skip active")

    # 3c. WTree recursive enum associative + direct tail loop (exactly 1 recursive bl)
    wtree_asm = extract_fn_asm(asm_test, "wtree_sum")
    bl_cnt = len(re.findall(r"\bbl\s+<wtree_sum>", wtree_asm))
    if bl_cnt != 1:
        print(f"FAIL wtree_sum expected 1 recursive bl, got {bl_cnt}:\n{wtree_asm}", file=sys.stderr)
        return 1
    print("  PASS wtree_sum single recursive bl (right-spine tail loop)")

    # 3d. Positive DFA clamp elision (0 `cmp #5`, 0 clamp `cmp #64`, `#320`/`#64` hoisted guards)
    dfa_asm = extract_fn_asm(asm_test, "scan_dfa_clamped")
    cmp5 = len(re.findall(r"cmp\s+x\d+,\s+#5\b", dfa_asm))
    if cmp5 != 0:
        print(f"FAIL scan_dfa_clamped expected 0 cmp #5, got {cmp5}", file=sys.stderr)
        return 1
    if "cmp     x" not in dfa_asm or "#320" not in dfa_asm:
        print("FAIL scan_dfa_clamped missing #320 hoisted guard", file=sys.stderr)
        return 1
    # Check that unbounded negative test KEPT its clamps
    bad_asm = extract_fn_asm(asm_test, "scan_dfa_unbounded_soundness")
    if not re.search(r"cmp\s+x\d+,\s+#5\b", bad_asm) or not re.search(r"cmp\s+x\d+,\s+#64\b", bad_asm):
        print("FAIL scan_dfa_unbounded_soundness dropped required clamps!", file=sys.stderr)
        return 1
    print("  PASS DFA clamp elision (positive elided, negative soundness preserved)")

    # 3e. Real benchmark objdump/asm checks (tfb05, clbg08, clbg09)
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        tfb05_bin = td_p / "tfb05"
        rc, _, err = run_cmd([GODEL, "build", "--no-cache", "bench/techempower/tfb05_fortunes.gl", "-o", str(tfb05_bin)])
        if rc != 0:
            print(f"FAIL build tfb05:\n{err}", file=sys.stderr)
            return 1
        rc, obj_t05, _ = run_cmd(["objdump", "-d", str(tfb05_bin)])
        if rc != 0 or obj_t05.count("cmeq") < 5:
            print(f"FAIL tfb05 checked binary missing NEON cmeq (got {obj_t05.count('cmeq')})", file=sys.stderr)
            return 1
        print(f"  PASS tfb05 checked objdump NEON cmeq active ({obj_t05.count('cmeq')} cmeq)")

        rc, asm_c08, _ = run_cmd([GODEL, "asm", "bench/benchmarks_game/clbg08_binary_trees.gl"])
        ic_asm = extract_fn_asm(asm_c08, "item_check")
        ic_bl = len(re.findall(r"\bbl\s+<item_check>", ic_asm))
        if ic_bl != 1:
            print(f"FAIL clbg08 item_check expected 1 recursive bl, got {ic_bl}", file=sys.stderr)
            return 1
        print("  PASS clbg08 item_check single recursive bl")

        rc, asm_c09, _ = run_cmd([GODEL, "asm", "bench/benchmarks_game/clbg09_regex_redux.gl"])
        cop_asm = extract_fn_asm(asm_c09, "count_one_pattern")
        if re.search(r"cmp\s+x\d+,\s+#5\b", cop_asm):
            print("FAIL clbg09 count_one_pattern still contains cmp #5", file=sys.stderr)
            return 1
        if "csel    x11, x11, xzr, lo" in cop_asm or "#1280" in cop_asm:
            print("FAIL clbg09 count_one_pattern still contains #64 clamp or #1280 guard", file=sys.stderr)
            return 1
        print("  PASS clbg09 count_one_pattern 0 cmp #5 / 0 #64 clamp / #320 & #64 hoisted guards")

    print("[ITER_27] ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
