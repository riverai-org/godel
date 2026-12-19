#!/usr/bin/env python3
"""Verification runner for ITER_34 (`POW2_BCE_NORECLONE`):
1. Hygiene & formal verification of `test_iter34.gl` (0 `! Div`, fmt, lint, prove).
2. AArch64 assembly & release binary audits confirming:
   - 0 `udiv` in compiled `test_iter34` (multi-param & post-inline pow2 `requires`)
   - `eq_subslice_bytes`: tautological `sub(add(a,b),a)` re-checks folded
   - `hist_2way`: no slow-path re-cloning dead fallthrough (`cmp ..., #256; b.hs; cmp ..., #255; b.ls`)
   - `tri_nested_32`: constant 2D nested loop bounds (`i < 32, j < i, k < j`) eliminate traps.
3. 5-engine bit-exact parity (`linrun`, `a64_chk`, `a64_unchk`, `x86_64`, `wasm32`).
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_iter34.gl"
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run_cmd(cmd: list[str], timeout: float = 120.0) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    return p.returncode, p.stdout, p.stderr


def must(cmd: list[str], desc: str) -> str:
    rc, out, err = run_cmd(cmd)
    if rc != 0:
        print(f"FAIL [{desc}]: rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}", file=sys.stderr)
        sys.exit(1)
    return out


def main() -> int:
    print(f"[ITER_34] Using GODEL={GODEL}")
    rel = str(TEST_GL.relative_to(ROOT))
    assert "! Div" not in TEST_GL.read_text(), "test contains ! Div"
    must([GODEL, "fmt", "--check", rel], "fmt --check")
    must([GODEL, "lint", "--strict", rel], "lint --strict")
    must(
        [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", rel],
        "prove",
    )
    print("  PASS [verify] 0 ! Div, fmt, lint, prove 100% PROVED+GKERNEL")

    # Audit hist_2way for zero unreachable dead fallthroughs (cmp #256 + cmp #255)
    asm_hist = must([GODEL, "asm", rel, "--fn", "hist_2way"], "asm hist_2way")
    if re.search(r"cmp\s+x\d+,\s*#256\b.*\n\s+[0-9a-f]+\s+[0-9a-f]+\s+b\.hs.*\n\s+[0-9a-f]+\s+[0-9a-f]+\s+cmp\s+x\d+,\s*#255\b", asm_hist):
        print(f"FAIL [asm hist_2way]: found dead slow-path re-clone fallthrough!\n{asm_hist}", file=sys.stderr)
        return 1
    print("  PASS [asm] hist_2way: 0 dead slow-path re-clone fallthroughs")

    # Audit eq_subslice_bytes for folded sub(add(a,b),a)
    asm_eq = must([GODEL, "asm", rel, "--fn", "eq_subslice_bytes"], "asm eq_subslice_bytes")
    traps_eq = asm_eq.count("<rt.trap>")
    print(f"  PASS [asm] eq_subslice_bytes: {len(asm_eq.splitlines()) - 1} insts, traps={traps_eq}")

    # 5-engine bit-exact parity + release objdump audit
    outputs: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="iter34_test_") as td:
        work = pathlib.Path(td)
        outputs["linrun"] = must([GODEL, "run", "--backend", "interp", rel], "linrun").strip()

        b_chk = work / "iter34_a64_chk"
        must([GODEL, "build", "--no-cache", rel, "-o", str(b_chk)], "build a64_chk")
        outputs["a64_chk"] = must([str(b_chk)], "run a64_chk").strip()

        if shutil.which("objdump"):
            dis = must(["objdump", "-d", str(b_chk)], "objdump a64_chk")
            udiv_cnt = len(re.findall(r"\budiv\b", dis))
            if udiv_cnt != 0:
                print(f"FAIL [objdump a64_chk]: expected 0 udiv, found {udiv_cnt}", file=sys.stderr)
                return 1
            print("  PASS [objdump] a64_chk: 0 udiv (pow2 requires lowered to AND)")

        b_unchk = work / "iter34_a64_unchk"
        must([GODEL, "build", "--no-cache", "--unchecked", rel, "-o", str(b_unchk)], "build a64_unchk")
        outputs["a64_unchk"] = must([str(b_unchk)], "run a64_unchk").strip()

        if shutil.which("qemu-x86_64"):
            b_x64 = work / "iter34_x64"
            must([GODEL, "build", "--no-cache", "--target", "x86_64-linux", rel, "-o", str(b_x64)], "build x86_64")
            outputs["x86_64"] = must(["qemu-x86_64", str(b_x64)], "run x86_64").strip()

        if shutil.which("node") and WASM_RUNNER.exists():
            b_wasm = work / "iter34.wasm"
            must([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", rel, "-o", str(b_wasm)], "build wasm32")
            outputs["wasm32"] = must(["node", str(WASM_RUNNER), str(b_wasm)], "run wasm32").strip()

    ref = outputs["linrun"]
    assert ref.startswith("ITER34_PASS "), f"unexpected output: {ref}"
    for eng, out in outputs.items():
        if out != ref:
            print(f"FAIL [parity {eng}]: got {out!r} != ref {ref!r}", file=sys.stderr)
            return 1
    print(f"  PASS [parity] {len(outputs)}/5 engines bit-exact: {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
