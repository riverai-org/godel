#!/usr/bin/env python3
"""Verification runner for Task F7:
1. Hygiene & formal verification of `test_f7_prefetch_bsearch.gl` (0 `! Div`, fmt, lint, prove).
2. 5-engine bit-exact parity (`linrun`, `a64_chk`, `a64_unchk`, `x86_64`, `wasm32`).
3. AArch64 assembly audit confirming:
   - branchless `csel` synthesis in `bsearch_shift`, `bsearch_div_upper`, `bsearch_4state`
   - hardware `PRFM PLDL1KEEP` (`f9800200`) emission in `gather_mod_sum` and `gather_base_mask_sum`.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_f7_prefetch_bsearch.gl"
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
    print(f"[F7] Using GODEL={GODEL}")
    rel = str(TEST_GL.relative_to(ROOT))
    assert "! Div" not in TEST_GL.read_text(), "test contains ! Div"
    must([GODEL, "fmt", "--check", rel], "fmt --check")
    must([GODEL, "lint", "--strict", rel], "lint --strict")
    must([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", rel], "prove")
    print("  PASS [verify] 0 ! Div, fmt, lint, prove 100% PROVED+GKERNEL")

    # Assembly audit
    for fn_name in ("bsearch_shift", "bsearch_div_upper", "bsearch_4state"):
        asm = must([GODEL, "asm", rel, "--fn", fn_name], f"asm {fn_name}")
        csel_cnt = sum(1 for ln in asm.splitlines() if "\tcsel" in ln or " csel " in ln or "  csel " in ln)
        want = 4 if fn_name == "bsearch_4state" else 2
        if csel_cnt < want:
            print(f"FAIL [asm {fn_name}]: expected >= {want} csel, found {csel_cnt}\n{asm}", file=sys.stderr)
            return 1
        print(f"  PASS [asm] {fn_name}: {csel_cnt} branchless csel instructions")

    for fn_name in ("gather_mod_sum", "gather_base_mask_sum"):
        asm = must([GODEL, "asm", rel, "--fn", fn_name], f"asm {fn_name}")
        prfm_cnt = asm.count("f9800200")
        if prfm_cnt < 1:
            print(f"FAIL [asm {fn_name}]: expected >= 1 prfm pldl1keep (0xf9800200), found {prfm_cnt}\n{asm}", file=sys.stderr)
            return 1
        print(f"  PASS [asm] {fn_name}: {prfm_cnt} PRFM PLDL1KEEP (0xf9800200) instruction(s)")

    # 5-engine bit-exact parity
    outputs: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="f7_test_") as td:
        work = pathlib.Path(td)
        outputs["linrun"] = must([GODEL, "run", "--backend", "interp", rel], "linrun").strip()

        b_chk = work / "f7_a64_chk"
        must([GODEL, "build", "--no-cache", rel, "-o", str(b_chk)], "build a64_chk")
        outputs["a64_chk"] = must([str(b_chk)], "run a64_chk").strip()

        b_unchk = work / "f7_a64_unchk"
        must([GODEL, "build", "--no-cache", "--unchecked", rel, "-o", str(b_unchk)], "build a64_unchk")
        outputs["a64_unchk"] = must([str(b_unchk)], "run a64_unchk").strip()

        if shutil.which("qemu-x86_64"):
            b_x64 = work / "f7_x64"
            must([GODEL, "build", "--no-cache", "--target", "x86_64-linux", rel, "-o", str(b_x64)], "build x86_64")
            outputs["x86_64"] = must(["qemu-x86_64", str(b_x64)], "run x86_64").strip()

        if shutil.which("node") and WASM_RUNNER.exists():
            b_wasm = work / "f7.wasm"
            must([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", rel, "-o", str(b_wasm)], "build wasm32")
            outputs["wasm32"] = must(["node", str(WASM_RUNNER), str(b_wasm)], "run wasm32").strip()

    ref = outputs["linrun"]
    assert ref.startswith("F7_PASS "), f"unexpected output: {ref}"
    for eng, out in outputs.items():
        if out != ref:
            print(f"FAIL [parity {eng}]: got {out!r} != ref {ref!r}", file=sys.stderr)
            return 1
    print(f"  PASS [parity] {len(outputs)}/5 engines bit-exact: {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
