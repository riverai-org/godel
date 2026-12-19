#!/usr/bin/env python3
"""Verification runner for ITER_29:
1. Hygiene & formal verification of `test_iter29.gl` (0 `! Div`, fmt, lint, prove).
2. AArch64 assembly audits confirming:
   - `raid6_pq_simd16`: 4x jammed `v128` SIMD loop (>= 4 `cmhi` / `eor` chains)
   - `philox_2x32_10`: 10-round full straight-line unroll (0 loop backedge branches)
   - `sort8_form_b` & `scan_form_a`: spinning boolean-flag break threading (0 `eor ..., #0x1`)
   - `bsearch_offset_shr` & `bsearch_gt_hdr`: branchless `csinc` + `csel` synthesis.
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
TEST_GL = HERE / "test_iter29.gl"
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
    print(f"[ITER_29] Using GODEL={GODEL}")
    rel = str(TEST_GL.relative_to(ROOT))
    assert "! Div" not in TEST_GL.read_text(), "test contains ! Div"
    must([GODEL, "fmt", "--check", rel], "fmt --check")
    must([GODEL, "lint", "--strict", rel], "lint --strict")
    must([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", rel], "prove")
    print("  PASS [verify] 0 ! Div, fmt, lint, prove 100% PROVED+GKERNEL")

    # 1. RAID-6 4x SIMD outer unroll-and-jam audit
    asm_r6 = must([GODEL, "asm", rel, "--fn", "raid6_pq_simd16"], "asm raid6_pq_simd16")
    cmhi_cnt = sum(1 for ln in asm_r6.splitlines() if "cmhi" in ln)
    if cmhi_cnt < 5:
        print(f"FAIL [asm raid6_pq_simd16]: expected >= 5 cmhi (4x main + 1x tail), found {cmhi_cnt}\n{asm_r6}", file=sys.stderr)
        return 1
    print(f"  PASS [asm] raid6_pq_simd16: {cmhi_cnt} NEON cmhi instructions (4x jammed main + tail)")

    # 2. Philox 10-round full straight-line unroll audit (0 branches)
    asm_ph = must([GODEL, "asm", rel, "--fn", "philox_2x32_10"], "asm philox_2x32_10")
    br_cnt = sum(1 for ln in asm_ph.splitlines() if re.search(r"\b(b\.|cbz|cbnz|tbz|tbnz)\b", ln))
    mul_cnt = sum(1 for ln in asm_ph.splitlines() if re.search(r"\bmul\b", ln))
    if br_cnt != 0 or mul_cnt < 10:
        print(f"FAIL [asm philox_2x32_10]: expected 0 branches & >=10 muls, found br={br_cnt} mul={mul_cnt}\n{asm_ph}", file=sys.stderr)
        return 1
    print(f"  PASS [asm] philox_2x32_10: {mul_cnt} muls, 0 branches (10-round full straight-line unroll)")

    # 3. Boolean-flag spinning-loop break threading audit (Form B & Form A)
    for fn_name in ("sort8_form_b", "scan_form_a"):
        asm_b = must([GODEL, "asm", rel, "--fn", fn_name], f"asm {fn_name}")
        not_flag = sum(1 for ln in asm_b.splitlines() if re.search(r"\beor\b.*#0x1\b", ln))
        if not_flag != 0:
            print(f"FAIL [asm {fn_name}]: expected 0 active-flag inversions (eor #0x1), found {not_flag}\n{asm_b}", file=sys.stderr)
            return 1
        print(f"  PASS [asm] {fn_name}: 0 spinning-flag checks (direct break threaded)")

    # 4. Generalized branchless binary search audit (`csinc` + `csel`)
    for fn_name in ("bsearch_offset_shr", "bsearch_gt_hdr"):
        asm_bs = must([GODEL, "asm", rel, "--fn", fn_name], f"asm {fn_name}")
        sel_cnt = sum(1 for ln in asm_bs.splitlines() if re.search(r"\b(csel|csinc)\b", ln))
        if sel_cnt < 2:
            print(f"FAIL [asm {fn_name}]: expected >= 2 csel/csinc, found {sel_cnt}\n{asm_bs}", file=sys.stderr)
            return 1
        print(f"  PASS [asm] {fn_name}: {sel_cnt} branchless csel/csinc instructions")

    # 5-engine bit-exact parity
    outputs: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="iter29_test_") as td:
        work = pathlib.Path(td)
        outputs["linrun"] = must([GODEL, "run", "--backend", "interp", rel], "linrun").strip()

        b_chk = work / "iter29_a64_chk"
        must([GODEL, "build", "--no-cache", rel, "-o", str(b_chk)], "build a64_chk")
        outputs["a64_chk"] = must([str(b_chk)], "run a64_chk").strip()

        b_unchk = work / "iter29_a64_unchk"
        must([GODEL, "build", "--no-cache", "--unchecked", rel, "-o", str(b_unchk)], "build a64_unchk")
        outputs["a64_unchk"] = must([str(b_unchk)], "run a64_unchk").strip()

        if shutil.which("qemu-x86_64"):
            b_x64 = work / "iter29_x64"
            must([GODEL, "build", "--no-cache", "--target", "x86_64-linux", rel, "-o", str(b_x64)], "build x86_64")
            outputs["x86_64"] = must(["qemu-x86_64", str(b_x64)], "run x86_64").strip()

        if shutil.which("node") and WASM_RUNNER.exists():
            b_wasm = work / "iter29.wasm"
            must([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", rel, "-o", str(b_wasm)], "build wasm32")
            outputs["wasm32"] = must(["node", str(WASM_RUNNER), str(b_wasm)], "run wasm32").strip()

    ref = outputs["linrun"]
    assert ref.startswith("ITER29_PASS "), f"unexpected output: {ref}"
    for eng, out in outputs.items():
        if out != ref:
            print(f"FAIL [parity {eng}]: got {out!r} != ref {ref!r}", file=sys.stderr)
            return 1
    print(f"  PASS [parity] {len(outputs)}/5 engines bit-exact: {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
