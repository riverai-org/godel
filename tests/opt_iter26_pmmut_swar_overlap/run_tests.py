#!/usr/bin/env python3
"""Verification runner for Perfect-Assembly Iteration 26 (`ITER_26`):
  1. Bounded-loop PMMut helper inlining (`iter26_write_u32_dec`, `iter26_qr`),
     32..=128 B const-literal `copy_slice_bounded` specialization (`ldp/stp`),
     and 4-byte `write_le32` store fusion (`str w`, 0 `strb`).
  2. Zero inner traps in pre-guarded SWAR-16 / SWAR-8 `eq_bytes` & `msg_gt`
     loops + byte-0 fast-exit.
  3. Overlapping 16-byte NEON copy tail for disjoint `Slice<u8>` copies (`n >= 16`).
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST_DIR = pathlib.Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and proc.returncode != 0:
        sys.stderr.write(f"FAIL ({proc.returncode}): {' '.join(cmd)}\n")
        if proc.stdout:
            sys.stderr.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        sys.exit(proc.returncode)
    return proc


def extract_fn_asm(full_asm: str, fn_name: str) -> str:
    lines: list[str] = []
    show = False
    prefix = f"fn {fn_name}:"
    for line in full_asm.splitlines():
        if line.startswith("fn "):
            show = line.startswith(prefix)
        if show:
            lines.append(line)
    return "\n".join(lines)


def main() -> int:
    test_gl = str(TEST_DIR / "test_iter26.gl")
    print(f"[ITER_26] Compiler: {GODEL}")

    # 1. Hygiene + 100% formal proof (`0 ! Div`, `fmt --check`, `lint --strict`, `prove`)
    src = pathlib.Path(test_gl).read_text(encoding="utf-8")
    if re.search(r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)", src):
        print("[ITER_26] FAIL: forbidden `! Div` in test_iter26.gl")
        return 1
    run([GODEL, "fmt", "--check", test_gl])
    run([GODEL, "lint", "--strict", test_gl])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", test_gl])
    print("[ITER_26] hygiene + 100% prove: PASS")

    # 2. Disassembly assertions on compiled program
    full_asm = run([GODEL, "asm", test_gl]).stdout

    # 2a. Smoking Gun #1: bounded-loop PMMut helper inlining + 66B const-literal copy
    fmt_asm = extract_fn_asm(full_asm, "iter26_format_http_world")
    if not fmt_asm:
        print("[ITER_26] FAIL: missing iter26_format_http_world in asm")
        return 1
    if "bl      <iter26_write_u32_dec>" in fmt_asm:
        print(f"[ITER_26] FAIL: iter26_write_u32_dec was not inlined:\n{fmt_asm}")
        return 1
    if "bl      <iter26_copy_slice>" in fmt_asm:
        print(f"[ITER_26] FAIL: const-literal iter26_copy_slice was not specialized:\n{fmt_asm}")
        return 1
    if "ldp     x16, x17" not in fmt_asm or "stp     x16, x17" not in fmt_asm:
        print(f"[ITER_26] FAIL: 66B const-literal copy did not lower to ldp/stp:\n{fmt_asm}")
        return 1
    print("[ITER_26] asm iter26_format_http_world: 0 calls + ldp/stp 66B copy (PASS)")

    # 2b. ChaCha-style 8-call PMMut leaf inlining + write_le32 store fusion
    dr_asm = extract_fn_asm(full_asm, "iter26_double_round")
    if not dr_asm or "bl      <iter26_qr>" in dr_asm:
        print(f"[ITER_26] FAIL: iter26_qr not inlined into iter26_double_round:\n{dr_asm}")
        return 1
    print("[ITER_26] asm iter26_double_round: 0 calls to iter26_qr (PASS)")

    le_asm = extract_fn_asm(full_asm, "iter26_write_le32_block")
    if not le_asm or "strb    " in le_asm or "str     w" not in le_asm:
        print(f"[ITER_26] FAIL: iter26_write_le32_block not fused to 32-bit str w:\n{le_asm}")
        return 1
    print("[ITER_26] asm iter26_write_le32_block: fused 32-bit str w, 0 strb (PASS)")

    # 2c. Smoking Gun #2: 0 inner traps inside SWAR-16 / SWAR-8 eq_bytes & msg_gt + byte-0 fast-exit
    eq_asm = run([GODEL, "asm", test_gl, "--fn", "iter26_eq_bytes"]).stdout
    if not eq_asm:
        print("[ITER_26] FAIL: missing iter26_eq_bytes in asm")
        return 1
    for line in eq_asm.splitlines():
        if "adds    x" in line and ", #8" in line:
            print(f"[ITER_26] FAIL: checked SWAR OpLeLoad trap remains in iter26_eq_bytes: {line}\n{eq_asm}")
            return 1
    if "frame=0 B" not in eq_asm.splitlines()[0]:
        print(f"[ITER_26] FAIL: iter26_eq_bytes expected frame=0 B:\n{eq_asm.splitlines()[0]}")
        return 1
    print("[ITER_26] asm iter26_eq_bytes: 0 SWAR OpLeLoad traps, frame=0 B (PASS)")

    gt_asm = run([GODEL, "asm", test_gl, "--fn", "iter26_msg_gt"]).stdout
    if not gt_asm:
        print("[ITER_26] FAIL: missing iter26_msg_gt in asm")
        return 1
    for line in gt_asm.splitlines():
        if "adds    x" in line and ", #8" in line:
            print(f"[ITER_26] FAIL: checked SWAR OpLeLoad trap remains in iter26_msg_gt: {line}\n{gt_asm}")
            return 1
    if "ldrb    w" not in gt_asm:
        print(f"[ITER_26] FAIL: missing byte-0 fast-exit in iter26_msg_gt:\n{gt_asm}")
        return 1
    print("[ITER_26] asm iter26_msg_gt: 0 SWAR OpLeLoad traps + byte-0 fast-exit (PASS)")

    # 2d. Smoking Gun #3: overlapping 16B NEON copy tail in iter26_copy_slice
    cp_asm = run([GODEL, "asm", test_gl, "--fn", "iter26_copy_slice"]).stdout
    if not cp_asm or ", #16" not in cp_asm or "sub     x" not in cp_asm:
        print(f"[ITER_26] FAIL: overlapping 16B NEON tail missing in iter26_copy_slice:\n{cp_asm}")
        return 1
    print("[ITER_26] asm iter26_copy_slice: overlapping 16B NEON copy tail present (PASS)")

    # 3. Cross-engine bit-exact parity: checked native == unchecked native == linrun
    with tempfile.TemporaryDirectory(prefix="iter26_test_") as td:
        bin_chk = os.path.join(td, "iter26_chk")
        bin_unc = os.path.join(td, "iter26_unc")
        run([GODEL, "build", "--no-cache", test_gl, "-o", bin_chk])
        run([GODEL, "build", "--no-cache", "--unchecked", test_gl, "-o", bin_unc])
        out_chk = run([bin_chk]).stdout.strip()
        out_unc = run([bin_unc]).stdout.strip()
        out_lin = run([GODEL, "run", test_gl]).stdout.strip()
        if not out_chk or out_chk != out_unc or out_chk != out_lin:
            print(
                f"[ITER_26] FAIL: cross-engine mismatch:\n"
                f"  chk: {out_chk}\n"
                f"  unc: {out_unc}\n"
                f"  lin: {out_lin}"
            )
            return 1
        print(f"[ITER_26] cross-engine parity (a64_chk == a64_unc == linrun): PASS ({out_chk})")

    print("[ITER_26] ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
