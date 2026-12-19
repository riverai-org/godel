#!/usr/bin/env python3
"""Verification & assembly audit runner for SEQ_2_SOAC_FUSION_BENCH (`godelc/lin/vec/soac_seq_opt.gl`)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_seq_soac_units.gl"
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run_cmd(cmd: list[str], timeout: float = 180.0) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
    )
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    print(f"[SOAC] Compiler: {GODEL}")
    # 1. Hygiene & strict formal proof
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

    # 2. 5-engine bit-exact differential test
    with tempfile.TemporaryDirectory(prefix="soac_test_") as td:
        td_p = pathlib.Path(td)
        outs: dict[str, str] = {}

        rc, out, err = run_cmd([GODEL, "run", "--backend", "interp", str(TEST_GL)])
        if rc != 0:
            print(f"FAIL linrun:\n{out}\n{err}", file=sys.stderr)
            return 1
        outs["linrun"] = out.strip()

        for eng, flags, runner in [
            ("a64_chk", ["build", "--release", "--no-cache"], None),
            ("a64_unchk", ["build", "--release", "--no-cache", "--unchecked"], None),
            ("x86_64", ["build", "--release", "--no-cache", "--target", "x86_64-linux"], ["qemu-x86_64"]),
            ("wasm32", ["build", "--release", "--no-cache", "--target", "wasm32-wasi"], ["node", "--no-warnings", str(WASM_RUNNER)]),
        ]:
            bin_p = td_p / f"soac_{eng}"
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
        if not ref.startswith("SOAC_TEST_OK hash="):
            print(f"FAIL unexpected output: {ref}", file=sys.stderr)
            return 1
        for eng, val in outs.items():
            if val != ref:
                print(f"FAIL mismatch {eng}: {val!r} != {ref!r}", file=sys.stderr)
                return 1
        print(f"  PASS 5-engine bit-exact parity ({ref})")

        # 3. Live AArch64 objdump + godel asm verification across all 4 pillars
        chk_bin = td_p / "soac_a64_chk"
        rc, dis, err = run_cmd(["objdump", "-d", str(chk_bin)])
        if rc != 0:
            print(f"FAIL objdump:\n{err}", file=sys.stderr)
            return 1
        for insn in ["fmla\t", "faddp\t"]:
            if insn not in dis:
                print(f"FAIL objdump audit: missing expected NEON instruction {insn!r}", file=sys.stderr)
                return 1
        print("  PASS objdump audit (fmla, faddp verified in checked release binary)")

        # Pillar 3: Verify 0 rt.alloc / 0 rt.free / 0 rt.vec_grow in in-place filter_map
        rc, fm_asm, err = run_cmd([GODEL, "asm", str(TEST_GL), "--fn", "soac_inplace_filter_map_u64"])
        if rc != 0:
            print(f"FAIL godel asm filter_map:\n{err}", file=sys.stderr)
            return 1
        for bad in ["<rt.alloc>", "<rt.free>", "<rt.vec_grow>"]:
            if bad in fm_asm:
                print(f"FAIL Pillar 3: {bad} still present in soac_inplace_filter_map_u64:\n{fm_asm}", file=sys.stderr)
                return 1
        print("  PASS Pillar 3 audit (soac_inplace_filter_map_u64: 0 rt.alloc, 0 rt.free, 0 rt.vec_grow)")

        # Pillar 1+2: Verify 4x NEON dual-reduction fusion in soac_fused_sum_max_u32 (add + umax + addv) and soac_sum_smin_i32 (add + smin + addv)
        rc, sm_asm, err = run_cmd([GODEL, "asm", str(TEST_GL), "--fn", "soac_fused_sum_max_u32"])
        if rc != 0 or "dup     v19.4s" not in sm_asm or "dup     v23.4s" not in sm_asm or "6eb066b5" not in sm_asm or "4eb1ba1e" not in sm_asm:
            print(f"FAIL Pillar 1+2: expected 4x sum + 4x max NEON accumulators (umax + addv) in soac_fused_sum_max_u32:\n{sm_asm}", file=sys.stderr)
            return 1
        rc, mn_asm, err = run_cmd([GODEL, "asm", str(TEST_GL), "--fn", "soac_sum_smin_i32"])
        if rc != 0 or "4eb06eb5" not in mn_asm or "4eb1ba1e" not in mn_asm:
            print(f"FAIL Pillar 1+2: expected 4x sum + 4x smin NEON accumulators (smin + addv) in soac_sum_smin_i32:\n{mn_asm}", file=sys.stderr)
            return 1
        print("  PASS Pillar 1+2 audit (soac_fused_sum_max_u32: umax+addv; soac_sum_smin_i32: smin+addv)")

        # Pillar 4: Verify 0 inner-loop bounds traps in soac_zip_cond_bce_u64 (no index traps, loop body trap-free)
        rc, zc_asm, err = run_cmd([GODEL, "asm", str(TEST_GL), "--fn", "soac_zip_cond_bce_u64"])
        if rc != 0:
            print(f"FAIL godel asm zip_cond:\n{err}", file=sys.stderr)
            return 1
        trap_cnt = zc_asm.count("b       <rt.trap>")
        if trap_cnt > 1:
            print(f"FAIL Pillar 4: expected <= 1 preheader trap (0 inner-loop index traps) in soac_zip_cond_bce_u64, got {trap_cnt}:\n{zc_asm}", file=sys.stderr)
            return 1
        print("  PASS Pillar 4 audit (soac_zip_cond_bce_u64: 0 inner-loop bounds traps)")

        # Pillar 2 (f64 L2): Verify 4x NEON fsub + fmla .2d + faddp in soac_l2_fast_f64
        rc, l2_asm, err = run_cmd([GODEL, "asm", str(TEST_GL), "--fn", "soac_l2_fast_f64"])
        if rc != 0 or "#0xfffffffffffffff8" not in l2_asm or "4e70ce11" not in l2_asm or "7e70da10" not in l2_asm:
            print(f"FAIL Pillar 2 f64 L2: expected 4x2=8 f64/iter NEON fsub+fmla.2d+faddp in soac_l2_fast_f64:\n{l2_asm}", file=sys.stderr)
            return 1
        print("  PASS Pillar 2 f64 L2 audit (soac_l2_fast_f64: 4x NEON fsub+fmla.2d+faddp)")

    print("[SOAC] ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
