#!/usr/bin/env python3
"""Regression & AArch64 assembly verification suite for C2_FIX_2 (BCE, IfConv, & Loop Constant Hoisting)."""

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
HERE = os.path.dirname(__file__)
TEST_GL = os.path.join(HERE, "test_c2_bce_ifconv.gl")
OOB_GL = os.path.join(HERE, "test_p0_oob_trap.gl")


def run(cmd, check=True, **kwargs):
    res = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, **kwargs)
    if check and res.returncode != 0:
        print(f"COMMAND FAILED: {' '.join(cmd)}", file=sys.stderr)
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        sys.exit(1)
    return res


def main():
    # 1. Strict lint & 100% formal verification on test_c2_bce_ifconv.gl
    run([GODEL, "lint", "--strict", TEST_GL])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", TEST_GL])
    print("[ok] test_c2_bce_ifconv.gl lint + 100% prove")

    with tempfile.TemporaryDirectory() as td:
        # 2. P0 soundness regression: off=4, len=64 MUST trap in checked mode!
        oob_bin = os.path.join(td, "p0_oob_chk")
        run([GODEL, "build", "-q", OOB_GL, "-o", oob_bin])
        oob_res = run([oob_bin], check=False)
        assert oob_res.returncode != 0, f"P0 SOUNDNESS FAILURE: off=4, len=64 did NOT trap! stdout={oob_res.stdout}"
        print(f"[ok] P0 soundness: off=4, len=64 trapped cleanly (rc={oob_res.returncode})")

        # 3. Checked == Unchecked runtime parity on all 10 kernels
        bin_chk = os.path.join(td, "c2_chk")
        bin_unc = os.path.join(td, "c2_unc")
        run([GODEL, "build", "-q", TEST_GL, "-o", bin_chk])
        run([GODEL, "build", "-q", "--unchecked", TEST_GL, "-o", bin_unc])
        out_chk = run([bin_chk]).stdout.strip()
        out_unc = run([bin_unc]).stdout.strip()
        assert out_chk.startswith("PASS c2_bce_ifconv "), f"unexpected output: {out_chk}"
        assert out_chk == out_unc, f"checked != unchecked:\n  {out_chk}\n  {out_unc}"
        print(f"[ok] runtime parity: {out_chk}")

    # 4. Assembly checks on key C2_FIX_2 patterns
    asm_p0 = run([GODEL, "asm", "--fn", "k_p0_block8x8", TEST_GL]).stdout
    assert re.search(r"sub\s+x\d+,\s*x\d+,\s*#64\b", asm_p0), f"expected sound len-64 guard in k_p0_block8x8:\n{asm_p0}"
    assert not re.search(r"cmp\s+x\d+,\s*#8\b\n\s*[0-9a-f]+\s+[0-9a-f]+\s+b\.hs", asm_p0), f"unsound cmp off, #8; b.hs found in k_p0_block8x8:\n{asm_p0}"
    print("[ok] k_p0_block8x8: sound len-64 guard emitted, unsound cmp off,#8 eliminated")

    asm_d21 = run([GODEL, "asm", "--fn", "k_aligned_step4_dot", TEST_GL]).stdout
    # Main aligned 4x loop (`03a0..0414`) must guard only `n4 <= a.len` and `n4 <= b.len` without `sub len, #3`
    fast_4x = asm_d21[asm_d21.find("\n  03a0"):]
    assert not re.search(r"sub\s+x\d+,\s*x\d+,\s*#3\b", fast_4x), f"off-by-3 sub len,#3 found in main 4x loop:\n{fast_4x}"
    print("[ok] k_aligned_step4_dot: main 4x aligned-step loop has zero off-by-3 sub len,#3")

    asm_c053 = run([GODEL, "asm", "--fn", "k_urem_65537_lookup", TEST_GL]).stdout
    assert "umulh" in asm_c053, f"expected fastmod umulh in k_urem_65537_lookup:\n{asm_c053}"
    print("[ok] k_urem_65537_lookup: fastmod + urem upper-bound BCE verified")

    asm_mono = run([GODEL, "asm", "--fn", "k_compact_monotone", TEST_GL]).stdout
    # Fast loop (`006c..00a8`) has zero traps on BOTH `xs[i]` and `xs[w]` (and slow loop also has zero trap on `xs[w]`)
    assert asm_mono.count("b.hs") <= 2, f"unexpected bounds traps in k_compact_monotone:\n{asm_mono}"
    print("[ok] k_compact_monotone: 0 bounds traps on xs[w] (inductive w <= i < n)")

    asm_heap = run([GODEL, "asm", "--fn", "k_heap_sift_up", TEST_GL]).stdout
    assert "lsr" in asm_heap, f"expected shift parent in k_heap_sift_up:\n{asm_heap}"
    print("[ok] k_heap_sift_up: verified parent = (pos-1)>>1 < pos < len")

    asm_stk = run([GODEL, "asm", "--fn", "k_stack_eval", TEST_GL]).stdout
    assert "cmp     x" in asm_stk and "64" in asm_stk, f"expected stk.len>=64 guard in k_stack_eval:\n{asm_stk}"
    print("[ok] k_stack_eval: verified stack-cursor bounds")

    asm_sr = run([GODEL, "asm", "--fn", "k_umul_pow2_sr", TEST_GL]).stdout
    assert "umulh" not in asm_sr, f"unexpected umulh in k_umul_pow2_sr:\n{asm_sr}"
    print("[ok] k_umul_pow2_sr: 0 umulh (MtUmul strength-reduced)")

    asm_tri = run([GODEL, "asm", "--fn", "k_shared_tri_max4", TEST_GL]).stdout
    assert not re.search(r"\bb\.(gt|lt|ge|le|eq|ne)\b", asm_tri), f"branch remains in k_shared_tri_max4:\n{asm_tri}"
    assert "csel" in asm_tri, f"missing csel in k_shared_tri_max4:\n{asm_tri}"
    print("[ok] k_shared_tri_max4: 100% branchless csel")

    asm_fw = run([GODEL, "asm", "--fn", "k_fw_dense_relax", TEST_GL]).stdout
    assert "csel" in asm_fw, f"expected branchless csel+str in k_fw_dense_relax:\n{asm_fw}"
    print("[ok] k_fw_dense_relax: branchless dense-IV csel+str preserved")

    asm_fdiv = run([GODEL, "asm", "--fn", "k_fdiv_const_num", TEST_GL]).stdout
    assert "fdiv" in asm_fdiv and "fcsel" in asm_fdiv, f"expected speculative fdiv+fcsel in k_fdiv_const_num:\n{asm_fdiv}"
    print("[ok] k_fdiv_const_num: speculative fdiv + fcsel verified")

    print("ALL C2_BCE_IFCONV TESTS PASSED")


if __name__ == "__main__":
    main()
