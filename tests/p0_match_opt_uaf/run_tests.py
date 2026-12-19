#!/usr/bin/env python3
"""5-engine parity & soundness regression suite for P0_MATCH_OPT_UAF_FIX."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
TEST_DIR = Path(__file__).resolve().parent


def run_cmd(cmd, *, cwd=ROOT, check=True):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={p.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{p.stdout}\nstderr:\n{p.stderr}"
        )
    return p


def run_5_engines(src: Path, expected_stdout: str):
    results = {}
    with tempfile.TemporaryDirectory(prefix="p0_match_opt_uaf_") as td:
        td_p = Path(td)

        # 1. linrun
        p_interp = run_cmd([GODEL, "run", "--backend", "interp", str(src)])
        results["linrun"] = p_interp.stdout.strip()

        # 2. a64_chk
        bin_chk = td_p / f"{src.stem}_a64_chk"
        run_cmd([GODEL, "build", "--no-cache", str(src), "-o", str(bin_chk)])
        results["a64_chk"] = run_cmd([str(bin_chk)]).stdout.strip()

        # 3. a64_unchk
        bin_unchk = td_p / f"{src.stem}_a64_unchk"
        run_cmd(
            [GODEL, "build", "--no-cache", "--unchecked", str(src), "-o", str(bin_unchk)]
        )
        results["a64_unchk"] = run_cmd([str(bin_unchk)]).stdout.strip()

        # 4. x86_64
        bin_x86 = td_p / f"{src.stem}_x86"
        run_cmd(
            [
                GODEL,
                "build",
                "--no-cache",
                "--target",
                "x86_64-linux",
                str(src),
                "-o",
                str(bin_x86),
            ]
        )
        results["x86_64"] = run_cmd(["qemu-x86_64", str(bin_x86)]).stdout.strip()

        # 5. wasm32
        bin_wasm = td_p / f"{src.stem}.wasm"
        run_cmd(
            [
                GODEL,
                "build",
                "--no-cache",
                "--target",
                "wasm32-wasi",
                str(src),
                "-o",
                str(bin_wasm),
            ]
        )
        results["wasm32"] = run_cmd(
            ["node", str(ROOT / "tests/targets/run_wasm.mjs"), str(bin_wasm)]
        ).stdout.strip()

    for eng, out in results.items():
        if out != expected_stdout:
            raise AssertionError(
                f"{src.name} [{eng}] mismatch:\n  got:      {out!r}\n  expected: {expected_stdout!r}"
            )
    print(f"[PASS] {src.name}: 5-engine parity ({', '.join(results.keys())}) -> {expected_stdout}")


def main():
    uaf_gl = TEST_DIR / "test_match_uaf.gl"
    opt_gl = TEST_DIR / "test_opt_eq.gl"

    for gl in (uaf_gl, opt_gl):
        run_cmd([GODEL, "fmt", "--check", str(gl)])
        run_cmd([GODEL, "lint", "--strict", str(gl)])
        run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                str(gl),
            ]
        )
        print(f"[PASS] {gl.name}: fmt + lint --strict + prove 100%")

    # Expected checksums for make_vec(64, seed):
    # sum(((i*7 + seed) % 251) for i in range(64))
    def exp_sum(seed: int) -> int:
        return sum((i * 7 + seed) % 251 for i in range(64))

    expected_uaf = " ".join(
        str(exp_sum(s)) for s in (3, 3, 5, 9, 11, 13, 17, 3, 3)
    )
    run_5_engines(uaf_gl, expected_uaf)

    # Expected bitmasks for test_opt_eq.gl
    exp_bits = []
    for k in range(8):
        b = 0
        if k % 4 == 0:
            b |= 1 | 4 | 32 | 128 | 1024 | 2048
        else:
            b |= 2 | 8 | 16 | 64 | 1024
            if k % 4 == 1:
                b |= 256
            elif k % 4 == 2:
                b |= 512
        if k % 3 == 0:
            b |= 4096 | 16384 | 65536 | 131072 | 262144
        else:
            b |= 8192
            if k % 3 == 1:
                b |= 32768
        exp_bits.append(b)
    expected_opt = " ".join(str(x) for x in exp_bits) + f" {sum(exp_bits) + 1}"
    run_5_engines(opt_gl, expected_opt)

    print("ALL P0_MATCH_OPT_UAF_FIX CHECKS PASSED!")


if __name__ == "__main__":
    main()
