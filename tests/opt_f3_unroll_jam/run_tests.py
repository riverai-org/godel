#!/usr/bin/env python3
"""Verification harness for Task F3 (lin_loop_unroll_tile.gl).

Checks:
  1. Zero `! Div`, canonical formatting, and strict lint on `test_f3_units.gl` and `test_f3_oob_trap.gl`.
  2. 100% formal verification (`PROVED+GKERNEL`) on `test_f3_units.gl`.
  3. 5-engine differential equivalence (`linrun`, `a64_chk`, `a64_unchk`, `x86_64`, `wasm32`) on `test_f3_units.gl`.
  4. Checked-mode out-of-bounds trap preservation on `test_f3_oob_trap.gl`.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True)
    if check and p.returncode != 0:
        sys.stderr.write(f"FAIL: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}\n")
        sys.exit(p.returncode)
    return p


def main() -> int:
    units = HERE / "test_f3_units.gl"
    oob = HERE / "test_f3_oob_trap.gl"

    print(f"=== F3 Unit & Soundness Suite (GODEL={GODEL}) ===")
    run([GODEL, "fmt", "--check", str(units), str(oob)])
    run([GODEL, "lint", "--strict", str(units), str(oob)])
    print("  PASS [fmt+lint]")

    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(units)])
    print("  PASS [prove] test_f3_units.gl 100% PROVED+GKERNEL")

    sys.path.insert(0, str(ROOT / "tests" / "diff_fuzz"))
    import run_diff_fuzz as rdf

    _, ok, msg = rdf.test_one_program("test_f3_units", units, str(pathlib.Path(GODEL).resolve()), rdf.ALL_ENGINES, 45.0)
    print(f"  {msg}")
    if not ok:
        return 1

    with tempfile.TemporaryDirectory(prefix="f3_oob_") as td:
        bin_path = pathlib.Path(td) / "oob_bin"
        run([GODEL, "build", "--no-cache", str(oob), "-o", str(bin_path)])
        p = subprocess.run([str(bin_path)], text=True, capture_output=True)
        if p.returncode == 0 or "UNEXPECTED_NO_TRAP" in p.stdout:
            sys.stderr.write(f"FAIL [oob_trap]: expected non-zero trap, got rc={p.returncode} out={p.stdout!r}\n")
            return 1
        print(f"  PASS [oob_trap] trapped cleanly in checked mode (rc={p.returncode})")

    print("=== ALL F3 UNIT & SOUNDNESS CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
