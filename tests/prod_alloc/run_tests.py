#!/usr/bin/env python3
"""End-to-end verification suite for Task P3: Production Memory Management.

Checks:
  1. Compiles a fresh compiler from `godelc/cli/godel.gl` (unless `--godel` / `GODEL`
     is explicitly supplied) so tests always exercise the current `godelc/mach/ir/rt_a64.gl`.
  2. `godel fmt --check` on all P3 owned `.gl` files (`0 would change`).
  3. `godel prove --no-cache std/region.gl std/try_vec.gl` -> 100% PROVED+GKERNEL (0 open VCs).
  4. Native AArch64 `tests/prod_alloc/stress_rss.gl`:
     - 1,000 x 4 MiB = 4 GiB faulted churn stays `< 24 MiB` VmRSS (`/proc/self/statm`)
     - 32 MiB burst reclaims immediately via `SYS_munmap` (`< 16 MiB` after drop)
     - Mixed large (`> 64 KiB`) and medium (`4..64 KiB`, 4 MiB quarantine) reclamation
     - 8-thread cross-thread allocator + `Task` pool stress (0 corruption, bounded RSS)
  5. Native AArch64 `tests/prod_alloc/test_region_tryvec.gl`:
     - `std/region.gl` alignment, linear `RegionLease`, 1-store `reset()`, `Region.checked`
     - 100,000 HTTP/gRPC-style allocation benchmark: `Region` vs heap `Vec` (`> 10x` speedup)
     - `std/try_vec.gl` hostile 100 GiB `Content-Length` rejection, `Overflow`/`ExceedsBudget`/`OutOfMemory`
     - 8-thread `Task` concurrent `Region` + `TryVec` stress
  6. Regression checks on existing `tests/run/s4_region.gl` and `tests/runtime_mt/test_alloc_mt.gl`.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

OWNED_GL_FILES = [
    "godelc/mach/ir/rt_a64.gl",
    "godelc/codegen/x86_rt.gl",
    "std/region.gl",
    "std/vec.gl",
    "tests/prod_alloc/stress_rss.gl",
    "tests/prod_alloc/test_region_tryvec.gl",
]


def run_cmd(cmd, label, cwd=ROOT, timeout=300):
    t0 = time.monotonic()
    print(f"=== {label} ===", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    dt = time.monotonic() - t0
    if proc.stdout:
        for line in proc.stdout.rstrip().splitlines():
            print(f"  {line}", flush=True)
    if proc.returncode != 0:
        print(f"FAIL: {label} exited with code {proc.returncode} ({dt:.2f}s)", flush=True)
        sys.exit(proc.returncode)
    print(f"OK: {label} ({dt:.2f}s)\n", flush=True)
    return proc.stdout


def main():
    parser = argparse.ArgumentParser(description="Run P3 Production Memory Management test suite")
    parser.add_argument("--godel", default=os.environ.get("GODEL", ""), help="Path to upgraded godel compiler binary")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="godel-prod-alloc-") as tmp:
        tmp_path = Path(tmp)

        if args.godel:
            godel = Path(args.godel).resolve()
            if not godel.is_file():
                print(f"FAIL: specified compiler does not exist: {godel}", file=sys.stderr)
                sys.exit(2)
        else:
            seed = ROOT / "bin" / "godel"
            if not seed.is_file():
                print(f"FAIL: seed compiler not found at {seed}", file=sys.stderr)
                sys.exit(2)
            godel = tmp_path / "godel_stage1"
            run_cmd(
                [str(seed), "build", "godelc/cli/godel.gl", "-o", str(godel)],
                "Build fresh godel compiler with upgraded rt_a64.gl",
            )

        # 1. Canonical formatting check
        run_cmd(
            [str(godel), "fmt", "--check", *OWNED_GL_FILES],
            "godel fmt --check on all owned .gl files",
        )

        # 2. Full gkernel verification (--no-cache) of std/region.gl and std/vec.gl
        prove_out = run_cmd(
            [str(godel), "prove", "--no-cache", "std/region.gl", "std/vec.gl"],
            "godel prove --no-cache std/region.gl std/vec.gl",
        )
        if "std/region.gl: PROVED" not in prove_out or "std/vec.gl: PROVED" not in prove_out:
            print("FAIL: expected PROVED output for both std/region.gl and std/vec.gl", file=sys.stderr)
            sys.exit(1)

        # 3. Compile & run stress_rss.gl
        stress_bin = tmp_path / "stress_rss"
        run_cmd(
            [str(godel), "build", "--no-cache", "tests/prod_alloc/stress_rss.gl", "-o", str(stress_bin)],
            "Compile tests/prod_alloc/stress_rss.gl",
        )
        run_cmd([str(stress_bin)], "Run stress_rss (4GiB churn < 24MiB RSS + immediate munmap + 8T MT)")

        # 4. Compile & run test_region_tryvec.gl
        rtv_bin = tmp_path / "test_region_tryvec"
        run_cmd(
            [str(godel), "build", "--no-cache", "tests/prod_alloc/test_region_tryvec.gl", "-o", str(rtv_bin)],
            "Compile tests/prod_alloc/test_region_tryvec.gl",
        )
        run_cmd([str(rtv_bin)], "Run test_region_tryvec (Region 100k bench + TryVec hostile 100GiB + 8T Task)")

        # 5. Regression: existing Region.checked & 8-thread alloc_mt
        s4_bin = tmp_path / "s4_region"
        run_cmd(
            [str(godel), "build", "--no-cache", "tests/run/s4_region.gl", "-o", str(s4_bin)],
            "Compile regression tests/run/s4_region.gl",
        )
        run_cmd([str(s4_bin)], "Run regression tests/run/s4_region.gl")

        mt_bin = tmp_path / "test_alloc_mt"
        run_cmd(
            [str(godel), "build", "--no-cache", "tests/runtime_mt/test_alloc_mt.gl", "-o", str(mt_bin)],
            "Compile regression tests/runtime_mt/test_alloc_mt.gl",
        )
        run_cmd([str(mt_bin)], "Run regression tests/runtime_mt/test_alloc_mt.gl")

    print("ALL P3 PRODUCTION MEMORY MANAGEMENT TESTS PASSED (100%).", flush=True)


if __name__ == "__main__":
    main()
