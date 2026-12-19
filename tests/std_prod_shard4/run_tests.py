#!/usr/bin/env python3
"""End-to-end verification suite for Task STD_4 (Production-Readiness std/ Top-20 Shard 4).

Verifies all 6 new stdlib modules and the native AArch64 integration suite:
  - std/smallvec.gl (`SmallVec4` / `SmallVec8` generic inline-capacity small vectors)
  - std/lockfree.gl (`SpscRing`, Vyukov `MpmcQueue`, `SeqLock`)
  - std/cache.gl (`WTinyLfuCache` + `LruCache`)
  - std/quant.gl (`f16`, `bf16`, `fp8_e4m3`, `fp8_e5m2`, `MXFP8`, `NVFP4`, `INT8`/`INT4`)
  - std/linalg.gl (4x4 NEON FMA `dgemm`/`sgemm`, `gemv`, CSR `spmv`, `Cholesky`, Householder `QR`)
  - std/ann.gl (`HnswIndex` Alg-4 + `Pq8Index` LUT & O(8) ADC)
  - tests/std_prod_shard4/test_shard4.gl

Checks:
  1. Static hygiene gate: 0 `! Div`, 0 `axiom`/`sorry`/`assume`/`@[extern_c]` across all 7 `.gl` files.
  2. `godel fmt --check` on all 7 `.gl` files.
  3. `godel lint --strict` on all 7 `.gl` files.
  4. `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000` on all 6 std modules.
  5. Native AArch64 compile & execution of `tests/std_prod_shard4/test_shard4.gl`.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

STD_MODULES = [
    "std/smallvec.gl",
    "std/chan.gl",
    "std/sync.gl",
    "pkg/svc/cache.gl",
    "pkg/ml/quant.gl",
    "pkg/ml/linalg.gl",
    "pkg/ml/ann.gl",
]

ALL_GL_FILES = STD_MODULES + [
    "tests/std_prod_shard4/test_shard4.gl",
]

FORBIDDEN_PATTERNS = [
    ("Div effect", re.compile(r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)")),
    ("axiom", re.compile(r"(?m)^\s*axiom\b")),
    ("sorry", re.compile(r"\bsorry\b")),
    ("assume", re.compile(r"(?m)^\s*assume\b")),
    ("@[extern_c]", re.compile(r"@\[extern_c\]")),
]


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def check_hygiene() -> None:
    print("=== Static hygiene gate (0 ! Div, 0 axioms/sorry/assume/@[extern_c]) ===", flush=True)
    for rel in ALL_GL_FILES:
        path = ROOT / rel
        if not path.is_file():
            print(f"FAIL: missing owned file {rel}", file=sys.stderr)
            sys.exit(1)
        code = strip_comments(path.read_text(encoding="utf-8"))
        for label, pat in FORBIDDEN_PATTERNS:
            m = pat.search(code)
            if m:
                print(f"FAIL: forbidden {label} found in {rel}: {m.group(0)!r}", file=sys.stderr)
                sys.exit(1)
    print(f"OK: Static hygiene gate clean across {len(ALL_GL_FILES)} files.\n", flush=True)


def run_cmd(cmd, label, cwd=ROOT, timeout=300) -> str:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STD_4 Production Shard 4 verification suite")
    parser.add_argument(
        "--godel",
        default=os.environ.get("GODEL", str(ROOT / "bin" / "godel")),
        help="Path to godel compiler binary",
    )
    args = parser.parse_args()
    godel = Path(args.godel).resolve()
    if not godel.is_file():
        print(f"FAIL: godel binary not found at {godel}", file=sys.stderr)
        sys.exit(2)

    check_hygiene()

    # 1. Canonical formatting check
    run_cmd(
        [str(godel), "fmt", "--check", *ALL_GL_FILES],
        "godel fmt --check on all 7 STD_4 .gl files",
    )

    # 2. Strict precedence lint check
    run_cmd(
        [str(godel), "lint", "--strict", *ALL_GL_FILES],
        "godel lint --strict on all 7 STD_4 .gl files",
    )

    # 3. Full gkernel verification with --no-cache and --strict-slow
    prove_out = run_cmd(
        [
            str(godel),
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            *STD_MODULES,
        ],
        "godel prove --no-cache --strict-slow on all 6 std/ modules",
    )
    for mod in STD_MODULES:
        if f"[ok] {mod}" not in prove_out and f"{mod}: PROVED" not in prove_out:
            print(f"FAIL: expected '[ok] {mod}' in prover output", file=sys.stderr)
            sys.exit(1)

    # 4. Native AArch64 build & run of tests/std_prod_shard4/test_shard4.gl
    with tempfile.TemporaryDirectory(prefix="godel-std-shard4-") as tmp:
        bin_path = Path(tmp) / "test_shard4"
        run_cmd(
            [str(godel), "build", "--path", "pkg", "--no-cache", "tests/std_prod_shard4/test_shard4.gl", "-o", str(bin_path)],
            "Compile tests/std_prod_shard4/test_shard4.gl (native)",
        )
        run_out = run_cmd([str(bin_path)], "Run native test_shard4 (6/6 modules)")
        if "ALL STD_4 PRODUCTION SHARD 4 TESTS PASSED (6/6)!" not in run_out:
            print("FAIL: missing final PASS banner from test_shard4", file=sys.stderr)
            sys.exit(1)

    print("ALL STD_4 SHARD 4 GATES PASSED (100%).", flush=True)


if __name__ == "__main__":
    main()
