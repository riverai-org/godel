#!/usr/bin/env python3
"""Regression, safety, and liblz4 bidirectional cross-compat test suite for `std/lz4.gl`."""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
TEST_GL = Path(__file__).resolve().parent / "test_lz4_fast.gl"
BENCH_DIR = ROOT / "bench" / "stdlib_vs_external"


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout.decode(errors='replace')}\n"
            f"STDERR:\n{proc.stderr.decode(errors='replace')}"
        )
    return proc


def main() -> int:
    print("[1/4] Formatting & strict linting std/lz4.gl and test_lz4_fast.gl...")
    for f in [str(ROOT / "std" / "lz4.gl"), str(TEST_GL)]:
        run_cmd([GODEL, "fmt", "--check", f])
        run_cmd([GODEL, "lint", "--strict", f])

    print("[2/4] Proving std/lz4.gl and test_lz4_fast.gl (0 open, 0 slow <= 500ms)...")
    r_prove = run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(ROOT / "std" / "lz4.gl")])
    print(" ", r_prove.stdout.decode().strip())
    r_prove_t = run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(TEST_GL)])
    print(" ", r_prove_t.stdout.decode().strip())

    with tempfile.TemporaryDirectory(prefix="godel_lz4_fast_test_") as td:
        tmp = Path(td)
        print("[3/4] Running test_lz4_fast.gl in Checked and Unchecked modes...")
        b_chk = tmp / "test_lz4_fast_chk"
        b_unc = tmp / "test_lz4_fast_unc"
        run_cmd([GODEL, "build", str(TEST_GL), "-o", str(b_chk)])
        run_cmd([GODEL, "build", "--unchecked", str(TEST_GL), "-o", str(b_unc)])
        for label, b in [("checked", b_chk), ("unchecked", b_unc)]:
            out = run_cmd([str(b)]).stdout.decode().strip()
            assert "PASS stdlib_lz4_fast" in out, f"missing PASS marker in {label}: {out}"
            print(f"  [{label:9s}] {out}")

        print("[4/4] Verifying bidirectional Godel <-> liblz4 compat across diverse corpora...")
        ext = tmp / "ext_bench"
        run_cmd([
            "clang++", "-O3", str(BENCH_DIR / "ext_bench.cpp"),
            "/lib/aarch64-linux-gnu/libz.so.1", "-lzstd", "/lib/aarch64-linux-gnu/liblz4.so.1",
            "-lcrypto", "/lib/aarch64-linux-gnu/libjson-c.so.5", "/lib/aarch64-linux-gnu/libfastjson.so.4",
            "-o", str(ext),
        ])
        gcomp = tmp / "bench_compress_chk"
        run_cmd([GODEL, "build", str(BENCH_DIR / "bench_compress.gl"), "-o", str(gcomp)])

        rng = random.Random(42)
        corpora: list[tuple[str, bytes]] = [
            ("ovl_periods_1_15", b"".join(bytes((65 + (i % p)) for i in range(4096)) for p in range(1, 16))),
            ("u16_small_32k", (b'{"k":"val","n":12345,"ok":true}\n' * 1024)[:32768]),
            ("u32_large_128k", (b'{"service":"edge","lat":1.23,"tags":["a","b","c"]}\n' * 2600)),
            ("random_70k", rng.randbytes(70000)),
        ]
        for name, raw in corpora:
            pin = tmp / f"{name}.bin"
            pin.write_bytes(raw)
            g_lz4 = tmp / f"{name}.g.lz4"
            c_lz4 = tmp / f"{name}.c.lz4"
            g_from_c = tmp / f"{name}.gfc.bin"
            c_from_g = tmp / f"{name}.cfg.bin"
            run_cmd([str(gcomp), "dump", "lz4", str(pin), str(g_lz4)])
            run_cmd([str(ext), "dump", "unlz4", str(g_lz4), str(c_from_g), str(len(raw))])
            assert c_from_g.read_bytes() == raw, f"Godel -> liblz4 mismatch on {name}"
            run_cmd([str(ext), "dump", "lz4", str(pin), str(c_lz4)])
            run_cmd([str(gcomp), "dump", "unlz4", str(c_lz4), str(g_from_c), str(len(raw))])
            assert g_from_c.read_bytes() == raw, f"liblz4 -> Godel mismatch on {name}"
            print(f"  [compat] {name:18s}: PASS (raw={len(raw)} B, godel={g_lz4.stat().st_size} B, liblz4={c_lz4.stat().st_size} B)")

    print("ALL STDLIB_LZ4_FAST GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
