#!/usr/bin/env python3
"""Verification & microbenchmark runner for Task O9a:
1. 5-engine bit-exact parity (`linrun`, `a64_chk`, `a64_unchk`, `x86_64`, `wasm32`)
   on `tests/verif_neon_sdot_tbl/test_parity.gl` covering `sdot`, `udot`, `tbl`,
   `umin`/`umax`/`smin`/`smax`, and `cnt`.
2. AArch64 encoder + `.text` decode certification (`test_enc_cert.gl`) across all
   new ARMv8.4/NEON instruction forms AND 100% of `bench_sdot_tbl`'s `.text`,
   confirming live hardware `sdot`, `udot`, `tbl`, `cnt`, and `min`/`max` emission.
3. Hardware microbenchmarks on Neoverse-V2 (`bench_sdot_tbl.gl` built `--unchecked`):
   - `sdot` INT8 GEMM (`>= 50.0 GOPS/s`, beating Clang `-O3`'s `34.75 GOPS/s`),
   - `tbl` GF(2^8) throughput (`>= 20.0 GB/s`),
   - `cnt` + `udot` popcount throughput (`>= 20.0 GB/s`).
"""

from __future__ import annotations

import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"


def extract_elf64_text(elf_path: pathlib.Path) -> bytes:
    data = elf_path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise RuntimeError(f"{elf_path}: expected ELF64 LE")
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != 183:
        raise RuntimeError(f"{elf_path}: expected EM_AARCH64 (183), got {e_machine}")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, _t, _f, _a, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", data, off)
        end = data.index(b"\0", shstr_off + sh_name)
        if data[shstr_off + sh_name : end] == b".text":
            return data[sh_offset : sh_offset + sh_size]
    raise RuntimeError(f"{elf_path}: .text section not found")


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


def run_5engine_parity(godel: str, tmp: pathlib.Path) -> None:
    src = HERE / "test_parity.gl"
    outputs: dict[str, str] = {}

    # 1. linrun
    rc, out, err = run_cmd([godel, "run", "--backend", "interp", str(src)])
    if rc != 0:
        raise RuntimeError(f"linrun failed (rc={rc}):\n{out}\n{err}")
    outputs["linrun"] = out

    # 2. a64 checked
    b_a64_chk = tmp / "parity_a64_chk"
    rc, out, err = run_cmd([godel, "build", "--no-cache", str(src), "-o", str(b_a64_chk)])
    if rc != 0:
        raise RuntimeError(f"a64_chk build failed:\n{out}\n{err}")
    rc, out, err = run_cmd([str(b_a64_chk)])
    if rc != 0:
        raise RuntimeError(f"a64_chk run failed:\n{out}\n{err}")
    outputs["a64_chk"] = out

    # 3. a64 unchecked
    b_a64_unchk = tmp / "parity_a64_unchk"
    rc, out, err = run_cmd([godel, "build", "--no-cache", "--unchecked", str(src), "-o", str(b_a64_unchk)])
    if rc != 0:
        raise RuntimeError(f"a64_unchk build failed:\n{out}\n{err}")
    rc, out, err = run_cmd([str(b_a64_unchk)])
    if rc != 0:
        raise RuntimeError(f"a64_unchk run failed:\n{out}\n{err}")
    outputs["a64_unchk"] = out

    # 4. x86_64 via qemu-x86_64
    b_x64 = tmp / "parity_x86_64"
    rc, out, err = run_cmd([godel, "build", "--no-cache", "--target", "x86_64-linux", str(src), "-o", str(b_x64)])
    if rc != 0:
        raise RuntimeError(f"x86_64 build failed:\n{out}\n{err}")
    rc, out, err = run_cmd(["qemu-x86_64", str(b_x64)])
    if rc != 0:
        raise RuntimeError(f"x86_64 run failed:\n{out}\n{err}")
    outputs["x86_64"] = out

    # 5. wasm32 via node
    b_wasm = tmp / "parity.wasm"
    rc, out, err = run_cmd([godel, "build", "--no-cache", "--target", "wasm32-wasi", str(src), "-o", str(b_wasm)])
    if rc != 0:
        raise RuntimeError(f"wasm32 build failed:\n{out}\n{err}")
    rc, out, err = run_cmd(["node", str(WASM_RUNNER), str(b_wasm)])
    if rc != 0:
        raise RuntimeError(f"wasm32 run failed:\n{out}\n{err}")
    outputs["wasm32"] = out

    ref = outputs["linrun"]
    for eng, val in outputs.items():
        if val != ref:
            raise RuntimeError(f"5-engine parity MISMATCH for {eng}:\n--- linrun ---\n{ref}\n--- {eng} ---\n{val}")
    print("[PASS] 5-engine parity (linrun == a64_chk == a64_unchk == x86_64 == wasm32):")
    for line in ref.strip().splitlines():
        print(f"       {line}")


def run_enc_cert_and_bench(godel: str, tmp: pathlib.Path) -> None:
    enc_src = HERE / "test_enc_cert.gl"
    bench_src = HERE / "bench_sdot_tbl.gl"
    enc_bin = tmp / "test_enc_cert"
    bench_bin = tmp / "bench_sdot_tbl"

    rc, out, err = run_cmd([godel, "build", "--no-cache", str(enc_src), "-o", str(enc_bin)])
    if rc != 0:
        raise RuntimeError(f"test_enc_cert build failed:\n{out}\n{err}")

    rc, out, err = run_cmd([godel, "build", "--no-cache", "--unchecked", str(bench_src), "-o", str(bench_bin)])
    if rc != 0:
        raise RuntimeError(f"bench_sdot_tbl build failed:\n{out}\n{err}")

    text_blob = tmp / "bench_sdot_tbl.text"
    text_blob.write_bytes(extract_elf64_text(bench_bin))

    rc, out, err = run_cmd([str(enc_bin), str(text_blob)])
    if rc != 0:
        raise RuntimeError(f"test_enc_cert failed:\n{out}\n{err}")
    print("[PASS] AArch64 NEON encoder + .text decode certifier:")
    for line in out.strip().splitlines():
        print(f"       {line}")

    for tok in ("SDOT=", "UDOT=", "TBL=", "CNT=", "MINMAX="):
        m = re.search(rf"{tok}(\d+)", out)
        if not m or int(m.group(1)) <= 0:
            raise RuntimeError(f"expected live emitted hardware instructions for {tok}, got: {out}")

    # Run microbenchmarks (best of 3 runs to filter transient scheduling jitter)
    best_gemm = 0.0
    best_tbl = 0.0
    best_pop = 0.0
    last_out = ""
    for _ in range(3):
        rc, out, err = run_cmd([str(bench_bin)])
        if rc != 0:
            raise RuntimeError(f"bench_sdot_tbl run failed:\n{out}\n{err}")
        last_out = out
        m_g = re.search(r"SDOT_GEMM_GOPS_X100=(\d+)", out)
        m_t = re.search(r"TBL_GF256_GBS_X100=(\d+)", out)
        m_p = re.search(r"CNT_POPCNT_GBS_X100=(\d+)", out)
        if not (m_g and m_t and m_p):
            raise RuntimeError(f"could not parse benchmark output:\n{out}")
        best_gemm = max(best_gemm, int(m_g.group(1)) / 100.0)
        best_tbl = max(best_tbl, int(m_t.group(1)) / 100.0)
        best_pop = max(best_pop, int(m_p.group(1)) / 100.0)

    print(
        f"[BENCH] sdot INT8 GEMM: {best_gemm:.2f} GOPS/s (gate >= 50.00 GOPS/s, clang -O3 = 34.75 GOPS/s)\n"
        f"[BENCH] tbl GF(2^8):    {best_tbl:.2f} GB/s (gate >= 20.00 GB/s)\n"
        f"[BENCH] cnt+udot popc:  {best_pop:.2f} GB/s (gate >= 20.00 GB/s)"
    )
    if best_gemm < 50.0:
        raise RuntimeError(f"sdot INT8 GEMM {best_gemm:.2f} GOPS/s < 50.0 GOPS/s gate!\n{last_out}")
    if best_tbl < 20.0:
        raise RuntimeError(f"tbl GF(2^8) {best_tbl:.2f} GB/s < 20.0 GB/s gate!\n{last_out}")
    if best_pop < 20.0:
        raise RuntimeError(f"cnt+udot popcount {best_pop:.2f} GB/s < 20.0 GB/s gate!\n{last_out}")


def main() -> int:
    godel = os.path.abspath(os.environ.get("GODEL", str(ROOT / "bin" / "godel")))
    if not os.path.isfile(godel):
        print(f"ERROR: godel binary not found at {godel}", file=sys.stderr)
        return 1
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="verif_neon_sdot_tbl_") as td:
        tmp = pathlib.Path(td)
        run_5engine_parity(godel, tmp)
        run_enc_cert_and_bench(godel, tmp)
    print(f"[PASS] verif_neon_sdot_tbl ALL CHECKS PASSED in {time.monotonic() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
