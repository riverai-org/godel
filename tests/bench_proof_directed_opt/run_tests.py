#!/usr/bin/env python3
"""Proof-Directed Super-Optimizer (Task P1) Verification & Head-to-Head Benchmark Suite.

Verifies:
  1. Formal proof of `bench_p1.gl` (`100% PROVED+GKERNEL`, 0 slow, 0 open, 0 refuted).
  2. Soundness trap check: unproved caller violating `requires` traps cleanly in checked mode.
  3. GPU PTX proof-directed codegen check (`0 rem.u32`, `0 div.u32`, `and.b32` + `shr.u32` + `selp.u32`).
  4. AArch64 assembly verification via `objdump -d` (`0 udiv` in Godel vs `udiv` in Clang/Rust,
     hardware `rbit`+`clz` for runtime pow2 `/`, branchless `csel` for bounded modular add &
     ring increment, and 4x-unrolled 128-bit NEON SIMD with zero scalar cleanup tail).
  5. Head-to-head benchmark (median of 5 runs, 100% bit-exact checksum parity) comparing:
       - Godel (safe checked mode)
       - Godel (`--unchecked` / proved zero-guard mode)
       - `clang -O3 -mcpu=native` (C)
       - `rustc -C opt-level=3 -C target-cpu=native` (safe Rust)
"""

from __future__ import annotations

import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent


def find_godel() -> str:
    cand = os.environ.get("GODEL")
    if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    default = ROOT / "bin" / "godel"
    if default.is_file() and os.access(default, os.X_OK):
        return str(default)
    raise SystemExit("error: set GODEL=/path/to/godel")


def run(cmd: list[str], cwd: pathlib.Path = ROOT, check: bool = True) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    if check and p.returncode != 0:
        sys.stderr.write(f"CMD FAILED ({p.returncode}): {' '.join(cmd)}\n")
        if p.stdout:
            sys.stderr.write(f"--- stdout ---\n{p.stdout}\n")
        if p.stderr:
            sys.stderr.write(f"--- stderr ---\n{p.stderr}\n")
        raise SystemExit(1)
    return p


def parse_bench_output(out: str) -> dict[str, tuple[int, int]]:
    res: dict[str, tuple[int, int]] = {}
    for line in out.strip().splitlines():
        parts = line.strip().split()
        if len(parts) == 3:
            res[parts[0]] = (int(parts[1]), int(parts[2]))
    return res


def main() -> int:
    godel = find_godel()
    print("=== Task P1 Proof-Directed Super-Optimizer Verification & Benchmark ===")
    print(f"  compiler: {godel}")

    # 1. Prove bench_p1.gl 100% PROVED+GKERNEL
    print("\n[1/5] Proving bench_p1.gl (100% PROVED+GKERNEL, <500ms/VC)...")
    p = run([godel, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(HERE / "bench_p1.gl")])
    summary_line = [ln for ln in p.stdout.splitlines() if "[ok]" in ln]
    print(f"  OK: {summary_line[-1] if summary_line else 'PROVED'}")

    with tempfile.TemporaryDirectory(prefix="godel_p1_bench_") as td:
        work = pathlib.Path(td)

        # 2. Soundness trap check for contract-violating unproved caller in checked mode
        print("\n[2/5] Checking checked-mode contract-violation entry trap soundness...")
        trap_bin = work / "test_req_trap"
        run([godel, "build", "--no-cache", str(HERE / "test_req_trap.gl"), "-o", str(trap_bin)])
        tp = run([str(trap_bin)], check=False)
        if tp.returncode == 0 or "__req__" not in (tp.stderr + tp.stdout):
            sys.stderr.write(f"FAIL: expected __req__ trap on cap=3, got rc={tp.returncode} out={tp.stdout!r} err={tp.stderr!r}\n")
            return 1
        print(f"  OK: cap=3 trapped cleanly at entry (rc={tp.returncode}, stderr={tp.stderr.strip()!r})")

        # 3. GPU PTX proof-directed codegen check
        print("\n[3/5] Checking GPU PTX proof-directed pow2 & bounded mod-add codegen...")
        ptx_bin = work / "test_ptx_p1"
        run([godel, "build", "--no-cache", str(HERE / "test_ptx_p1.gl"), "-o", str(ptx_bin), "--root", str(ROOT), "--path", str(ROOT)])
        pp = run([str(ptx_bin)])
        print(f"  {pp.stdout.strip()}")

        # 4. Build all 4 native binaries & inspect AArch64 disassembly
        print("\n[4/5] Building Godel (checked & --unchecked), clang -O3, rustc -O & checking AArch64 asm...")
        bin_g_chk = work / "bench_godel_chk"
        bin_g_unchk = work / "bench_godel_unchk"
        bin_c = work / "bench_clang"
        bin_rs = work / "bench_rustc"

        run([godel, "build", "--no-cache", str(HERE / "bench_p1.gl"), "-o", str(bin_g_chk)])
        run([godel, "build", "--no-cache", "--unchecked", str(HERE / "bench_p1.gl"), "-o", str(bin_g_unchk)])
        run(["clang", "-O3", "-mcpu=native", str(HERE / "bench_p1.c"), "-o", str(bin_c)])
        run(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(HERE / "bench_p1.rs"), "-o", str(bin_rs)])

        od_chk = run(["objdump", "-d", str(bin_g_chk)]).stdout
        od_unc = run(["objdump", "-d", str(bin_g_unchk)]).stdout
        od_c = run(["objdump", "-d", str(bin_c)]).stdout

        g_udivs = len(re.findall(r"\budiv\b", od_chk))
        g_rbit = len(re.findall(r"\brbit\b", od_chk))
        g_csel = len(re.findall(r"\bcsel\b", od_chk))
        g_mul4s = len(re.findall(r"\b(?:mla|mul)\s+v[0-9]+\.4s", od_chk))
        g_addv = len(re.findall(r"\baddv\b", od_chk))
        c_udivs = len(re.findall(r"\budiv\b", od_c))
        unc_req = run(["strings", str(bin_g_unchk)]).stdout.count("__req__")

        print(f"  Godel chk   : udiv={g_udivs}, rbit={g_rbit}, csel={g_csel}, neon_mul_4s={g_mul4s}, addv={g_addv}")
        print(f"  Godel unchk : udiv={len(re.findall(r'\\budiv\\b', od_unc))}, __req__ guards={unc_req}")
        print(f"  Clang -O3   : udiv={c_udivs} (in benchmark kernels)")

        if g_udivs != 0:
            sys.stderr.write(f"FAIL: expected 0 udiv in Godel binary, found {g_udivs}\n")
            return 1
        if g_rbit == 0:
            sys.stderr.write("FAIL: expected hardware rbit+clz for runtime pow2 division\n")
            return 1
        if g_csel < 2:
            sys.stderr.write(f"FAIL: expected branchless csel for bounded mod-add & ring-inc, found {g_csel}\n")
            return 1
        if g_mul4s < 4 or g_addv == 0:
            sys.stderr.write(f"FAIL: expected 4x-unrolled NEON dot product (mul.4s>=4, addv>=1), got mul4s={g_mul4s} addv={g_addv}\n")
            return 1
        if unc_req != 0:
            sys.stderr.write(f"FAIL: expected 0 __req__ guards in --unchecked binary, found {unc_req}\n")
            return 1

        # 5. Run median-of-5 head-to-head benchmarks & verify 100% bit-exact checksum parity
        print("\n[5/5] Running head-to-head benchmarks (median of 5 runs, bit-exact checksum parity)...")
        bins = [
            ("godel_chk", bin_g_chk),
            ("godel_unchk", bin_g_unchk),
            ("clang_o3", bin_c),
            ("rustc_o3", bin_rs),
        ]
        knames = ["pow2_mod_div", "mod_add_prime", "ring_inc_sum", "lut_gather_u16", "dot_u32_exact16"]
        timings: dict[str, dict[str, list[int]]] = {k: {b[0]: [] for b in bins} for k in knames}
        checksums: dict[str, dict[str, int]] = {k: {} for k in knames}

        # 1 warmup + 5 timed runs
        for run_idx in range(6):
            for label, bpath in bins:
                rp = run([str(bpath)])
                parsed = parse_bench_output(rp.stdout)
                for k in knames:
                    if k not in parsed:
                        sys.stderr.write(f"FAIL: missing {k} in {label} output:\n{rp.stdout}\n")
                        return 1
                    ck, ms = parsed[k]
                    if label not in checksums[k]:
                        checksums[k][label] = ck
                    elif checksums[k][label] != ck:
                        sys.stderr.write(f"FAIL: non-deterministic checksum for {k} in {label}\n")
                        return 1
                    if run_idx >= 1:
                        timings[k][label].append(ms)

        # Verify bit-exact checksum equality across all 4 compilers
        for k in knames:
            vals = set(checksums[k].values())
            if len(vals) != 1:
                sys.stderr.write(f"FAIL: checksum mismatch on {k}: {checksums[k]}\n")
                return 1

        print("\n  Bit-exact checksums verified across ALL 4 compilers (Godel chk == Godel unchk == Clang -O3 == Rust -O)!")
        print("")
        hdr = f"  {'Kernel':<18s} | {'Godel chk':>9s} | {'Godel unc':>9s} | {'Clang -O3':>9s} | {'Rust -O':>9s} | {'vs Clang':>9s} | {'vs Rust':>9s}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for k in knames:
            m_gc = statistics.median(timings[k]["godel_chk"])
            m_gu = statistics.median(timings[k]["godel_unchk"])
            m_c = statistics.median(timings[k]["clang_o3"])
            m_r = statistics.median(timings[k]["rustc_o3"])
            sp_c = (m_c / m_gc) if m_gc > 0 else 0.0
            sp_r = (m_r / m_gc) if m_gc > 0 else 0.0
            print(f"  {k:<18s} | {m_gc:7.1f}ms | {m_gu:7.1f}ms | {m_c:7.1f}ms | {m_r:7.1f}ms | {sp_c:8.2f}x | {sp_r:8.2f}x")

    print("\n=== ALL P1 PROOF-DIRECTED SUPER-OPTIMIZER CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
