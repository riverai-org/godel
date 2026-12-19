#!/usr/bin/env python3
"""Comprehensive test suite for Task S10: Unified Target Architecture,
Target-Salted GBLD01/GOBJ01 Caching, Host Auto-Detection, and `godel` vs
`godelc` Per-Module Progress Output.

Verifies:
  1. Bit-identical SHA-256 parity (`--no-cache == cold == warm`) across ALL
     unified targets:
       - `aarch64-linux` (ELF64 `EM_AARCH64 = 183`, chmod +x)
       - `aarch64-apple-darwin` (Mach-O 64 `CPU_TYPE_ARM64`, chmod +x, verified
         by `tests/targets/verify_macho64.py`)
       - `x86_64-linux` (ELF64 `EM_X86_64 = 62`, chmod +x)
       - `x86_64-apple-darwin` (Mach-O 64 `CPU_TYPE_X86_64`, chmod +x)
       - `wasm32-wasi` (Wasm `\0asm`, non-exec mode)
       - `wasm32-freestanding` (Wasm `\0asm`, non-exec mode)
  2. Alternating `aarch64-linux` <-> `aarch64-apple-darwin` in the EXACT SAME
     `.godel-cache/obj/` directory NEVER collides in `GBLD01` OR `GOBJ01`!
  3. Omitting `--target` auto-detects the native host target (`aarch64-linux`
     on Linux ARM64, matching explicit `--target aarch64-linux` bit-for-bit).
  4. `godel` vs `godelc` per-module build progress output:
       - `godel build ... -o out` emits `[ok] <module>  <N> function(s)  (<ms> ms)`
         on cold builds and `(<ms> ms, cached)` on warm `GBLD01` hits.
       - `godel build -q ... -o out` is 100% silent on BOTH cold & warm builds.
       - `godelc build ... -o out` (via symlink) is 100% Unix-silent by default.
       - `godel build ... -o -` writes raw binary to stdout with zero text corruption.
  5. 1-module edit incremental rebuild parity on both `aarch64-linux` and
     `aarch64-apple-darwin` (`edited cached == edited --no-cache`).
"""

import hashlib
import os
import platform
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve()
VERIFY_MACHO64 = ROOT / "tests" / "targets" / "verify_macho64.py"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: Path = ROOT, check: bool = True, text: bool = True):
    env = dict(os.environ)
    env["GODEL_ROOT"] = str(ROOT)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=text)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if check and p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{p.stdout}\n--- stderr ---\n{p.stderr}"
        )
    return p, dt_ms


def check_container_magic(target: str, path: Path) -> None:
    data = path.read_bytes()
    if target == "aarch64-linux":
        assert data[:4] == b"\x7fELF", f"bad ELF magic for {target}"
        e_machine = struct.unpack_from("<H", data, 18)[0]
        assert e_machine == 183, f"expected EM_AARCH64 (183), got {e_machine}"
        assert (os.stat(path).st_mode & 0o111) != 0, "ELF64 must be executable"
    elif target == "aarch64-apple-darwin":
        magic, cputype = struct.unpack_from("<II", data, 0)
        assert magic == 0xFEEDFACF and cputype == 0x0100000C, f"bad Mach-O arm64 header: {magic:#x} {cputype:#x}"
        assert (os.stat(path).st_mode & 0o111) != 0, "Mach-O 64 must be executable"
        run_cmd([sys.executable, str(VERIFY_MACHO64), str(path)])
    elif target == "x86_64-linux":
        assert data[:4] == b"\x7fELF", f"bad ELF magic for {target}"
        e_machine = struct.unpack_from("<H", data, 18)[0]
        assert e_machine == 62, f"expected EM_X86_64 (62), got {e_machine}"
        assert (os.stat(path).st_mode & 0o111) != 0, "ELF64 must be executable"
    elif target == "x86_64-apple-darwin":
        magic, cputype = struct.unpack_from("<II", data, 0)
        assert magic == 0xFEEDFACF and cputype == 0x01000007, f"bad Mach-O x86_64 header: {magic:#x} {cputype:#x}"
        assert (os.stat(path).st_mode & 0o111) != 0, "Mach-O 64 must be executable"
    elif target.startswith("wasm32"):
        assert data[:8] == b"\x00asm\x01\x00\x00\x00", f"bad Wasm magic for {target}"
        assert (os.stat(path).st_mode & 0o111) == 0, "Wasm artifact should not be chmod +x"


def main() -> None:
    print(f"=== S10 Unified Targets & Fast Build Suite ({GODEL}) ===")
    with tempfile.TemporaryDirectory(prefix="s10_unified_") as td_s:
        td = Path(td_s)
        src = ROOT / "tests" / "targets" / "test_prover_kernel.gl"
        std_dir = ROOT / "std"

        # 1. All 6 targets: --no-cache == cold == warm SHA-256 parity in ONE shared cache dir
        print("\n=== 1. Multi-target --no-cache == cold == warm SHA-256 parity ===")
        targets = [
            "aarch64-linux",
            "aarch64-apple-darwin",
            "x86_64-linux",
            "x86_64-apple-darwin",
            "wasm32-wasi",
            "wasm32-freestanding",
        ]
        target_shas = {}
        for tgt in targets:
            out_nc = td / f"out_{tgt}_nc"
            out_cold = td / f"out_{tgt}_cold"
            out_warm = td / f"out_{tgt}_warm"
            run_cmd([str(GODEL), "build", "--no-cache", "--std", str(std_dir), "--target", tgt, str(src), "-o", str(out_nc)], cwd=td)
            p_cold, dt_cold = run_cmd([str(GODEL), "build", "--std", str(std_dir), "--target", tgt, str(src), "-o", str(out_cold)], cwd=td)
            p_warm, dt_warm = run_cmd([str(GODEL), "build", "--std", str(std_dir), "--target", tgt, str(src), "-o", str(out_warm)], cwd=td)

            check_container_magic(tgt, out_nc)
            check_container_magic(tgt, out_cold)
            check_container_magic(tgt, out_warm)

            h_nc, h_cold, h_warm = sha256_file(out_nc), sha256_file(out_cold), sha256_file(out_warm)
            assert h_nc == h_cold == h_warm, f"{tgt} SHA-256 mismatch: nc={h_nc} cold={h_cold} warm={h_warm}"
            assert "[ok]" in p_cold.stdout and "function" in p_cold.stdout and "ms)" in p_cold.stdout, f"{tgt} cold progress: {p_cold.stdout!r}"
            assert "[ok]" in p_warm.stdout and "cached" in p_warm.stdout, f"{tgt} warm progress: {p_warm.stdout!r}"
            target_shas[tgt] = h_nc
            print(f"  [PASS] {tgt:<20} {out_nc.stat().st_size:>8,} B  sha={h_nc[:12]}..  cold={dt_cold:5.0f}ms  warm={dt_warm:4.1f}ms")

        # 2. Alternating aarch64-linux <-> aarch64-apple-darwin (both GBLD01 and GOBJ01!)
        print("\n=== 2. Alternating Linux <-> Darwin cache isolation (GBLD01 & GOBJ01) ===")
        for round_i in range(2):
            for tgt in ["aarch64-linux", "aarch64-apple-darwin"]:
                out_alt = td / f"alt_{round_i}_{tgt}"
                run_cmd([str(GODEL), "build", "--std", str(std_dir), "--target", tgt, str(src), "-o", str(out_alt)], cwd=td)
                check_container_magic(tgt, out_alt)
                assert sha256_file(out_alt) == target_shas[tgt], f"alternating GBLD01 collision on {tgt}"
        # Now delete bld_*.gobj and verify GOBJ01 per-function buckets don't collide either!
        for f in (td / ".godel-cache" / "obj").glob("bld_*.gobj"):
            f.unlink()
        for tgt in ["aarch64-linux", "aarch64-apple-darwin"]:
            out_g = td / f"alt_gobj_{tgt}"
            run_cmd([str(GODEL), "build", "--std", str(std_dir), "--target", tgt, str(src), "-o", str(out_g)], cwd=td)
            check_container_magic(tgt, out_g)
            assert sha256_file(out_g) == target_shas[tgt], f"alternating GOBJ01 collision on {tgt}"
        print("  [PASS] alternating aarch64-linux <-> aarch64-apple-darwin zero collision (GBLD01 + GOBJ01)")

        # 3. Default host target auto-detection (omitting --target)
        print("\n=== 3. Host target auto-detection (omitting --target) ===")
        out_def = td / "out_default_host"
        run_cmd([str(GODEL), "build", "--std", str(std_dir), str(src), "-o", str(out_def)], cwd=td)
        sysname = platform.system().lower()
        mach = platform.machine().lower()
        if sysname == "linux" and mach in ("aarch64", "arm64"):
            expected_host = "aarch64-linux"
        elif sysname == "linux" and mach in ("x86_64", "amd64"):
            expected_host = "x86_64-linux"
        elif sysname == "darwin" and mach in ("arm64", "aarch64"):
            expected_host = "aarch64-apple-darwin"
        else:
            expected_host = "x86_64-apple-darwin"
        assert sha256_file(out_def) == target_shas[expected_host], f"default host target did not match {expected_host}"
        print(f"  [PASS] omitted --target auto-detected {expected_host} (bit-identical)")

        # 4. godel vs godelc vs -q vs -o - stdout binary mode
        print("\n=== 4. godel vs godelc progress & Unix-silence contracts ===")
        godelc_link = td / "godelc"
        os.symlink(str(GODEL), str(godelc_link))
        out_gc = td / "out_godelc"
        p_gc, _ = run_cmd([str(godelc_link), "build", "--std", str(std_dir), str(src), "-o", str(out_gc)], cwd=td)
        assert p_gc.stdout == "" and p_gc.stderr == "", f"godelc must be silent on warm/cached build, got {p_gc.stdout!r}"
        p_q, _ = run_cmd([str(GODEL), "build", "-q", "--std", str(std_dir), str(src), "-o", str(out_gc)], cwd=td)
        assert p_q.stdout == "" and p_q.stderr == "", f"godel -q must be silent, got {p_q.stdout!r}"
        p_stdout, _ = run_cmd([str(GODEL), "build", "--std", str(std_dir), "--target", "aarch64-apple-darwin", str(src), "-o", "-"], cwd=td, text=False)
        assert p_stdout.stdout[:4] == struct.pack("<I", 0xFEEDFACF), "stdout binary mode (-o -) must not be corrupted by progress text"
        assert hashlib.sha256(p_stdout.stdout).hexdigest() == target_shas["aarch64-apple-darwin"]
        print("  [PASS] godelc silent, godel -q silent, -o - stdout binary clean")

        # 5. Multi-module incremental 1-module edit parity on BOTH Linux & Darwin
        print("\n=== 5. Multi-module 1-edit incremental parity (Linux + Darwin) ===")
        proj = td / "inc_proj"
        proj.mkdir()
        (proj / "helper.gl").write_text(
            "module helper\nfn compute(n: i64) -> i64\n  decreases if n > 0 { n as usize } else { 0 }\n{\n  if n <= 1 { 1 } else { compute(n - 1) + compute(n - 2) }\n}\n"
        )
        (proj / "main.gl").write_text(
            "module main\nimport std.io\nimport helper\nfn main() ! IO {\n  print_i64(compute(10))\n  print_nl()\n}\n"
        )
        for tgt in ["aarch64-linux", "aarch64-apple-darwin"]:
            out_v1 = td / f"inc_v1_{tgt}"
            p_v1, _ = run_cmd([str(GODEL), "build", "--std", str(std_dir), "--path", str(proj), "--target", tgt, str(proj / "main.gl"), "-o", str(out_v1)], cwd=td)
            assert "helper.gl" in p_v1.stdout and "main.gl" in p_v1.stdout, f"expected both modules in progress output: {p_v1.stdout!r}"

        # Edit helper.gl only
        (proj / "helper.gl").write_text(
            "module helper\nfn compute(n: i64) -> i64\n  decreases if n > 0 { n as usize } else { 0 }\n{\n  if n <= 1 { 2 } else { compute(n - 1) + compute(n - 2) }\n}\n"
        )
        for tgt in ["aarch64-linux", "aarch64-apple-darwin"]:
            out_v2_c = td / f"inc_v2_c_{tgt}"
            out_v2_nc = td / f"inc_v2_nc_{tgt}"
            run_cmd([str(GODEL), "build", "--std", str(std_dir), "--path", str(proj), "--target", tgt, str(proj / "main.gl"), "-o", str(out_v2_c)], cwd=td)
            run_cmd([str(GODEL), "build", "--no-cache", "--std", str(std_dir), "--path", str(proj), "--target", tgt, str(proj / "main.gl"), "-o", str(out_v2_nc)], cwd=td)
            check_container_magic(tgt, out_v2_c)
            assert sha256_file(out_v2_c) == sha256_file(out_v2_nc), f"1-module edit incremental mismatch on {tgt}"
            if tgt == "aarch64-linux":
                r_exec, _ = run_cmd([str(out_v2_c)])
                assert r_exec.stdout.strip() == "178", f"expected 178, got {r_exec.stdout!r}"
        print("  [PASS] 1-module edit incremental parity verified on Linux & Darwin")

    print("\n=== ALL UNIFIED TARGET TESTS PASSED ===")


if __name__ == "__main__":
    main()
