#!/usr/bin/env python3
"""End-to-end verification of the unified cached & 12-worker parallel
Apple Silicon macOS (`aarch64-apple-darwin`) Mach-O 64 backend (`S10`).

Verifies:
  1. All `tests/targets/*.gl` programs compile via `--target aarch64-apple-darwin`
     and pass strict `tests/targets/verify_macho64.py` (16 KiB segment alignment,
     `LC_MAIN`, `svc #0x80` stub, every relocation in bounds, every 4 KiB SHA-256
     `LC_CODE_SIGNATURE` page hash exact).
  2. SHA-256 bit-for-bit parity: `--no-cache` == cold-cache == warm `GBLD01`
     cache == `GOBJ01`-only stitch (after removing `bld_*.gobj`).
  3. Target alias canonicalization (`arm64-darwin`, `aarch64-apple-darwin`,
     `macos-arm64`, `macho64`) all hit the exact same `GBLD01` cache entry and
     produce bit-identical Mach-O 64 binaries.
  4. `--ident` isolation (`com.godel.alpha` vs `com.godel.beta`) produces
     distinct, valid Mach-O 64 binaries with zero cache collision.
  5. Tamper check: flipping 1 bit inside `__text` is rejected by
     `verify_macho64.py`.
"""

import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve()
VERIFY_MACHO64 = ROOT / "tests" / "targets" / "verify_macho64.py"

TARGET_TESTS = [
    "test_arith_rec",
    "test_structs_match",
    "test_vec_slice_str",
    "test_floats",
    "test_prover_kernel",
    "test_wasi_heap_args",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: Path = ROOT, check: bool = True):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if check and p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{p.stdout}\n--- stderr ---\n{p.stderr}"
        )
    return p, dt_ms


def find_macho_text_fileoff(data: bytes) -> int:
    _, _, _, _, ncmds, _, _, _ = struct.unpack_from("<IIIIIIII", data, 0)
    off = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        if cmd == 0x19:
            segname_b, _, _, _, _, _, _, nsects, _ = struct.unpack_from("<16sQQQQIIII", data, off + 8)
            if segname_b.split(b"\x00", 1)[0] == b"__TEXT":
                soff = off + 72
                for _ in range(nsects):
                    sectname_b, _, _, _, s_off, _, _, _, _ = struct.unpack_from("<16s16sQQIIIII", data, soff)
                    if sectname_b.split(b"\x00", 1)[0] == b"__text":
                        return s_off
                    soff += 80
        off += cmdsize
    raise AssertionError("__TEXT,__text section not found in Mach-O binary")


def verify_macho(path: Path) -> None:
    run_cmd([sys.executable, str(VERIFY_MACHO64), str(path)])


def main() -> None:
    print(f"=== S10 macOS Mach-O 64 Unified Backend Suite ({GODEL}) ===")
    with tempfile.TemporaryDirectory(prefix="s10_macos_macho_") as td_s:
        td = Path(td_s)

        # 1. All tests/targets/*.gl programs: --no-cache == cold == warm == GOBJ01-only
        print("\n=== 1. Multi-program Mach-O 64 validation & cache parity ===")
        for name in TARGET_TESTS:
            src = ROOT / "tests" / "targets" / f"{name}.gl"
            out_nc = td / f"{name}.nc.macho"
            out_cold = td / f"{name}.cold.macho"
            out_warm = td / f"{name}.warm.macho"
            out_gobj = td / f"{name}.gobj.macho"
            ident = f"com.godel.{name}"

            run_cmd(
                [str(GODEL), "build", "--no-cache", "--std", str(ROOT / "std"), "--target", "aarch64-apple-darwin", "--ident", ident, str(src), "-o", str(out_nc)],
                cwd=td,
            )
            verify_macho(out_nc)

            _, dt_cold = run_cmd(
                [str(GODEL), "build", "--std", str(ROOT / "std"), "--target", "aarch64-apple-darwin", "--ident", ident, str(src), "-o", str(out_cold)],
                cwd=td,
            )
            p_warm, dt_warm = run_cmd(
                [str(GODEL), "build", "--std", str(ROOT / "std"), "--target", "aarch64-apple-darwin", "--ident", ident, str(src), "-o", str(out_warm)],
                cwd=td,
            )
            assert "cached" in p_warm.stdout, f"expected cached progress line on warm hit, got: {p_warm.stdout!r}"

            # Remove Level-1 bld_*.gobj to exercise Level-2 GOBJ01 per-function stitch
            for f in (td / ".godel-cache" / "obj").glob("bld_*.gobj"):
                f.unlink()
            _, dt_gobj = run_cmd(
                [str(GODEL), "build", "--std", str(ROOT / "std"), "--target", "aarch64-apple-darwin", "--ident", ident, str(src), "-o", str(out_gobj)],
                cwd=td,
            )

            h_nc = sha256_file(out_nc)
            h_cold = sha256_file(out_cold)
            h_warm = sha256_file(out_warm)
            h_gobj = sha256_file(out_gobj)
            assert h_nc == h_cold == h_warm == h_gobj, (
                f"SHA-256 mismatch on {name}: nc={h_nc} cold={h_cold} warm={h_warm} gobj={h_gobj}"
            )
            assert (os.stat(out_warm).st_mode & 0o111) != 0, f"{out_warm} must be executable"
            print(
                f"  [PASS] {name}: {out_nc.stat().st_size:,} B sha={h_nc[:12]}.. "
                f"cold={dt_cold:.0f}ms gobj={dt_gobj:.0f}ms warm={dt_warm:.0f}ms"
            )

        # 2. Target alias canonicalization (arm64-darwin == aarch64-apple-darwin == macos-arm64 == macho64)
        print("\n=== 2. Target alias canonicalization & GBLD01 sharing ===")
        src0 = ROOT / "tests" / "targets" / "test_prover_kernel.gl"
        ref_out = td / "alias_ref"
        run_cmd(
            [str(GODEL), "build", "--std", str(ROOT / "std"), "--target", "aarch64-apple-darwin", str(src0), "-o", str(ref_out)],
            cwd=td,
        )
        ref_sha = sha256_file(ref_out)
        for alias in ["arm64-darwin", "arm64-apple-darwin", "darwin-arm64", "macos-arm64", "macho64"]:
            a_out = td / f"alias_{alias}"
            p_a, dt_a = run_cmd(
                [str(GODEL), "build", "--std", str(ROOT / "std"), "--target", alias, str(src0), "-o", str(a_out)],
                cwd=td,
            )
            assert sha256_file(a_out) == ref_sha, f"alias {alias} diverged from canonical aarch64-apple-darwin"
            assert "cached" in p_a.stdout, f"alias {alias} should hit shared GBLD01 cache: {p_a.stdout!r}"
            print(f"  [PASS] alias {alias} -> shared GBLD01 hit in {dt_a:.1f}ms")

        # 3. --ident isolation (zero cache collision)
        print("\n=== 3. --ident cache isolation ===")
        out_id1 = td / "ident_alpha"
        out_id2 = td / "ident_beta"
        run_cmd(
            [str(GODEL), "build", "--std", str(ROOT / "std"), "--target", "aarch64-apple-darwin", "--ident", "com.godel.alpha", str(src0), "-o", str(out_id1)],
            cwd=td,
        )
        run_cmd(
            [str(GODEL), "build", "--std", str(ROOT / "std"), "--target", "aarch64-apple-darwin", "--ident", "com.godel.beta", str(src0), "-o", str(out_id2)],
            cwd=td,
        )
        verify_macho(out_id1)
        verify_macho(out_id2)
        assert sha256_file(out_id1) != sha256_file(out_id2), "--ident must salt Mach-O GBLD01 cache"
        assert b"com.godel.alpha\x00" in out_id1.read_bytes()
        assert b"com.godel.beta\x00" in out_id2.read_bytes()
        print("  [PASS] --ident alpha/beta isolated & verified")

        # 4. Tamper check
        print("\n=== 4. CodeDirectory SHA-256 tamper rejection ===")
        tamper = td / "tampered.macho"
        raw = bytearray(out_id1.read_bytes())
        text_off = find_macho_text_fileoff(bytes(raw))
        raw[text_off + 4] ^= 0x01
        tamper.write_bytes(bytes(raw))
        p_t, _ = run_cmd([sys.executable, str(VERIFY_MACHO64), str(tamper)], check=False)
        assert p_t.returncode != 0, "verify_macho64.py must reject 1-bit __text tamper"
        assert "SHA-256 mismatch" in p_t.stderr, f"expected SHA-256 tamper failure, got: {p_t.stderr!r}"
        print("  [PASS] 1-bit flip in __text rejected by verify_macho64.py (SHA-256 mismatch)")

    print("\n=== ALL MACOS MACH-O 64 TESTS PASSED ===")


if __name__ == "__main__":
    main()
