#!/usr/bin/env python3
"""Task V4.1 verification runner:
1. Compiles `tests/verif_a64_enc/test_a64_enc.gl` with `GODEL` (default `./bin/godel`).
2. Runs the encoder/decoder round-trip suite + planted-mutation negative tests.
3. Extracts the entire `.text` section of `GODEL` (the compiled self-hosted `godel`
   binary itself — ~15 MB / ~3.9M 32-bit ARM64 instruction words!) and certifies
   100.0% of its instruction words via `godelc/verify/a64_decode_cert.gl`'s
   `a64_certify_text_bytes` (`0` unknown/corrupted words).
"""

import os
import struct
import subprocess
import sys
import tempfile
import time


def extract_elf64_text(elf_path: str) -> bytes:
    with open(elf_path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise RuntimeError(f"{elf_path}: expected ELF64 little-endian binary")
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != 183:  # EM_AARCH64
        raise RuntimeError(f"{elf_path}: expected EM_AARCH64 (183), got {e_machine}")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, _sh_type, _sh_flags, _sh_addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, off
        )
        end = data.index(b"\0", shstr_off + sh_name)
        name = data[shstr_off + sh_name : end]
        if name == b".text":
            return data[sh_offset : sh_offset + sh_size]
    raise RuntimeError(f"{elf_path}: .text section not found")


def main() -> int:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    godel = os.environ.get("GODEL", os.path.join(repo_root, "bin", "godel"))
    godel = os.path.abspath(godel)
    if not os.path.isfile(godel):
        print(f"ERROR: godel binary not found at {godel}", file=sys.stderr)
        return 1

    test_gl = os.path.join(repo_root, "tests", "verif_a64_enc", "test_a64_enc.gl")
    with tempfile.TemporaryDirectory(prefix="verif_a64_enc_") as tmp:
        exe = os.path.join(tmp, "test_a64_enc")
        t0 = time.time()
        build = subprocess.run(
            [godel, "build", "--no-cache", "-o", exe, test_gl],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        if build.returncode != 0:
            print("ERROR: failed to build test_a64_enc.gl", file=sys.stderr)
            print(build.stdout, file=sys.stderr)
            print(build.stderr, file=sys.stderr)
            return 1
        print(f"[build] test_a64_enc compiled in {time.time() - t0:.2f}s")

        # Extract entire `.text` section of `godel` (e.g. `./s2`)
        text_bytes = extract_elf64_text(godel)
        assert len(text_bytes) > 0 and len(text_bytes) % 4 == 0
        expected_words = len(text_bytes) // 4
        text_path = os.path.join(tmp, "godel.text.bin")
        with open(text_path, "wb") as f:
            f.write(text_bytes)
        print(
            f"[extract] {godel} .text: {len(text_bytes):,} bytes "
            f"({expected_words:,} 32-bit ARM64 instruction words)"
        )

        # Run compiled certifier across unit tests + 100% of `godel`'s `.text`
        t1 = time.time()
        run = subprocess.run(
            [exe, text_path],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        dt = time.time() - t1
        print(run.stdout.strip())
        if run.stderr.strip():
            print(run.stderr.strip(), file=sys.stderr)
        if run.returncode != 0:
            print(f"ERROR: test_a64_enc exited with {run.returncode}", file=sys.stderr)
            return 1

        expected_marker = f"CERTIFIED_WORDS={expected_words}"
        if expected_marker not in run.stdout or "ALL_A64_ENC_CERT_PASS" not in run.stdout:
            print(f"ERROR: missing expected certification output ({expected_marker})", file=sys.stderr)
            return 1
        print(
            f"[PASS] Certified 100.0% ({expected_words:,}/{expected_words:,}) of "
            f"{os.path.basename(godel)} .text words bit-identically in {dt:.2f}s!"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
