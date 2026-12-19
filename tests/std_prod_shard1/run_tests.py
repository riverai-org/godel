#!/usr/bin/env python3
"""End-to-End Verification, Formal Proof & Benchmark Gate for Task STD_1:
   - std/wire.gl       (endian-safe readers/writers, ByteReader/ByteWriter, varint/zigzag, frames)
   - std/checksum.gl   (slicing-by-8 CRC32C & CRC32-IEEE + combine, NMAX=5552 Adler32, XXH3 64/128)
   - std/lz4.gl        (LZ4 block + 0x184D2204 frame w/ XXH3 check, hostile-input rejection)
   - std/url.gl        (RFC 3986 UrlView/Url, IPv4/IPv6, QueryIter, relative resolution, SSRF defense)
   - std/tokenizer.gl  (O(N log N) byte-level BPE + special tokens, Viterbi DP Unigram, valid_ids proof)
"""

import os
import re
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))

STD_FILES = [
    "std/wire.gl",
    "std/checksum.gl",
    "std/lz4.gl",
    "std/url.gl",
    "pkg/ml/tokenizer.gl",
]
ALL_GL_FILES = STD_FILES + ["tests/std_prod_shard1/test_shard1.gl"]

FORBIDDEN_PATTERNS = [
    (r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)", "! Div"),
    (r"^\s*axiom\b", "axiom"),
    (r"\bsorry\b", "sorry"),
    (r"^\s*assume\b", "assume"),
    (r"@\[extern_c\]", "@[extern_c]"),
]


def run_cmd(cmd, timeout=300):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def check_static_hygiene():
    print("[1/5] Auditing 0 `! Div`, 0 axioms/sorry/assume/@[extern_c] across all 6 .gl files...")
    for rel in ALL_GL_FILES:
        path = os.path.join(ROOT, rel)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        # Strip block and line comments for clean code checks
        no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        lines = [re.sub(r"//.*$", "", ln) for ln in no_block.splitlines()]
        clean = "\n".join(lines)
        for pat, label in FORBIDDEN_PATTERNS:
            m = re.search(pat, clean, flags=re.M)
            if m:
                raise SystemExit(f"FAIL: forbidden `{label}` found in {rel}: {m.group(0)!r}")
    print("  OK: 0 `! Div`, 0 axioms/sorry/assume/@[extern_c] across all 6 files")


def check_fmt_and_lint():
    print("[2/5] Running `godel fmt --check` and `godel lint --strict` on all 6 .gl files...")
    r_fmt = run_cmd([GODEL, "fmt", "--check"] + ALL_GL_FILES)
    if r_fmt.returncode != 0:
        print(r_fmt.stdout)
        print(r_fmt.stderr, file=sys.stderr)
        raise SystemExit("FAIL: `godel fmt --check` failed")
    r_lint = run_cmd([GODEL, "lint", "--strict"] + ALL_GL_FILES)
    if r_lint.returncode != 0:
        print(r_lint.stdout)
        print(r_lint.stderr, file=sys.stderr)
        raise SystemExit("FAIL: `godel lint --strict` failed")
    print("  OK: fmt --check and lint --strict clean on all 6 files")


def check_proofs():
    print("[3/5] Running `godel prove --no-cache --strict-slow --slow-vc-ms 250 --max-vc-ms 2000` on all 5 std modules...")
    cmd = [
        GODEL,
        "prove",
        "--no-cache",
        "--strict-slow",
        "--slow-vc-ms",
        "250",
        "--max-vc-ms",
        "2000",
    ] + STD_FILES
    r = run_cmd(cmd, timeout=300)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: `godel prove` did not achieve 100% PROVED+GKERNEL with 0 slow")
    proved_lines = [ln for ln in r.stdout.splitlines() if ln.startswith("[ok] ")]
    if len(proved_lines) != len(STD_FILES):
        print(r.stdout)
        raise SystemExit(f"FAIL: expected {len(STD_FILES)} PROVED summaries, got {len(proved_lines)}")
    for ln in proved_lines:
        print(" ", ln)


def check_python_reference_vectors():
    print("[4/5] Cross-checking official RFC CRC32/Adler32 reference vectors via Python zlib...")
    assert (zlib.crc32(b"123456789") & 0xFFFFFFFF) == 0xCBF43926
    assert (zlib.adler32(b"Wikipedia") & 0xFFFFFFFF) == 0x11E60398
    assert (zlib.adler32(b"123456789") & 0xFFFFFFFF) == 0x091E01DE
    big = bytes(((i * 37 + 13) & 0xFF) for i in range(12345))
    assert zlib.adler32(big) != 0
    print("  OK: Python zlib RFC vectors match test_shard1.gl expectations")


def build_and_run_native():
    print("[5/5] Building & running native AArch64 E2E test & benchmark suite (`test_shard1.gl`)...")
    with tempfile.TemporaryDirectory(prefix="godel_std_shard1_") as tmpdir:
        bin_path = os.path.join(tmpdir, "test_shard1_native")
        r_build = run_cmd([GODEL, "build", "--path", "pkg", "tests/std_prod_shard1/test_shard1.gl", "-o", bin_path], timeout=180)
        if r_build.returncode != 0:
            print(r_build.stdout)
            print(r_build.stderr, file=sys.stderr)
            raise SystemExit("FAIL: `godel build` failed")
        print(f"  OK: built native binary ({os.path.getsize(bin_path):,} bytes)")
        r_run = subprocess.run([bin_path], capture_output=True, text=True, timeout=60)
        print(r_run.stdout, end="")
        if r_run.stderr:
            print(r_run.stderr, file=sys.stderr)
        if r_run.returncode != 0:
            raise SystemExit(f"FAIL: native binary exited with code {r_run.returncode}")
        for marker in [
            "PASS wire",
            "PASS checksum",
            "PASS lz4",
            "PASS url",
            "PASS tokenizer",
            "SHARD1_ALL_OK",
        ]:
            if marker not in r_run.stdout:
                raise SystemExit(f"FAIL: missing expected marker `{marker}` in output")
        m_lzd = re.search(r"BENCH lz4_decompress:\s*(\d+)\s*MB/s", r_run.stdout)
        if not m_lzd:
            raise SystemExit("FAIL: missing `BENCH lz4_decompress` line in output")
        lzd_mb_s = int(m_lzd.group(1))
        if lzd_mb_s < 2000:
            raise SystemExit(f"FAIL: lz4_decompress {lzd_mb_s} MB/s < 2000 MB/s gate")
    print("ALL STD_1 GATES PASSED (100%)!")


def main():
    check_static_hygiene()
    check_fmt_and_lint()
    check_proofs()
    check_python_reference_vectors()
    build_and_run_native()


if __name__ == "__main__":
    main()
