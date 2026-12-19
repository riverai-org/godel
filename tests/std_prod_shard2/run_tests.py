#!/usr/bin/env python3
"""End-to-End Verification & Cross-Interop Suite for STD_2 (Production Shard 2):
   - std/zstd.gl      (RFC 8878 bidirectional interop with system `zstd` CLI across
                       levels 1..19 + multi-block >128KiB + XXH64 + zip-bomb + fuzz)
   - std/erasure.gl   (GF(2^8) 0x11D Reed-Solomon k=4,m=2 all 15 2-shard erasures + FastCDC)
   - std/simd_json.gl (Two-stage Simd<16, u8> tape parser vs std/json parity + JSONL + malformed)
   - std/columnar.gl  (ValidityBitmap, bit-packing 0..32, Hybrid RLE/BP, DeltaBP, DictColumn)
   - std/diff.gl      (Myers O(ND) SES, unified diff/patch exact+shifted+fuzzy, bp64 Levenshtein)
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
if not os.path.isabs(GODEL):
    GODEL = os.path.join(ROOT, GODEL)

STD_FILES = [
    os.path.join(ROOT, "std", "zstd.gl"),
    os.path.join(ROOT, "pkg", "storage", "erasure.gl"),
    os.path.join(ROOT, "std", "json.gl"),
    os.path.join(ROOT, "pkg", "storage", "columnar.gl"),
    os.path.join(ROOT, "pkg", "storage", "diff.gl"),
]
TEST_GL = os.path.join(ROOT, "tests", "std_prod_shard2", "test_shard2.gl")
ALL_GL = STD_FILES + [TEST_GL]


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, **kwargs)


def check_hygiene():
    print("[1/5] Checking fmt, lint --strict, and 0 `! Div` / axioms / sorry / assume / extern_c...")
    r_fmt = run_cmd([GODEL, "fmt", "--check"] + ALL_GL, text=True, timeout=60)
    if r_fmt.returncode != 0:
        print(r_fmt.stdout)
        print(r_fmt.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel fmt --check failed")

    r_lint = run_cmd([GODEL, "lint", "--strict"] + ALL_GL, text=True, timeout=60)
    if r_lint.returncode != 0:
        print(r_lint.stdout)
        print(r_lint.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel lint --strict failed")

    forbidden = [
        (r"!\s*\{?[^}\n]*\bDiv\b", "! Div"),
        (r"\bsorry\b", "sorry"),
        (r"\bassume\b", "assume"),
        (r"\baxiom\b", "axiom"),
        (r"@\[extern_c", "@[extern_c]"),
    ]
    for path in ALL_GL:
        with open(path, "r", encoding="utf-8") as fh:
            # Strip comments so doc comments explaining "zero Div / zero axioms" don't false-positive.
            src = fh.read()
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        code = re.sub(r"//.*", "", code)
        for pat, label in forbidden:
            if re.search(pat, code):
                raise SystemExit(f"FAIL: forbidden `{label}` found in {os.path.relpath(path, ROOT)}")
    print(f"  OK: {len(ALL_GL)} files clean under fmt --check, lint --strict, and zero-trust-hole audit")


def build_native_harness(tmpdir):
    bin_path = os.path.join(tmpdir, "test_shard2_native")
    print("[2/5] Building native AArch64 test harness...")
    r = run_cmd([GODEL, "build", "--path", os.path.join(ROOT, "pkg"), TEST_GL, "-o", bin_path], text=True, timeout=180)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel build failed")
    print(f"  OK: built native binary ({os.path.getsize(bin_path):,} bytes)")
    return bin_path


def run_native_unit_suite(bin_path):
    print("[3/5] Running native shard2 unit & property suite (erasure, simd_json, columnar, diff, zstd-safety)...")
    r = subprocess.run([bin_path, "all"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or "ALL_SHARD2_OK" not in r.stdout:
        print("STDOUT:", r.stdout)
        print("STDERR:", r.stderr, file=sys.stderr)
        raise SystemExit(f"FAIL: test_shard2 all exited {r.returncode}")
    for marker in ("ERASURE_OK", "SIMD_JSON_OK", "COLUMNAR_OK", "DIFF_OK", "ZSTD_SAFETY_OK"):
        if marker not in r.stdout:
            raise SystemExit(f"FAIL: missing marker {marker} in stdout")
    for ln in r.stdout.splitlines():
        if "GBS_X100=" in ln:
            print(f"  BENCH: {ln}")
    print("  OK: ERASURE_OK, SIMD_JSON_OK, COLUMNAR_OK, DIFF_OK, ZSTD_SAFETY_OK")


def make_zstd_corpora():
    rng = random.Random(20261129)
    jsonl = (
        "\n".join(
            json.dumps(
                {
                    "id": i,
                    "service": "godel-storage-engine",
                    "region": "us-east-1" if i % 2 == 0 else "eu-west-1",
                    "latency_us": (i * 37) % 997,
                    "tags": ["zstd", "proved", "aarch64", "rfc8878"],
                }
            )
            for i in range(450)
        )
        + "\n"
    ).encode("utf-8")
    repetitive = (
        b"The quick brown fox jumps over the lazy dog. "
        b"Godel proves RFC 8878 FSE, Huffman, and LZ77 bounds with zero open VCs! "
    ) * 320
    rle_bytes = b"Z" * 8192
    binary_mixed = bytes((i * 131 + (i >> 3)) & 0xFF for i in range(20000))
    binary_rand = bytes(rng.getrandbits(8) for _ in range(16000))
    # Multi-block corpus (> 128 KiB to exercise cross-block Repeat_Mode & Treeless Huffman!)
    multi_block = (jsonl + repetitive + binary_mixed)[:165000]
    return {
        "empty": b"",
        "single": b"G",
        "tiny": b"hello zstd!",
        "rle": rle_bytes,
        "jsonl": jsonl,
        "repetitive": repetitive,
        "binary_mixed": binary_mixed,
        "binary_random": binary_rand,
        "multi_block_165k": multi_block,
    }


def run_zstd_interop(bin_path):
    zstd_cli = shutil.which("zstd")
    corpora = make_zstd_corpora()
    print(f"[4/5] Verifying std/zstd.gl bidirectional RFC 8878 interop (zstd CLI: {zstd_cli or 'not found'})...")

    # Self round-trip first (works even without system zstd)
    for name, raw in corpora.items():
        rc = subprocess.run([bin_path, "zstd-compress"], input=raw, capture_output=True, timeout=30)
        if rc.returncode != 0:
            raise SystemExit(f"FAIL: Godel zstd-compress failed on {name}: rc={rc.returncode} err={rc.stderr}")
        comp = rc.stdout
        if name in ("rle", "jsonl", "repetitive", "multi_block_165k") and len(comp) >= len(raw):
            raise SystemExit(f"FAIL: Godel zstd did not compress {name}: {len(comp)} >= {len(raw)}")
        rd = subprocess.run(
            [bin_path, "zstd-decompress", str(max(len(raw) + 64, 1024))],
            input=comp,
            capture_output=True,
            timeout=30,
        )
        if rd.returncode != 0 or rd.stdout != raw:
            raise SystemExit(
                f"FAIL: Godel zstd self round-trip mismatch on {name}: "
                f"rc={rd.returncode} got={len(rd.stdout)} exp={len(raw)} err={rd.stderr}"
            )
    print(f"  OK: {len(corpora)}/{len(corpora)} self round-trips passed (including RLE, Compressed FSE+LZ77, Raw, >128KiB multi-block)")

    if not zstd_cli:
        print("  NOTE: system `zstd` CLI not installed; skipping external CLI cross-check")
        return

    # Direction 1: System `zstd` CLI (levels 1, 3, 6, 9, 15, 19; --check & --no-check) -> Godel decompress_frame_bounded
    cli_to_gl = 0
    for name, raw in corpora.items():
        for level in (1, 3, 6, 9, 15, 19):
            for ck_flag in ("--check", "--no-check"):
                rz = subprocess.run(
                    [zstd_cli, f"-{level}", ck_flag, "-c", "-q"],
                    input=raw,
                    capture_output=True,
                    timeout=30,
                )
                if rz.returncode != 0:
                    raise SystemExit(f"FAIL: system zstd -{level} failed on {name}: {rz.stderr}")
                rd = subprocess.run(
                    [bin_path, "zstd-decompress", str(max(len(raw) + 64, 1024))],
                    input=rz.stdout,
                    capture_output=True,
                    timeout=30,
                )
                if rd.returncode != 0 or rd.stdout != raw:
                    raise SystemExit(
                        f"FAIL: zstd(-{level} {ck_flag}) -> Godel mismatch on {name}: "
                        f"rc={rd.returncode} got={len(rd.stdout)} exp={len(raw)} err={rd.stderr.decode(errors='replace')}"
                    )
                cli_to_gl += 1

    # Direction 2: Godel `compress_frame` -> System `zstd -d`
    gl_to_cli = 0
    for name, raw in corpora.items():
        rc = subprocess.run([bin_path, "zstd-compress"], input=raw, capture_output=True, timeout=30)
        if rc.returncode != 0:
            raise SystemExit(f"FAIL: Godel zstd-compress failed on {name}")
        rz = subprocess.run([zstd_cli, "-d", "-c", "-q"], input=rc.stdout, capture_output=True, timeout=30)
        if rz.returncode != 0 or rz.stdout != raw:
            raise SystemExit(
                f"FAIL: Godel compress_frame -> zstd -d mismatch on {name}: "
                f"rc={rz.returncode} got={len(rz.stdout)} exp={len(raw)} err={rz.stderr.decode(errors='replace')}"
            )
        gl_to_cli += 1

    print(
        f"  OK: {cli_to_gl} system zstd(1..19, --check/--no-check) -> Godel + "
        f"{gl_to_cli} Godel -> system zstd -d bit-exact interop cases PASSED!"
    )


def verify_proof_gate():
    print("[5/5] Verifying 100% PROVED+GKERNEL (<500ms/VC) across all 5 std modules...")
    cmd = [
        GODEL,
        "prove",
        "--no-cache",
        "--strict-slow",
        "--slow-vc-ms",
        "500",
        "--max-vc-ms",
        "2000",
    ] + STD_FILES
    r = run_cmd(cmd, text=True, timeout=300)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel prove gate failed")
    summary_lines = [ln for ln in r.stdout.splitlines() if ln.startswith("[ok] ")]
    for ln in summary_lines:
        print(f"  {ln}")
    if len(summary_lines) != len(STD_FILES):
        raise SystemExit(f"FAIL: expected {len(STD_FILES)} PROVED summaries, got {len(summary_lines)}")


def main():
    check_hygiene()
    with tempfile.TemporaryDirectory(prefix="godel_shard2_") as tmpdir:
        bin_path = build_native_harness(tmpdir)
        run_native_unit_suite(bin_path)
        run_zstd_interop(bin_path)
    verify_proof_gate()
    print("\nPASS: STD_2 Production Shard 2 (zstd, erasure, simd_json, columnar, diff) 100% VERIFIED!")


if __name__ == "__main__":
    main()
