#!/usr/bin/env python3
"""End-to-end verification & runtime test suite for Task STD_3 (std/ Prod Shard 3):
  - std/http/{route,radix,sse,ws,extract}.gl
  - std/{kvstore,rate_limit,csv,uuid}.gl

Verifies:
  1. Zero `! Div`, zero `axiom`/`sorry`/`assume`/`@[extern_c]` in code.
  2. `godel fmt --check` & `godel lint --strict` across all owned `.gl` files.
  3. `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`
     -> 100% PROVED+GKERNEL (0 open, 0 refuted, 0 slow).
  4. Native execution of `tests/std_prod_shard3/test_shard3.gl`:
     - RFC 6455 WebSocket official accept vector (`s3pPLMBiTxaQ9kYGzzhZRbK+xOo=`),
       HTTP 101 upgrade response, NEON `Simd<16, u8>` XOR mask/unmask,
       7/16/64-bit frames, control frames & strict RFC 6455 rejection.
     - Compressed Radix Router LCP splitting, `:param`, `*wild`, backtracking,
       405 + `Allow:` header vs 404 vs 501 integration with `std/http/route.gl`.
     - Zero-alloc SSE multi-line encoder + rollback + byte-by-byte streaming
       `SseParser` + `[DONE]` sentinel.
     - Zero-copy HTTP extractors (Bearer, RFC 7617 Basic Auth, Cookies, Query,
       RFC 9110 Byte Range, Accept-Encoding `zstd`/`gzip`/`q=0`).
     - Pure WAL CRC32C torn-tail & bit-flip recovery AND real cross-process
       on-disk `KvStore` WAL crash recovery + auto-heal + `compact()` snapshot.
     - `GcraLimiter`, `HdrHistogram` p50/p95/p99/p999, `JumpConsistentHash`,
       and 65537-slot `MaglevRouter` balance & consistency.
     - SIMD RFC-4180 CSV & TSV round-trip, quoted commas/newlines/escaped quotes,
       header lookup, `field_i64`/`field_f64`/`field_str`.
     - RFC 9562 UUIDv4/v7 & 26-char Crockford Base32 ULID strict monotonicity,
       ASCII k-sortability, and format/parse round-trip.
"""

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

STD_MODULES = [
    "std/http/route.gl",
    "std/http/radix.gl",
    "std/http/sse.gl",
    "std/http/ws.gl",
    "std/http/extract.gl",
    "pkg/storage/kvstore.gl",
    "pkg/svc/rate_limit.gl",
    "std/csv.gl",
    "std/uuid.gl",
]

TEST_GL = "tests/std_prod_shard3/test_shard3.gl"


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


def strip_comments(src: str) -> str:
    # Remove block comments (/* ... */) and line comments (// ...)
    out = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    out = re.sub(r"//[^\n]*", "", out)
    return out


def audit_zero_div_and_trust():
    print("=== Static audit: 0 ! Div, 0 axioms/sorry/assume/@[extern_c] ===", flush=True)
    banned = [
        (r"!\s*Div\b", "! Div"),
        (r"\baxiom\b", "axiom"),
        (r"\bsorry\b", "sorry"),
        (r"\bassume\b", "assume"),
        (r"@\[extern_c", "@[extern_c]"),
    ]
    for rel in STD_MODULES:
        code = strip_comments((ROOT / rel).read_text())
        for pat, desc in banned:
            m = re.search(pat, code)
            if m:
                print(f"FAIL: found banned construct `{desc}` in {rel}", flush=True)
                sys.exit(1)
    print(f"OK: Audited {len(STD_MODULES)} modules — 0 ! Div, 0 axioms/sorry/assume/@[extern_c]\n", flush=True)


def main():
    godel_env = os.environ.get("GODEL", "")
    godel = Path(godel_env).resolve() if godel_env else (ROOT / "bin" / "godel")
    if not godel.is_file():
        print(f"FAIL: godel binary not found at {godel}", file=sys.stderr)
        sys.exit(2)

    audit_zero_div_and_trust()

    all_gl = STD_MODULES + [TEST_GL]
    run_cmd([str(godel), "fmt", "--check", *all_gl], "godel fmt --check (all 10 .gl files)")
    run_cmd([str(godel), "lint", "--strict", *all_gl], "godel lint --strict (all 10 .gl files)")
    run_cmd(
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
        "godel prove --no-cache --strict-slow (all 9 std modules -> 100% PROVED+GKERNEL)",
    )

    with tempfile.TemporaryDirectory(prefix="godel-shard3-") as tmp:
        tmp_path = Path(tmp)
        bin_path = tmp_path / "test_shard3"
        run_cmd(
            [str(godel), "build", "--path", "pkg", TEST_GL, "-o", str(bin_path)],
            "Build native test_shard3 executable",
        )

        # 1. Core functional & protocol test suite
        out = run_cmd([str(bin_path)], "Run test_shard3 native suite")
        for marker in [
            "PASS: websocket",
            "PASS: radix_router",
            "PASS: sse",
            "PASS: http_extract",
            "PASS: kvstore_wal_pure",
            "PASS: rate_limit",
            "PASS: csv",
            "PASS: uuid_ulid",
            "ALL_SHARD3_TESTS_PASSED",
        ]:
            if marker not in out:
                print(f"FAIL: missing expected marker `{marker}`", flush=True)
                sys.exit(1)

        # 2. Real cross-process on-disk KvStore WAL torn-tail crash recovery & compaction
        wal_path = tmp_path / "prod_kv.wal"
        out1 = run_cmd(
            [str(bin_path), "kv-phase1", str(wal_path)],
            "KvStore disk phase 1: durable puts, atomic WriteBatch, sorted scans",
        )
        assert "PASS: kvstore_disk_phase1" in out1
        assert wal_path.is_file() and wal_path.stat().st_size > 0

        # Simulate mid-write crash by appending a torn/corrupted frame onto the WAL file
        torn_tail = b"KVB1\xde\xad\xbe\xef\x40\x00\x00\x00\x02\x00\x00\x00\x01\x03\x00\x00\x00part"
        with open(wal_path, "ab") as f:
            f.write(torn_tail)
        print(f"Injected {len(torn_tail)}-byte torn tail into {wal_path}\n", flush=True)

        out2 = run_cmd(
            [str(bin_path), "kv-phase2", str(wal_path)],
            "KvStore disk phase 2: torn-tail recovery, WAL auto-heal, compact(), reopen",
        )
        assert "PASS: kvstore_disk_phase2" in out2

    print("ALL STD_3 VERIFICATION & RUNTIME GATES PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
