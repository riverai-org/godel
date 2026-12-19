#!/usr/bin/env python3
"""End-to-End Verification & Interop Suite for Task P6:
   - std/process.gl  (real POSIX subprocess execution over raw Linux syscalls)
   - std/signal.gl   (SIGPIPE -> EPIPE survival + live SIGTERM ShutdownToken drain)
   - std/gzip.gl     (bidirectional RFC 1951/1952 interop with Python gzip level 1..9,
                      10 MB Zip-Bomb rejection at 65536 bytes, CRC32/ISIZE tamper
                      rejection, and Round 0 vs Round 1 throughput benchmark)
"""

import gzip
import io
import json
import os
import random
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
TEST_GL = os.path.join(ROOT, "tests", "prod_os_gzip", "test_os_gzip.gl")


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, **kwargs)


def build_native_harness(tmpdir):
    bin_path = os.path.join(tmpdir, "test_os_gzip_native")
    print("[1/6] Building native AArch64 test harness...")
    r = run_cmd([GODEL, "build", TEST_GL, "-o", bin_path], text=True, timeout=180)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel build failed")
    print(f"  OK: built native AArch64 binary ({os.path.getsize(bin_path):,} bytes)")
    return bin_path


def test_process_e2e(bin_path):
    print("[2/6] Verifying std/process.gl (echo, tr small+128KiB pipe, env, exit 42, ENOENT)...")
    r = subprocess.run([bin_path, "proc-e2e"], capture_output=True, text=True, timeout=30)
    if r.returncode != 0 or "PROC_E2E_OK" not in r.stdout:
        print("STDOUT:", r.stdout)
        print("STDERR:", r.stderr)
        raise SystemExit(f"FAIL: proc-e2e exited {r.returncode}")
    print("  OK: /bin/echo, /usr/bin/tr (small & 128 KiB piped stdin->stdout), /usr/bin/env, exit 42 + stderr, ENOENT")


def test_signal_e2e(bin_path):
    print("[3/6] Verifying std/signal.gl (SIGPIPE -> EPIPE on closed socket + live SIGTERM drain)...")
    # Part A: Open loopback TCP server that accepts and immediately closes with RST/FIN
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)

    def accept_and_close():
        try:
            conn, _ = srv.accept()
            conn.close()
        except Exception:
            pass

    t = threading.Thread(target=accept_and_close, daemon=True)
    t.start()
    r = subprocess.run([bin_path, "sigpipe-e2e", str(port)], capture_output=True, text=True, timeout=15)
    t.join(timeout=2)
    srv.close()
    if r.returncode != 0 or "SIGPIPE_E2E_OK" not in r.stdout:
        print("STDOUT:", r.stdout)
        print("STDERR:", r.stderr)
        raise SystemExit(f"FAIL: sigpipe-e2e exited {r.returncode} (signal death if < 0)")
    print("  OK: SIGPIPE ignored — closed pipe & closed TCP socket returned EPIPE cleanly (zero SIGPIPE death)")

    # Part B: Spawn child in sigterm-drain mode, wait for READY <pid>, send real SIGTERM!
    p = subprocess.Popen(
        [bin_path, "sigterm-drain"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready_line = p.stdout.readline().strip()
        m = re.match(r"^READY (\d+)$", ready_line)
        if not m:
            raise SystemExit(f"FAIL: expected 'READY <pid>', got {ready_line!r}")
        child_pid = int(m.group(1))
        assert child_pid == p.pid, (child_pid, p.pid)
        t0 = time.monotonic()
        os.kill(child_pid, signal.SIGTERM)
        rest_out, err = p.communicate(timeout=5)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if p.returncode != 0 or "DRAINED sig=15 count=1" not in rest_out:
            print("STDOUT:", rest_out)
            print("STDERR:", err)
            raise SystemExit(f"FAIL: sigterm-drain exited {p.returncode}")
        print(f"  OK: live SIGTERM (pid={child_pid}) flipped ShutdownToken & drained cleanly in {elapsed_ms:.2f} ms ({rest_out.strip()})")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def make_corpora():
    rng = random.Random(20261129)
    jsonl_lines = [
        json.dumps(
            {
                "id": i,
                "service": "godel-grpc-gateway",
                "method": "/v1.Storage/BatchWrite",
                "status": "OK" if i % 7 else "RETRY",
                "latency_us": (i * 17) % 1000,
                "tags": ["arm64", "proved", "gzip"],
            }
        )
        for i in range(400)
    ]
    jsonl = ("\n".join(jsonl_lines) + "\n").encode("utf-8")
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "Godel proves memory safety, bit-reader bounds, and Zip-Bomb limits in gkernel! "
    ).encode("utf-8") * 250
    binary_mixed = bytes((i * 131 + (i >> 3)) & 0xFF for i in range(16384))
    binary_rand = bytes(rng.getrandbits(8) for _ in range(12000))
    return {
        "empty": b"",
        "single": b"G",
        "jsonl": jsonl,
        "text": text,
        "binary_mixed": binary_mixed,
        "binary_random": binary_rand,
    }


def test_gzip_bidirectional_interop(bin_path):
    print("[4/6] Verifying std/gzip.gl bidirectional interop with Python gzip (levels 1..9 + FNAME/FEXTRA/FHCRC)...")
    corpora = make_corpora()

    # Direction 1: Python gzip.compress(level=1..9) -> Godel gzip_decompress_bounded
    py_to_gl_cases = 0
    for name, raw in corpora.items():
        for level in range(1, 10):
            gz = gzip.compress(raw, compresslevel=level, mtime=0)
            r = subprocess.run(
                [bin_path, "gzip-decompress", str(max(len(raw) + 64, 1024))],
                input=gz,
                capture_output=True,
                timeout=15,
            )
            if r.returncode != 0 or r.stdout != raw:
                raise SystemExit(
                    f"FAIL: Python(lvl={level}) -> Godel mismatch on {name}: "
                    f"rc={r.returncode} got={len(r.stdout)} exp={len(raw)} stderr={r.stderr.decode(errors='replace')}"
                )
            py_to_gl_cases += 1

    # Also test RFC 1952 optional header fields: FNAME + FCOMMENT + FEXTRA + FHCRC
    sample = corpora["jsonl"][:2048]
    raw_deflate = zlib.compressobj(level=6, wbits=-15)
    body = raw_deflate.compress(sample) + raw_deflate.flush()
    extra = b"GP\x02\x00OK"
    fname = b"telemetry.jsonl\x00"
    fcomment = b"godel-p6-header-test\x00"
    flg = 0x02 | 0x04 | 0x08 | 0x10  # FHCRC | FEXTRA | FNAME | FCOMMENT
    hdr = bytes([0x1F, 0x8B, 8, flg, 0, 0, 0, 0, 0, 3]) + struct.pack("<H", len(extra)) + extra + fname + fcomment
    hdr += struct.pack("<H", zlib.crc32(hdr) & 0xFFFF)
    trailer = struct.pack("<II", zlib.crc32(sample) & 0xFFFFFFFF, len(sample) & 0xFFFFFFFF)
    full_hdr_gz = hdr + body + trailer
    assert gzip.decompress(full_hdr_gz) == sample
    r = subprocess.run([bin_path, "gzip-decompress", "8192"], input=full_hdr_gz, capture_output=True, timeout=15)
    if r.returncode != 0 or r.stdout != sample:
        raise SystemExit(f"FAIL: RFC 1952 FEXTRA+FNAME+FCOMMENT+FHCRC failed: rc={r.returncode} stderr={r.stderr}")

    # Direction 2: Godel gzip_compress_level(0, 1, 6, 9) -> Python gzip.decompress
    gl_to_py_cases = 0
    for name, raw in corpora.items():
        for level in (0, 1, 6, 9):
            r = subprocess.run(
                [bin_path, "gzip-compress", str(level)],
                input=raw,
                capture_output=True,
                timeout=15,
            )
            if r.returncode != 0:
                raise SystemExit(f"FAIL: Godel compress lvl={level} on {name} rc={r.returncode} stderr={r.stderr}")
            try:
                dec = gzip.decompress(r.stdout)
            except Exception as exc:
                raise SystemExit(f"FAIL: Python gzip.decompress rejected Godel lvl={level} on {name}: {exc}")
            if dec != raw:
                raise SystemExit(f"FAIL: Godel(lvl={level}) -> Python data mismatch on {name}")
            gl_to_py_cases += 1

    print(
        f"  OK: {py_to_gl_cases} Python(lvl 1..9)->Godel cases + RFC1952 FEXTRA/FNAME/FCOMMENT/FHCRC + "
        f"{gl_to_py_cases} Godel(lvl 0,1,6,9)->Python cases 100% bit-exact!"
    )


def test_gzip_zipbomb_and_tamper(bin_path):
    print("[5/6] Verifying 10 MB Zip-Bomb rejection at max_output_bytes=65536 + CRC32/ISIZE tamper rejection...")
    # 10 MB of zeros compressed to ~10 KB (1000x gzip bomb!)
    bomb_raw = b"\x00" * (10 * 1024 * 1024)
    bomb_gz = gzip.compress(bomb_raw, compresslevel=9, mtime=0)
    ratio = len(bomb_raw) / len(bomb_gz)
    assert len(bomb_gz) < 20000, f"expected <20 KB bomb, got {len(bomb_gz)}"

    t0 = time.monotonic()
    r = subprocess.run(
        [bin_path, "gzip-decompress", "65536"],
        input=bomb_gz,
        capture_output=True,
        timeout=10,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if r.returncode != 10 or b"ZipBombLimitExceeded" not in r.stderr:
        raise SystemExit(
            f"FAIL: expected rc=10 ZipBombLimitExceeded on 10 MB bomb, got rc={r.returncode} stderr={r.stderr}"
        )
    print(
        f"  OK: 10 MiB zeros ({len(bomb_gz):,} B compressed, {ratio:.0f}x bomb) rejected at 65,536 B "
        f"with Err(ZipBombLimitExceeded) in {elapsed_ms:.2f} ms!"
    )

    # Corrupted CRC32 rejection
    good = gzip.compress(b"production gzip integrity check payload" * 16, compresslevel=6, mtime=0)
    bad_crc = bytearray(good)
    bad_crc[-8] ^= 0xFF
    r_crc = subprocess.run([bin_path, "gzip-decompress", "65536"], input=bytes(bad_crc), capture_output=True, timeout=10)
    if r_crc.returncode != 11 or b"GzipCrcMismatch" not in r_crc.stderr:
        raise SystemExit(f"FAIL: expected GzipCrcMismatch (rc=11), got rc={r_crc.returncode} stderr={r_crc.stderr}")

    # Corrupted ISIZE rejection
    bad_sz = bytearray(good)
    bad_sz[-4] ^= 0x01
    r_sz = subprocess.run([bin_path, "gzip-decompress", "65536"], input=bytes(bad_sz), capture_output=True, timeout=10)
    if r_sz.returncode != 12 or b"GzipSizeMismatch" not in r_sz.stderr:
        raise SystemExit(f"FAIL: expected GzipSizeMismatch (rc=12), got rc={r_sz.returncode} stderr={r_sz.stderr}")

    print("  OK: corrupted CRC32 -> Err(GzipCrcMismatch) and corrupted ISIZE -> Err(GzipSizeMismatch)")


def test_gzip_benchmark(bin_path):
    print("[6/6] Running native AArch64 Round 0 vs Round 1 gzip throughput benchmark...")
    r = subprocess.run([bin_path, "gzip-bench"], capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not r.stdout.startswith("BENCH "):
        print("STDOUT:", r.stdout)
        print("STDERR:", r.stderr)
        raise SystemExit(f"FAIL: gzip-bench exited {r.returncode}")
    kv = dict(tok.split("=", 1) for tok in r.stdout.strip().split()[1:])
    raw_b = int(kv["raw_bytes"])
    iters = int(kv["iters"])
    total_mb = (raw_b * iters) / (1024.0 * 1024.0)

    def mbs(ns_key):
        return total_mb / (int(kv[ns_key]) / 1e9)

    r0_comp_mbs = mbs("r0_comp_ns")
    r1_fixed_mbs = mbs("r1_fixed_ns")
    r1_dyn_mbs = mbs("r1_dyn_ns")
    r0_dec_mbs = mbs("r0_decomp_ns")
    r1_dec_mbs = mbs("r1_decomp_ns")

    print(f"  Corpus: {raw_b:,} bytes JSONL x {iters} iters")
    print(
        f"  Sizes:  Round 0 (literal+bitwise)={int(kv['r0_size']):,} B ({raw_b/int(kv['r0_size']):.2f}x) | "
        f"Round 1 Fixed={int(kv['r1_fixed_size']):,} B ({raw_b/int(kv['r1_fixed_size']):.2f}x) | "
        f"Round 1 Dynamic={int(kv['r1_dyn_size']):,} B ({raw_b/int(kv['r1_dyn_size']):.2f}x)"
    )
    print(
        f"  Compress:   Round 0={r0_comp_mbs:.2f} MB/s -> Round 1 Fixed={r1_fixed_mbs:.2f} MB/s "
        f"({r1_fixed_mbs/r0_comp_mbs:.2f}x) | Round 1 Dynamic={r1_dyn_mbs:.2f} MB/s ({r1_dyn_mbs/r0_comp_mbs:.2f}x)"
    )
    print(
        f"  Decompress: Round 0={r0_dec_mbs:.2f} MB/s -> Round 1 (9-bit LUT + slicing-by-8)={r1_dec_mbs:.2f} MB/s "
        f"({r1_dec_mbs/r0_dec_mbs:.2f}x)"
    )


def main():
    with tempfile.TemporaryDirectory(prefix="godel_p6_") as tmpdir:
        bin_path = build_native_harness(tmpdir)
        test_process_e2e(bin_path)
        test_signal_e2e(bin_path)
        test_gzip_bidirectional_interop(bin_path)
        test_gzip_zipbomb_and_tamper(bin_path)
        test_gzip_benchmark(bin_path)
    print("\nALL P6 PROCESS, SIGNAL, & GZIP INTEROP TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
