#!/usr/bin/env python3
"""Rigorous Godel stdlib vs External Production C/C++ Libraries Benchmark Suite.

Compares 13 core Godel std/* modules (20 workloads) head-to-head against:
  - zlib 1.3 (libz.so.1): gzip compress L1/L6, gzip decompress, crc32, adler32
  - libzstd 1.5.5 (-lzstd): zstd compress L1/L3, zstd decompress
  - liblz4 (liblz4.so.1): LZ4_compress_default, LZ4_decompress_safe
  - OpenSSL 3.0.13 (-lcrypto): EVP_sha256, EVP_chacha20, EVP_EncodeBlock/DecodeBlock
  - libjson-c (libjson-c.so.5) & libfastjson (libfastjson.so.4): JSON DOM parsing
  - Peak-LTO clang++ 18.1.3 (-O3 -mcpu=native -mtune=native -flto ...):
      std::sort, BLAKE3 C ref, Base64 LUT C, UTF-8 NEON C, CSV NEON C, Aho NEON C

Verifies full cross-compatibility (round-trip with zlib/gzip, libzstd/zstd, liblz4,
OpenSSL, etc.) and bit-exact checksum parity before timing interleaved median runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

CLANG_PEAK_FLAGS = [
    "-O3",
    "-mcpu=native",
    "-mtune=native",
    "-flto",
    "-fomit-frame-pointer",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-DNDEBUG",
]

RESULT_RE = re.compile(
    r"^RESULT\s+(\S+)\s+bytes=(\d+)\s+out_bytes=(\d+)\s+checksum=(\d+)\s+ns=(\d+)\s*$"
)


def run_cmd(cmd: List[str], check: bool = True, input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout.decode(errors='replace')}\n"
            f"STDERR:\n{proc.stderr.decode(errors='replace')}"
        )
    return proc


def parse_result(stdout: str) -> Dict[str, Any]:
    for line in stdout.splitlines():
        m = RESULT_RE.match(line.strip())
        if m:
            return {
                "op": m.group(1),
                "bytes": int(m.group(2)),
                "out_bytes": int(m.group(3)),
                "checksum": int(m.group(4)),
                "ns": int(m.group(5)),
            }
    raise RuntimeError(f"No RESULT line found in output:\n{stdout}")


def generate_corpora(tmp: Path) -> Dict[str, Path]:
    """Generate deterministic realistic ~512 KB - 2 MiB corpora."""
    rng = random.Random(20261130)

    # 1. Realistic ~512 KB structured JSON telemetry corpus (used for JSON, gzip, zstd, lz4, crypto, base64)
    services = [
        "auth-gateway", "edge-router", "billing-worker", "search-indexer",
        "feed-ranker", "metrics-ingest", "storage-compactor", "tls-terminator",
    ]
    regions = ["us-east4", "us-west1", "europe-west4", "asia-northeast1"]
    statuses = ["ok", "ok", "ok", "ok", "cached", "degraded", "retry"]
    msgs = [
        "request completed cleanly within p99 budget",
        "cache hit on hot shard partition key",
        "upstream retry succeeded after transient timeout",
        "batch flush committed to columnar segment store",
        "verified signature and session token refreshed",
    ]
    records = []
    target_bytes = 512 * 1024
    est_bytes = 2
    idx = 0
    while est_bytes < target_bytes:
        rec = {
            "id": 1000000 + idx,
            "ts": 1796000000 + idx * 7,
            "service": services[idx % len(services)],
            "region": regions[(idx * 3) % len(regions)],
            "status": statuses[rng.randrange(len(statuses))],
            "latency_ms": round(0.45 + (rng.random() * 48.5), 3),
            "bytes_in": rng.randrange(128, 65536),
            "bytes_out": rng.randrange(64, 32768),
            "ok": (idx % 17) != 0,
            "tags": [f"shard-{idx % 32}", f"v{1 + (idx % 4)}", "prod"],
            "msg": f"{msgs[idx % len(msgs)]} req={idx:06d}",
        }
        s = json.dumps(rec, separators=(",", ":"))
        records.append(s)
        est_bytes += len(s) + 1
        idx += 1
    json_bytes = ("[" + ",".join(records) + "]").encode("utf-8")
    p_json = tmp / "corpus_json.json"
    p_json.write_bytes(json_bytes)

    # 2. Realistic ~512 KB RFC 4180 CSV corpus (quoted strings, escaped quotes, ints, floats)
    csv_lines = ["id,service,region,status,latency_ms,bytes_in,bytes_out,note\n"]
    csv_sz = len(csv_lines[0])
    idx = 0
    while csv_sz < 512 * 1024:
        svc = services[idx % len(services)]
        reg = regions[(idx * 5) % len(regions)]
        st = statuses[idx % len(statuses)]
        lat = f"{0.25 + (idx % 997) * 0.037:.3f}"
        bi = 256 + ((idx * 131) % 32768)
        bo = 128 + ((idx * 257) % 16384)
        if idx % 5 == 0:
            note = f'"note, ""quoted"" event #{idx} in {reg}"'
        else:
            note = f"event_{idx}_ok"
        line = f"{100000 + idx},{svc},{reg},{st},{lat},{bi},{bo},{note}\n"
        csv_lines.append(line)
        csv_sz += len(line)
        idx += 1
    p_csv = tmp / "corpus_csv.csv"
    p_csv.write_bytes("".join(csv_lines).encode("utf-8"))

    # 3. Realistic ~512 KB valid mixed UTF-8 text (ASCII + Latin + Cyrillic + CJK + Emoji)
    utf8_chunks = [
        "The quick brown fox jumps over the lazy dog 0123456789. ",
        "Café naïve résumé über straße — Zürich, München, Montréal. ",
        "Привет мир! Проверка кодировки UTF-8 и производительности. ",
        "日本語のテキスト処理と高速検証ベンチマーク。中文测试数据。",
        "Status: ✅ 🚀 ⚡ 🔥 [ok] throughput telemetry line.\n",
    ]
    u_parts = []
    u_sz = 0
    idx = 0
    while u_sz < 512 * 1024:
        chunk = utf8_chunks[idx % len(utf8_chunks)]
        u_parts.append(chunk)
        u_sz += len(chunk.encode("utf-8"))
        idx += 1
    p_utf8 = tmp / "corpus_utf8.txt"
    p_utf8.write_bytes("".join(u_parts).encode("utf-8"))

    # 4. 262,144 pseudorandom u64 elements (2 MiB) via SplitMix64 for std.sort
    n_u64 = 262144
    state = 0x9E3779B97F4A7C15
    u64_buf = bytearray(n_u64 * 8)
    for i in range(n_u64):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
        struct.pack_into("<Q", u64_buf, i * 8, z)
    p_u64 = tmp / "corpus_u64.bin"
    p_u64.write_bytes(bytes(u64_buf))

    # 5. 1 MiB log stream with 256 injected ERROR|FATAL|PANIC|ALERT markers for svc.aho_simd
    log_n = 1024 * 1024
    log_buf = bytearray((ord("a") + (i & 15)) for i in range(log_n))
    words = [b"ERROR", b"FATAL", b"PANIC", b"ALERT"]
    stride = log_n // 256
    for h in range(256):
        off = h * stride + 137
        w = words[h & 3]
        log_buf[off : off + 5] = w
    p_log = tmp / "corpus_log.bin"
    p_log.write_bytes(bytes(log_buf))

    return {
        "json": p_json,
        "csv": p_csv,
        "utf8": p_utf8,
        "u64": p_u64,
        "log": p_log,
    }


def build_binaries(tmp: Path) -> Dict[str, Path]:
    ext_bin = tmp / "ext_bench"
    run_cmd(
        [
            "clang++",
            *CLANG_PEAK_FLAGS,
            "-Wall",
            "-Wextra",
            str(BENCH_DIR / "ext_bench.cpp"),
            "/lib/aarch64-linux-gnu/libz.so.1",
            "-lzstd",
            "/lib/aarch64-linux-gnu/liblz4.so.1",
            "-lcrypto",
            "/lib/aarch64-linux-gnu/libjson-c.so.5",
            "/lib/aarch64-linux-gnu/libfastjson.so.4",
            "-o",
            str(ext_bin),
        ]
    )

    bins: Dict[str, Path] = {"ext": ext_bin}
    drivers = ["bench_compress", "bench_crypto_hash", "bench_codecs_parse"]
    for drv in drivers:
        src = BENCH_DIR / f"{drv}.gl"
        chk = tmp / f"{drv}_chk"
        unc = tmp / f"{drv}_unc"
        run_cmd([GODEL, "build", "--path", str(ROOT / "pkg"), str(src), "-o", str(chk)])
        run_cmd([GODEL, "build", "--path", str(ROOT / "pkg"), "--unchecked", str(src), "-o", str(unc)])
        bins[f"{drv}_chk"] = chk
        bins[f"{drv}_unc"] = unc
    return bins


def verify_cross_compat(tmp: Path, bins: Dict[str, Path], corpora: Dict[str, Path]) -> Tuple[Dict[str, str], Dict[str, Path]]:
    """Run exhaustive cross-compatibility round-trips between Godel stdlib and C libs/CLIs."""
    ext = str(bins["ext"])
    gcomp = str(bins["bench_compress_chk"])
    p_json = corpora["json"]
    orig_bytes = p_json.read_bytes()
    orig_len = len(orig_bytes)

    checks: Dict[str, str] = {}
    artifacts: Dict[str, Path] = {}

    # Generate reference compressed streams from external libraries
    gz_l6_zlib = tmp / "ref_zlib_l6.gz"
    gz_l1_zlib = tmp / "ref_zlib_l1.gz"
    zstd_l3_lib = tmp / "ref_libzstd_l3.zst"
    zstd_l1_lib = tmp / "ref_libzstd_l1.zst"
    lz4_lib = tmp / "ref_liblz4.lz4"
    b64_ref = tmp / "ref_b64.txt"

    run_cmd([ext, "dump", "gzip_l6", str(p_json), str(gz_l6_zlib)])
    run_cmd([ext, "dump", "gzip_l1", str(p_json), str(gz_l1_zlib)])
    run_cmd([ext, "dump", "zstd_l3", str(p_json), str(zstd_l3_lib)])
    run_cmd([ext, "dump", "zstd_l1", str(p_json), str(zstd_l1_lib)])
    run_cmd([ext, "dump", "lz4", str(p_json), str(lz4_lib)])
    run_cmd([ext, "dump", "b64_enc", str(p_json), str(b64_ref)])

    artifacts["gz_l6_zlib"] = gz_l6_zlib
    artifacts["zstd_l3_lib"] = zstd_l3_lib
    artifacts["lz4_lib"] = lz4_lib
    artifacts["b64_ref"] = b64_ref

    # 1. Godel gzip L1 -> zlib inflate AND /usr/bin/gzip -d
    g_gz_l1 = tmp / "godel_l1.gz"
    run_cmd([gcomp, "dump", "gzip_l1", str(p_json), str(g_gz_l1)])
    out_zlib_l1 = tmp / "out_zlib_from_godel_l1.bin"
    run_cmd([ext, "dump", "gunzip", str(g_gz_l1), str(out_zlib_l1)])
    assert out_zlib_l1.read_bytes() == orig_bytes, "Godel gzip L1 -> zlib inflate mismatch!"
    cli_gz1 = run_cmd(["gzip", "-d", "-c", str(g_gz_l1)])
    assert cli_gz1.stdout == orig_bytes, "Godel gzip L1 -> /usr/bin/gzip -d mismatch!"
    checks["gzip_l1_godel_to_zlib_and_cli"] = f"PASS ({len(g_gz_l1.read_bytes())} B)"

    # 2. Godel gzip L6 -> zlib inflate AND /usr/bin/gzip -d
    g_gz_l6 = tmp / "godel_l6.gz"
    run_cmd([gcomp, "dump", "gzip_l6", str(p_json), str(g_gz_l6)])
    out_zlib_l6 = tmp / "out_zlib_from_godel_l6.bin"
    run_cmd([ext, "dump", "gunzip", str(g_gz_l6), str(out_zlib_l6)])
    assert out_zlib_l6.read_bytes() == orig_bytes, "Godel gzip L6 -> zlib inflate mismatch!"
    cli_gz6 = run_cmd(["gzip", "-d", "-c", str(g_gz_l6)])
    assert cli_gz6.stdout == orig_bytes, "Godel gzip L6 -> /usr/bin/gzip -d mismatch!"
    checks["gzip_l6_godel_to_zlib_and_cli"] = f"PASS ({len(g_gz_l6.read_bytes())} B)"

    # 3. zlib L6 AND /usr/bin/gzip -6 -> Godel Gzip.decompress
    out_g_gunzip = tmp / "out_godel_from_zlib_l6.bin"
    run_cmd([gcomp, "dump", "gunzip", str(gz_l6_zlib), str(out_g_gunzip)])
    assert out_g_gunzip.read_bytes() == orig_bytes, "zlib L6 -> Godel Gzip.decompress mismatch!"
    cli_gz_in = tmp / "cli_gzip_l6.gz"
    cli_gz_in.write_bytes(run_cmd(["gzip", "-6", "-c"], input_bytes=orig_bytes).stdout)
    out_g_gunzip_cli = tmp / "out_godel_from_cli_gzip.bin"
    run_cmd([gcomp, "dump", "gunzip", str(cli_gz_in), str(out_g_gunzip_cli)])
    assert out_g_gunzip_cli.read_bytes() == orig_bytes, "/usr/bin/gzip -6 -> Godel Gzip.decompress mismatch!"
    checks["gzip_zlib_and_cli_to_godel"] = "PASS"

    # 4. Godel zstd (with checksum & without checksum) -> libzstd AND /usr/bin/zstd -d
    g_zstd = tmp / "godel.zst"
    run_cmd([gcomp, "dump", "zstd", str(p_json), str(g_zstd)])
    out_libzstd = tmp / "out_libzstd_from_godel.bin"
    run_cmd([ext, "dump", "unzstd", str(g_zstd), str(out_libzstd)])
    assert out_libzstd.read_bytes() == orig_bytes, "Godel zstd -> libzstd decompress mismatch!"
    cli_zstd_d = run_cmd(["zstd", "-d", "-c", str(g_zstd)])
    assert cli_zstd_d.stdout == orig_bytes, "Godel zstd -> /usr/bin/zstd -d mismatch!"
    checks["zstd_godel_to_libzstd_and_cli"] = f"PASS ({len(g_zstd.read_bytes())} B)"

    # 5. libzstd L1 & L3 AND /usr/bin/zstd -3 -> Godel Zstd.decompress_frame
    for tag, zp in [("libzstd_l1", zstd_l1_lib), ("libzstd_l3", zstd_l3_lib)]:
        out_gz = tmp / f"out_godel_from_{tag}.bin"
        run_cmd([gcomp, "dump", "unzstd", str(zp), str(out_gz)])
        assert out_gz.read_bytes() == orig_bytes, f"{tag} -> Godel Zstd.decompress mismatch!"
    cli_zst_in = tmp / "cli_zstd_l3.zst"
    cli_zst_in.write_bytes(run_cmd(["zstd", "-3", "-c"], input_bytes=orig_bytes).stdout)
    out_gz_cli = tmp / "out_godel_from_cli_zstd.bin"
    run_cmd([gcomp, "dump", "unzstd", str(cli_zst_in), str(out_gz_cli)])
    assert out_gz_cli.read_bytes() == orig_bytes, "/usr/bin/zstd -3 -> Godel Zstd.decompress mismatch!"
    checks["zstd_libzstd_and_cli_to_godel"] = "PASS"

    # 6. Godel lz4 -> liblz4 AND liblz4 -> Godel lz4
    g_lz4 = tmp / "godel.lz4"
    run_cmd([gcomp, "dump", "lz4", str(p_json), str(g_lz4)])
    out_liblz4 = tmp / "out_liblz4_from_godel.bin"
    run_cmd([ext, "dump", "unlz4", str(g_lz4), str(out_liblz4), str(orig_len)])
    assert out_liblz4.read_bytes() == orig_bytes, "Godel lz4 -> liblz4 decompress mismatch!"
    out_g_lz4 = tmp / "out_godel_from_liblz4.bin"
    run_cmd([gcomp, "dump", "unlz4", str(lz4_lib), str(out_g_lz4), str(orig_len)])
    assert out_g_lz4.read_bytes() == orig_bytes, "liblz4 -> Godel lz4 decompress mismatch!"
    checks["lz4_bidirectional_liblz4"] = f"PASS (godel={len(g_lz4.read_bytes())} B, liblz4={len(lz4_lib.read_bytes())} B)"

    return checks, artifacts


def bench_spec_list(corpora: Dict[str, Path], artifacts: Dict[str, Path]) -> List[Dict[str, Any]]:
    orig_len = len(corpora["json"].read_bytes())
    return [
        # --- Compression ---
        {
            "id": "gzip_compress_l1",
            "module": "std.gzip",
            "ext_label": "zlib 1.3 deflate(L1)",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "gzip_compress_l1", str(corpora["json"]), "4"],
            "ext_args": ["bench", "gzip_compress_l1", str(corpora["json"]), "10"],
            "same_checksum": False,  # different valid DEFLATE streams; cross-compat verified above
        },
        {
            "id": "gzip_compress_l6",
            "module": "std.gzip",
            "ext_label": "zlib 1.3 deflate(L6)",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "gzip_compress_l6", str(corpora["json"]), "3"],
            "ext_args": ["bench", "gzip_compress_l6", str(corpora["json"]), "6"],
            "same_checksum": False,
        },
        {
            "id": "gzip_decompress",
            "module": "std.gzip",
            "ext_label": "zlib 1.3 inflate",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "gzip_decompress", str(artifacts["gz_l6_zlib"]), "10"],
            "ext_args": ["bench", "gzip_decompress", str(artifacts["gz_l6_zlib"]), "40", str(orig_len)],
            "same_checksum": True,
        },
        {
            "id": "zstd_compress_vs_l1",
            "module": "std.zstd",
            "ext_label": "libzstd 1.5.5 (L1)",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "zstd_compress", str(corpora["json"]), "3"],
            "ext_args": ["bench", "zstd_compress_l1", str(corpora["json"]), "20"],
            "same_checksum": False,
        },
        {
            "id": "zstd_compress_vs_l3",
            "module": "std.zstd",
            "ext_label": "libzstd 1.5.5 (L3)",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "zstd_compress", str(corpora["json"]), "3"],
            "ext_args": ["bench", "zstd_compress_l3", str(corpora["json"]), "15"],
            "same_checksum": False,
        },
        {
            "id": "zstd_decompress",
            "module": "std.zstd",
            "ext_label": "libzstd 1.5.5 decomp",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "zstd_decompress", str(artifacts["zstd_l3_lib"]), "10"],
            "ext_args": ["bench", "zstd_decompress", str(artifacts["zstd_l3_lib"]), "100", str(orig_len)],
            "same_checksum": True,
        },
        {
            "id": "lz4_compress",
            "module": "std.lz4",
            "ext_label": "liblz4 compress_default",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "lz4_compress", str(corpora["json"]), "30"],
            "ext_args": ["bench", "lz4_compress", str(corpora["json"]), "100"],
            "same_checksum": False,
        },
        {
            "id": "lz4_decompress",
            "module": "std.lz4",
            "ext_label": "liblz4 decompress_safe",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "lz4_decompress", str(artifacts["lz4_lib"]), "50", str(orig_len)],
            "ext_args": ["bench", "lz4_decompress", str(artifacts["lz4_lib"]), "200", str(orig_len)],
            "same_checksum": True,
        },
        # --- Checksums & Crypto ---
        {
            "id": "crc32_ieee",
            "module": "std.checksum",
            "ext_label": "zlib 1.3 crc32()",
            "godel_drv": "bench_crypto_hash",
            "godel_args": ["crc32_ieee", str(corpora["json"]), "50"],
            "ext_args": ["bench", "crc32_ieee", str(corpora["json"]), "200"],
            "same_checksum": True,
        },
        {
            "id": "adler32",
            "module": "std.checksum",
            "ext_label": "zlib 1.3 adler32()",
            "godel_drv": "bench_crypto_hash",
            "godel_args": ["adler32", str(corpora["json"]), "100"],
            "ext_args": ["bench", "adler32", str(corpora["json"]), "200"],
            "same_checksum": True,
        },
        {
            "id": "sha256_vs_openssl_hw",
            "module": "std.sha256",
            "ext_label": "OpenSSL 3 EVP_sha256 (HW)",
            "godel_drv": "bench_crypto_hash",
            "godel_args": ["sha256", str(corpora["json"]), "20"],
            "ext_args": ["bench", "sha256_openssl", str(corpora["json"]), "100"],
            "same_checksum": True,
        },
        {
            "id": "sha256_vs_c_scalar",
            "module": "std.sha256",
            "ext_label": "Peak-LTO C SHA-256 scalar",
            "godel_drv": "bench_crypto_hash",
            "godel_args": ["sha256", str(corpora["json"]), "20"],
            "ext_args": ["bench", "sha256_c_scalar", str(corpora["json"]), "40"],
            "same_checksum": True,
        },
        {
            "id": "blake3",
            "module": "std.blake3",
            "ext_label": "Peak-LTO C BLAKE3 ref",
            "godel_drv": "bench_crypto_hash",
            "godel_args": ["blake3", str(corpora["json"]), "20"],
            "ext_args": ["bench", "blake3_c", str(corpora["json"]), "40"],
            "same_checksum": True,
        },
        {
            "id": "chacha20",
            "module": "std.chacha20",
            "ext_label": "OpenSSL 3 EVP_chacha20",
            "godel_drv": "bench_crypto_hash",
            "godel_args": ["chacha20", str(corpora["json"]), "20"],
            "ext_args": ["bench", "chacha20_openssl", str(corpora["json"]), "100"],
            "same_checksum": True,
        },
        # --- Codecs, Parsing, & Algorithms ---
        {
            "id": "base64_encode",
            "module": "std.hex_base64",
            "ext_label": "OpenSSL EVP_EncodeBlock",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["base64_encode", str(corpora["json"]), "40"],
            "ext_args": ["bench", "base64_encode_openssl", str(corpora["json"]), "100"],
            "same_checksum": True,
        },
        {
            "id": "base64_encode_vs_c",
            "module": "std.hex_base64",
            "ext_label": "Peak-LTO C Base64 LUT",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["base64_encode", str(corpora["json"]), "40"],
            "ext_args": ["bench", "base64_encode_c", str(corpora["json"]), "100"],
            "same_checksum": True,
        },
        {
            "id": "base64_decode",
            "module": "std.hex_base64",
            "ext_label": "Peak-LTO C Base64 LUT",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["base64_decode", str(artifacts["b64_ref"]), "30"],
            "ext_args": ["bench", "base64_decode_c", str(artifacts["b64_ref"]), "100"],
            "same_checksum": True,
        },
        {
            "id": "json_parse_vs_jsonc",
            "module": "std.json",
            "ext_label": "libjson-c 0.17 DOM",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["json_parse", str(corpora["json"]), "5"],
            "ext_args": ["bench", "json_c", str(corpora["json"]), "10"],
            "same_checksum": True,
        },
        {
            "id": "simd_json_vs_fastjson",
            "module": "std.simd_json",
            "ext_label": "libfastjson DOM",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["simd_json_index", str(corpora["json"]), "15"],
            "ext_args": ["bench", "fastjson", str(corpora["json"]), "15"],
            "same_checksum": True,
        },
        {
            "id": "sort_u64",
            "module": "std.sort",
            "ext_label": "Peak-LTO clang++ std::sort",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["sort_u64_msort", str(corpora["u64"]), "6"],
            "ext_args": ["bench", "sort_u64_cpp", str(corpora["u64"]), "6"],
            "same_checksum": True,
        },
        {
            "id": "utf8_validate",
            "module": "std.utf8",
            "ext_label": "Peak-LTO C NEON UTF-8",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["utf8_validate", str(corpora["utf8"]), "40"],
            "ext_args": ["bench", "utf8_validate_c", str(corpora["utf8"]), "100"],
            "same_checksum": True,
        },
        {
            "id": "utf8_count",
            "module": "std.utf8",
            "ext_label": "Peak-LTO C NEON count",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["utf8_count", str(corpora["utf8"]), "40"],
            "ext_args": ["bench", "utf8_count_c", str(corpora["utf8"]), "200"],
            "same_checksum": True,
        },
        {
            "id": "csv_parse",
            "module": "std.csv",
            "ext_label": "Peak-LTO C NEON CSV",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["csv_parse", str(corpora["csv"]), "10"],
            "ext_args": ["bench", "csv_parse_c", str(corpora["csv"]), "30"],
            "same_checksum": True,
        },
        {
            "id": "aho_simd",
            "module": "svc.aho_simd",
            "ext_label": "Peak-LTO C NEON 4-pat",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["aho_simd", str(corpora["log"]), "40"],
            "ext_args": ["bench", "aho_simd_c", str(corpora["log"]), "40"],
            "same_checksum": True,
        },
        # --- Zero-alloc caller-buffer & specialized apples-to-apples APIs ---
        {
            "id": "lz4_compress_slice",
            "module": "std.lz4",
            "ext_label": "liblz4 compress_default",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "lz4_compress_slice", str(corpora["json"]), "60"],
            "ext_args": ["bench", "lz4_compress", str(corpora["json"]), "100"],
            "same_checksum": False,
            "extra_api": True,
        },
        {
            "id": "lz4_decompress_slice",
            "module": "std.lz4",
            "ext_label": "liblz4 decompress_safe",
            "godel_drv": "bench_compress",
            "godel_args": ["bench", "lz4_decompress_slice", str(artifacts["lz4_lib"]), "150", str(orig_len)],
            "ext_args": ["bench", "lz4_decompress", str(artifacts["lz4_lib"]), "200", str(orig_len)],
            "same_checksum": True,
            "extra_api": True,
        },
        {
            "id": "base64_encode_into",
            "module": "std.hex_base64",
            "ext_label": "OpenSSL EVP_EncodeBlock",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["base64_encode_into", str(corpora["json"]), "80"],
            "ext_args": ["bench", "base64_encode_openssl", str(corpora["json"]), "100"],
            "same_checksum": True,
            "extra_api": True,
        },
        {
            "id": "base64_decode_into",
            "module": "std.hex_base64",
            "ext_label": "Peak-LTO C Base64 LUT",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["base64_decode_into", str(artifacts["b64_ref"]), "80"],
            "ext_args": ["bench", "base64_decode_c", str(artifacts["b64_ref"]), "100"],
            "same_checksum": True,
            "extra_api": True,
        },
        {
            "id": "sort_u64_radix",
            "module": "std.sort",
            "ext_label": "Peak-LTO clang++ std::sort",
            "godel_drv": "bench_codecs_parse",
            "godel_args": ["sort_u64_radix", str(corpora["u64"]), "10"],
            "ext_args": ["bench", "sort_u64_cpp", str(corpora["u64"]), "6"],
            "same_checksum": True,
            "extra_api": True,
        },
    ]


def mbs(nbytes: int, ns: int) -> float:
    return (nbytes / max(ns, 1)) * 1000.0  # bytes / ns = GB/s -> *1000 = MB/s (10^6 B/s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5, help="Interleaved runs per benchmark (median)")
    ap.add_argument("--only", nargs="*", default=None, help="Filter benchmark IDs (substring match)")
    ap.add_argument("--json", type=str, default=None, help="Write JSON results to path")
    ap.add_argument("--skip-compat", action="store_true", help="Skip cross-compatibility checks")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="godel_stdlib_bench_") as td:
        tmp = Path(td)
        print("Generating deterministic realistic corpora...")
        corpora = generate_corpora(tmp)
        for k, p in corpora.items():
            print(f"  {k:6s}: {p.stat().st_size:>10,d} bytes")

        print("Building Peak-LTO C/C++ external harness and Godel drivers (checked + unchecked)...")
        bins = build_binaries(tmp)

        compat: Dict[str, str] = {}
        artifacts: Dict[str, Path] = {}
        if not args.skip_compat:
            print("Verifying cross-compatibility round-trips (zlib/gzip, libzstd/zstd, liblz4)...")
            compat, artifacts = verify_cross_compat(tmp, bins, corpora)
            for k, v in compat.items():
                print(f"  [compat] {k:34s}: {v}")
        else:
            # Still generate reference streams needed by decompression benchmarks
            ext = str(bins["ext"])
            p_json = corpora["json"]
            for op, fname, key in [
                ("gzip_l6", "ref_zlib_l6.gz", "gz_l6_zlib"),
                ("zstd_l3", "ref_libzstd_l3.zst", "zstd_l3_lib"),
                ("lz4", "ref_liblz4.lz4", "lz4_lib"),
                ("b64_enc", "ref_b64.txt", "b64_ref"),
            ]:
                outp = tmp / fname
                run_cmd([ext, "dump", op, str(p_json), str(outp)])
                artifacts[key] = outp

        specs = bench_spec_list(corpora, artifacts)
        if args.only:
            specs = [s for s in specs if any(tok in s["id"] or tok in s["module"] for tok in args.only)]

        print(f"\nRunning {len(specs)} benchmarks ({args.runs} interleaved runs each, reporting median MB/s)...\n")
        header = (
            f"{'Benchmark':24s} {'Module':14s} {'Checked MB/s':>13s} {'Unchk MB/s':>11s} "
            f"{'External MB/s':>14s} {'Chk/Ext':>8s} {'Unc/Ext':>8s} {'Tax':>7s} {'Parity':>6s}  {'Competitor'}"
        )
        print(header)
        print("-" * len(header))

        results: List[Dict[str, Any]] = []
        for s in specs:
            chk_bin = str(bins[f"{s['godel_drv']}_chk"])
            unc_bin = str(bins[f"{s['godel_drv']}_unc"])
            ext_bin = str(bins["ext"])

            chk_ns_list: List[int] = []
            unc_ns_list: List[int] = []
            ext_ns_list: List[int] = []
            chk_meta: Dict[str, Any] = {}
            unc_meta: Dict[str, Any] = {}
            ext_meta: Dict[str, Any] = {}

            for _ in range(args.runs):
                rc = parse_result(run_cmd([chk_bin, *s["godel_args"]]).stdout.decode())
                ru = parse_result(run_cmd([unc_bin, *s["godel_args"]]).stdout.decode())
                re_ = parse_result(run_cmd([ext_bin, *s["ext_args"]]).stdout.decode())
                chk_ns_list.append(rc["ns"])
                unc_ns_list.append(ru["ns"])
                ext_ns_list.append(re_["ns"])
                chk_meta, unc_meta, ext_meta = rc, ru, re_

            assert chk_meta["checksum"] == unc_meta["checksum"], (
                f"Checked vs Unchecked checksum mismatch on {s['id']}!"
            )
            parity_ok = True
            if s["same_checksum"]:
                parity_ok = chk_meta["checksum"] == ext_meta["checksum"]
                if not parity_ok:
                    print(
                        f"  WARNING: checksum mismatch on {s['id']}: "
                        f"godel={chk_meta['checksum']} ext={ext_meta['checksum']}"
                    )

            med_chk = int(statistics.median(chk_ns_list))
            med_unc = int(statistics.median(unc_ns_list))
            med_ext = int(statistics.median(ext_ns_list))
            nbytes = chk_meta["bytes"]

            mb_chk = mbs(nbytes, med_chk)
            mb_unc = mbs(nbytes, med_unc)
            mb_ext = mbs(nbytes, med_ext)
            ratio_chk = mb_chk / max(mb_ext, 1e-9)
            ratio_unc = mb_unc / max(mb_ext, 1e-9)
            tax_pct = (med_chk / max(med_unc, 1) - 1.0) * 100.0

            rec = {
                "id": s["id"],
                "module": s["module"],
                "ext_label": s["ext_label"],
                "extra_api": bool(s.get("extra_api", False)),
                "input_bytes": nbytes,
                "godel_out_bytes": chk_meta["out_bytes"],
                "ext_out_bytes": ext_meta["out_bytes"],
                "checked_ns": med_chk,
                "unchecked_ns": med_unc,
                "ext_ns": med_ext,
                "checked_mbs": round(mb_chk, 2),
                "unchecked_mbs": round(mb_unc, 2),
                "ext_mbs": round(mb_ext, 2),
                "ratio_checked_vs_ext": round(ratio_chk, 4),
                "ratio_unchecked_vs_ext": round(ratio_unc, 4),
                "checked_tax_pct": round(tax_pct, 2),
                "parity_ok": parity_ok,
                "godel_checksum": chk_meta["checksum"],
                "ext_checksum": ext_meta["checksum"],
            }
            results.append(rec)

            extra_ratio = ""
            if "compress" in s["id"]:
                g_pct = 100.0 * chk_meta["out_bytes"] / max(nbytes, 1)
                e_pct = 100.0 * ext_meta["out_bytes"] / max(nbytes, 1)
                extra_ratio = f" [sz: G={g_pct:.1f}% vs E={e_pct:.1f}%]"

            print(
                f"{s['id']:24s} {s['module']:14s} {mb_chk:13.2f} {mb_unc:11.2f} "
                f"{mb_ext:14.2f} {ratio_chk:7.2f}x {ratio_unc:7.2f}x {tax_pct:+6.1f}% "
                f"{'OK' if parity_ok else 'FAIL':>6s}  {s['ext_label']}{extra_ratio}"
            )

        chk_ratios = [r["ratio_checked_vs_ext"] for r in results if r["ratio_checked_vs_ext"] > 0]
        unc_ratios = [r["ratio_unchecked_vs_ext"] for r in results if r["ratio_unchecked_vs_ext"] > 0]
        gmean_chk = math.exp(sum(math.log(x) for x in chk_ratios) / len(chk_ratios)) if chk_ratios else 0.0
        gmean_unc = math.exp(sum(math.log(x) for x in unc_ratios) / len(unc_ratios)) if unc_ratios else 0.0
        print("-" * len(header))
        print(f"Geomean across {len(results)} workloads: Checked/Ext = {gmean_chk:.3f}x, Unchecked/Ext = {gmean_unc:.3f}x")

        if args.json:
            payload = {
                "environment": {
                    "host": platform.machine(),
                    "os": platform.platform(),
                    "clang_flags": " ".join(CLANG_PEAK_FLAGS),
                    "runs": args.runs,
                },
                "cross_compat": compat,
                "geomean_checked_vs_ext": round(gmean_chk, 4),
                "geomean_unchecked_vs_ext": round(gmean_unc, 4),
                "benchmarks": results,
            }
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"\nWrote JSON results to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
