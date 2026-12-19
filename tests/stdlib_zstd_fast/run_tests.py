#!/usr/bin/env python3
"""Regression & bidirectional zstd CLI interop test runner for std/zstd.gl."""
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = ROOT / "bin" / "godel"
SRC = Path(__file__).resolve().parent / "test_zstd_fast.gl"


def run(cmd, **kwargs):
    r = subprocess.run(cmd, capture_output=True, **kwargs)
    if r.returncode != 0:
        sys.stderr.write(f"CMD FAILED ({r.returncode}): {cmd}\n")
        if r.stdout:
            sys.stderr.write(r.stdout.decode(errors="replace"))
        if r.stderr:
            sys.stderr.write(r.stderr.decode(errors="replace"))
        sys.exit(r.returncode)
    return r


def make_corpora():
    rng = random.Random(20260417)
    corpora = {
        "empty": b"",
        "single": b"A",
        "rle_100k": b"Z" * 100_000,
        "period_3": (b"abc" * 4000),
        "period_7": (b"abcdefg" * 2000),
        "period_13": (b"0123456789abc" * 1500),
        "period_15": (b"0123456789abcde" * 1500),
        "json_300k": "".join(
            f'{{"id":{i},"svc":"auth-gw-{i%7}","region":"us-east-{i%4}","lat":{i*17%997},"ok":true}}\n'
            for i in range(4200)
        ).encode(),
        "skew_ascii_50k": bytes(
            rng.choices(b"eeeeetttaaaooiiinnnssshhhrrrdddllluuu,.:;{}[]0123456789\n", k=50_000)
        ),
        "incompressible_8k": rng.randbytes(8192),
        "mixed_binary_64k": (bytes(range(256)) * 64) + rng.randbytes(4096) + (b"hello world! " * 2000),
    }
    return corpora


def main():
    with tempfile.TemporaryDirectory(prefix="zstd_fast_") as td:
        td_path = Path(td)
        exe = td_path / "test_zstd_fast"
        run([str(GODEL), "build", "--backend", "a64", str(SRC), "-o", str(exe)], cwd=ROOT)

        # 1. Run built-in Gödel unit & safety tests.
        r = run([str(exe)])
        print(r.stdout.decode().strip())

        # 2. Bidirectional interop with /usr/bin/zstd across levels -1, -3, -9, -19.
        corpora = make_corpora()
        for name, raw in corpora.items():
            raw_p = td_path / f"{name}.raw"
            g_zst = td_path / f"{name}.godel.zst"
            raw_p.write_bytes(raw)

            # Gödel compress -> /usr/bin/zstd -d
            run([str(exe), "compress", str(raw_p), str(g_zst)])
            cli_dec = run(["zstd", "-d", "-c", str(g_zst)]).stdout
            assert cli_dec == raw, f"Gödel->CLI mismatch on {name}"

            # /usr/bin/zstd -L -> Gödel decompress (covers custom/RLE/repeat FSE & treeless/FSE Huffman)
            for lvl in ("-1", "-3", "-9", "-19"):
                c_zst = td_path / f"{name}.cli{lvl}.zst"
                g_out = td_path / f"{name}.godel{lvl}.out"
                c_zst.write_bytes(run(["zstd", lvl, "-c"], input=raw).stdout)
                run([str(exe), "decompress", str(c_zst), str(g_out)])
                got = g_out.read_bytes()
                assert got == raw, f"CLI({lvl})->Gödel mismatch on {name}"

        print(f"PASS: bidirectional zstd interop ({len(corpora)} corpora x levels -1/-3/-9/-19)")


if __name__ == "__main__":
    main()
