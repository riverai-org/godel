#!/usr/bin/env python3
"""Independent pure-Python RFC 8439 ChaCha20 reference cross-check for demos/crypto_wire."""

import struct
import subprocess
import sys


def rotl32(v: int, c: int) -> int:
    return ((v << c) & 0xFFFFFFFF) | (v >> (32 - c))


def qr(st: list[int], a: int, b: int, c: int, d: int) -> None:
    st[a] = (st[a] + st[b]) & 0xFFFFFFFF
    st[d] = rotl32(st[d] ^ st[a], 16)
    st[c] = (st[c] + st[d]) & 0xFFFFFFFF
    st[b] = rotl32(st[b] ^ st[c], 12)
    st[a] = (st[a] + st[b]) & 0xFFFFFFFF
    st[d] = rotl32(st[d] ^ st[a], 8)
    st[c] = (st[c] + st[d]) & 0xFFFFFFFF
    st[b] = rotl32(st[b] ^ st[c], 7)


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    st = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574]
    st += list(struct.unpack("<8I", key))
    st.append(counter & 0xFFFFFFFF)
    st += list(struct.unpack("<3I", nonce))
    working = list(st)
    for _ in range(10):
        qr(working, 0, 4, 8, 12)
        qr(working, 1, 5, 9, 13)
        qr(working, 2, 6, 10, 14)
        qr(working, 3, 7, 11, 15)
        qr(working, 0, 5, 10, 15)
        qr(working, 1, 6, 11, 12)
        qr(working, 2, 7, 8, 13)
        qr(working, 3, 4, 9, 14)
    out = [(working[i] + st[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out)


def chacha20_xor(key: bytes, counter: int, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    off = 0
    ctr = counter
    while off < len(data):
        ks = chacha20_block(key, ctr, nonce)
        take = min(64, len(data) - off)
        for j in range(take):
            out[off + j] = data[off + j] ^ ks[j]
        off += take
        ctr = (ctr + 1) & 0xFFFFFFFF
    return bytes(out)


def main() -> int:
    # 1. RFC 8439 Section 2.1.1 Quarter Round
    st = [0x11111111, 0x01020304, 0x9B8D6F43, 0x01234567]
    qr(st, 0, 1, 2, 3)
    assert st == [0xEA2A92F4, 0xCB1CF8CE, 0x4581472E, 0x5881C4BB]

    # 2. RFC 8439 Section 2.3.2 64-byte Block Vector
    key = bytes(range(32))
    nonce = bytes.fromhex("000000090000004a00000000")
    expected_block = bytes.fromhex(
        "10f1e7e4d13b5915500fdd1fa32071c4"
        "c7d1f4c733c068030422aa9ac3d46c4e"
        "d2826446079faa0914c2d705d98b02a2"
        "b5129cd1de164eb9cbd083e8a2503c4e"
    )
    assert chacha20_block(key, 1, nonce) == expected_block

    # 3. Cross-check bench_chacha20 byte 0 after 256 XOR passes over 64 KiB (0x42 init)
    b0 = 0x42
    for k in range(256):
        b0 ^= chacha20_block(key, (k + 1) & 0xFFFFFFFF, nonce)[0]

    # 4. If a binary path was passed, execute it and assert exact digest_byte agreement
    if len(sys.argv) > 1:
        proc = subprocess.run([sys.argv[1]], capture_output=True, text=True, check=True)
        print(proc.stdout.strip())
        assert "track5_conc=true track5_chan=true track6_wire=true track6_crypto=true" in proc.stdout
        assert f"digest_byte={b0}" in proc.stdout, f"expected digest_byte={b0}, got: {proc.stdout}"
    print(f"python rfc8439 oracle OK (256-pass 16 MiB digest_byte={b0})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
