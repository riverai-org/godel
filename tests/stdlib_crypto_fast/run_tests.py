#!/usr/bin/env python3
"""Verification & 5-engine parity runner for C2_STD_CRYPTO (`tests/stdlib_crypto_fast`).

Verifies:
1. Mandatory hygiene & formal verification gates on all 4 upgraded `std/*.gl` modules
   plus `test_stdlib_crypto_fast.gl` (0 `! Div`, 0 axioms, `fmt --check`, `lint --strict`,
   `prove --no-cache --strict-slow --slow-vc-ms 500`).
2. AArch64 hardware ISA audits confirming native hardware instruction emission:
   - `std/checksum.gl` (`Crc32.update_ieee_4way`): `crc32x`
   - `std/sha256.gl` (`Sha256.compress_blocks`): `sha256h`, `sha256h2`, `sha256su0`, `sha256su1`
   - `std/chacha20.gl` (`ChaCha20.xor_blocks512_neon`): NEON `rev32.8h`, `shl`, `sri`
   - `std/blake3.gl` (`Blake3.compress8x_all16`): NEON `rev32.8h`, `shl`, `sri`
3. 5-engine bit-exact parity (`a64_chk == a64_unchk == x86_64 == wasm32 == linrun`).
4. Independent oracle cross-check against Python `zlib.crc32`, `hashlib.sha256`, `hmac`,
   OpenSSL 3 `EVP_chacha20` (via `ctypes`), and a clean pure-Python reference BLAKE3.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_stdlib_crypto_fast.gl"
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

STD_MODULES = [
    "std/checksum.gl",
    "std/sha256.gl",
    "std/chacha20.gl",
    "std/blake3.gl",
]


def run_cmd(cmd: list[str], timeout: float = 300.0) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    return p.returncode, p.stdout, p.stderr


def must(cmd: list[str], desc: str) -> str:
    rc, out, err = run_cmd(cmd)
    if rc != 0:
        print(f"FAIL [{desc}]: rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}", file=sys.stderr)
        sys.exit(1)
    return out


def disasm_godel_asm(asm_text: str) -> str:
    if not shutil.which("objdump"):
        return asm_text
    words: list[int] = []
    for ln in asm_text.splitlines():
        m = re.match(r"\s*[0-9a-f]{4}\s+([0-9a-f]{8})\s+", ln)
        if m:
            words.append(int(m.group(1), 16))
    if not words:
        return asm_text
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        for w in words:
            tf.write(struct.pack("<I", w))
        bin_path = tf.name
    try:
        return must(["objdump", "-D", "-b", "binary", "-m", "aarch64", bin_path], "objdump")
    finally:
        os.unlink(bin_path)


def synth_bytes(n: int, seed: int) -> bytes:
    out = bytearray(n)
    for i in range(n):
        x = ((i * 131 + seed * 17 + 29) & 0xFFFFFFFF) ^ (i >> 3)
        out[i] = x & 0xFF
    return bytes(out)


# --- Independent pure-Python BLAKE3 reference oracle ---
_B3_IV = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]
_B3_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
_M32 = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & _M32)) & _M32


def _b3_g(st: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    st[a] = (st[a] + st[b] + mx) & _M32
    st[d] = _rotr32(st[d] ^ st[a], 16)
    st[c] = (st[c] + st[d]) & _M32
    st[b] = _rotr32(st[b] ^ st[c], 12)
    st[a] = (st[a] + st[b] + my) & _M32
    st[d] = _rotr32(st[d] ^ st[a], 8)
    st[c] = (st[c] + st[d]) & _M32
    st[b] = _rotr32(st[b] ^ st[c], 7)


def _b3_compress(cv: list[int], blk: bytes, ctr: int, blen: int, flags: int) -> list[int]:
    m = list(struct.unpack("<16I", blk.ljust(64, b"\x00")))
    st = list(cv) + _B3_IV[:4] + [ctr & _M32, (ctr >> 32) & _M32, blen, flags]
    for r in range(7):
        _b3_g(st, 0, 4, 8, 12, m[0], m[1])
        _b3_g(st, 1, 5, 9, 13, m[2], m[3])
        _b3_g(st, 2, 6, 10, 14, m[4], m[5])
        _b3_g(st, 3, 7, 11, 15, m[6], m[7])
        _b3_g(st, 0, 5, 10, 15, m[8], m[9])
        _b3_g(st, 1, 6, 11, 12, m[10], m[11])
        _b3_g(st, 2, 7, 8, 13, m[12], m[13])
        _b3_g(st, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[p] for p in _B3_PERM]
    for i in range(8):
        st[i] ^= st[i + 8]
        st[i + 8] ^= cv[i]
    return st


def ref_blake3(data: bytes) -> bytes:
    CHUNK_START, CHUNK_END, PARENT, ROOT = 1, 2, 4, 8

    def chunk_out(chunk: bytes, ctr: int) -> tuple[list[int], bytes, int, int, int]:
        cv = list(_B3_IV)
        if not chunk:
            return (cv, b"\x00" * 64, ctr, 0, CHUNK_START | CHUNK_END)
        pos = 0
        while len(chunk) - pos > 64:
            fl = CHUNK_START if pos == 0 else 0
            cv = _b3_compress(cv, chunk[pos : pos + 64], ctr, 64, fl)[:8]
            pos += 64
        fl = CHUNK_END | (CHUNK_START if pos == 0 else 0)
        return (cv, chunk[pos:], ctr, len(chunk) - pos, fl)

    stack: list[list[int]] = []
    pos = 0
    ctr = 0
    while len(data) - pos > 1024:
        cv, blk, c, bl, fl = chunk_out(data[pos : pos + 1024], ctr)
        new_cv = _b3_compress(cv, blk, c, bl, fl)[:8]
        ctr += 1
        t = ctr
        while (t & 1) == 0:
            left = stack.pop()
            pblk = struct.pack("<8I8I", *left, *new_cv)
            new_cv = _b3_compress(_B3_IV, pblk, 0, 64, PARENT)[:8]
            t >>= 1
        stack.append(new_cv)
        pos += 1024
    out = chunk_out(data[pos:], ctr)
    while stack:
        left = stack.pop()
        right = _b3_compress(*out)[:8]
        pblk = struct.pack("<8I8I", *left, *right)
        out = (_B3_IV, pblk, 0, 64, PARENT)
    words = _b3_compress(out[0], out[1], out[2], out[3], out[4] | ROOT)[:8]
    return struct.pack("<8I", *words)


def ref_chacha20_py(key: bytes, ctr: int, nonce: bytes, data: bytes) -> bytes:
    """Pure-Python RFC 8439 ChaCha20 with exact 32-bit modular block counter wrap."""
    out = bytearray(data)
    kw = struct.unpack("<8I", key)
    nw = struct.unpack("<3I", nonce)
    for off in range(0, len(data), 64):
        st = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574, *kw, (ctr + off // 64) & _M32, *nw]
        w = list(st)

        def qr(a: int, b: int, c: int, d: int) -> None:
            w[a] = (w[a] + w[b]) & _M32; w[d] = _rotr32(w[d] ^ w[a], 16)
            w[c] = (w[c] + w[d]) & _M32; w[b] = _rotr32(w[b] ^ w[c], 20)
            w[a] = (w[a] + w[b]) & _M32; w[d] = _rotr32(w[d] ^ w[a], 24)
            w[c] = (w[c] + w[d]) & _M32; w[b] = _rotr32(w[b] ^ w[c], 25)

        for _ in range(10):
            qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15)
            qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14)
        ks = struct.pack("<16I", *((w[i] + st[i]) & _M32 for i in range(16)))
        for j in range(min(64, len(data) - off)):
            out[off + j] ^= ks[j]
    return bytes(out)


def ref_chacha20_xor(key: bytes, ctr: int, nonce: bytes, data: bytes) -> bytes:
    """Cross-check against OpenSSL 3 EVP_chacha20 when counter does not cross 2^32
    (OpenSSL carries into nonce[0], whereas RFC 8439 wraps u32), and always check RFC 8439."""
    py_ct = ref_chacha20_py(key, ctr, nonce, data)
    blocks = (len(data) + 63) // 64
    if ctr + blocks <= 0xFFFFFFFF:
        iv = struct.pack("<I", ctr & 0xFFFFFFFF) + nonce
        lib = ctypes.CDLL("libcrypto.so.3")
        lib.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p
        lib.EVP_chacha20.restype = ctypes.c_void_p
        ctx = lib.EVP_CIPHER_CTX_new()
        assert ctx
        try:
            rc = lib.EVP_EncryptInit_ex(
                ctypes.c_void_p(ctx),
                ctypes.c_void_p(lib.EVP_chacha20()),
                None,
                ctypes.c_char_p(key),
                ctypes.c_char_p(iv),
            )
            assert rc == 1
            out_buf = ctypes.create_string_buffer(len(data) + 64)
            out_len = ctypes.c_int(0)
            if len(data) > 0:
                rc = lib.EVP_EncryptUpdate(
                    ctypes.c_void_p(ctx),
                    out_buf,
                    ctypes.byref(out_len),
                    ctypes.c_char_p(data),
                    ctypes.c_int(len(data)),
                )
                assert rc == 1
            ossl_ct = out_buf.raw[: out_len.value]
            assert ossl_ct == py_ct, "OpenSSL vs RFC 8439 reference mismatch!"
        finally:
            lib.EVP_CIPHER_CTX_free(ctypes.c_void_p(ctx))
    return py_ct


def digest_words_str(d: bytes) -> str:
    w = struct.unpack(">4Q", d)
    return f"{w[0]},{w[1]},{w[2]},{w[3]}"


def verify_oracles(output: str) -> None:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    assert lines and lines[-1] == "STDLIB_CRYPTO_FAST_PASS", f"Missing PASS marker: {lines[-3:]}"
    key = synth_bytes(32, 7)
    nonce = synth_bytes(12, 9)
    crc_seen = sha_seen = hmac_seen = cc_seen = b3_seen = 0
    for ln in lines[:-1]:
        if ln.startswith("CRC32 "):
            m = re.match(r"CRC32 len=(\d+) val=(\d+) stream_ok=(\d+)", ln)
            assert m, f"Bad CRC32 line: {ln}"
            n, got, sok = int(m.group(1)), int(m.group(2)), int(m.group(3))
            want = zlib.crc32(synth_bytes(n, 3)) & 0xFFFFFFFF
            assert sok == 1, f"CRC32 streaming mismatch at len={n}"
            assert got == want, f"CRC32 mismatch len={n}: got={got}, want={want}"
            crc_seen += 1
        elif ln.startswith("SHA256 "):
            m = re.match(r"SHA256 len=(\d+) w=([0-9,]+) stream_ok=(\d+)", ln)
            assert m, f"Bad SHA256 line: {ln}"
            n, got, sok = int(m.group(1)), m.group(2), int(m.group(3))
            want = digest_words_str(hashlib.sha256(synth_bytes(n, 5)).digest())
            assert sok == 1, f"SHA256 streaming mismatch at len={n}"
            assert got == want, f"SHA256 mismatch len={n}: got={got}, want={want}"
            sha_seen += 1
        elif ln.startswith("HMAC256 "):
            m = re.match(r"HMAC256 w=([0-9,]+) verify_mask=(\d+)", ln)
            assert m, f"Bad HMAC256 line: {ln}"
            got, mask = m.group(1), int(m.group(2))
            want = digest_words_str(hmac.new(synth_bytes(41, 11), synth_bytes(273, 13), hashlib.sha256).digest())
            assert mask == 255, f"HMAC256 verify_mask={mask}, expected 255"
            assert got == want, f"HMAC256 mismatch: got={got}, want={want}"
            hmac_seen += 1
        elif ln.startswith("CHACHA20 "):
            m = re.match(r"CHACHA20 len=(\d+) ctr=(\d+) w=([0-9,]+) rt_ok=(\d+)", ln)
            assert m, f"Bad CHACHA20 line: {ln}"
            n, ctr, got, rtok = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
            pt = synth_bytes(n, 19)
            want_ct = ref_chacha20_xor(key, ctr, nonce, pt)
            want = digest_words_str(hashlib.sha256(want_ct).digest())
            assert rtok == 1, f"ChaCha20 roundtrip failed at len={n}, ctr={ctr}"
            assert got == want, f"ChaCha20 mismatch len={n} ctr={ctr}: got={got}, want={want}"
            cc_seen += 1
        elif ln.startswith("BLAKE3 "):
            m = re.match(r"BLAKE3 len=(\d+) w=([0-9,]+)", ln)
            assert m, f"Bad BLAKE3 line: {ln}"
            n, got = int(m.group(1)), m.group(2)
            want = digest_words_str(ref_blake3(synth_bytes(n, 23)))
            assert got == want, f"BLAKE3 mismatch len={n}: got={got}, want={want}"
            b3_seen += 1
        else:
            raise AssertionError(f"Unexpected output line: {ln}")
    assert crc_seen == 10 and sha_seen == 8 and hmac_seen == 1 and cc_seen == 9 and b3_seen == 10
    print(
        f"  PASS [oracles] {crc_seen} CRC32 (zlib), {sha_seen} SHA-256 + {hmac_seen} HMAC (hashlib/hmac), "
        f"{cc_seen} ChaCha20 (OpenSSL 3), {b3_seen} BLAKE3 (ref) bit-exact!"
    )


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def main() -> int:
    print(f"[C2_STD_CRYPTO] Using GODEL={GODEL}")
    rel_test = str(TEST_GL.relative_to(ROOT))
    all_files = STD_MODULES + [rel_test]

    # 1. Hygiene & formal verification gates
    for rel in all_files:
        txt = strip_comments((ROOT / rel).read_text())
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", txt), f"{rel} contains ! Div effect"
        assert not re.search(r"^\s*axiom\b", txt, re.M), f"{rel} contains axiom"
        must([GODEL, "fmt", "--check", rel], f"fmt --check {rel}")
        must([GODEL, "lint", "--strict", rel], f"lint --strict {rel}")
        must([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rel], f"prove {rel}")
    print(f"  PASS [verify] {len(all_files)} files: 0 ! Div, 0 axioms, fmt, lint --strict, 100% prove (<500ms/VC)")

    # 2. AArch64 hardware ISA audits
    asm_crc = disasm_godel_asm(must([GODEL, "asm", "std/checksum.gl", "--fn", "Crc32.update_ieee_4way"], "asm crc32"))
    assert re.search(r"\bcrc32x\b", asm_crc), f"Missing hardware crc32x:\n{asm_crc}"
    print("  PASS [ISA] std/checksum.gl (Crc32.update_ieee_4way): hardware crc32x emitted")

    asm_sha = disasm_godel_asm(must([GODEL, "asm", "std/sha256.gl", "--fn", "Sha256.compress_blocks"], "asm sha256"))
    for mn in ("sha256h", "sha256h2", "sha256su0", "sha256su1"):
        assert re.search(rf"\b{mn}\b", asm_sha), f"Missing hardware {mn}"
    print("  PASS [ISA] std/sha256.gl (Sha256.compress_blocks): hardware sha256h/h2/su0/su1 emitted")

    asm_cc = disasm_godel_asm(must([GODEL, "asm", "std/chacha20.gl", "--fn", "ChaCha20.xor_blocks512_neon"], "asm chacha20"))
    for pat in (r"\brev32\s+v\d+\.8h", r"\bshl\s+v\d+\.4s", r"\bsri\s+v\d+\.4s"):
        assert re.search(pat, asm_cc), f"Missing NEON {pat} in ChaCha20"
    print("  PASS [ISA] std/chacha20.gl (ChaCha20.xor_blocks512_neon): NEON rev32.8h + shl + sri emitted")

    asm_b3 = disasm_godel_asm(must([GODEL, "asm", "std/blake3.gl", "--fn", "Blake3.compress8x_all16"], "asm blake3"))
    for pat in (r"\brev32\s+v\d+\.8h", r"\bshl\s+v\d+\.4s", r"\bsri\s+v\d+\.4s"):
        assert re.search(pat, asm_b3), f"Missing NEON {pat} in BLAKE3"
    print("  PASS [ISA] std/blake3.gl (Blake3.compress8x_all16): NEON rev32.8h + shl + sri emitted")

    # 3. 5-engine bit-exact parity (`a64_chk == a64_unchk == x86_64 == wasm32 == linrun`)
    outputs: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="c2_std_crypto_") as td:
        work = pathlib.Path(td)

        b_chk = work / "crypto_a64_chk"
        must([GODEL, "build", "--no-cache", rel_test, "-o", str(b_chk)], "build a64_chk")
        outputs["a64_chk"] = must([str(b_chk)], "run a64_chk").strip()

        b_unchk = work / "crypto_a64_unchk"
        must([GODEL, "build", "--no-cache", "--unchecked", rel_test, "-o", str(b_unchk)], "build a64_unchk")
        outputs["a64_unchk"] = must([str(b_unchk)], "run a64_unchk").strip()

        assert shutil.which("qemu-x86_64"), "qemu-x86_64 required for x86_64 parity"
        b_x64 = work / "crypto_x86_64"
        must([GODEL, "build", "--no-cache", "--target", "x86_64-linux", rel_test, "-o", str(b_x64)], "build x86_64")
        outputs["x86_64"] = must(["qemu-x86_64", str(b_x64)], "run x86_64").strip()

        assert shutil.which("node") and WASM_RUNNER.exists(), "node + run_wasm.mjs required for wasm32 parity"
        b_wasm = work / "crypto.wasm"
        must([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", rel_test, "-o", str(b_wasm)], "build wasm32")
        outputs["wasm32"] = must(["node", str(WASM_RUNNER), str(b_wasm)], "run wasm32").strip()

        outputs["linrun"] = must([GODEL, "run", "--backend", "interp", rel_test], "run linrun").strip()

    ref = outputs["a64_chk"]
    verify_oracles(ref)

    for eng, out in outputs.items():
        if out != ref:
            print(f"FAIL [parity {eng}]: mismatch vs a64_chk!\n--- a64_chk ---\n{ref}\n--- {eng} ---\n{out}", file=sys.stderr)
            return 1
    print(f"  PASS [parity] All {len(outputs)} engines bit-exact ({', '.join(outputs.keys())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
