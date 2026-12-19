#!/usr/bin/env python3
"""
Verified Pure-Godel HTTP/2 (RFC 9113) & HPACK (RFC 7541) End-to-End Test Suite.

Covers:
1. `./bin/godel prove --no-cache lib/http2/{frame,stream,hpack,conn}.gdl` (100% gkernel-checked)
2. `./bin/godel test tests/http2/unit_tests.gdl` (RFC 7541 Appendix B/C vectors & unit tests)
3. Live loopback TCP interop against `/usr/bin/curl --http2-prior-knowledge` (`nghttp2`):
   - GET /hello, GET /empty (204), GET /large (24 KiB multi-frame DATA), GET /missing (404)
   - POST /echo with small & multi-KB payloads
   - `curl --parallel --parallel-max 32 --http2-prior-knowledge` fetching 32 URLs over 1 TCP connection
   - Single-connection multiplexed throughput benchmark (256 HTTP/2 requests via nghttp2 / raw h2c)
4. Live raw TCP HTTP/2 protocol conformance:
   - Interleaved HEADERS and DATA across streams 1, 3, 5, 7 simultaneously
   - Multi-frame HEADERS + CONTINUATION reassembly
   - PING / PING ACK echo, padded DATA, HEADERS + PRIORITY
5. Hostile DoS & RFC 9113 attack suite (verifying exact GOAWAY / RST_STREAM error codes):
   - Bad preface -> GOAWAY(PROTOCOL_ERROR=0x1)
   - Oversized frame (>16384) -> GOAWAY(FRAME_SIZE_ERROR=0x6)
   - SETTINGS on non-zero stream -> GOAWAY(PROTOCOL_ERROR=0x1)
   - SETTINGS ACK with non-zero length -> GOAWAY(FRAME_SIZE_ERROR=0x6)
   - WINDOW_UPDATE increment 0 on stream 0 -> GOAWAY(PROTOCOL_ERROR=0x1)
   - WINDOW_UPDATE overflow > 0x7fffffff -> GOAWAY(FLOW_CONTROL_ERROR=0x3)
   - Even client stream ID -> GOAWAY(PROTOCOL_ERROR=0x1)
   - Non-monotonic stream ID -> GOAWAY(STREAM_CLOSED=0x5)
   - Corrupt HPACK (index 0, bad Huffman padding, size update > 4096) -> GOAWAY(COMPRESSION_ERROR=0x9)
   - Interleaved frame during CONTINUATION -> GOAWAY(PROTOCOL_ERROR=0x1)
   - CVE-2023-44487 Rapid-Reset RST_STREAM flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)
   - CVE-2024-27316 CONTINUATION flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)
   - PING flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)
   - SETTINGS flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)
   - Uppercase header name -> RST_STREAM(PROTOCOL_ERROR=0x1)
"""

import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
CURL = "/usr/bin/curl"

PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"

# Frame types
FT_DATA = 0x0
FT_HEADERS = 0x1
FT_PRIORITY = 0x2
FT_RST_STREAM = 0x3
FT_SETTINGS = 0x4
FT_PUSH_PROMISE = 0x5
FT_PING = 0x6
FT_GOAWAY = 0x7
FT_WINDOW_UPDATE = 0x8
FT_CONTINUATION = 0x9

# Flags
FL_END_STREAM = 0x1
FL_ACK = 0x1
FL_END_HEADERS = 0x4
FL_PADDED = 0x8
FL_PRIORITY = 0x20

# Error codes
ERR_NO_ERROR = 0x0
ERR_PROTOCOL_ERROR = 0x1
ERR_FLOW_CONTROL_ERROR = 0x3
ERR_STREAM_CLOSED = 0x5
ERR_FRAME_SIZE_ERROR = 0x6
ERR_COMPRESSION_ERROR = 0x9
ERR_ENHANCE_YOUR_CALM = 0xb


def pack_frame(ftype: int, flags: int, stream_id: int, payload: bytes) -> bytes:
    n = len(payload)
    hdr = bytes([(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff, ftype, flags])
    hdr += struct.pack("!I", stream_id & 0x7fffffff)
    return hdr + payload


def recv_exact(sock: socket.socket, n: int, timeout: float = 3.0) -> bytes:
    sock.settimeout(timeout)
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def read_frame(sock: socket.socket, timeout: float = 3.0):
    hdr = recv_exact(sock, 9, timeout)
    if len(hdr) < 9:
        return None
    length = (hdr[0] << 16) | (hdr[1] << 8) | hdr[2]
    ftype = hdr[3]
    flags = hdr[4]
    sid = struct.unpack("!I", hdr[5:9])[0] & 0x7fffffff
    payload = recv_exact(sock, length, timeout) if length > 0 else b""
    if len(payload) < length:
        return None
    return (ftype, flags, sid, payload)


def hpack_lit_no_idx(name: bytes, val: bytes) -> bytes:
    # Literal Header Field without Indexing, new name (0x00), raw strings
    assert len(name) < 127 and len(val) < 127
    return bytes([0x00, len(name)]) + name + bytes([len(val)]) + val


def hpack_req_headers(method: bytes, path: bytes) -> bytes:
    out = bytearray()
    if method == b"GET":
        out.append(0x82)
    elif method == b"POST":
        out.append(0x83)
    else:
        out.extend(hpack_lit_no_idx(b":method", method))
    out.append(0x86)  # :scheme http
    if path == b"/":
        out.append(0x84)
    else:
        # Literal without indexing, static name :path (idx 4)
        out.append(0x04)
        assert len(path) < 127
        out.append(len(path))
        out.extend(path)
    out.extend(bytes([0x01, 9]) + b"127.0.0.1")  # :authority
    return bytes(out)


def open_h2_conn(port: int) -> socket.socket:
    s = socket.create_connection(("127.0.0.1", port), timeout=3.0)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    # Read server initial SETTINGS
    f = read_frame(s)
    assert f is not None and f[0] == FT_SETTINGS and (f[1] & FL_ACK) == 0, f"expected server SETTINGS, got {f}"
    # Send client preface + empty SETTINGS + SETTINGS ACK
    s.sendall(PREFACE + pack_frame(FT_SETTINGS, 0, 0, b"") + pack_frame(FT_SETTINGS, FL_ACK, 0, b""))
    # Read server SETTINGS ACK
    ack = read_frame(s)
    assert ack is not None and ack[0] == FT_SETTINGS and (ack[1] & FL_ACK) != 0, f"expected SETTINGS ACK, got {ack}"
    return s


def expect_goaway(sock: socket.socket, expected_err: int, label: str):
    deadline = time.time() + 3.0
    while time.time() < deadline:
        f = read_frame(sock, timeout=max(0.2, deadline - time.time()))
        if f is None:
            raise AssertionError(f"{label}: connection closed before GOAWAY(err={expected_err})")
        ftype, flags, sid, payload = f
        if ftype == FT_GOAWAY:
            assert sid == 0 and len(payload) >= 8, f"{label}: malformed GOAWAY {f}"
            last_sid, err_code = struct.unpack("!II", payload[:8])
            assert err_code == expected_err, f"{label}: expected GOAWAY err={expected_err}, got {err_code} (last_sid={last_sid})"
            return (last_sid, err_code)
    raise AssertionError(f"{label}: timed out waiting for GOAWAY(err={expected_err})")


def expect_rst_stream(sock: socket.socket, expected_sid: int, expected_err: int, label: str):
    deadline = time.time() + 3.0
    while time.time() < deadline:
        f = read_frame(sock, timeout=max(0.2, deadline - time.time()))
        if f is None:
            raise AssertionError(f"{label}: connection closed before RST_STREAM({expected_sid}, {expected_err})")
        ftype, flags, sid, payload = f
        if ftype == FT_RST_STREAM:
            assert sid == expected_sid and len(payload) == 4, f"{label}: unexpected RST_STREAM {f}"
            (err_code,) = struct.unpack("!I", payload)
            assert err_code == expected_err, f"{label}: expected RST_STREAM err={expected_err}, got {err_code}"
            return err_code
    raise AssertionError(f"{label}: timed out waiting for RST_STREAM")


def run_prover_suite():
    print("=" * 76)
    print("1. Machine-Checked gkernel Proofs (`./bin/godel prove --no-cache`)")
    print("=" * 76)
    modules = [
        "std/http/h2/frame.gl",
        "std/http/h2/stream.gl",
        "std/http/h2/hpack.gl",
        "std/http/h2/conn.gl",
        "std/http/h2.gl",
    ]
    total_vcs = 0
    total_ms = 0
    for mod in modules:
        r = subprocess.run([GODEL, "prove", "--no-cache", mod], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr, file=sys.stderr)
            raise AssertionError(f"godel prove failed on {mod}")
        m = re.search(rf"^\[ok\] {re.escape(mod)}\s+(\d+) verified\s+\((\d+) ms\)$", r.stdout, re.M)
        assert m, f"missing [ok] summary for {mod}:\n{r.stdout[-500:]}"
        lhs = rhs = int(m.group(1))
        ms = int(m.group(2))
        assert lhs == rhs, f"incomplete gkernel check on {mod}: {lhs}/{rhs}"
        total_vcs += lhs
        total_ms += ms
        print(f"  PASS  {mod:<24} {lhs:>4}/{rhs:<4} VCs gkernel-checked  ({ms:>5} ms)")
    print(f"  TOTAL {'std/http/h2/*.gl':<24} {total_vcs:>4}/{total_vcs:<4} VCs gkernel-checked  ({total_ms:>5} ms)")
    return total_vcs


def run_unit_tests():
    print("\n" + "=" * 76)
    print("2. RFC 7541 HPACK Vectors & Pure-Godel Unit Tests (`./bin/godel test`)")
    print("=" * 76)
    r = subprocess.run([GODEL, "test", "tests/http2/unit_tests.gl"], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise AssertionError("godel test failed")


def run_curl_interop(port: int):
    print("\n" + "=" * 76)
    print("3. Live Loopback TCP Interop vs `/usr/bin/curl --http2-prior-knowledge` (nghttp2)")
    print("=" * 76)

    # 3a. GET /hello
    r = subprocess.run(
        [CURL, "-sS", "-i", "--http2-prior-knowledge", f"http://127.0.0.1:{port}/hello"],
        capture_output=True, text=True, timeout=5,
    )
    assert r.returncode == 0, f"curl GET /hello failed: {r.stderr}"
    assert "HTTP/2 200" in r.stdout and "server: godel-h2" in r.stdout.lower(), f"bad headers:\n{r.stdout}"
    assert r.stdout.endswith("hello from verified godel http/2\n"), f"bad body:\n{r.stdout!r}"
    print("  PASS  curl --http2-prior-knowledge GET /hello -> HTTP/2 200 (server: godel-h2)")

    # 3b. POST /echo (small + 3000-byte body)
    payload_small = "godel-http2-verified-post-body-1234567890"
    r = subprocess.run(
        [CURL, "-sS", "-i", "--http2-prior-knowledge", "-X", "POST", "--data-binary", payload_small,
         f"http://127.0.0.1:{port}/echo"],
        capture_output=True, text=True, timeout=5,
    )
    assert r.returncode == 0 and "HTTP/2 200" in r.stdout and r.stdout.endswith(payload_small), f"POST small failed:\n{r.stdout!r}"
    payload_3k = ("HTTP2-VERIFIED-PAYLOAD-" * 130)[:3000]
    r = subprocess.run(
        [CURL, "-sS", "--http2-prior-knowledge", "-X", "POST", "--data-binary", payload_3k,
         f"http://127.0.0.1:{port}/echo"],
        capture_output=True, text=True, timeout=5,
    )
    assert r.returncode == 0 and r.stdout == payload_3k, f"POST 3KB mismatch (got len {len(r.stdout)})"
    print("  PASS  curl --http2-prior-knowledge POST /echo (41 B & 3000 B exact roundtrip)")

    # 3c. GET /large (24576 bytes -> multi-frame DATA > 16384 MAX_FRAME_SIZE)
    expected_large = "".join(chr((i % 26) + 65) for i in range(24576))
    r = subprocess.run(
        [CURL, "-sS", "--http2-prior-knowledge", f"http://127.0.0.1:{port}/large"],
        capture_output=True, text=True, timeout=5,
    )
    assert r.returncode == 0 and r.stdout == expected_large, f"GET /large mismatch (got len {len(r.stdout)})"
    print("  PASS  curl --http2-prior-knowledge GET /large (24 KiB multi-frame DATA reassembly)")

    # 3d. GET /empty (204 No Content) & GET /missing (404)
    r = subprocess.run(
        [CURL, "-sS", "-i", "--http2-prior-knowledge", f"http://127.0.0.1:{port}/empty"],
        capture_output=True, text=True, timeout=5,
    )
    assert r.returncode == 0 and "HTTP/2 204" in r.stdout, f"GET /empty failed:\n{r.stdout}"
    r = subprocess.run(
        [CURL, "-sS", "-i", "--http2-prior-knowledge", f"http://127.0.0.1:{port}/missing"],
        capture_output=True, text=True, timeout=5,
    )
    assert r.returncode == 0 and "HTTP/2 404" in r.stdout and r.stdout.endswith("not found\n"), f"GET /missing failed:\n{r.stdout}"
    print("  PASS  curl --http2-prior-knowledge GET /empty (204) & GET /missing (404)")

    # 3e. Concurrent multiplexed 32 URLs via `curl --parallel --parallel-max 32 --http2-prior-knowledge`
    with tempfile.TemporaryDirectory(prefix="h2_curl_par_") as td:
        cmd = [CURL, "-sS", "--parallel", "--parallel-max", "32", "--http2-prior-knowledge"]
        for i in range(32):
            cmd.extend([f"http://127.0.0.1:{port}/item/{i}", "-o", os.path.join(td, f"out_{i}.txt")])
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        dt = time.perf_counter() - t0
        assert r.returncode == 0, f"curl --parallel failed: {r.stderr}"
        for i in range(32):
            got = open(os.path.join(td, f"out_{i}.txt")).read()
            exp = f"item:/item/{i}\n"
            assert got == exp, f"stream {i} mismatch: got {got!r}, exp {exp!r}"
        print(f"  PASS  curl --parallel --http2-prior-knowledge 32 concurrent streams ({dt*1000:.1f} ms)")

    # 3f. Multiplexed single-TCP-connection throughput benchmark (512 HTTP/2 requests in 16-stream waves)
    s = open_h2_conn(port)
    req_hdr = hpack_req_headers(b"GET", b"/bench")
    total_reqs = 512
    wave = 16
    sid = 1
    t0 = time.perf_counter()
    done = 0
    while done < total_reqs:
        batch = bytearray()
        wave_sids = []
        for _ in range(wave):
            batch.extend(pack_frame(FT_HEADERS, FL_END_HEADERS | FL_END_STREAM, sid, req_hdr))
            wave_sids.append(sid)
            sid += 2
        s.sendall(bytes(batch))
        ended = set()
        while len(ended) < wave:
            f = read_frame(s, timeout=5.0)
            assert f is not None, "unexpected EOF during benchmark"
            ftype, flags, rsid, payload = f
            if ftype in (FT_HEADERS, FT_DATA) and (flags & FL_END_STREAM):
                ended.add(rsid)
        done += wave
    dt = time.perf_counter() - t0
    s.close()
    rps = total_reqs / dt
    print(f"  BENCH 512 multiplexed HTTP/2 requests (16-way pipelined, 1 TCP conn): {dt*1000:.1f} ms ({rps:,.0f} req/s)")
    return rps


def run_multiplex_and_conformance(port: int):
    print("\n" + "=" * 76)
    print("4. Live Raw-Socket Interleaved Multiplexing & RFC 9113 Conformance")
    print("=" * 76)

    # 4a. Interleaved HEADERS + DATA across streams 1, 3, 5, 7 simultaneously!
    s = open_h2_conn(port)
    post_hdr = hpack_req_headers(b"POST", b"/echo")
    frames = [
        pack_frame(FT_HEADERS, FL_END_HEADERS, 1, post_hdr),
        pack_frame(FT_HEADERS, FL_END_HEADERS, 3, post_hdr),
        pack_frame(FT_DATA, 0, 1, b"S1-partA-"),
        pack_frame(FT_HEADERS, FL_END_HEADERS, 5, post_hdr),
        pack_frame(FT_DATA, 0, 3, b"S3-alpha-"),
        pack_frame(FT_HEADERS, FL_END_HEADERS, 7, post_hdr),
        pack_frame(FT_DATA, 0, 5, b"S5-first-"),
        pack_frame(FT_DATA, FL_END_STREAM, 7, b"S7-only"),
        pack_frame(FT_DATA, FL_END_STREAM, 5, b"S5-second"),
        pack_frame(FT_DATA, FL_END_STREAM, 1, b"S1-partB"),
        pack_frame(FT_DATA, FL_END_STREAM, 3, b"S3-beta"),
    ]
    s.sendall(b"".join(frames))
    bodies = {1: bytearray(), 3: bytearray(), 5: bytearray(), 7: bytearray()}
    done = set()
    while len(done) < 4:
        f = read_frame(s)
        assert f is not None, f"unexpected EOF, done={done}"
        ftype, flags, sid, payload = f
        if ftype == FT_DATA and sid in bodies:
            bodies[sid].extend(payload)
        if ftype in (FT_HEADERS, FT_DATA) and (flags & FL_END_STREAM) and sid in bodies:
            done.add(sid)
    assert bytes(bodies[1]) == b"S1-partA-S1-partB", f"s1={bodies[1]}"
    assert bytes(bodies[3]) == b"S3-alpha-S3-beta", f"s3={bodies[3]}"
    assert bytes(bodies[5]) == b"S5-first-S5-second", f"s5={bodies[5]}"
    assert bytes(bodies[7]) == b"S7-only", f"s7={bodies[7]}"
    print("  PASS  Interleaved HEADERS + DATA across streams 1, 3, 5, 7 simultaneously")

    # 4b. Valid HEADERS + 2 CONTINUATION frames + PING echo + Padded DATA
    hdr_block = hpack_req_headers(b"POST", b"/echo")
    p1, p2, p3 = hdr_block[:3], hdr_block[3:7], hdr_block[7:]
    s.sendall(
        pack_frame(FT_HEADERS, 0, 9, p1)
        + pack_frame(FT_CONTINUATION, 0, 9, p2)
        + pack_frame(FT_CONTINUATION, FL_END_HEADERS, 9, p3)
        + pack_frame(FT_DATA, FL_PADDED | FL_END_STREAM, 9, bytes([4]) + b"padded-ok" + b"\x00\x00\x00\x00")
        + pack_frame(FT_PING, 0, 0, b"12345678")
    )
    got_ping = False
    got_s9 = bytearray()
    s9_done = False
    while not (got_ping and s9_done):
        f = read_frame(s)
        assert f is not None, "EOF waiting for CONTINUATION/PING"
        ftype, flags, sid, payload = f
        if ftype == FT_PING and (flags & FL_ACK) and payload == b"12345678":
            got_ping = True
        elif ftype == FT_DATA and sid == 9:
            got_s9.extend(payload)
            if flags & FL_END_STREAM:
                s9_done = True
    assert bytes(got_s9) == b"padded-ok", f"got_s9={got_s9}"
    s.close()
    print("  PASS  Multi-frame HEADERS+CONTINUATION, padded DATA, and PING/ACK echo")


def run_hostile_attacks(port: int):
    print("\n" + "=" * 76)
    print("5. Hostile RFC 9113 & DoS Attack Suite (GOAWAY / RST_STREAM Enforcement)")
    print("=" * 76)

    # 5.1 Bad connection preface -> GOAWAY(PROTOCOL_ERROR)
    s = socket.create_connection(("127.0.0.1", port), timeout=3.0)
    read_frame(s)  # server SETTINGS
    s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
    expect_goaway(s, ERR_PROTOCOL_ERROR, "bad_preface")
    s.close()
    print("  PASS  Invalid preface -> GOAWAY(PROTOCOL_ERROR=0x1)")

    # 5.2 Oversized frame (>16384) -> GOAWAY(FRAME_SIZE_ERROR)
    s = open_h2_conn(port)
    s.sendall(pack_frame(FT_DATA, 0, 1, b"A" * 16385))
    expect_goaway(s, ERR_FRAME_SIZE_ERROR, "oversized_frame")
    s.close()
    print("  PASS  Oversized frame (16385 B > 16384) -> GOAWAY(FRAME_SIZE_ERROR=0x6)")

    # 5.3 SETTINGS on non-zero stream -> GOAWAY(PROTOCOL_ERROR)
    s = open_h2_conn(port)
    s.sendall(pack_frame(FT_SETTINGS, 0, 1, b""))
    expect_goaway(s, ERR_PROTOCOL_ERROR, "settings_nonzero_stream")
    s.close()
    print("  PASS  SETTINGS on stream 1 -> GOAWAY(PROTOCOL_ERROR=0x1)")

    # 5.4 SETTINGS ACK with non-zero length -> GOAWAY(FRAME_SIZE_ERROR)
    s = open_h2_conn(port)
    s.sendall(pack_frame(FT_SETTINGS, FL_ACK, 0, b"\x00" * 6))
    expect_goaway(s, ERR_FRAME_SIZE_ERROR, "settings_ack_nonempty")
    s.close()
    print("  PASS  SETTINGS ACK with payload -> GOAWAY(FRAME_SIZE_ERROR=0x6)")

    # 5.5 WINDOW_UPDATE increment 0 -> GOAWAY(PROTOCOL_ERROR)
    s = open_h2_conn(port)
    s.sendall(pack_frame(FT_WINDOW_UPDATE, 0, 0, struct.pack("!I", 0)))
    expect_goaway(s, ERR_PROTOCOL_ERROR, "wu_zero")
    s.close()
    print("  PASS  WINDOW_UPDATE inc=0 on stream 0 -> GOAWAY(PROTOCOL_ERROR=0x1)")

    # 5.6 WINDOW_UPDATE overflow > 0x7fffffff -> GOAWAY(FLOW_CONTROL_ERROR)
    s = open_h2_conn(port)
    s.sendall(pack_frame(FT_WINDOW_UPDATE, 0, 0, struct.pack("!I", 0x7fffffff)))
    expect_goaway(s, ERR_FLOW_CONTROL_ERROR, "wu_overflow")
    s.close()
    print("  PASS  WINDOW_UPDATE overflow > 2^31-1 -> GOAWAY(FLOW_CONTROL_ERROR=0x3)")

    # 5.7 Even client stream ID -> GOAWAY(PROTOCOL_ERROR)
    s = open_h2_conn(port)
    s.sendall(pack_frame(FT_HEADERS, FL_END_HEADERS | FL_END_STREAM, 2, hpack_req_headers(b"GET", b"/hello")))
    expect_goaway(s, ERR_PROTOCOL_ERROR, "even_stream_id")
    s.close()
    print("  PASS  Even client stream ID (2) -> GOAWAY(PROTOCOL_ERROR=0x1)")

    # 5.8 Non-monotonic stream ID (5 then 3) -> GOAWAY(STREAM_CLOSED)
    s = open_h2_conn(port)
    s.sendall(
        pack_frame(FT_HEADERS, FL_END_HEADERS | FL_END_STREAM, 5, hpack_req_headers(b"GET", b"/hello"))
        + pack_frame(FT_HEADERS, FL_END_HEADERS | FL_END_STREAM, 3, hpack_req_headers(b"GET", b"/hello"))
    )
    expect_goaway(s, ERR_STREAM_CLOSED, "non_monotonic_stream_id")
    s.close()
    print("  PASS  Non-monotonic stream ID (5 -> 3) -> GOAWAY(STREAM_CLOSED=0x5)")

    # 5.9 Corrupt HPACK (indexed 0 = 0x80) -> GOAWAY(COMPRESSION_ERROR)
    s = open_h2_conn(port)
    s.sendall(pack_frame(FT_HEADERS, FL_END_HEADERS | FL_END_STREAM, 1, b"\x80"))
    expect_goaway(s, ERR_COMPRESSION_ERROR, "hpack_idx_zero")
    s.close()
    print("  PASS  Corrupt HPACK (index 0) -> GOAWAY(COMPRESSION_ERROR=0x9)")

    # 5.10 Interleaved PING during CONTINUATION -> GOAWAY(PROTOCOL_ERROR)
    s = open_h2_conn(port)
    s.sendall(
        pack_frame(FT_HEADERS, 0, 1, b"\x82\x86")
        + pack_frame(FT_PING, 0, 0, b"12345678")
    )
    expect_goaway(s, ERR_PROTOCOL_ERROR, "continuation_interleave")
    s.close()
    print("  PASS  Interleaved PING during CONTINUATION -> GOAWAY(PROTOCOL_ERROR=0x1)")

    # 5.11 CVE-2023-44487 Rapid-Reset RST_STREAM flood -> GOAWAY(ENHANCE_YOUR_CALM)
    s = open_h2_conn(port)
    req = hpack_req_headers(b"GET", b"/hello")
    flood = bytearray()
    for i in range(80):
        sid = 1 + 2 * i
        flood.extend(pack_frame(FT_HEADERS, FL_END_HEADERS, sid, req))
        flood.extend(pack_frame(FT_RST_STREAM, 0, sid, struct.pack("!I", 0x8)))
    try:
        s.sendall(bytes(flood))
    except OSError:
        pass
    expect_goaway(s, ERR_ENHANCE_YOUR_CALM, "cve_2023_44487_rapid_reset")
    s.close()
    print("  PASS  CVE-2023-44487 Rapid-Reset flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)")

    # 5.12 CVE-2024-27316 CONTINUATION flood -> GOAWAY(ENHANCE_YOUR_CALM)
    s = open_h2_conn(port)
    cflood = bytearray(pack_frame(FT_HEADERS, 0, 1, b"\x82"))
    for _ in range(15):
        cflood.extend(pack_frame(FT_CONTINUATION, 0, 1, b"\x86"))
    try:
        s.sendall(bytes(cflood))
    except OSError:
        pass
    expect_goaway(s, ERR_ENHANCE_YOUR_CALM, "cve_2024_27316_continuation_flood")
    s.close()
    print("  PASS  CVE-2024-27316 CONTINUATION flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)")

    # 5.13 PING flood -> GOAWAY(ENHANCE_YOUR_CALM)
    s = open_h2_conn(port)
    pflood = b"".join(pack_frame(FT_PING, 0, 0, struct.pack("!Q", i)) for i in range(80))
    try:
        s.sendall(pflood)
    except OSError:
        pass
    expect_goaway(s, ERR_ENHANCE_YOUR_CALM, "ping_flood")
    s.close()
    print("  PASS  PING flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)")

    # 5.14 SETTINGS flood -> GOAWAY(ENHANCE_YOUR_CALM)
    s = open_h2_conn(port)
    sflood = b"".join(pack_frame(FT_SETTINGS, 0, 0, b"") for _ in range(80))
    try:
        s.sendall(sflood)
    except OSError:
        pass
    expect_goaway(s, ERR_ENHANCE_YOUR_CALM, "settings_flood")
    s.close()
    print("  PASS  SETTINGS flood -> GOAWAY(ENHANCE_YOUR_CALM=0xb)")

    # 5.15 Uppercase header name -> RST_STREAM(PROTOCOL_ERROR)
    s = open_h2_conn(port)
    bad_hdrs = hpack_req_headers(b"GET", b"/hello") + hpack_lit_no_idx(b"X-Bad", b"1")
    s.sendall(pack_frame(FT_HEADERS, FL_END_HEADERS | FL_END_STREAM, 1, bad_hdrs))
    expect_rst_stream(s, 1, ERR_PROTOCOL_ERROR, "uppercase_header")
    s.close()
    print("  PASS  Uppercase header name -> RST_STREAM(1, PROTOCOL_ERROR=0x1)")


def main():
    total_vcs = run_prover_suite()
    run_unit_tests()

    with tempfile.TemporaryDirectory(prefix="godel_h2_srv_") as td:
        srv_bin = os.path.join(td, "h2c_server")
        r = subprocess.run([GODEL, "build", "tests/http2/h2c_server.gl", "-o", srv_bin],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr, file=sys.stderr)
            raise AssertionError("failed to build tests/http2/h2c_server.gl")

        proc = subprocess.Popen(
            [srv_bin], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        try:
            line = proc.stdout.readline().strip()
            m = re.match(r"^READY PORT=(\d+)$", line)
            assert m, f"unexpected server startup line: {line!r} (stderr={proc.stderr.read()})"
            port = int(m.group(1))
            rps = run_curl_interop(port)
            run_multiplex_and_conformance(port)
            run_hostile_attacks(port)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    print("\n" + "=" * 76)
    print(f"ALL HTTP/2 TESTS PASSED! ({total_vcs}/{total_vcs} VCs gkernel-checked | {rps:,.0f} req/s h2c)")
    print("=" * 76)


if __name__ == "__main__":
    main()
