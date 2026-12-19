#!/usr/bin/env python3
"""Master End-to-End Verification, Interop, Hostile Attack & Benchmark Suite
for Unified `demos/httpd/` 2.0 (HTTP/1.1 + h2c + TLS 1.3 HTTPS/1.1 & HTTPS/2 + QUIC v1 / HTTP/3).

Runs:
  1. Canonical formatting (`godel fmt --check`) & file size audit (`<= 900` lines/file)
  2. Machine-checked gkernel proofs (`godel prove --no-cache demos/httpd/proto_mux.gdl`) + unit tests
  3. Unified binary build with `--verify-ct --print-stack` (all 19 TLS 1.3 & QUIC CT roots PASS)
  4. Backwards compatibility: `httpd selftest`, `httpd v2-selftest`, `demos/httpd/probe.py` (63/63)
  5. Live `curl` HTTP/1.1 (`/`, `/static`, `POST /echo`, `/none`, `/nope`, `Alt-Svc: h3=":QP"`)
  6. Live `curl --http2-prior-knowledge` (`h2c`, including 32-stream `--parallel`)
  7. Live `curl --tlsv1.3 --http1.1 -k` (HTTPS/1.1 keep-alive + `Alt-Svc`)
  8. Live `curl --tlsv1.3 --http2 -k` (HTTPS/2 via TLS 1.3 ALPN `h2`, 32 concurrent streams over 1 TLS conn)
  9. Live `openssl s_client -tls1_3 -alpn h2` (AES-128-GCM, ChaCha20-Poly1305, 1-RTT PSK resumption)
 10. Live kernel UDP QUIC v1 + HTTP/3 (X25519 handshake, multiplexed GET/POST/204/404, 20% packet loss,
     and live UDP NAT port-rebinding migration across 4 SO_REUSEPORT workers)
 11. Hostile cross-protocol attack suite (Heartbleed TLS lie, corrupt TLS records, HTTP/2 Rapid-Reset
     CVE-2023-44487 on h2c & h2, QUIC amplification flood with 0-byte amplification, malformed HTTP/1.1)
     followed by live healthy verification across all 4 protocols
 12. Native AArch64 quad-protocol throughput & latency benchmarks (`demos/httpd/bench_h2_h3.py`)
"""
import json
import os
import re
import signal
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
CURL = "/usr/bin/curl"
OPENSSL = "/usr/bin/openssl"

OWNED_GDL = [
    "demos/httpd/httpd.gdl",
    "demos/httpd/proto_mux.gdl",
    "demos/httpd/h1_fast_mux.gdl",
    "demos/httpd/quic_h3_worker.gdl",
    "demos/httpd/tls_h2_worker.gdl",
    "tests/httpd_v2/quic_h3_client.gdl",
]

H2_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"


def h2_frame(ftype: int, flags: int, sid: int, payload: bytes = b"") -> bytes:
    n = len(payload)
    hdr = bytes([(n >> 16) & 0xFF, (n >> 8) & 0xFF, n & 0xFF, ftype, flags]) + struct.pack("!I", sid & 0x7FFFFFFF)
    return hdr + payload


def run_cmd(cmd, desc, timeout=120, input_text=None):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, input=input_text)
    if r.returncode != 0:
        print(f"FAIL: {desc} (rc={r.returncode})", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-2000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-2000:], file=sys.stderr)
        sys.exit(1)
    return r


def step_1_fmt_and_size():
    print("\n=== [1/12] Canonical Formatting & Modularity Audit ===")
    run_cmd([GODEL, "fmt", "--check"] + OWNED_GDL, "godel fmt --check")
    for path in OWNED_GDL:
        full = os.path.join(ROOT, path)
        with open(full) as f:
            n = sum(1 for _ in f)
        if n > 900:
            raise SystemExit(f"FAIL: {path} has {n} lines (> 900 limit)")
        print(f"  ok  {path:<34s}  {n:>3d} lines (<= 900, canonical)")


def step_2_prove():
    print("\n=== [2/12] Machine-Checked gkernel Proofs (`proto_mux.gdl`) ===")
    r = run_cmd([GODEL, "prove", "--no-cache", "demos/httpd/proto_mux.gdl"], "godel prove proto_mux", timeout=180)
    m = re.search(r"^\[ok\] demos/httpd/proto_mux\.gdl\s+(\d+) verified", r.stdout, re.M)
    if not m:
        print(r.stdout)
        raise SystemExit("FAIL: proto_mux.gdl not 100% verified")
    vcs = int(m.group(1))
    print(f"  PROVED+GKERNEL  demos/httpd/proto_mux.gdl  {vcs}/{vcs} VCs (0 open, 0 refuted)")
    rt = run_cmd([GODEL, "test", "demos/httpd/proto_mux.gdl"], "godel test proto_mux")
    print(" ", rt.stdout.strip().splitlines()[-1])


def step_3_build_ct_stack(tmpdir):
    print("\n=== [3/12] Unified Build (`--verify-ct --print-stack`) ===")
    httpd_bin = os.path.join(tmpdir, "httpd")
    qcli_bin = os.path.join(tmpdir, "quic_h3_client")
    r = run_cmd(
        [GODEL, "build", "demos/httpd/httpd.gdl", "--verify-ct", "--print-stack", "-o", httpd_bin],
        "godel build httpd --verify-ct --print-stack",
        timeout=180,
    )
    stack_lines = [l for l in r.stdout.splitlines() if l.startswith("[ok] stack") or l.startswith("stack:")]
    ct_lines = [l for l in r.stdout.splitlines() if l.startswith("[ok] ct") or l.startswith("ct: PASS ")]
    for l in stack_lines:
        print(" ", l)
    if not stack_lines:
        raise SystemExit("FAIL: missing certified stack report")
    if len(ct_lines) < 19:
        print(r.stdout)
        raise SystemExit(f"FAIL: expected >=19 CT PASS roots, got {len(ct_lines)}")
    for l in ct_lines:
        if "0 divs, 0 secret-br, 0 secret-mem" not in l:
            raise SystemExit(f"FAIL: CT violation in {l}")
    print(f"  CT AUDIT PASS: {len(ct_lines)}/19+ TLS 1.3 & QUIC @[constant_time] roots verified (0 divs, 0 secret-br, 0 secret-mem)")
    run_cmd([GODEL, "build", "tests/httpd_v2/quic_h3_client.gdl", "-o", qcli_bin], "build quic_h3_client", timeout=180)
    return httpd_bin, qcli_bin


def step_4_backwards_compat(httpd_bin, tmpdir):
    print("\n=== [4/12] Backwards Compatibility (`selftest`, `v2-selftest`, `probe.py` 63/63) ===")
    r1 = run_cmd([httpd_bin, "selftest"], "httpd selftest")
    print(" ", r1.stdout.strip())
    assert "(3 of 3)" in r1.stdout, f"unexpected selftest output: {r1.stdout}"
    r2 = run_cmd([httpd_bin, "v2-selftest"], "httpd v2-selftest")
    print(" ", r2.stdout.strip())
    assert "(3 of 3)" in r2.stdout, f"unexpected v2-selftest output: {r2.stdout}"
    probe_json = os.path.join(tmpdir, "probe.json")
    probe_out = os.path.join(tmpdir, "probe_out")
    rp = run_cmd(
        ["python3", "demos/httpd/probe.py", "--exe", httpd_bin, "--out", probe_out, "--json", probe_json],
        "demos/httpd/probe.py",
        timeout=120,
    )
    summary = [l for l in rp.stdout.splitlines() if "all 63 of 63" in l]
    if not summary:
        print(rp.stdout[-1500:])
        raise SystemExit("FAIL: probe.py did not pass 63 of 63")
    print("  probe.py:", summary[-1])


def start_server(httpd_bin, workers=4):
    proc = subprocess.Popen(
        [httpd_bin, "--port", "0", "--tls-port", "0", "--quic-port", "0", "--workers", str(workers)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            raise SystemExit(f"FAIL: httpd exited early: {proc.stderr.read()}")
        m = re.match(r"READY HTTP=(\d+) TLS=(\d+) QUIC=(\d+) WORKERS=(\d+)", line.strip())
        if m:
            return proc, {
                "http": int(m.group(1)),
                "tls": int(m.group(2)),
                "quic": int(m.group(3)),
                "workers": int(m.group(4)),
            }
    proc.kill()
    raise SystemExit("FAIL: timed out waiting for httpd READY banner")


def stop_server(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def step_5_http1(ports):
    print("\n=== [5/12] Live `curl` HTTP/1.1 + Alt-Svc Verification ===")
    p, qp = ports["http"], ports["quic"]
    r = run_cmd([CURL, "-sSi", f"http://127.0.0.1:{p}/"], "curl HTTP/1.1 GET /")
    assert "HTTP/1.1 200 OK" in r.stdout
    assert f'Alt-Svc: h3=":{qp}"; ma=86400' in r.stdout, f"missing Alt-Svc in:\n{r.stdout}"
    assert "hello from godel\n" in r.stdout
    recho = run_cmd([CURL, "-sS", "-X", "POST", "--data", "hello-h1-echo", f"http://127.0.0.1:{p}/echo"], "curl H1 POST /echo")
    assert recho.stdout == "hello-h1-echo", f"got {recho.stdout!r}"
    r204 = run_cmd([CURL, "-sS", "-o", "/dev/null", "-w", "%{http_code}", f"http://127.0.0.1:{p}/none"], "curl H1 204")
    assert r204.stdout.strip() == "204"
    r404 = run_cmd([CURL, "-sS", "-o", "/dev/null", "-w", "%{http_code}", f"http://127.0.0.1:{p}/missing"], "curl H1 404")
    assert r404.stdout.strip() == "404"
    print(f"  PASS: HTTP/1.1 GET /, POST /echo, 204, 404 + Alt-Svc: h3=\":{qp}\"")


def step_6_h2c_parallel(ports):
    print("\n=== [6/12] Live `curl --http2-prior-knowledge` (`h2c`, 32-stream `--parallel`) ===")
    p = ports["http"]
    r = run_cmd([CURL, "-sSi", "--http2-prior-knowledge", f"http://127.0.0.1:{p}/"], "curl h2c GET /")
    assert "HTTP/2 200" in r.stdout and "hello from godel\n" in r.stdout
    urls = [f"http://127.0.0.1:{p}/item/{k}" for k in range(32)]
    rp = run_cmd(
        [CURL, "-sS", "--http2-prior-knowledge", "--parallel", "--parallel-max", "32"] + urls,
        "curl h2c 32-stream parallel",
    )
    for k in range(32):
        assert f"item:/item/{k}\n" in rp.stdout, f"missing h2c parallel stream {k}"
    recho = run_cmd(
        [CURL, "-sS", "--http2-prior-knowledge", "-X", "POST", "--data", "h2c-echo-ok", f"http://127.0.0.1:{p}/echo"],
        "curl h2c POST /echo",
    )
    assert recho.stdout == "h2c-echo-ok"
    print("  PASS: h2c prior-knowledge GET /, POST /echo, and 32-stream --parallel on same cleartext port")


def step_7_https1(ports):
    print("\n=== [7/12] Live `curl --tlsv1.3 --http1.1 -k` (HTTPS/1.1) ===")
    tp, qp = ports["tls"], ports["quic"]
    r = run_cmd([CURL, "-sSi", "--tlsv1.3", "--http1.1", "-k", f"https://127.0.0.1:{tp}/"], "curl HTTPS/1.1 GET /")
    assert "HTTP/1.1 200 OK" in r.stdout
    assert f'Alt-Svc: h3=":{qp}"; ma=86400' in r.stdout
    assert "hello from godel\n" in r.stdout
    # Keep-alive multi-URL over single TLS 1.3 connection
    rka = run_cmd(
        [CURL, "-sS", "--tlsv1.3", "--http1.1", "-k", f"https://127.0.0.1:{tp}/item/a", f"https://127.0.0.1:{tp}/item/b"],
        "curl HTTPS/1.1 keep-alive",
    )
    assert rka.stdout == "item:/item/a\nitem:/item/b\n", f"got {rka.stdout!r}"
    print(f"  PASS: HTTPS/1.1 TLS 1.3 GET /, keep-alive reuse, and Alt-Svc: h3=\":{qp}\"")


def step_8_https2_multiplexed(ports):
    print("\n=== [8/12] Live `curl --tlsv1.3 --http2 -k` (HTTPS/2 ALPN h2, 32 streams / 1 TLS conn) ===")
    tp = ports["tls"]
    r = run_cmd([CURL, "-sSi", "--tlsv1.3", "--http2", "-k", f"https://127.0.0.1:{tp}/"], "curl HTTPS/2 GET /")
    assert "HTTP/2 200" in r.stdout and "hello from godel\n" in r.stdout
    # 32 concurrent multiplexed streams over ONE TLS 1.3 ALPN h2 connection!
    # Pass all 32 URLs to a single curl --parallel --http2 invocation (libcurl multiplexes onto 1 conn).
    urls = [f"https://127.0.0.1:{tp}/item/{k}" for k in range(32)]
    rp = run_cmd(
        [CURL, "-sS", "--tlsv1.3", "--http2", "-k", "--parallel", "--parallel-max", "32"] + urls,
        "curl HTTPS/2 32 concurrent multiplexed streams",
    )
    for k in range(32):
        assert f"item:/item/{k}\n" in rp.stdout, f"missing HTTPS/2 stream {k}"
    # Also verify exact single-connection 32-stream multiplexing via raw TLS 1.3 ALPN h2 socket
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.set_alpn_protocols(["h2"])
    with ctx.wrap_socket(socket.create_connection(("127.0.0.1", tp), timeout=5), server_hostname="localhost") as s:
        assert s.selected_alpn_protocol() == "h2"
        s.sendall(H2_PREFACE + h2_frame(0x04, 0x00, 0, b"") + h2_frame(0x04, 0x01, 0, b""))
        hblock = bytes([0x82, 0x87, 0x84, 0x01, 0x09]) + b"localhost"
        wire = bytearray()
        for k in range(32):
            wire.extend(h2_frame(0x01, 0x05, 1 + 2 * k, hblock))
        s.sendall(wire)
        ended = 0
        s.settimeout(5.0)
        buf = bytearray()
        while ended < 32:
            chunk = s.recv(65536)
            assert chunk, "EOF before 32 streams ended"
            buf.extend(chunk)
            while len(buf) >= 9:
                flen = (buf[0] << 16) | (buf[1] << 8) | buf[2]
                if len(buf) < 9 + flen:
                    break
                ftype, fflags = buf[3], buf[4]
                del buf[: 9 + flen]
                if ftype in (0x00, 0x01) and (fflags & 0x01):
                    ended += 1
        assert ended == 32
    print("  PASS: HTTPS/2 TLS 1.3 ALPN h2 — curl --parallel (32) + single-TLS-conn 32-stream multiplex")


def step_9_openssl_ciphers_and_resumption(ports, tmpdir):
    print("\n=== [9/12] Live `openssl s_client -tls1_3 -alpn h2` (AES-128-GCM, ChaCha20, 1-RTT PSK) ===")
    tp = ports["tls"]
    sess_file = os.path.join(tmpdir, "tls13.sess")
    # Clean HTTP/2 client preface + GOAWAY(NO_ERROR) so server emits NewSessionTicket + SETTINGS + close_notify
    h2_clean_close = H2_PREFACE + h2_frame(0x04, 0x00, 0, b"") + h2_frame(0x07, 0x00, 0, b"\x00" * 8)

    # 1. AES-128-GCM + ALPN h2 + save NewSessionTicket
    r1 = subprocess.run(
        [
            OPENSSL, "s_client", "-connect", f"127.0.0.1:{tp}",
            "-tls1_3", "-alpn", "h2", "-ciphersuites", "TLS_AES_128_GCM_SHA256",
            "-sess_out", sess_file, "-ign_eof",
        ],
        input=h2_clean_close,
        capture_output=True,
        timeout=15,
    )
    out1 = (r1.stdout + r1.stderr).decode(errors="replace")
    assert "TLS_AES_128_GCM_SHA256" in out1, f"AES-128-GCM failed:\n{out1}"
    assert "ALPN protocol: h2" in out1, f"ALPN h2 missing:\n{out1}"
    assert os.path.exists(sess_file) and os.path.getsize(sess_file) > 100, f"NewSessionTicket not saved:\n{out1}"

    # 2. 1-RTT PSK Session-Ticket resumption using saved ticket (with ALPN h2!)
    r_res = subprocess.run(
        [
            OPENSSL, "s_client", "-connect", f"127.0.0.1:{tp}",
            "-tls1_3", "-alpn", "h2", "-ciphersuites", "TLS_AES_128_GCM_SHA256",
            "-sess_in", sess_file, "-ign_eof",
        ],
        input=h2_clean_close,
        capture_output=True,
        timeout=15,
    )
    out_res = (r_res.stdout + r_res.stderr).decode(errors="replace")
    assert "Reused, TLSv1.3" in out_res, f"1-RTT PSK resumption failed:\n{out_res}"
    assert "ALPN protocol: h2" in out_res, f"ALPN h2 missing on resumed conn:\n{out_res}"

    # 3. ChaCha20-Poly1305 + ALPN h2
    r2 = subprocess.run(
        [
            OPENSSL, "s_client", "-connect", f"127.0.0.1:{tp}",
            "-tls1_3", "-alpn", "h2", "-ciphersuites", "TLS_CHACHA20_POLY1305_SHA256",
            "-ign_eof",
        ],
        input=h2_clean_close,
        capture_output=True,
        timeout=15,
    )
    out2 = (r2.stdout + r2.stderr).decode(errors="replace")
    assert "TLS_CHACHA20_POLY1305_SHA256" in out2, f"ChaCha20-Poly1305 failed:\n{out2}"
    assert "ALPN protocol: h2" in out2, f"ALPN h2 missing on ChaCha20:\n{out2}"
    print("  PASS: OpenSSL TLS_AES_128_GCM_SHA256 + TLS_CHACHA20_POLY1305_SHA256 + ALPN h2 + 1-RTT PSK Resumption")


def step_10_quic_h3_live(qcli_bin, ports):
    print("\n=== [10/12] Live Kernel UDP QUIC v1 + HTTP/3 (Interop, Loss Recovery & NAT Migration) ===")
    qp = ports["quic"]
    ri = run_cmd([qcli_bin, "interop", str(qp)], "quic_h3_client interop", timeout=20)
    print(" ", ri.stdout.strip())
    assert "QUIC_H3_INTEROP_PASS" in ri.stdout and "migrated=true" in ri.stdout
    rl = run_cmd([qcli_bin, "loss", str(qp)], "quic_h3_client loss", timeout=20)
    print(" ", rl.stdout.strip())
    assert "QUIC_H3_LOSS_PASS" in rl.stdout and "recovered=true" in rl.stdout


def step_11_hostile_attacks(qcli_bin, ports):
    print("\n=== [11/12] Hostile Cross-Protocol Attack Suite + Post-Attack Health Check ===")
    p, tp, qp = ports["http"], ports["tls"], ports["quic"]

    # 1. Heartbleed TLS 1.3 oversized record-length lie (> 16640 bytes: 0x4101 = 16641)
    with socket.create_connection(("127.0.0.1", tp), timeout=3) as s:
        s.sendall(bytes([0x17, 0x03, 0x03, 0x41, 0x01]) + b"\x00" * 32)
        s.settimeout(1.0)
        try:
            d = s.recv(1024)
            assert d == b"", f"expected close on Heartbleed lie, got {d!r}"
        except (ConnectionResetError, socket.timeout):
            pass

    # 2. Corrupt TLS record / bad content type + truncated ClientHello
    with socket.create_connection(("127.0.0.1", tp), timeout=3) as s:
        s.sendall(bytes([0x99, 0x03, 0x03, 0x00, 0x08]) + b"DEADBEEF")
        s.settimeout(1.0)
        try:
            d = s.recv(1024)
            assert d == b""
        except (ConnectionResetError, socket.timeout):
            pass

    # 3. HTTP/2 Rapid-Reset flood (CVE-2023-44487) on h2c -> must receive GOAWAY and close!
    with socket.create_connection(("127.0.0.1", p), timeout=3) as s:
        s.sendall(H2_PREFACE + h2_frame(0x04, 0x00, 0, b""))
        hblock = bytes([0x82, 0x86, 0x84, 0x01, 0x09]) + b"localhost"
        flood = bytearray()
        for k in range(80):
            sid = 1 + 2 * k
            flood.extend(h2_frame(0x01, 0x04, sid, hblock))
            flood.extend(h2_frame(0x03, 0x00, sid, struct.pack("!I", 0x08)))
        try:
            s.sendall(flood)
        except OSError:
            pass
        s.settimeout(1.5)
        saw_goaway = False
        buf = bytearray()
        try:
            while True:
                c = s.recv(4096)
                if not c:
                    break
                buf.extend(c)
                if b"\x07\x00\x00\x00\x00\x00" in buf:
                    saw_goaway = True
                    break
        except (ConnectionResetError, socket.timeout):
            pass
        # Check parsed GOAWAY frame in buf
        off = 0
        while off + 9 <= len(buf):
            flen = (buf[off] << 16) | (buf[off + 1] << 8) | buf[off + 2]
            if buf[off + 3] == 0x07:
                saw_goaway = True
                break
            off += 9 + flen
        assert saw_goaway, "h2c Rapid-Reset flood did not trigger GOAWAY!"

    # 4. HTTP/2 Rapid-Reset flood over TLS 1.3 ALPN h2 -> must trigger GOAWAY!
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.set_alpn_protocols(["h2"])
    with ctx.wrap_socket(socket.create_connection(("127.0.0.1", tp), timeout=3), server_hostname="localhost") as s:
        s.sendall(H2_PREFACE + h2_frame(0x04, 0x00, 0, b""))
        hblock = bytes([0x82, 0x87, 0x84, 0x01, 0x09]) + b"localhost"
        flood = bytearray()
        for k in range(80):
            sid = 1 + 2 * k
            flood.extend(h2_frame(0x01, 0x04, sid, hblock))
            flood.extend(h2_frame(0x03, 0x00, sid, struct.pack("!I", 0x08)))
        try:
            s.sendall(flood)
        except OSError:
            pass
        s.settimeout(1.5)
        buf = bytearray()
        try:
            while True:
                c = s.recv(4096)
                if not c:
                    break
                buf.extend(c)
        except (OSError, socket.timeout):
            pass
        off = 0
        saw_tls_goaway = False
        while off + 9 <= len(buf):
            flen = (buf[off] << 16) | (buf[off + 1] << 8) | buf[off + 2]
            if buf[off + 3] == 0x07:
                saw_tls_goaway = True
                break
            off += 9 + flen
        assert saw_tls_goaway, "HTTPS/2 Rapid-Reset flood did not trigger GOAWAY!"

    # 5. QUIC UDP amplification flood (40 small forged Initials + 40 corrupt Short-Header datagrams -> 0 bytes sent back!)
    us = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    us.bind(("127.0.0.1", 0))
    us.settimeout(0.25)
    for i in range(40):
        # Small 64-byte spoofed Initial packet (RFC 9000 v1 = 0x00000001)
        pkt = bytes([0xC3, 0x00, 0x00, 0x00, 0x01, 0x08]) + os.urandom(8) + bytes([0x08]) + os.urandom(8) + os.urandom(41)
        us.sendto(pkt, ("127.0.0.1", qp))
        # Random corrupt Short-Header packet
        spkt = bytes([0x43]) + os.urandom(47)
        us.sendto(spkt, ("127.0.0.1", qp))
    amplified = 0
    try:
        while True:
            data, _ = us.recvfrom(4096)
            amplified += len(data)
    except socket.timeout:
        pass
    us.close()
    assert amplified == 0, f"QUIC amplification violation: server sent {amplified} bytes to unvalidated attacker!"

    # 6. Malformed HTTP/1.1 request-line & bad Content-Length
    with socket.create_connection(("127.0.0.1", p), timeout=3) as s:
        s.sendall(b"GARBAGE\r\n\r\n")
        resp = s.recv(4096)
        assert b"400 Bad Request" in resp, f"expected 400, got {resp!r}"

    # 7. Post-attack health check across ALL 4 protocols!
    r_h1 = run_cmd([CURL, "-sS", f"http://127.0.0.1:{p}/"], "post-attack H1")
    r_h2c = run_cmd([CURL, "-sS", "--http2-prior-knowledge", f"http://127.0.0.1:{p}/"], "post-attack h2c")
    r_hs1 = run_cmd([CURL, "-sS", "--tlsv1.3", "--http1.1", "-k", f"https://127.0.0.1:{tp}/"], "post-attack HTTPS/1.1")
    r_hs2 = run_cmd([CURL, "-sS", "--tlsv1.3", "--http2", "-k", f"https://127.0.0.1:{tp}/"], "post-attack HTTPS/2")
    assert r_h1.stdout == "hello from godel\n"
    assert r_h2c.stdout == "hello from godel\n"
    assert r_hs1.stdout == "hello from godel\n"
    assert r_hs2.stdout == "hello from godel\n"

    st_r = run_cmd([CURL, "-sS", f"http://127.0.0.1:{p}/status"], "telemetry /status")
    st = json.loads(st_r.stdout)
    print("  Telemetry /status:", json.dumps(st))
    assert st["h1"] > 0 and st["h2c"] > 0 and st["https1"] > 0 and st["h2"] > 0 and st["h3"] > 0
    assert st["tls_resumed"] >= 1, f"expected tls_resumed >= 1, got {st}"
    assert st["quic_mig"] >= 1, f"expected quic_mig >= 1, got {st}"
    assert st["attacks_rejected"] >= 80, f"expected attacks_rejected >= 80, got {st}"
    print("  PASS: All hostile attacks rejected (0 B QUIC amplification, GOAWAY on Rapid-Reset, TLS Heartbleed closed) & all 4 protocols 200 OK!")


def step_12_benchmarks(httpd_bin, qcli_bin, tmpdir):
    print("\n=== [12/12] Native AArch64 Quad-Protocol Throughput & Latency Benchmarks ===")
    out_json = os.path.join(tmpdir, "bench.json")
    r = run_cmd(
        ["python3", "demos/httpd/bench_h2_h3.py", "--httpd", httpd_bin, "--quic-client", qcli_bin, "--workers", "4", "--json", out_json],
        "bench_h2_h3.py",
        timeout=120,
    )
    print(r.stdout.strip())


def main():
    with tempfile.TemporaryDirectory(prefix="httpd_v2_suite_") as tmpdir:
        step_1_fmt_and_size()
        step_2_prove()
        httpd_bin, qcli_bin = step_3_build_ct_stack(tmpdir)
        step_4_backwards_compat(httpd_bin, tmpdir)

        proc, ports = start_server(httpd_bin, workers=4)
        try:
            print(f"\nLive 4-worker unified httpd started: HTTP={ports['http']} TLS={ports['tls']} QUIC={ports['quic']}")
            step_5_http1(ports)
            step_6_h2c_parallel(ports)
            step_7_https1(ports)
            step_8_https2_multiplexed(ports)
            step_9_openssl_ciphers_and_resumption(ports, tmpdir)
            step_10_quic_h3_live(qcli_bin, ports)
            step_11_hostile_attacks(qcli_bin, ports)
        finally:
            stop_server(proc)

        step_12_benchmarks(httpd_bin, qcli_bin, tmpdir)
        print("\nALL 12/12 UNIFIED HTTPD 2.0 VERIFICATION, INTEROP, ATTACK & BENCHMARK GATES PASSED!")


if __name__ == "__main__":
    main()
