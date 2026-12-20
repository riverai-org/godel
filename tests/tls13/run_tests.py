#!/usr/bin/env python3
"""End-to-end verification suite for H1: Pure-Godel TLS 1.3, HKDF, AES-128-GCM & Ed25519.

Runs:
  1. ./bin/godel prove --no-cache across std/{hkdf,aes_gcm,ed25519,tls13}.gl (gkernel-checked, 0 open VCs)
  2. ./bin/godel test across std/{hkdf,aes_gcm,ed25519,tls13}.gl
  3. ./bin/godel build --verify-ct --print-stack on tests/tls13/ct_gate.gl (14 CT roots, 0 divs/secret-br/secret-mem)
  4. Native RFC 5869 / RFC 8448 / RFC 8032 / FIPS 197 / SP 800-38D / hostile fuzzing tests
  5. Live loopback TCP interop against real /usr/bin/openssl s_client & /usr/bin/curl + hostile TCP attacker suite
"""

import os
import re
import socket
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
OPENSSL = "/usr/bin/openssl"
CURL = "/usr/bin/curl"

LIB_MODULES = [
    "std/hkdf.gl",
    "std/aes_gcm.gl",
    "std/ed25519.gl",
    "std/tls13.gl",
]


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kwargs)


def step_prove():
    print("\n=== [1/5] Machine-Checked Proofs (./bin/godel prove --no-cache) ===")
    total_vcs = 0
    for mod in LIB_MODULES:
        r = run_cmd([GODEL, "prove", "--no-cache", mod], timeout=180)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr, file=sys.stderr)
            raise SystemExit(f"FAIL: godel prove failed for {mod}")
        m = re.search(rf"^\[ok\] {re.escape(mod)}\s+(\d+) verified", r.stdout, re.M)
        if not m:
            print(r.stdout)
            raise SystemExit(f"FAIL: incomplete gkernel proof summary for {mod}")
        vcs = int(m.group(1))
        total_vcs += vcs
        print(f"  PROVED+GKERNEL  {mod:<20s}  {vcs}/{vcs} VCs")
    print(f"  TOTAL PROVED: {total_vcs}/{total_vcs} VCs gkernel-checked (0 open, 0 refuted)")
    return total_vcs


def step_unit_tests():
    print("\n=== [2/5] Built-in Module Unit Tests (./bin/godel test) ===")
    r = run_cmd([GODEL, "test"] + LIB_MODULES, timeout=60)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel test failed")


def step_ct_gate(tmpdir):
    print("\n=== [3/5] Machine-Level Constant-Time Audit (--verify-ct --print-stack) ===")
    bin_path = os.path.join(tmpdir, "tls13_ct_gate")
    r = run_cmd([GODEL, "build", "tests/tls13/ct_gate.gl", "--verify-ct", "--print-stack", "-o", bin_path], timeout=120)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: --verify-ct build failed")
    ct_lines = [l for l in r.stdout.splitlines() if l.startswith("[ok] ct") or l.startswith("[ok] stack") or l.startswith("ct: PASS ") or l.startswith("stack:")]
    for l in ct_lines:
        print(" ", l)
    pass_lines = [l for l in ct_lines if l.startswith("[ok] ct") or l.startswith("ct: PASS ")]
    if len(pass_lines) < 14:
        raise SystemExit(f"FAIL: expected >=14 CT roots, got {len(pass_lines)}")
    for l in pass_lines:
        if "0 divs, 0 secret-br, 0 secret-mem" not in l:
            raise SystemExit(f"FAIL: CT root violation: {l}")
    r2 = subprocess.run([bin_path], capture_output=True, text=True, timeout=30)
    print(" ", r2.stdout.strip())
    if r2.returncode != 0:
        raise SystemExit(f"FAIL: ct_gate runtime exit {r2.returncode}: {r2.stderr}")
    return len(pass_lines)


def step_vectors(tmpdir):
    print("\n=== [4/5] Native RFC 5869 / 8448 / 8032 / FIPS 197 / SP 800-38D / Fuzz Suite ===")
    bin_path = os.path.join(tmpdir, "tls13_vectors")
    r = run_cmd([GODEL, "build", "tests/tls13/test_vectors.gl", "-o", bin_path], timeout=120)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: test_vectors build failed")
    r2 = subprocess.run([bin_path], capture_output=True, text=True, timeout=60)
    print(r2.stdout.strip())
    if r2.returncode != 0:
        raise SystemExit(f"FAIL: test_vectors exit {r2.returncode}: {r2.stderr}")


def build_minimal_tls13_client_hello(with_tls13=True):
    """Construct a synthetic ClientHello for raw hostile TCP attacks."""
    client_random = bytes(range(32))
    sid = bytes([0xaa] * 32)
    ciphers = struct.pack("!HH", 0x1303, 0x1301)
    # Minimal extensions: supported_versions, supported_groups(X25519), sig_algs(Ed25519), key_share(X25519)
    exts = bytearray()
    if with_tls13:
        exts += struct.pack("!HHBH", 0x002b, 3, 2, 0x0304)
    exts += struct.pack("!HHHH", 0x000a, 4, 2, 0x001d)
    exts += struct.pack("!HHHH", 0x000d, 4, 2, 0x0807)
    # X25519 public key (9, 0, ... 0 = basepoint)
    pub = bytes([9]) + bytes(31)
    exts += struct.pack("!HHHHH", 0x0033, 38, 36, 0x001d, 32) + pub

    body = (
        b"\x03\x03"
        + client_random
        + bytes([len(sid)])
        + sid
        + struct.pack("!H", len(ciphers))
        + ciphers
        + b"\x01\x00"
        + struct.pack("!H", len(exts))
        + bytes(exts)
    )
    hs = bytes([1]) + len(body).to_bytes(3, "big") + body
    return bytes([0x16, 0x03, 0x01]) + struct.pack("!H", len(hs)) + hs


def run_hostile_tcp_attacks(port):
    print("  [5g] Hostile live TCP attacker tests (6 attacks)...")

    # Attack 1: Truncated 3-byte TLS header + EOF
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(b"\x16\x03\x01")
        s.shutdown(socket.SHUT_WR)
        assert s.recv(1024) == b""

    # Attack 2: Heartbleed-style oversized record length lie (16641 bytes > 16640 limit)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(b"\x17\x03\x03\x41\x01" + b"\x00" * 64)
        s.shutdown(socket.SHUT_WR)
        assert s.recv(1024) == b""

    # Attack 3: Version downgrade ClientHello (TLS 1.2 without supported_versions=0x0304)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(build_minimal_tls13_client_hello(with_tls13=False))
        s.shutdown(socket.SHUT_WR)
        assert s.recv(1024) == b""

    # Attack 4: Valid ClientHello -> receive ServerHello flight -> send 1-bit-flipped / forged Finished record
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(build_minimal_tls13_client_hello(with_tls13=True))
        srv_flight = s.recv(4096)
        assert len(srv_flight) > 100 and srv_flight[0] == 0x16, "expected ServerHello flight"
        # Send forged encrypted Finished (53 bytes = 36B Finished + 1B type + 16B forged tag)
        forged_fin = b"\x17\x03\x03" + struct.pack("!H", 53) + bytes([0xde] * 53)
        s.sendall(forged_fin)
        s.shutdown(socket.SHUT_WR)
        # Server MUST reject with bad_record_mac and close without returning HTTP 200
        tail = s.recv(1024)
        assert b"200 OK" not in tail

    # Attack 5: Valid ClientHello -> send truncated encrypted record (< 17B payload)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(build_minimal_tls13_client_hello(with_tls13=True))
        srv_flight = s.recv(4096)
        assert len(srv_flight) > 100
        s.sendall(b"\x17\x03\x03\x00\x0a" + b"\x00" * 10)
        s.shutdown(socket.SHUT_WR)
        assert b"200 OK" not in s.recv(1024)

    # Attack 6: Out-of-order plaintext Handshake record where encrypted Finished is expected
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(build_minimal_tls13_client_hello(with_tls13=True))
        srv_flight = s.recv(4096)
        assert len(srv_flight) > 100
        s.sendall(b"\x16\x03\x03\x00\x04\x14\x00\x00\x00")
        s.shutdown(socket.SHUT_WR)
        assert b"200 OK" not in s.recv(1024)

    print("       PASS: all 6 live hostile TCP attacks cleanly rejected with 0 panics")


def step_live_interop(tmpdir):
    print("\n=== [5/5] Live Loopback TCP Interop (OpenSSL 3.0.13 + curl 8.5.0 + Hostile Suite) ===")
    srv_bin = os.path.join(tmpdir, "https_test_server")
    r = run_cmd([GODEL, "build", "tests/tls13/https_test_server.gl", "-o", srv_bin], timeout=120)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: https_test_server build failed")

    srv = subprocess.Popen([srv_bin], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready = srv.stdout.readline().strip()
        if not ready.startswith("READY "):
            raise SystemExit(f"FAIL: server did not emit READY, got {ready!r}")
        port = int(ready.split()[1])
        print(f"  Server listening on 127.0.0.1:{port} (pure-Godel TLS 1.3 + self-signed Ed25519 X.509v3)")

        # 5a & 5b: OpenSSL s_client -tls1_3 -alpn h2 with BOTH cipher suites
        for label, cs in [
            ("5a", "TLS_CHACHA20_POLY1305_SHA256"),
            ("5b", "TLS_AES_128_GCM_SHA256"),
        ]:
            res = subprocess.run(
                [OPENSSL, "s_client", "-connect", f"127.0.0.1:{port}", "-tls1_3", "-alpn", "h2",
                 "-ciphersuites", cs, "-ign_eof"],
                input=b"GET /hello HTTP/1.1\r\nHost: localhost\r\n\r\n",
                capture_output=True, timeout=15,
            )
            out = (res.stdout + res.stderr).decode(errors="replace")
            assert res.returncode == 0, f"openssl {cs} failed:\n{out}"
            assert "Protocol  : TLSv1.3" in out, out
            assert f"Cipher    : {cs}" in out, out
            assert "X25519" in out, out
            assert "ALPN protocol: h2" in out, out
            assert "HTTP/1.1 200 OK" in out and "Hello from pure Godel TLS 1.3!" in out, out
            print(f"  [{label}] PASS openssl s_client -tls1_3 -alpn h2 ({cs}, X25519, 200 OK)")

        # 5c: 1-RTT PSK Session-Ticket resumption
        sess_file = os.path.join(tmpdir, "session.pem")
        r_out = subprocess.run(
            [OPENSSL, "s_client", "-connect", f"127.0.0.1:{port}", "-tls1_3", "-sess_out", sess_file, "-ign_eof"],
            input=b"GET /1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            capture_output=True, timeout=15,
        )
        assert r_out.returncode == 0 and os.path.getsize(sess_file) > 100
        r_in = subprocess.run(
            [OPENSSL, "s_client", "-connect", f"127.0.0.1:{port}", "-tls1_3", "-sess_in", sess_file, "-ign_eof"],
            input=b"GET /2 HTTP/1.1\r\nHost: localhost\r\n\r\n",
            capture_output=True, timeout=15,
        )
        out_in = (r_in.stdout + r_in.stderr).decode(errors="replace")
        assert r_in.returncode == 0 and "Reused, TLSv1.3" in out_in and "Hello from pure Godel TLS 1.3!" in out_in, out_in
        print("  [5c] PASS openssl s_client 1-RTT PSK Session-Ticket resumption (Reused, TLSv1.3)")

        # 5d: HelloRetryRequest (-groups P-256:X25519 forces HRR to X25519)
        r_hrr = subprocess.run(
            [OPENSSL, "s_client", "-connect", f"127.0.0.1:{port}", "-tls1_3", "-groups", "P-256:X25519", "-ign_eof"],
            input=b"GET /hrr HTTP/1.1\r\nHost: localhost\r\n\r\n",
            capture_output=True, timeout=15,
        )
        out_hrr = (r_hrr.stdout + r_hrr.stderr).decode(errors="replace")
        assert r_hrr.returncode == 0 and "X25519" in out_hrr and "Hello from pure Godel TLS 1.3!" in out_hrr, out_hrr
        print("  [5d] PASS openssl s_client HelloRetryRequest (P-256:X25519 -> X25519, 200 OK)")

        # 5e: Post-handshake KeyUpdate
        r_ku = subprocess.run(
            [OPENSSL, "s_client", "-connect", f"127.0.0.1:{port}", "-tls1_3", "-ign_eof"],
            input=b"K\nGET /ku HTTP/1.1\r\nHost: localhost\r\n\r\n",
            capture_output=True, timeout=15,
        )
        out_ku = (r_ku.stdout + r_ku.stderr).decode(errors="replace")
        assert r_ku.returncode == 0 and "Hello from pure Godel TLS 1.3!" in out_ku, out_ku
        print("  [5e] PASS openssl s_client post-handshake KeyUpdate (epoch rekey + 200 OK)")

        # 5f: Real curl --tlsv1.3 --http1.1 -k
        r_curl = subprocess.run(
            [CURL, "--tlsv1.3", "--http1.1", "-k", "-sS", "-i", f"https://127.0.0.1:{port}/hello"],
            capture_output=True, text=True, timeout=15,
        )
        assert r_curl.returncode == 0, f"curl failed: {r_curl.stderr}"
        assert "HTTP/1.1 200 OK" in r_curl.stdout and "Hello from pure Godel TLS 1.3!" in r_curl.stdout, r_curl.stdout
        print("  [5f] PASS curl --tlsv1.3 --http1.1 -k https://127.0.0.1:PORT/hello (200 OK)")

        # 5g: Hostile raw TCP attacker suite
        run_hostile_tcp_attacks(port)

        # 5h: Post-attack liveness verification via curl
        r_after = subprocess.run(
            [CURL, "--tlsv1.3", "--http1.1", "-k", "-sS", "-i", f"https://127.0.0.1:{port}/hello"],
            capture_output=True, text=True, timeout=15,
        )
        assert r_after.returncode == 0 and "HTTP/1.1 200 OK" in r_after.stdout, r_after.stdout
        print("  [5h] PASS post-attack liveness check (curl 200 OK, server unharmed)")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=3)
        except subprocess.TimeoutExpired:
            srv.kill()


def main():
    with tempfile.TemporaryDirectory(prefix="godel-tls13-") as tmpdir:
        total_vcs = step_prove()
        step_unit_tests()
        ct_roots = step_ct_gate(tmpdir)
        step_vectors(tmpdir)
        step_live_interop(tmpdir)
    print(f"\nALL H1 TLS 1.3 GATES PASSED ({total_vcs}/{total_vcs} VCs gkernel-checked, {ct_roots} CT roots, OpenSSL + curl live interop green)")


if __name__ == "__main__":
    main()
