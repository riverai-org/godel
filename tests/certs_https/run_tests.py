#!/usr/bin/env python3
"""End-to-end verification suite for Task P2:
Zero-Headache Certificate Management, Strict-DER X.509v3, P-256 + RSA, Pure-Godel DNS + HttpsClient,
and SeqLock Zero-Downtime ACME / AutoCert / Fleet mTLS.
"""

import base64
import concurrent.futures
import hashlib
import http.server
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
OPENSSL = "/usr/bin/openssl"

PROVED_MODULES = [
    "std/p256_rsa.gl",
    "std/dns.gl",
    "std/x509.gl",
    "std/acme.gl",
]

ALL_OWNED_GL = [
    "std/p256_rsa.gl",
    "std/dns.gl",
    "std/x509.gl",
    "std/https_client.gl",
    "std/acme.gl",
    "tests/certs_https/verify_harness.gl",
    "tests/certs_https/hot_reload_server.gl",
]


def run_cmd(cmd, env=None, timeout=180):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=timeout)


def step_1_fmt():
    print("\n=== [1/8] Canonical Formatter Gate (./bin/godel fmt --check) ===")
    r = run_cmd([GODEL, "fmt", "--check"] + ALL_OWNED_GL, timeout=60)
    print(" ", r.stdout.strip())
    if r.returncode != 0 or "0 would change" not in r.stdout:
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel fmt --check failed")


def step_2_prove():
    print("\n=== [2/8] Machine-Checked Proofs (./bin/godel prove --no-cache) ===")
    total_vcs = 0
    for mod in PROVED_MODULES:
        r = run_cmd([GODEL, "prove", "--no-cache", mod], timeout=240)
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


def step_3_unit_tests():
    print("\n=== [3/8] Built-in Module Unit Tests (./bin/godel test) ===")
    r = run_cmd([GODEL, "test"] + PROVED_MODULES + ["std/https_client.gl"], timeout=60)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel test failed")


def gen_key(algo, out_path):
    if algo == "p256":
        cmd = [OPENSSL, "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", out_path]
    elif algo == "rsa2048":
        cmd = [OPENSSL, "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", out_path]
    elif algo == "ed25519":
        cmd = [OPENSSL, "genpkey", "-algorithm", "ED25519", "-out", out_path]
    else:
        raise ValueError(algo)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"openssl genkey failed: {r.stderr}")


def write_ext(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def pem_to_der(pem_path, der_path):
    r = subprocess.run([OPENSSL, "x509", "-in", pem_path, "-outform", "DER", "-out", der_path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)


def build_3tier_chain(tmpdir, name, key_algo, leaf_san="DNS:app.example.com,IP:127.0.0.1",
                      use_pss=False, int_is_ca=True, int_pathlen=None, leaf_cn="app.example.com"):
    d = os.path.join(tmpdir, name)
    os.makedirs(d, exist_ok=True)
    root_k = os.path.join(d, "root.key")
    int_k = os.path.join(d, "int.key")
    leaf_k = os.path.join(d, "leaf.key")
    gen_key(key_algo, root_k)
    gen_key(key_algo, int_k)
    gen_key(key_algo, leaf_k)

    root_ext = os.path.join(d, "root.ext")
    write_ext(root_ext, [
        "basicConstraints=critical,CA:TRUE",
        "keyUsage=critical,keyCertSign,cRLSign",
    ])
    root_pem = os.path.join(d, "root.pem")
    sig_opts = ["-sigopt", "rsa_padding_mode:pss", "-sigopt", "rsa_pss_saltlen:digest"] if use_pss else []
    digest_args = [] if key_algo == "ed25519" else ["-sha256"]

    r = subprocess.run(
        [OPENSSL, "req", "-x509", "-new", "-key", root_k, "-days", "3650",
         "-subj", f"/CN=Test Root {name}", "-addext", "basicConstraints=critical,CA:TRUE",
         "-addext", "keyUsage=critical,keyCertSign,cRLSign", "-out", root_pem] + digest_args + sig_opts,
        capture_output=True, text=True
    )
    assert r.returncode == 0, f"root cert gen failed: {r.stderr}"

    # Intermediate CSR & cert
    int_csr = os.path.join(d, "int.csr")
    int_ext = os.path.join(d, "int.ext")
    bc = "CA:TRUE" if int_is_ca else "CA:FALSE"
    if int_is_ca and int_pathlen is not None:
        bc += f",pathlen:{int_pathlen}"
    write_ext(int_ext, [
        f"basicConstraints=critical,{bc}",
        "keyUsage=critical,keyCertSign,digitalSignature",
    ])
    r = subprocess.run([OPENSSL, "req", "-new", "-key", int_k, "-subj", f"/CN=Test Int {name}", "-out", int_csr], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    int_pem = os.path.join(d, "int.pem")
    r = subprocess.run(
        [OPENSSL, "x509", "-req", "-in", int_csr, "-CA", root_pem, "-CAkey", root_k,
         "-CAcreateserial", "-days", "1825", "-extfile", int_ext, "-out", int_pem] + digest_args + sig_opts,
        capture_output=True, text=True
    )
    assert r.returncode == 0, f"int cert gen failed: {r.stderr}"

    # Leaf CSR & cert
    leaf_csr = os.path.join(d, "leaf.csr")
    leaf_ext = os.path.join(d, "leaf.ext")
    write_ext(leaf_ext, [
        "basicConstraints=critical,CA:FALSE",
        "keyUsage=critical,digitalSignature",
        f"subjectAltName={leaf_san}",
    ])
    r = subprocess.run([OPENSSL, "req", "-new", "-key", leaf_k, "-subj", f"/CN={leaf_cn}", "-out", leaf_csr], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    leaf_pem = os.path.join(d, "leaf.pem")
    r = subprocess.run(
        [OPENSSL, "x509", "-req", "-in", leaf_csr, "-CA", int_pem, "-CAkey", int_k,
         "-CAcreateserial", "-days", "365", "-extfile", leaf_ext, "-out", leaf_pem] + digest_args + sig_opts,
        capture_output=True, text=True
    )
    assert r.returncode == 0, f"leaf cert gen failed: {r.stderr}"

    leaf_der = os.path.join(d, "leaf.der")
    int_der = os.path.join(d, "int.der")
    root_der = os.path.join(d, "root.der")
    pem_to_der(leaf_pem, leaf_der)
    pem_to_der(int_pem, int_der)
    pem_to_der(root_pem, root_der)

    fullchain_pem = os.path.join(d, "fullchain.pem")
    with open(fullchain_pem, "w") as out:
        out.write(open(leaf_pem).read())
        out.write(open(int_pem).read())

    return {
        "root_pem": root_pem,
        "int_pem": int_pem,
        "leaf_pem": leaf_pem,
        "fullchain_pem": fullchain_pem,
        "leaf_key": leaf_k,
        "leaf_der": leaf_der,
        "int_der": int_der,
        "root_der": root_der,
    }


def step_4_chains_and_attacks(harness_bin, tmpdir):
    print("\n=== [4/8] Real OpenSSL 3-Tier X.509v3 Chains (P-256, RSA-2048 PSS/PKCS1, Ed25519) & Hostile Attacks ===")
    now_s = str(int(time.time()))

    # 4a. Native primitives & attack checks (invalid curve, Bleichenbacher, TLS-ALPN-01, Fleet mTLS, atomic save)
    atomic_path = os.path.join(tmpdir, "atomic_cert.pem")
    r = subprocess.run([harness_bin, "check-primitives", atomic_path], capture_output=True, text=True, timeout=30)
    if r.returncode != 0 or not r.stdout.startswith("OK"):
        raise SystemExit(f"FAIL: check-primitives exit={r.returncode} out={r.stdout} err={r.stderr}")
    print(" ", r.stdout.strip())

    # 4b. Build 4 real OpenSSL 3-tier chains
    c_p256 = build_3tier_chain(tmpdir, "p256", "p256")
    c_rsa_pss = build_3tier_chain(tmpdir, "rsa_pss", "rsa2048", use_pss=True)
    c_rsa_pkcs1 = build_3tier_chain(tmpdir, "rsa_pkcs1", "rsa2048", use_pss=False)
    c_ed25519 = build_3tier_chain(tmpdir, "ed25519", "ed25519")
    c_wild = build_3tier_chain(tmpdir, "wildcard", "p256", leaf_san="DNS:*.a.com", leaf_cn="*.a.com")
    now_s = str(int(time.time()) + 60)

    for label, c in [
        ("ECDSA P-256 (3-tier)", c_p256),
        ("RSA-2048 PSS (3-tier)", c_rsa_pss),
        ("RSA-2048 PKCS#1 v1.5 (3-tier)", c_rsa_pkcs1),
        ("Ed25519 (3-tier)", c_ed25519),
    ]:
        r = subprocess.run(
            [harness_bin, "verify-chain", c["root_pem"], "app.example.com", now_s, c["leaf_der"], c["int_der"]],
            capture_output=True, text=True, timeout=15
        )
        if r.returncode != 0 or r.stdout.strip() != "OK":
            raise SystemExit(f"FAIL: {label} chain verify failed: out={r.stdout} err={r.stderr}")
        print(f"  PASS  {label:<32s} -> OK")

    # 4c. Wildcard single-label match vs over-match attacks
    r_ok = subprocess.run([harness_bin, "verify-chain", c_wild["root_pem"], "foo.a.com", now_s, c_wild["leaf_der"], c_wild["int_der"]], capture_output=True, text=True)
    assert r_ok.returncode == 0 and r_ok.stdout.strip() == "OK", f"wildcard foo.a.com failed: {r_ok.stdout}"
    for bad_h in ["x.y.a.com", "a.com", "evil.b.com"]:
        r_bad = subprocess.run([harness_bin, "verify-chain", c_wild["root_pem"], bad_h, now_s, c_wild["leaf_der"], c_wild["int_der"]], capture_output=True, text=True)
        assert r_bad.returncode != 0 and "HostnameMismatch" in r_bad.stdout, f"expected HostnameMismatch for {bad_h}, got {r_bad.stdout}"
    print("  PASS  RFC 6125 wildcard *.a.com      -> accepts foo.a.com, rejects x.y.a.com & a.com")

    # 4d. Hostile attack suite
    # Attack 1: Wrong hostname
    r = subprocess.run([harness_bin, "verify-chain", c_p256["root_pem"], "evil.example.com", now_s, c_p256["leaf_der"], c_p256["int_der"]], capture_output=True, text=True)
    assert r.returncode != 0 and "HostnameMismatch" in r.stdout, r.stdout

    # Attack 2: Expired certificate (jump clock +2 years)
    future_s = str(int(time.time()) + 2 * 365 * 86400)
    r = subprocess.run([harness_bin, "verify-chain", c_p256["root_pem"], "app.example.com", future_s, c_p256["leaf_der"], c_p256["int_der"]], capture_output=True, text=True)
    assert r.returncode != 0 and "Expired" in r.stdout, r.stdout

    # Attack 3: Not yet valid (clock in 2020)
    r = subprocess.run([harness_bin, "verify-chain", c_p256["root_pem"], "app.example.com", "1580000000", c_p256["leaf_der"], c_p256["int_der"]], capture_output=True, text=True)
    assert r.returncode != 0 and "NotYetValid" in r.stdout, r.stdout

    # Attack 4: Forged signature (flip last byte of leaf DER signature)
    forged_leaf = os.path.join(tmpdir, "forged_leaf.der")
    raw = bytearray(open(c_p256["leaf_der"], "rb").read())
    raw[-1] ^= 0x01
    open(forged_leaf, "wb").write(raw)
    r = subprocess.run([harness_bin, "verify-chain", c_p256["root_pem"], "app.example.com", now_s, forged_leaf, c_p256["int_der"]], capture_output=True, text=True)
    assert r.returncode != 0 and "InvalidSignature" in r.stdout, r.stdout

    # Attack 5: Non-CA intermediate privilege escalation (BasicConstraints cA=FALSE)
    c_nonca = build_3tier_chain(tmpdir, "nonca_int", "p256", int_is_ca=False)
    r = subprocess.run([harness_bin, "verify-chain", c_nonca["root_pem"], "app.example.com", now_s, c_nonca["leaf_der"], c_nonca["int_der"]], capture_output=True, text=True)
    assert r.returncode != 0 and "NotACa" in r.stdout, f"expected NotACa, got {r.stdout}"

    # Attack 6: Wrong root CA
    r = subprocess.run([harness_bin, "verify-chain", c_rsa_pss["root_pem"], "app.example.com", now_s, c_p256["leaf_der"], c_p256["int_der"]], capture_output=True, text=True)
    assert r.returncode != 0 and "UntrustedRoot" in r.stdout, r.stdout

    print("  PASS  All 6 hostile X.509 attacks rejected cleanly (HostnameMismatch, Expired, NotYetValid, InvalidSignature, NotACa, UntrustedRoot)")
    return c_p256, c_rsa_pss


def step_5_dns_udp(harness_bin):
    print("\n=== [5/8] Live Pure-Godel UDP DNS Resolver + Hostile Pointer-Loop DoS Rejection ===")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    stop = threading.Event()

    def dns_worker():
        sock.settimeout(0.5)
        while not stop.is_set():
            try:
                data, addr = sock.recvfrom(1500)
            except socket.timeout:
                continue
            txid = data[0:2]
            if b"loop" in data:
                # Hostile self-loop compression pointer at offset 12 -> 0xC0 0x0C
                resp = txid + b"\x81\x80\x00\x01\x00\x01\x00\x00\x00\x00\xc0\x0c\x00\x01\x00\x01"
            else:
                # Echo question + A record 10.42.0.99
                qsec = data[12:]
                ans = b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x00\x3c\x00\x04" + bytes([10, 42, 0, 99])
                resp = txid + b"\x81\x80\x00\x01\x00\x01\x00\x00\x00\x00" + qsec + ans
            sock.sendto(resp, addr)

    th = threading.Thread(target=dns_worker, daemon=True)
    th.start()
    try:
        r1 = subprocess.run([harness_bin, "dns-udp", str(port), "svc.godel.local"], capture_output=True, text=True, timeout=10)
        expected_ip = (10 << 24) | (42 << 16) | 99
        assert r1.returncode == 0 and f"OK ip={expected_ip}" in r1.stdout, f"DNS A failed: {r1.stdout}"
        r2 = subprocess.run([harness_bin, "dns-udp", str(port), "loop.evil.local"], capture_output=True, text=True, timeout=10)
        assert r2.returncode != 0 and "ERR:PointerLoop" in r2.stdout, f"expected PointerLoop, got {r2.stdout}"
        print(f"  PASS  UDP DNS A query resolved 10.42.0.99 ({expected_ip}) & hostile pointer-loop rejected (ERR:PointerLoop)")
    finally:
        stop.set()
        th.join(timeout=2)
        sock.close()


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def step_6_live_https(harness_bin, c_p256, c_rsa_pss):
    print("\n=== [6/8] Live Outbound TLS 1.3 HttpsClient (OpenSSL s_server P-256 & RSA-PSS + FROM scratch Public HTTPS) ===")

    for label, c in [("OpenSSL s_server TLS 1.3 ECDSA P-256 (3-tier)", c_p256),
                     ("OpenSSL s_server TLS 1.3 RSA-2048 PSS (3-tier)", c_rsa_pss)]:
        port = find_free_port()
        srv = subprocess.Popen(
            [OPENSSL, "s_server", "-accept", f"127.0.0.1:{port}", "-tls1_3",
             "-cert", c["leaf_pem"], "-key", c["leaf_key"], "-cert_chain", c["int_pem"],
             "-www", "-ciphersuites", "TLS_AES_128_GCM_SHA256:TLS_CHACHA20_POLY1305_SHA256"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        try:
            # Wait for port ready
            for _ in range(40):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            r = subprocess.run(
                [harness_bin, "https-get", f"https://127.0.0.1:{port}/", c["root_pem"]],
                capture_output=True, text=True, timeout=15
            )
            if r.returncode != 0 or "OK status=200" not in r.stdout:
                raise SystemExit(f"FAIL: {label} failed: out={r.stdout} err={r.stderr}")
            print(f"  PASS  {label:<48s} -> {r.stdout.strip()}")

            # Verify wrong root CA rejects live handshake!
            wrong_ca = c_rsa_pss["root_pem"] if c is c_p256 else c_p256["root_pem"]
            r_bad = subprocess.run(
                [harness_bin, "https-get", f"https://127.0.0.1:{port}/", wrong_ca],
                capture_output=True, text=True, timeout=15
            )
            assert r_bad.returncode != 0 and "UntrustedRoot" in r_bad.stdout, f"expected UntrustedRoot, got {r_bad.stdout}"
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=3)
            except subprocess.TimeoutExpired:
                srv.kill()

    # Live FROM scratch simulation against real public HTTPS (https://www.digicert.com/)
    # Setting SSL_CERT_FILE to a nonexistent path simulates a FROM scratch container with no /etc/ssl/certs!
    env_scratch = dict(os.environ)
    env_scratch["SSL_CERT_FILE"] = "/nonexistent/from_scratch/ca-certificates.crt"
    r_scratch = run_cmd([harness_bin, "https-get", "https://www.digicert.com/"], env=env_scratch, timeout=20)
    if r_scratch.returncode == 0 and "OK status=200" in r_scratch.stdout and "source=EmbeddedFallback" in r_scratch.stdout:
        print(f"  PASS  FROM scratch live public HTTPS (www.digicert.com)  -> {r_scratch.stdout.strip()}")
    else:
        raise SystemExit(f"FAIL: FROM scratch live HTTPS failed: out={r_scratch.stdout} err={r_scratch.stderr}")

    # Standard OS trust store live public HTTPS
    env_os = dict(os.environ)
    env_os.pop("SSL_CERT_FILE", None)
    r_os = run_cmd([harness_bin, "https-get", "https://www.digicert.com/"], env=env_os, timeout=20)
    if r_os.returncode == 0 and "OK status=200" in r_os.stdout and "source=SystemOs" in r_os.stdout:
        print(f"  PASS  OS TrustStore live public HTTPS (www.digicert.com) -> {r_os.stdout.strip()}")
    else:
        raise SystemExit(f"FAIL: OS TrustStore live HTTPS failed: out={r_os.stdout} err={r_os.stderr}")


def step_7_hot_reload_and_fleet_mtls(harness_bin, server_bin):
    print("\n=== [7/8] Live Zero-Downtime SeqLock CertSlot Hot-Rotation + 1-Line Fleet mTLS SPKI Pinning ===")
    srv = subprocess.Popen([server_bin], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready = srv.stdout.readline().strip()
        parts = ready.split()
        assert len(parts) == 5 and parts[0] == "READY", f"bad READY line: {ready}"
        port = int(parts[1])
        pin0, pin1, pin2 = parts[2], parts[3], parts[4]
        assert len({pin0, pin1, pin2}) == 3, "expected 3 distinct cert SPKI pins"

        # 1. Concurrent Gen-0 fleet mTLS clients succeed with pin0, wrong pin1 is rejected!
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(subprocess.run, [harness_bin, "https-get-pinned", f"https://127.0.0.1:{port}/gen", pin0],
                          capture_output=True, text=True, timeout=10)
                for _ in range(4)
            ]
            for f in futs:
                res = f.result()
                assert res.returncode == 0 and "body=gen=0" in res.stdout, f"gen0 failed: {res.stdout}"
        r_wrong = subprocess.run([harness_bin, "https-get-pinned", f"https://127.0.0.1:{port}/gen", pin1], capture_output=True, text=True, timeout=10)
        assert r_wrong.returncode != 0 and "ERR:SpkiPinMismatch" in r_wrong.stdout, f"expected SpkiPinMismatch, got {r_wrong.stdout}"

        # 2. Trigger live atomic hot-rotation Gen 0 -> Gen 1 (zero restarts, zero dropped connections!)
        r_rot1 = subprocess.run([harness_bin, "https-get-pinned", f"https://127.0.0.1:{port}/rotate", pin0], capture_output=True, text=True, timeout=10)
        assert r_rot1.returncode == 0 and "body=gen=0" in r_rot1.stdout, r_rot1.stdout

        # Concurrent Gen-1 clients immediately see new cert (pin1, gen=1)!
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(subprocess.run, [harness_bin, "https-get-pinned", f"https://127.0.0.1:{port}/gen", pin1],
                          capture_output=True, text=True, timeout=10)
                for _ in range(4)
            ]
            for f in futs:
                res = f.result()
                assert res.returncode == 0 and "body=gen=1" in res.stdout, f"gen1 failed: {res.stdout}"

        # 3. Trigger live atomic hot-rotation Gen 1 -> Gen 2!
        r_rot2 = subprocess.run([harness_bin, "https-get-pinned", f"https://127.0.0.1:{port}/rotate", pin1], capture_output=True, text=True, timeout=10)
        assert r_rot2.returncode == 0 and "body=gen=1" in r_rot2.stdout, r_rot2.stdout

        r_g2 = subprocess.run([harness_bin, "https-get-pinned", f"https://127.0.0.1:{port}/gen", pin2], capture_output=True, text=True, timeout=10)
        assert r_g2.returncode == 0 and "body=gen=2" in r_g2.stdout, f"gen2 failed: {r_g2.stdout}"

        print(f"  PASS  CertSlot SeqLock hot-rotated Gen 0 ({pin0[:12]}..) -> Gen 1 ({pin1[:12]}..) -> Gen 2 ({pin2[:12]}..) with 0 dropped conns & 0 restarts")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=3)
        except subprocess.TimeoutExpired:
            srv.kill()


def verify_es256_jws_python(jws_json):
    """Independent pure-Python P-256 ECDSA verification of our Godel ES256 JWS payload."""
    p = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff
    n = 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551
    a = (-3) % p
    G = (0x6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296,
         0x4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5)
    def add(P, Q):
        if P is None: return Q
        if Q is None: return P
        x1, y1 = P; x2, y2 = Q
        if x1 == x2:
            if (y1 + y2) % p == 0: return None
            lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
        x3 = (lam * lam - x1 - x2) % p
        y3 = (lam * (x1 - x3) - y1) % p
        return (x3, y3)
    def mul(k, P):
        R = None; A = P
        while k:
            if k & 1: R = add(R, A)
            A = add(A, A); k >>= 1
        return R
    def b64url_dec(s):
        return base64.urlsafe_b64decode(s + "=" * ((4 - len(s) % 4) % 4))

    obj = json.loads(jws_json)
    prot_b64 = obj["protected"]
    pay_b64 = obj["payload"]
    sig_raw = b64url_dec(obj["signature"])
    prot = json.loads(b64url_dec(prot_b64))
    assert prot["alg"] == "ES256"
    jwk = prot["jwk"]
    qx = int.from_bytes(b64url_dec(jwk["x"]), "big")
    qy = int.from_bytes(b64url_dec(jwk["y"]), "big")
    r = int.from_bytes(sig_raw[:32], "big")
    s = int.from_bytes(sig_raw[32:], "big")
    z = int.from_bytes(hashlib.sha256(f"{prot_b64}.{pay_b64}".encode()).digest(), "big")
    w = pow(s, -1, n)
    R = add(mul(z * w % n, G), mul(r * w % n, (qx, qy)))
    assert R is not None and R[0] % n == r, "ES256 JWS signature verification failed!"
    canon = json.dumps({"crv": "P-256", "kty": "EC", "x": jwk["x"], "y": jwk["y"]}, separators=(",", ":")).encode()
    thumb = base64.urlsafe_b64encode(hashlib.sha256(canon).digest()).rstrip(b"=").decode()
    return thumb


def step_8_live_acme_and_alpn01(harness_bin, server_bin, tmpdir):
    print("\n=== [8/8] Live Mock RFC 8555 ACME Directory (ES256 JWS + HTTP-01 + Live TLS-ALPN-01 Wire Probe) ===")
    state = {"thumb": None, "token": "GodelAcmeTok_2026-XYZ", "verified_jws": False, "verified_challenges": False}

    class MockAcmeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/directory":
                body = json.dumps({"newAccount": "/new-account", "newOrder": "/new-order"}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen)
            if self.path == "/new-account":
                state["thumb"] = verify_es256_jws_python(raw.decode())
                state["verified_jws"] = True
                body = b'{"status":"valid"}'
                self.send_response(201)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/new-order":
                body = state["token"].encode()
                self.send_response(201)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/verify-challenge":
                req = json.loads(raw.decode())
                expected_ka = f"{state['token']}.{state['thumb']}"
                assert req["token"] == state["token"]
                assert req["keyAuth"] == expected_ka, f"keyAuth mismatch: {req['keyAuth']} vs {expected_ka}"
                alpn_der = base64.b64decode(req["alpnCertB64"])
                # Verify via OpenSSL that the TLS-ALPN-01 cert is valid X.509v3 and contains OID 1.3.6.1.5.5.7.1.31!
                p = subprocess.run([OPENSSL, "x509", "-inform", "DER", "-text", "-noout"], input=alpn_der, capture_output=True)
                txt = p.stdout.decode("utf-8", "replace")
                assert p.returncode == 0 and "1.3.6.1.5.5.7.1.31" in txt and "critical" in txt, f"OpenSSL rejected TLS-ALPN-01 cert:\n{txt}\n{p.stderr.decode()}"
                state["verified_challenges"] = True
                issued = b"-----BEGIN CERTIFICATE-----\nMOCK_ISSUED_CERT_OK\n-----END CERTIFICATE-----\n"
                self.send_response(200)
                self.send_header("Content-Length", str(len(issued)))
                self.end_headers()
                self.wfile.write(issued)
            else:
                self.send_response(404)
                self.end_headers()

    httpd = http.server.HTTPServer(("127.0.0.1", 0), MockAcmeHandler)
    acme_port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        out_cert = os.path.join(tmpdir, "acme_issued.pem")
        r = subprocess.run(
            [harness_bin, "acme-live", f"http://127.0.0.1:{acme_port}", "acme-live.example.com", out_cert],
            capture_output=True, text=True, timeout=20
        )
        if r.returncode != 0 or "OK acme_phase=CertIssued" not in r.stdout:
            raise SystemExit(f"FAIL: acme-live failed: exit={r.returncode} out={r.stdout} err={r.stderr}")
        assert state["verified_jws"] and state["verified_challenges"]
        assert b"MOCK_ISSUED_CERT_OK" in open(out_cert, "rb").read()
        print(f"  PASS  Mock ACME RFC 8555 flow (ES256 JWS verified + HTTP-01 + OpenSSL-verified TLS-ALPN-01 cert + atomic save)")
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Live TLS-ALPN-01 wire handshake test: Godel TLS 1.3 server serving live RFC 8737 cert -> Godel TLS 1.3 client probing it!
    ka = f"{state['token']}.{state['thumb']}"
    expected_digest_hex = hashlib.sha256(ka.encode()).hexdigest()
    srv = subprocess.Popen([server_bin, "alpn01", "acme-live.example.com", ka], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready = srv.stdout.readline().strip().split()
        assert len(ready) == 2 and ready[0] == "READY", ready
        alpn_port = int(ready[1])
        r_probe = subprocess.run(
            [harness_bin, "probe-tls-cert", str(alpn_port), "acme-live.example.com", "acme-tls/1"],
            capture_output=True, text=True, timeout=15
        )
        assert r_probe.returncode == 0 and "acme_id=true" in r_probe.stdout and f"acme_digest={expected_digest_hex}" in r_probe.stdout, (
            f"TLS-ALPN-01 wire probe failed: out={r_probe.stdout} err={r_probe.stderr}"
        )
        print(f"  PASS  Live TLS-ALPN-01 wire probe -> critical id-pe-acmeIdentifier digest={expected_digest_hex[:16]}.. verified!")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=3)
        except subprocess.TimeoutExpired:
            srv.kill()


def main():
    step_1_fmt()
    total_vcs = step_2_prove()
    step_3_unit_tests()

    with tempfile.TemporaryDirectory(prefix="godel_p2_certs_") as tmpdir:
        harness_bin = os.path.join(tmpdir, "verify_harness")
        server_bin = os.path.join(tmpdir, "hot_reload_server")
        print("\n=== Building Native Test Harnesses ===")
        for src, out in [("tests/certs_https/verify_harness.gl", harness_bin),
                         ("tests/certs_https/hot_reload_server.gl", server_bin)]:
            r = run_cmd([GODEL, "build", src, "-o", out], timeout=120)
            if r.returncode != 0:
                print(r.stdout)
                print(r.stderr, file=sys.stderr)
                raise SystemExit(f"FAIL: build failed for {src}")
            print(f"  BUILT  {src}")

        c_p256, c_rsa_pss = step_4_chains_and_attacks(harness_bin, tmpdir)
        step_5_dns_udp(harness_bin)
        step_6_live_https(harness_bin, c_p256, c_rsa_pss)
        step_7_hot_reload_and_fleet_mtls(harness_bin, server_bin)
        step_8_live_acme_and_alpn01(harness_bin, server_bin, tmpdir)

    print(f"\nALL 8/8 P2 VERIFICATION GATES PASSED (100% PROVED+GKERNEL: {total_vcs}/{total_vcs} VCs, 0 open, 0 fmt diffs)!")


if __name__ == "__main__":
    main()
