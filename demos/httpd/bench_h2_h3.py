#!/usr/bin/env python3
"""Quad-protocol native AArch64 benchmark harness for Unified `demos/httpd/` 2.0.

Measures live throughput (req/s) and latency (p50 / p99 us) against a single
unified `demos/httpd/httpd` binary across all 4 protocols simultaneously:
  1. HTTP/1.1  (cleartext TCP `--port`, keep-alive & pipelined depth=16)
  2. HTTPS/1.1 (TLS 1.3 ALPN `http/1.1` on `--tls-port`, keep-alive & pipelined)
  3. HTTP/2    (`h2c` cleartext & `h2` over TLS 1.3 ALPN `h2`, 16-stream multiplexed)
  4. HTTP/3    (QUIC v1 + QPACK over real kernel UDP `--quic-port`)
Plus optional legacy `serve` HTTP/1.1 fast-path check via `pload` if available.

Usage:
  python3 demos/httpd/bench_h2_h3.py [--httpd BIN] [--quic-client BIN] [--workers 4] [--json FILE]
"""
import argparse
import concurrent.futures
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
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
PLOAD_DEFAULT = os.environ.get("PLOAD", "")

H2_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"


def h2_frame(ftype: int, flags: int, sid: int, payload: bytes = b"") -> bytes:
    n = len(payload)
    hdr = bytes([(n >> 16) & 0xFF, (n >> 8) & 0xFF, n & 0xFF, ftype, flags]) + struct.pack("!I", sid & 0x7FFFFFFF)
    return hdr + payload


def h2_get_root_block(https: bool) -> bytes:
    # Static HPACK: :method=GET (0x82), :scheme=https(0x87)/http(0x86), :path=/ (0x84),
    # literal without indexing :authority=localhost (0x01, 0x09, "localhost")
    scheme = 0x87 if https else 0x86
    return bytes([0x82, scheme, 0x84, 0x01, 0x09]) + b"localhost"


def recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return round(s[idx], 1)


def start_unified_server(httpd_bin: str, workers: int) -> tuple[subprocess.Popen, dict]:
    proc = subprocess.Popen(
        [httpd_bin, "--port", "0", "--tls-port", "0", "--quic-port", "0", "--workers", str(workers)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ports = {}
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read()
            raise RuntimeError(f"httpd exited early (rc={proc.poll()}): {err}")
        m = re.match(r"READY HTTP=(\d+) TLS=(\d+) QUIC=(\d+) WORKERS=(\d+)", line.strip())
        if m:
            ports = {
                "http": int(m.group(1)),
                "tls": int(m.group(2)),
                "quic": int(m.group(3)),
                "workers": int(m.group(4)),
            }
            return proc, ports
    proc.kill()
    raise RuntimeError("timed out waiting for READY banner")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _h1_worker(port: int, use_tls: bool, batches: int, depth: int) -> tuple[int, list[float]]:
    raw_sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if use_tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.set_alpn_protocols(["http/1.1"])
        sock = ctx.wrap_socket(raw_sock, server_hostname="localhost")
    else:
        sock = raw_sock
    req_one = b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n"
    payload = req_one * depth
    lats = []
    done = 0
    buf = bytearray()
    for _ in range(batches):
        t0 = time.perf_counter_ns()
        sock.sendall(payload)
        got = 0
        while got < depth:
            while b"\r\n\r\n" not in buf:
                chunk = sock.recv(65536)
                if not chunk:
                    raise EOFError("h1 eof")
                buf.extend(chunk)
            idx = buf.index(b"\r\n\r\n")
            hdr = bytes(buf[:idx])
            m = re.search(rb"Content-Length:\s*(\d+)", hdr, re.I)
            cl = int(m.group(1)) if m else 0
            total = idx + 4 + cl
            while len(buf) < total:
                chunk = sock.recv(65536)
                if not chunk:
                    raise EOFError("h1 body eof")
                buf.extend(chunk)
            del buf[:total]
            got += 1
        t1 = time.perf_counter_ns()
        lats.append((t1 - t0) / 1000.0 / depth)
        done += depth
    sock.close()
    return done, lats


def bench_h1(port: int, use_tls: bool, conns: int, batches: int, depth: int) -> dict:
    t0 = time.perf_counter()
    all_lats: list[float] = []
    total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=conns) as ex:
        futs = [ex.submit(_h1_worker, port, use_tls, batches, depth) for _ in range(conns)]
        for f in futs:
            n, ls = f.result()
            total += n
            all_lats.extend(ls)
    dt = time.perf_counter() - t0
    return {
        "reqs": total,
        "elapsed_ms": round(dt * 1000.0, 1),
        "rps": round(total / dt, 1),
        "p50_us": pct(all_lats, 0.50),
        "p99_us": pct(all_lats, 0.99),
    }


def _h2_worker(port: int, use_tls: bool, batches: int, mux_depth: int) -> tuple[int, list[float]]:
    raw_sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if use_tls:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.set_alpn_protocols(["h2"])
        sock = ctx.wrap_socket(raw_sock, server_hostname="localhost")
        assert sock.selected_alpn_protocol() == "h2", f"expected h2, got {sock.selected_alpn_protocol()}"
    else:
        sock = raw_sock

    sock.sendall(H2_PREFACE + h2_frame(0x04, 0x00, 0, b"") + h2_frame(0x04, 0x01, 0, b""))
    hblock = h2_get_root_block(use_tls)
    sid = 1
    lats = []
    total = 0
    for _ in range(batches):
        t0 = time.perf_counter_ns()
        wire = bytearray()
        for _ in range(mux_depth):
            wire.extend(h2_frame(0x01, 0x05, sid, hblock))
            sid += 2
        sock.sendall(wire)
        ended = 0
        while ended < mux_depth:
            fhdr = recv_exact(sock, 9)
            flen = (fhdr[0] << 16) | (fhdr[1] << 8) | fhdr[2]
            ftype = fhdr[3]
            fflags = fhdr[4]
            fpay = recv_exact(sock, flen) if flen > 0 else b""
            if ftype in (0x00, 0x01) and (fflags & 0x01):
                ended += 1
            elif ftype == 0x07:
                raise RuntimeError(f"unexpected GOAWAY: {fpay!r}")
        t1 = time.perf_counter_ns()
        lats.append((t1 - t0) / 1000.0 / mux_depth)
        total += mux_depth
    sock.close()
    return total, lats


def bench_h2(port: int, use_tls: bool, conns: int, batches: int, mux_depth: int) -> dict:
    t0 = time.perf_counter()
    all_lats: list[float] = []
    total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=conns) as ex:
        futs = [ex.submit(_h2_worker, port, use_tls, batches, mux_depth) for _ in range(conns)]
        for f in futs:
            n, ls = f.result()
            total += n
            all_lats.extend(ls)
    dt = time.perf_counter() - t0
    return {
        "reqs": total,
        "elapsed_ms": round(dt * 1000.0, 1),
        "rps": round(total / dt, 1),
        "p50_us": pct(all_lats, 0.50),
        "p99_us": pct(all_lats, 0.99),
    }


def bench_h3(quic_client_bin: str, quic_port: int, reqs: int) -> dict:
    r = subprocess.run(
        [quic_client_bin, "bench", str(quic_port), str(reqs)],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return json.loads(r.stdout.strip())


def bench_legacy_h1_pload(httpd_bin: str, workers: int, pload_bin: str = PLOAD_DEFAULT) -> dict | None:
    if not pload_bin or not os.path.exists(pload_bin):
        return None
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    limits = ["0", "60000", "60000", "60000", "60000", "0", "0", "1000", "4294967295"]
    procs = []
    try:
        for i in range(workers):
            p = subprocess.Popen(
                ["taskset", "-c", str(i), httpd_bin, "serve", str(port)] + limits + ["--workers", str(workers)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            line = p.stdout.readline().strip()
            if not line.startswith("listening on 127.0.0.1:"):
                raise RuntimeError(f"legacy httpd failed: {line!r}")
            procs.append(p)
        conns = 16 * workers
        r = subprocess.run(
            ["taskset", "-c", f"{workers}-{workers + 7}", pload_bin, str(port), str(conns), "2", "/", "16", "0", "keep"],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        d = json.loads(r.stdout.strip())
        return {
            "workers": workers,
            "rps": round(float(d.get("requests_per_second", 0.0)), 1),
            "p50_us": round(float(d.get("round_us", {}).get("p50", 0.0)), 1),
            "p99_us": round(float(d.get("round_us", {}).get("p99", 0.0)), 1),
        }
    finally:
        for p in procs:
            stop_server(p)


def main():
    ap = argparse.ArgumentParser(description="Quad-protocol benchmark for demos/httpd 2.0")
    ap.add_argument("--httpd", default="", help="Path to compiled demos/httpd binary")
    ap.add_argument("--quic-client", default="", help="Path to compiled quic_h3_client binary")
    ap.add_argument("--pload", default=PLOAD_DEFAULT, help="Optional path to pload binary for legacy HTTP/1.1 bench")
    ap.add_argument("--workers", type=int, default=4, help="Unified server worker count")
    ap.add_argument("--json", default="", help="Optional JSON output path")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="httpd2_bench_") as tmp:
        httpd_bin = args.httpd or os.path.join(tmp, "httpd")
        qcli_bin = args.quic_client or os.path.join(tmp, "quic_h3_client")
        if not args.httpd:
            subprocess.run([GODEL, "build", "demos/httpd/httpd.gl", "-o", httpd_bin], cwd=ROOT, check=True)
        if not args.quic_client:
            subprocess.run([GODEL, "build", "tests/httpd_v2/quic_h3_client.gl", "-o", qcli_bin], cwd=ROOT, check=True)

        results = {"workers": args.workers}
        proc, ports = start_unified_server(httpd_bin, args.workers)
        try:
            print(f"\nUnified demos/httpd 2.0 Benchmark (workers={args.workers}, AArch64 native)")
            print(f"  Ports: HTTP/1.1+h2c={ports['http']}  TLS1.3(h2+h1)={ports['tls']}  QUIC/H3={ports['quic']}")
            print(f"  {'Protocol':<34}  {'Reqs':>7}  {'Req/s':>12}  {'p50 (us)':>10}  {'p99 (us)':>10}")
            print(f"  {'-' * 34}  {'-' * 7}  {'-' * 12}  {'-' * 10}  {'-' * 10}")

            h1_piped = bench_h1(ports["http"], False, conns=8, batches=400, depth=16)
            results["http1_unified_pipelined"] = h1_piped
            print(f"  {'HTTP/1.1 (unified, pipe=16, 8c)':<34}  {h1_piped['reqs']:>7}  {h1_piped['rps']:>12,.1f}  {h1_piped['p50_us']:>10.1f}  {h1_piped['p99_us']:>10.1f}")

            h2c_res = bench_h2(ports["http"], False, conns=8, batches=200, mux_depth=16)
            results["h2c_cleartext_mux16"] = h2c_res
            print(f"  {'HTTP/2 h2c (cleartext, mux=16)':<34}  {h2c_res['reqs']:>7}  {h2c_res['rps']:>12,.1f}  {h2c_res['p50_us']:>10.1f}  {h2c_res['p99_us']:>10.1f}")

            https1_res = bench_h1(ports["tls"], True, conns=8, batches=200, depth=8)
            results["https1_tls13"] = https1_res
            print(f"  {'HTTPS/1.1 (TLS 1.3, pipe=8, 8c)':<34}  {https1_res['reqs']:>7}  {https1_res['rps']:>12,.1f}  {https1_res['p50_us']:>10.1f}  {https1_res['p99_us']:>10.1f}")

            h2_tls_res = bench_h2(ports["tls"], True, conns=8, batches=150, mux_depth=16)
            results["https2_tls13_alpn_h2"] = h2_tls_res
            print(f"  {'HTTPS/2 (TLS 1.3 ALPN h2, mux=16)':<34}  {h2_tls_res['reqs']:>7}  {h2_tls_res['rps']:>12,.1f}  {h2_tls_res['p50_us']:>10.1f}  {h2_tls_res['p99_us']:>10.1f}")

            h3_res = bench_h3(qcli_bin, ports["quic"], reqs=1500)
            results["http3_quic_udp"] = h3_res
            print(f"  {'HTTP/3 (QUIC v1 UDP, live 1-RTT)':<34}  {h3_res['reqs']:>7}  {h3_res['rps']:>12,.1f}  {h3_res['p50_us']:>10.1f}  {h3_res['p99_us']:>10.1f}")
        finally:
            stop_server(proc)

        legacy = bench_legacy_h1_pload(httpd_bin, workers=8, pload_bin=args.pload)
        if legacy is not None:
            results["http1_legacy_uring_8w_pload"] = legacy
            print(f"  {'HTTP/1.1 (legacy serve, 8w pload)':<34}  {'2s':>7}  {legacy['rps']:>12,.1f}  {legacy['p50_us']:>10.1f}  {legacy['p99_us']:>10.1f}")

        if args.json:
            os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
            with open(args.json, "w") as fp:
                json.dump(results, fp, indent=2)


if __name__ == "__main__":
    main()
