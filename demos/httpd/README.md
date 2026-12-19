# `demos/httpd/` 2.0 — Unified Verified Quad-Protocol Production Server

A single static native AArch64 pure-Godel binary simultaneously speaking **HTTP/1.1**, **HTTP/2 (`h2c` & `h2`)**, **HTTPS TLS 1.3**, and **HTTP/3 over QUIC v1 (UDP)** — with zero external C crypto or HTTP libraries (`OpenSSL`, `nghttp2`, `quiche` are used only as live external clients to test interop).

## Architecture & Module Layout

| File | Role | Lines | Verification |
| --- | --- | ---: | --- |
| `demos/httpd/httpd.gl` | Unified CLI (legacy HTTP/1.1 modes + quad-protocol 2.0 + `selftest` / `v2-selftest`) | 784 | `--verify-ct --print-stack` |
| `demos/httpd/proto_mux.gl` | Cleartext HTTP/1.1 vs `h2c` preface detector, TLS ALPN router, `Alt-Svc` formatter, unified route classifier, `InvMutex SharedStats`, `CidRouteTable`, and 13 TLS 1.3 + QUIC `@[constant_time]` roots | 535 | `godel prove --no-cache` (`202/202` obligations `PROVED+GKERNEL`) |
| `demos/httpd/h1_fast_mux.gl` | Pipelined HTTP/1.1 & HTTPS/1.1 parser/formatter (`std.http.scan_simd`) + unified HTTP/2 stream dispatcher | 276 | Type-, ownership-, effect-, termination-checked |
| `demos/httpd/quic_h3_worker.gl` | `SharedBus` cross-worker telemetry & UDP forwarding ring + `QuicHub` (X25519/HKDF/ChaCha20-Poly1305 QUIC v1, RFC 9000 §8.1 anti-amplification, §9 NAT port migration, RFC 9002 PTO recovery, HTTP/3 + QPACK) | 628 | Type-, ownership-, effect-, termination-checked |
| `demos/httpd/tls_h2_worker.gl` | Unified per-worker non-blocking `epoll` event loop (`SO_REUSEPORT` TCP + TLS 1.3 + UDP) with pre-allocated heap connection pools | 630 | Type-, ownership-, effect-, termination-checked |
| `demos/httpd/site.gl` | Shared site routes and static assets | 136 | Existing verified fixture |
| `demos/httpd/bench_h2_h3.py` | Quad-protocol native AArch64 throughput & latency benchmark harness | 344 | — |
| `tests/httpd_v2/quic_h3_client.gl` | Live kernel UDP QUIC v1 + HTTP/3 interop, NAT migration, packet-loss, and benchmark client | 418 | `--verify-ct` |
| `tests/httpd_v2/run_all_protocols.py` | 12-stage master verification, live `curl`/`openssl`/UDP interop, hostile attack & benchmark suite | 521 | 12/12 gates |

## Usage

### Build with Constant-Time & Certified Stack Verification

```bash
./bin/godel build demos/httpd/httpd.gl --verify-ct --print-stack -o ./httpd
```

Audits **19 `@[constant_time]` TLS 1.3 & QUIC cryptographic roots** (`0 divs, 0 secret-br, 0 secret-mem`) and emits the machine-certified worst-case stack bound (`1,537,520 B`, well within the `4 MiB` worker OS thread stack).

### Unified Quad-Protocol 2.0 Mode

```bash
# Serve all 4 protocols simultaneously across 4 SO_REUSEPORT workers:
./httpd --port 8080 --tls-port 8443 --quic-port 8443 --workers 4

# Ephemeral OS-assigned ports (prints `READY HTTP=P TLS=TP QUIC=QP WORKERS=W`):
./httpd --port 0 --tls-port 0 --quic-port 0 --workers 4
```

- **Cleartext TCP (`--port P`):** Automatically detects RFC 9113 HTTP/2 prior-knowledge (`h2c`) vs pipelined HTTP/1.1 (`Alt-Svc: h3=":QP"; ma=86400` advertised on HTTP/1.1 responses).
- **HTTPS TLS 1.3 TCP (`--tls-port TP`):** Pure-Godel RFC 8446 TLS 1.3 (`TLS_AES_128_GCM_SHA256` & `TLS_CHACHA20_POLY1305_SHA256`, self-signed Ed25519 X.509v3 cert, 1-RTT PSK `NewSessionTicket` resumption across workers) with ALPN negotiation:
  - `ALPN "h2"` -> multiplexed HTTPS/2 (`H2.Conn`)
  - `ALPN "http/1.1"` (or no ALPN) -> keep-alive HTTPS/1.1 (`Alt-Svc` advertised)
- **QUIC v1 / HTTP/3 UDP (`--quic-port QP`):** Pure-Godel UDP `SO_REUSEPORT` (`UdpSocket.bind_reuseport`) with cross-worker `ConnectionId` forwarding (`SharedBus`), RFC 9000 §8.1 anti-amplification, RFC 9000 §9 live NAT port migration (`PATH_CHALLENGE` / `PATH_RESPONSE`), RFC 9002 PTO packet-loss recovery, and HTTP/3 + QPACK multiplexed streams.

### Legacy HTTP/1.1 Fast Path & Selftests (100% Backwards Compatible)

```bash
./httpd selftest
./httpd v2-selftest
./httpd serve 8080 --workers 8
python3 demos/httpd/probe.py --exe ./httpd   # 63/63 HTTP/1.1 probes
```

## Verification & Interop Suite

Run the full 12-stage verification, live interop, hostile attack, and benchmark suite:

```bash
python3 tests/httpd_v2/run_all_protocols.py
```

Verified live against system `curl 8.5.0`, `OpenSSL 3.0.13`, and live Linux kernel UDP sockets:
- `godel prove --no-cache demos/httpd/proto_mux.gl`: **`202/202` obligations `PROVED+GKERNEL` (`0` open, `0` refuted)**
- `godel build demos/httpd/httpd.gl --verify-ct --print-stack`: **19/19 `@[constant_time]` roots PASS (`0 divs, 0 secret-br, 0 secret-mem`)**
- `demos/httpd/probe.py`: **`63/63` HTTP/1.1 probes PASS**
- Live `curl` HTTP/1.1 + `Alt-Svc: h3=":QP"`, `curl --http2-prior-knowledge` (`h2c`, 32-stream `--parallel`), `curl --tlsv1.3 --http1.1 -k`, `curl --tlsv1.3 --http2 -k` (32 concurrent multiplexed streams over 1 TLS 1.3 connection)
- Live `openssl s_client -tls1_3 -alpn h2`: both `TLS_AES_128_GCM_SHA256` and `TLS_CHACHA20_POLY1305_SHA256` + **1-RTT PSK Session-Ticket resumption (`Reused, TLSv1.3`)**
- Live UDP QUIC v1 + HTTP/3: full X25519/HKDF handshake, multiplexed `GET`/`POST`/`204`/`404`, **20% bidirectional packet-loss recovery (RFC 9002 PTO)**, and **live UDP NAT port migration** to a new ephemeral socket across 4 `SO_REUSEPORT` workers
- Hostile cross-protocol attacks (Heartbleed TLS record-length lie, corrupt TLS records, HTTP/2 CVE-2023-44487 Rapid-Reset flood on both `h2c` and `h2` triggering `GOAWAY`, QUIC UDP amplification flood with **0 bytes amplified**, malformed HTTP/1.1) deterministically rejected while healthy `curl` traffic continues receiving `200 OK`

## Measured Native AArch64 Performance (`workers=4`, unified binary)

Measured via `python3 demos/httpd/bench_h2_h3.py --workers 4`:

| Protocol | Workload | Throughput (req/s) | p50 (µs) | p99 (µs) |
| --- | --- | ---: | ---: | ---: |
| HTTP/1.1 (legacy `serve`, 8w `pload`) | pipelined depth=16 | **5,852,153** | 311.0 | 848.0 |
| HTTP/1.1 (unified `--port`, 4w) | 8 conns, pipe=16 | **315,842** | 22.6 | 56.9 |
| HTTPS/1.1 (TLS 1.3 `--tls-port`, 4w) | 8 conns, pipe=8 | **186,697** | 33.2 | 92.7 |
| HTTP/2 `h2c` (`--port`, 4w) | 8 conns, mux=16 | **32,270** | 156.7 | 388.6 |
| HTTPS/2 (TLS 1.3 ALPN `h2`, 4w) | 8 conns, mux=16 | **24,852** | 162.0 | 482.4 |
| HTTP/3 (QUIC v1 UDP, 4w) | live 1-RTT UDP | **10,602** | 82.0 | 93.0 |
