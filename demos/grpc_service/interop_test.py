#!/usr/bin/env python3
"""End-to-End Bit-Identical Protobuf v3 & Live Bidirectional gRPC Interop Suite.

Verifies:
  1. Pure-Godel `godelc/cli/protoc.gl` (`protoc_gen`) schema compilation of `kv_telemetry.proto`
  2. Bit-for-bit wire identity (`godel_bytes == google_protobuf_bytes`) + 5-byte gRPC frames
  3. Live Python `grpcio` Client -> Pure-Godel HTTP/2 (`h2c`) gRPC Server (all 4 RPC modes + errors)
  4. Live Python `grpcio` Client -> Pure-Godel TLS 1.3 (`h2` ALPN via `std.tls13`) gRPC Server
  5. Live Pure-Godel gRPC Client -> Standard Python `grpcio` Server (all 4 RPC modes + errors)
  6. Round 0 (sequential Vec) vs Round 1 (pipelined HTTP/2 + zero-alloc slice) throughput & p50/p99
"""

from concurrent import futures
import math
import os
import queue
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time

import grpc


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL_BIN = os.path.join(REPO_ROOT, "bin", "godel")
DEMO_DIR = os.path.join(REPO_ROOT, "demos", "grpc_service")
PROTO_FILE = os.path.join(DEMO_DIR, "kv_telemetry.proto")


def run_checked(cmd, cwd=REPO_ROOT, timeout=120):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def start_godel_server(bin_path, mode="serve"):
    proc = subprocess.Popen(
        [bin_path, mode, "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    deadline = time.time() + 10.0
    port = None
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                err = proc.stderr.read()
                raise RuntimeError(f"Godel server exited early ({proc.returncode}): {err}")
            time.sleep(0.01)
            continue
        line = line.strip()
        if line.startswith("READY "):
            port = int(line.split()[1])
            break
    if port is None:
        proc.kill()
        raise RuntimeError("Timed out waiting for Godel server READY line")
    return proc, port


def make_python_grpc_server(pb2):
    """Standard Python grpcio server implementing all 4 RPC modes of KvTelemetry."""
    store = {}
    calls_seen = []

    def handle_put(req, context):
        calls_seen.append("Put")
        prev = store.get(req.key)
        ver = req.version if req.version > 0 else ((prev[3] + 1) if prev else 1)
        store[req.key] = (req.key, req.payload, req.telemetry, ver)
        return pb2.PutResponse(ok=True, version=ver, note="stored-py")

    def handle_get(req, context):
        calls_seen.append("Get")
        if req.key not in store:
            context.abort(grpc.StatusCode.NOT_FOUND, f"key not found: {req.key}")
        k, pay, mp, ver = store[req.key]
        return pb2.GetResponse(key=k, payload=pay, telemetry=mp, version=ver)

    def handle_watch(req, context):
        calls_seen.append("WatchRange")
        lim = req.limit if req.limit > 0 else 16
        seq = 0
        for k, (_, pay, mp, _) in store.items():
            if k.startswith(req.prefix):
                seq += 1
                yield pb2.WatchEvent(seq=seq, key=k, payload=pay, telemetry=mp)
                if seq >= lim:
                    break

    def handle_record_batch(req_iter, context):
        calls_seen.append("RecordBatch")
        cnt = 0
        total_delta = 0
        sum_val = 0.0
        for req in req_iter:
            cnt += 1
            total_delta += req.telemetry.delta
            sum_val += req.telemetry.value
            store[req.key] = (req.key, req.payload, req.telemetry, req.version or cnt)
        return pb2.BatchSummary(count=cnt, total_delta=total_delta, sum_value=sum_val)

    def handle_route_chat(req_iter, context):
        calls_seen.append("RouteChat")
        for note in req_iter:
            yield pb2.ChatNote(
                sender="python-server",
                message=f"py-ack:{note.message}",
                seq=note.seq * 10,
                latency_ms=note.latency_ms + 0.5,
            )

    handlers = {
        "Put": grpc.unary_unary_rpc_method_handler(
            handle_put,
            request_deserializer=pb2.PutRequest.FromString,
            response_serializer=pb2.PutResponse.SerializeToString,
        ),
        "Get": grpc.unary_unary_rpc_method_handler(
            handle_get,
            request_deserializer=pb2.GetRequest.FromString,
            response_serializer=pb2.GetResponse.SerializeToString,
        ),
        "WatchRange": grpc.unary_stream_rpc_method_handler(
            handle_watch,
            request_deserializer=pb2.WatchRequest.FromString,
            response_serializer=pb2.WatchEvent.SerializeToString,
        ),
        "RecordBatch": grpc.stream_unary_rpc_method_handler(
            handle_record_batch,
            request_deserializer=pb2.PutRequest.FromString,
            response_serializer=pb2.BatchSummary.SerializeToString,
        ),
        "RouteChat": grpc.stream_stream_rpc_method_handler(
            handle_route_chat,
            request_deserializer=pb2.ChatNote.FromString,
            response_serializer=pb2.ChatNote.SerializeToString,
        ),
    }
    generic = grpc.method_handlers_generic_handler("telemetry.v1.KvTelemetry", handlers)
    srv = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    srv.add_generic_rpc_handlers((generic,))
    port = srv.add_insecure_port("127.0.0.1:0")
    srv.start()
    return srv, port, calls_seen


def run_python_client_suite(channel, pb2, label):
    put_rpc = channel.unary_unary(
        "/telemetry.v1.KvTelemetry/Put",
        request_serializer=pb2.PutRequest.SerializeToString,
        response_deserializer=pb2.PutResponse.FromString,
    )
    get_rpc = channel.unary_unary(
        "/telemetry.v1.KvTelemetry/Get",
        request_serializer=pb2.GetRequest.SerializeToString,
        response_deserializer=pb2.GetResponse.FromString,
    )
    watch_rpc = channel.unary_stream(
        "/telemetry.v1.KvTelemetry/WatchRange",
        request_serializer=pb2.WatchRequest.SerializeToString,
        response_deserializer=pb2.WatchEvent.FromString,
    )
    batch_rpc = channel.stream_unary(
        "/telemetry.v1.KvTelemetry/RecordBatch",
        request_serializer=pb2.PutRequest.SerializeToString,
        response_deserializer=pb2.BatchSummary.FromString,
    )
    chat_rpc = channel.stream_stream(
        "/telemetry.v1.KvTelemetry/RouteChat",
        request_serializer=pb2.ChatNote.SerializeToString,
        response_deserializer=pb2.ChatNote.FromString,
    )
    bogus_rpc = channel.unary_unary(
        "/telemetry.v1.KvTelemetry/DoesNotExist",
        request_serializer=pb2.GetRequest.SerializeToString,
        response_deserializer=pb2.GetResponse.FromString,
    )

    # 1. Unary Put
    mp = pb2.MetricPoint(
        name="gpu.gb300.temp",
        delta=-4242424242,
        value=3.141592653589793,
        buckets=[0, 1, 127, 128, 16384, 1000000],
        active=True,
        severity=pb2.SEVERITY_WARN,
        retries=-7,
    )
    pr = put_rpc(
        pb2.PutRequest(key="metrics/node0", payload=b"\x00\x01godel\xff", telemetry=mp),
        timeout=5.0,
    )
    assert pr.ok is True and pr.version == 1 and pr.note == "stored", f"Unexpected PutResponse: {pr}"

    # 2. Unary Get (hit)
    gr = get_rpc(pb2.GetRequest(key="metrics/node0"), timeout=5.0)
    assert gr.key == "metrics/node0"
    assert gr.payload == b"\x00\x01godel\xff"
    assert gr.version == 1
    assert gr.telemetry.name == "gpu.gb300.temp"
    assert gr.telemetry.delta == -4242424242
    assert math.isclose(gr.telemetry.value, 3.141592653589793, rel_tol=0.0, abs_tol=0.0)
    assert list(gr.telemetry.buckets) == [0, 1, 127, 128, 16384, 1000000]
    assert gr.telemetry.active is True
    assert gr.telemetry.severity == pb2.SEVERITY_WARN
    assert gr.telemetry.retries == -7

    # 3. Unary Get (NOT_FOUND = 5)
    try:
        get_rpc(pb2.GetRequest(key="missing/key"), timeout=5.0)
        raise AssertionError("Expected NOT_FOUND error")
    except grpc.RpcError as e:
        assert e.code() == grpc.StatusCode.NOT_FOUND, f"Expected NOT_FOUND, got {e.code()}"
        assert "key not found: missing/key" in (e.details() or ""), f"Bad details: {e.details()}"

    # 4. Unknown method (UNIMPLEMENTED = 12)
    try:
        bogus_rpc(pb2.GetRequest(key="x"), timeout=5.0)
        raise AssertionError("Expected UNIMPLEMENTED error")
    except grpc.RpcError as e:
        assert e.code() == grpc.StatusCode.UNIMPLEMENTED, f"Expected UNIMPLEMENTED, got {e.code()}"

    # 5. Server-Streaming WatchRange
    for idx in (1, 2):
        put_rpc(
            pb2.PutRequest(
                key=f"metrics/node{idx}",
                payload=f"pay-{idx}".encode(),
                telemetry=pb2.MetricPoint(name=f"m{idx}", delta=-idx * 100, value=idx * 2.5),
            ),
            timeout=5.0,
        )
    events = list(watch_rpc(pb2.WatchRequest(prefix="metrics/", limit=10), timeout=5.0))
    assert len(events) == 3, f"Expected 3 WatchEvents, got {len(events)}"
    assert [e.seq for e in events] == [1, 2, 3]
    assert [e.key for e in events] == ["metrics/node0", "metrics/node1", "metrics/node2"]

    # 6. Client-Streaming RecordBatch
    def batch_gen():
        for i in range(1, 6):
            yield pb2.PutRequest(
                key=f"batch/k{i}",
                payload=b"b",
                telemetry=pb2.MetricPoint(name="b", delta=-10 * i, value=1.25 * i),
            )

    summary = batch_rpc(batch_gen(), timeout=5.0)
    assert summary.count == 5, f"Bad batch count: {summary}"
    assert summary.total_delta == -150, f"Bad batch delta: {summary}"
    assert math.isclose(summary.sum_value, 18.75, rel_tol=1e-12), f"Bad batch sum: {summary}"

    # 7. Bidirectional-Streaming RouteChat (TRUE full-duplex lockstep!)
    send_q = queue.Queue()
    send_q.put(pb2.ChatNote(sender="py-client", message="msg-1", seq=1, latency_ms=1.0))

    def chat_gen():
        while True:
            item = send_q.get()
            if item is None:
                return
            yield item

    replies = []
    resp_iter = chat_rpc(chat_gen(), timeout=5.0)
    for expected_idx in range(1, 5):
        rep = next(resp_iter)
        replies.append(rep)
        assert rep.sender == "godel-server"
        assert rep.message == f"ack:msg-{expected_idx}"
        assert rep.seq == expected_idx * 10
        assert math.isclose(rep.latency_ms, expected_idx + 0.5, rel_tol=1e-12)
        if expected_idx < 4:
            send_q.put(
                pb2.ChatNote(
                    sender="py-client",
                    message=f"msg-{expected_idx + 1}",
                    seq=expected_idx + 1,
                    latency_ms=float(expected_idx + 1),
                )
            )
        else:
            send_q.put(None)
    # Drain stream end cleanly
    assert list(resp_iter) == []
    print(f"  [PASS] {label}: Unary Put/Get, NOT_FOUND(5), UNIMPLEMENTED(12), Server-Stream, Client-Stream, Bidi-Stream (full-duplex)!")


def run_tls13_h2_grpc_test(host, port, pb2):
    """Real OpenSSL TLS 1.3 (ALPN h2) encrypted gRPC Put + Get against Pure-Godel std.tls13 server."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.set_alpn_protocols(["h2"])

    def hpack_lit_idx(idx, val_b):
        pref = bytes([idx]) if idx < 15 else bytes([15, idx - 15])
        return pref + bytes([len(val_b)]) + val_b

    def hpack_lit_new(name_b, val_b):
        return b"\x00" + bytes([len(name_b)]) + name_b + bytes([len(val_b)]) + val_b

    def h2_frame(ftype, flags, sid, payload):
        ln = len(payload)
        return bytes([(ln >> 16) & 255, (ln >> 8) & 255, ln & 255, ftype, flags]) + struct.pack(">I", sid) + payload

    def recv_exact(sock, n):
        out = bytearray()
        while len(out) < n:
            chunk = sock.recv(n - len(out))
            if not chunk:
                raise EOFError("TLS socket closed early")
            out.extend(chunk)
        return bytes(out)

    def send_unary(ssock, sid, path_b, req_bytes):
        hblk = (
            b"\x83\x87"  # :method POST, :scheme https
            + hpack_lit_idx(4, path_b)
            + hpack_lit_idx(1, b"localhost")
            + hpack_lit_new(b"te", b"trailers")
            + hpack_lit_idx(31, b"application/grpc")
        )
        grpc_body = struct.pack(">BI", 0, len(req_bytes)) + req_bytes
        ssock.sendall(h2_frame(1, 4, sid, hblk) + h2_frame(0, 1, sid, grpc_body))
        data_buf = bytearray()
        saw_end_headers = False
        while not saw_end_headers:
            hdr = recv_exact(ssock, 9)
            flen = (hdr[0] << 16) | (hdr[1] << 8) | hdr[2]
            ft, fl = hdr[3], hdr[4]
            fsid = struct.unpack(">I", hdr[5:9])[0] & 0x7FFFFFFF
            pay = recv_exact(ssock, flen) if flen > 0 else b""
            if ft == 4 and (fl & 1) == 0:
                ssock.sendall(h2_frame(4, 1, 0, b""))
            elif ft == 0 and fsid == sid:
                data_buf.extend(pay)
            elif ft == 1 and fsid == sid and (fl & 1) != 0:
                saw_end_headers = True
                trailers_raw = pay
        assert len(data_buf) >= 5
        cflag, mlen = struct.unpack(">BI", data_buf[:5])
        assert cflag == 0 and len(data_buf) == 5 + mlen
        assert b"grpc-status" in trailers_raw
        return bytes(data_buf[5:])

    with socket.create_connection((host, port), timeout=5.0) as sock:
        with ctx.wrap_socket(sock, server_hostname="localhost") as ssock:
            alpn = ssock.selected_alpn_protocol()
            cipher = ssock.cipher()
            assert alpn == "h2", f"Expected ALPN h2, got {alpn}"
            assert cipher[1] == "TLSv1.3", f"Expected TLSv1.3, got {cipher}"
            ssock.sendall(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" + h2_frame(4, 0, 0, b""))

            req = pb2.PutRequest(
                key="tls/node0",
                payload=b"encrypted-tls13-grpc",
                telemetry=pb2.MetricPoint(name="tls.rtt", delta=-99, value=1.5, buckets=[7, 128], active=True),
            )
            resp_b = send_unary(ssock, 1, b"/telemetry.v1.KvTelemetry/Put", req.SerializeToString())
            pr = pb2.PutResponse.FromString(resp_b)
            assert pr.ok is True and pr.version == 1

            get_b = send_unary(ssock, 3, b"/telemetry.v1.KvTelemetry/Get", pb2.GetRequest(key="tls/node0").SerializeToString())
            gr = pb2.GetResponse.FromString(get_b)
            assert gr.key == "tls/node0" and gr.payload == b"encrypted-tls13-grpc"
            assert gr.telemetry.delta == -99 and list(gr.telemetry.buckets) == [7, 128]
            print(f"  [PASS] OpenSSL {cipher[1]} ({cipher[0]}, ALPN={alpn}) -> Godel std.tls13 + std.grpc: Put + Get verified!")


def main():
    with tempfile.TemporaryDirectory(prefix="godel_grpc_interop_") as tmpdir:
        print("=== 1. Compile kv_telemetry.proto with BOTH Pure-Godel protoc & Google protoc ===")
        protoc_gen_bin = os.path.join(tmpdir, "protoc_gen")
        run_checked([GODEL_BIN, "build", "demos/grpc_service/protoc_gen.gl", "-o", protoc_gen_bin])
        run_checked(
            [
                protoc_gen_bin,
                PROTO_FILE,
                "--module",
                "demos.grpc_service.kv_telemetry_pb",
                "--out",
                os.path.join(DEMO_DIR, "kv_telemetry_pb.gl"),
            ]
        )
        run_checked([GODEL_BIN, "fmt", "-w", "demos/grpc_service/kv_telemetry_pb.gl"])
        run_checked(["protoc", f"-I{DEMO_DIR}", f"--python_out={tmpdir}", PROTO_FILE])
        sys.path.insert(0, tmpdir)
        import kv_telemetry_pb2 as pb2  # noqa: E402

        sc_bin = os.path.join(tmpdir, "server_client")
        run_checked([GODEL_BIN, "build", "demos/grpc_service/server_client.gl", "-o", sc_bin])
        print("  [PASS] Built Pure-Godel protoc_gen + generated kv_telemetry_pb.gl + server_client native binary!")

        print("\n=== 2. Bit-for-Bit Protobuf v3 & 5-Byte gRPC Frame Wire Identity ===")
        wire_out = run_checked([sc_bin, "wire-encode"]).stdout.strip().splitlines()
        kv_out = dict(line.split(":", 1) for line in wire_out)
        godel_pb = bytes.fromhex(kv_out["PB_HEX"])
        godel_frame = bytes.fromhex(kv_out["FRAME_HEX"])
        godel_default = bytes.fromhex(kv_out["DEFAULT_HEX"])

        google_req = pb2.PutRequest(
            key="node/gb300/rack-7",
            payload=b"godel-grpc-wire-exact\x00\xff",
            telemetry=pb2.MetricPoint(
                name="cpu.temp.core0",
                delta=-1234567890123,
                value=math.pi,
                buckets=[0, 1, 127, 128, 16384, 1000000],
                active=False,
                severity=pb2.SEVERITY_WARN,
                retries=-7,
            ),
            version=0,
        )
        google_pb = google_req.SerializeToString(deterministic=True)
        google_frame = struct.pack(">BI", 0, len(google_pb)) + google_pb

        assert godel_pb == google_pb, (
            f"Protobuf wire mismatch!\n  Godel : {godel_pb.hex()}\n  Google: {google_pb.hex()}"
        )
        assert godel_frame == google_frame, "5-byte gRPC Length-Prefixed-Message frame mismatch!"
        assert godel_default == pb2.PutRequest().SerializeToString() == b"", "Default proto3 message must encode to 0 bytes!"
        parsed = pb2.PutRequest()
        parsed.ParseFromString(godel_pb)
        assert parsed == google_req
        print(
            f"  [PASS] 100% BIT-FOR-BIT IDENTICAL ({len(godel_pb)} protobuf bytes, {len(godel_frame)} gRPC frame bytes, 0-byte default omission)!"
        )
        print(f"         Godel decode self-check: {kv_out['DECODE_OK']}")

        print("\n=== 3. Live Interop: Python grpcio Client -> Pure-Godel HTTP/2 (h2c) gRPC Server ===")
        srv_proc, h2c_port = start_godel_server(sc_bin, "serve")
        try:
            with grpc.insecure_channel(f"127.0.0.1:{h2c_port}") as ch:
                run_python_client_suite(ch, pb2, "Python grpcio -> Godel h2c")

                # Measure Python grpcio -> Godel unary latency (p50 / p99 us)
                put_rpc = ch.unary_unary(
                    "/telemetry.v1.KvTelemetry/Put",
                    request_serializer=pb2.PutRequest.SerializeToString,
                    response_deserializer=pb2.PutResponse.FromString,
                )
                req_lat = pb2.PutRequest(key="lat/k", payload=b"0123456789abcdef", version=1)
                for _ in range(20):
                    put_rpc(req_lat, timeout=5.0)
                lats_us = []
                n_lat = 200
                t_start = time.perf_counter_ns()
                for _ in range(n_lat):
                    t0 = time.perf_counter_ns()
                    put_rpc(req_lat, timeout=5.0)
                    lats_us.append((time.perf_counter_ns() - t0) / 1000.0)
                tot_s = (time.perf_counter_ns() - t_start) / 1e9
                lats_us.sort()
                p50 = lats_us[int(n_lat * 0.50)]
                p99 = lats_us[int(n_lat * 0.99)]
                print(
                    f"  [BENCH] Python grpcio -> Godel h2c Unary: {n_lat / tot_s:,.0f} RPCs/sec, p50={p50:.1f} us, p99={p99:.1f} us"
                )
        finally:
            srv_proc.terminate()
            srv_proc.wait(timeout=5)

        print("\n=== 4. Live Interop: TLS 1.3 (h2 ALPN via std.tls13) Pure-Godel gRPC Server ===")
        tls_proc, tls_port = start_godel_server(sc_bin, "serve-tls")
        try:
            run_tls13_h2_grpc_test("127.0.0.1", tls_port, pb2)
        finally:
            tls_proc.terminate()
            tls_proc.wait(timeout=5)

        print("\n=== 5. Live Interop: Pure-Godel gRPC Client -> Standard Python grpcio Server ===")
        py_srv, py_port, calls_seen = make_python_grpc_server(pb2)
        try:
            cli_res = run_checked([sc_bin, "client", str(py_port)], timeout=30)
            assert "CLIENT_ALL_OK" in cli_res.stdout, f"Unexpected client output: {cli_res.stdout}"
            assert calls_seen == ["Put", "Get", "Get", "WatchRange", "RecordBatch", "RouteChat"], (
                f"Unexpected server calls: {calls_seen}"
            )
            print(f"  [PASS] Pure-Godel Client -> Python grpcio Server: all 6 RPCs verified ({calls_seen})!")
        finally:
            py_srv.stop(0)

        print("\n=== 6. Throughput & Latency Benchmark: Round 0 vs Round 1 (Pure-Godel HTTP/2 gRPC) ===")
        b_proc, b_port = start_godel_server(sc_bin, "serve")
        try:
            r0 = run_checked([sc_bin, "bench", str(b_port), "1000", "2000", "0"], timeout=60).stdout.strip()
            r1 = run_checked([sc_bin, "bench", str(b_port), "4000", "200000", "1"], timeout=60).stdout.strip()
            print(f"  {r0}")
            print(f"  {r1}")

            def parse_bench(line):
                parts = dict(tok.split("=") for tok in line.split()[1:])
                un = int(parts["unary_n"])
                ums = max(1, int(parts["unary_ms"]))
                sn = int(parts["stream_n"])
                sack = int(parts["stream_ack"])
                sms = max(1, int(parts["stream_ms"]))
                assert sack == sn, f"Streaming bench mismatch: sent {sn}, server acked {sack}"
                return un * 1000.0 / ums, ums * 1000.0 / un, sn * 1000.0 / sms

            u0_rps, u0_us, s0_rps = parse_bench(r0)
            u1_rps, u1_us, s1_rps = parse_bench(r1)
            print(f"  Round 0 (Sequential Vec<u8>)             : Unary {u0_rps:,.0f} RPCs/s ({u0_us:.1f} us/RPC), Stream {s0_rps:,.0f} msgs/s")
            print(f"  Round 1 (Pipelined H2 + Packed Arena PB) : Unary {u1_rps:,.0f} RPCs/s ({u1_us:.1f} us/RPC, {u1_rps / u0_rps:.2f}x), Stream {s1_rps:,.0f} msgs/s ({s1_rps / s0_rps:.2f}x)")
        finally:
            b_proc.terminate()
            b_proc.wait(timeout=5)

    print("\nALL INTEROP & BENCHMARK CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
