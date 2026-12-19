# Pure-Godel Wire-Exact Protobuf v3 & gRPC over HTTP/2

End-to-end Pure-Godel Protocol Buffers v3 (`std/protobuf.gl`), gRPC over HTTP/2 (`std/grpc.gl`), `.proto` schema compiler (`godelc/cli/protoc.gl`), and live cross-language interoperability suite with standard Python `grpcio` and Google `protobuf`.

## Modules

- **`std/protobuf.gl`** — Verified bit-identical Protobuf v3 binary wire codec (`554/554` obligations `PROVED+GKERNEL`, `0` open, `0` axioms):
  - Wire types `0` (Varint: `int32`/`int64` 10-byte sign-extended negative varints, `uint32`/`uint64`, `bool`, `enum`, ZigZag `sint32`/`sint64`), `1` (64-bit LE: `fixed64`/`sfixed64`/`double`), `2` (Length-delimited: `string`/`bytes`/nested submessages/packed repeated scalars), `5` (32-bit LE: `fixed32`/`sfixed32`/`float`).
  - Exact proto3 default-value omission (`0`, `false`, `""`, empty `bytes`/repeated), unknown-field skipping (`Pb.skip_field`), and zero-alloc slice field writers (`Pb.write_bytes_field_slice`, `Pb.write_u64_field_slice`).
  - Machine-checked roundtrip theorems: `Pb.tag_roundtrip`, `Pb.zigzag32_roundtrip`, `Pb.zigzag32_inv_roundtrip`, `Pb.zigzag64_roundtrip`, `Pb.zigzag64_inv_roundtrip`, `Pb.varint_roundtrip`, `Pb.fixed32_roundtrip`, and `Pb.fixed64_roundtrip`.
- **`std/http/grpc.gl`** (with compat re-export **`std/grpc.gl`**) — Verified gRPC over HTTP/2 codec & streaming session engine built directly atop `std.http.h2.frame`, `std.http.h2.stream`, `std.http.h2.hpack`, and `std.http.types` (composing over cleartext `h2c` TCP or `std.tls13` TLS 1.3 `h2` ALPN):
  - Exact 5-byte gRPC Length-Prefixed-Message framing (`Grpc.encode_frame_hdr`, `Grpc.decode_frame_hdr`, `Grpc.peek_frame`, `Grpc.encode_frame_into`) with machine-checked `Grpc.frame_hdr_roundtrip` and `Grpc.frame_roundtrip_check`.
  - Exact HTTP/2 request/response headers & `END_STREAM` trailers (`:method: POST`, `:scheme`, `:path`, `:authority`, `te: trailers`, `content-type: application/grpc`, `grpc-timeout`, `grpc-status: 0..16`, percent-encoded `grpc-message`, and Trailers-Only error frames).
  - Full-duplex streaming session (`Grpc.Session.step_frame`) supporting all 4 gRPC RPC patterns: Unary, Server-Streaming, Client-Streaming, and Bidirectional-Streaming.
- **`godelc/cli/protoc.gl`** — Pure-Godel `syntax = "proto3";` parser & `.gl` code generator (`compile_proto3_to_godel`, `run_cli_protoc`) emitting structs, default constructors, bit-identical `encode`/`decode` codecs, and typed gRPC service route/call helpers.
  - Standalone CLI driver: `demos/grpc_service/protoc_gen.gl` (ready for 3-line wiring into `godelc/cli/godel.gl` on merge).

## Running Verification & Interop

```bash
# 1. Verify canonical formatting
./bin/godel fmt --check std/protobuf.gl std/grpc.gl godelc/cli/protoc.gl \
  demos/grpc_service/protoc_gen.gl demos/grpc_service/kv_telemetry_pb.gl \
  demos/grpc_service/server_client.gl

# 2. Prove std/protobuf.gl and std/grpc.gl in gkernel (0 open obligations, 0 axioms)
./bin/godel prove --no-cache std/protobuf.gl std/grpc.gl

# 3. Run full bit-identity, bidirectional live interop (h2c + TLS 1.3 h2), & benchmark suite
python3 demos/grpc_service/interop_test.py
```

## Measured Results (AArch64 Linux)

| Suite / Benchmark | Result |
|---|---|
| `godel prove --no-cache std/protobuf.gl` | **554/554 obligations `PROVED+GKERNEL`** (`0` open, `0` axioms) |
| `godel prove --no-cache std/grpc.gl` | **835/835 obligations `PROVED+GKERNEL`** (`0` open, `0` axioms) |
| Wire Identity (`godel_bytes == google_protobuf_bytes`) | **100% bit-for-bit identical** (104B protobuf, 109B gRPC frame, 0B default omission) |
| `Python grpcio` Client → Pure-Godel `h2c` Server | **PASS 4/4 RPC modes** (`Put`, `Get`, `NOT_FOUND=5`, `UNIMPLEMENTED=12`, `WatchRange`, `RecordBatch`, full-duplex `RouteChat`) |
| `Python grpcio` Client → Pure-Godel `h2c` Unary Latency | **13,632–15,021 RPCs/sec**, `p50 = 65.6–72.6 µs`, `p99 = 77.8–88.8 µs` |
| OpenSSL TLS 1.3 (`TLS_CHACHA20_POLY1305_SHA256`, ALPN `h2`) → Pure-Godel `std.tls13` + `std.grpc` | **PASS** (encrypted `Put` + `Get` roundtrip) |
| Pure-Godel Client → Standard `Python grpcio` Server | **PASS 6/6 RPCs** (`Put`, `Get`, `NOT_FOUND=5`, `WatchRange`, `RecordBatch`, `RouteChat`) |
| Pure-Godel Round 0 (Sequential `Vec<u8>`) | Unary **15,152 RPCs/sec** (`66.0 µs/RPC`), Stream **3,067 msgs/sec** (`2,000` acked) |
| Pure-Godel Round 1 (Pipelined H2 + Packed Arena PB) | Unary **71,429 RPCs/sec** (`14.0 µs/RPC`, **4.71×**), Stream **4,255,319 msgs/sec** (`200,000` acked in `47 ms`, **1,387×**) |
