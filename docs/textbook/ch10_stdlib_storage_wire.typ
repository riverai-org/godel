// ch10_stdlib_storage_wire.typ — Chapter 10: Deep Dive II — Storage, Wire Protocols, and Crypto
#import "style.typ": *

#chapter-opener(
  num: 10,
  part: "Part IV · Deep Dive: Solving Tough Problems With std.*",
  title: "Crash-Safe Storage, Wire Protocols, and Constant-Time Security",
  subtitle: "Binary framing without unsafe pointer casts, hostile-safe compression, zero-copy model files, gRPC, and assembly-audited cryptography.",
)

== 10.1 Problem 3: Binary Framing & Storage Pages Without `unsafe` Casts

Every storage engine, network protocol, and ML weight loader faces the same low-level hazard: turning raw `Slice<u8>`
bytes from disk or a socket into structured headers—and writing updates back—without buffer overruns, endianness bugs, or
compiler-inserted struct padding leaking uninitialized stack bytes onto the network.

In C, casting `(RecordHdr*)buf` triggers undefined behavior on unaligned buffers and silently exposes hidden padding
holes. Gödel's `std.*` stack solves binary persistence and wire protocols cleanly across four layers:

1. *Zero-Padding `@[repr(C)]` & Polymorphic `WireCodec` (`std.wire`):* Marking `RecordHdr` with `@[repr(C)] ... deriving(Eq, FromBytes, AsBytes)`
   verifies at compile time that its fields contain *zero implicit padding* (if alignment would create a gap, compilation
   stops and tells you the exact byte offset where an explicit `reserved` field belongs). It then generates proved
   `RecordHdr.read_at(buf, off)` and `hdr.write_at(&buf, off)` codecs—paired with explicit `BeU16`/`BeU32`/`BeU64` and
   `LeU16`/`LeU32`/`LeU64` types so host endianness never leaks onto the wire. For variable-length, generic, or recursive
   ADTs, `deriving(WireCodec)` synthesizes `Wire.to_bytes` / `Wire.from_bytes` automatically with zero manual byte cursors.
2. *Hardware Checksums, Proved Page Layouts, & Safe Compression (`std.hash_fast`, `std.lz4`, `std.zstd`, `storage.erasure`):*
   Pairing hardware-accelerated `Crc32c.hash(payload)` with quantified slice framing (`wal[0..off] == old(wal)[0..off]`
   on `wal_append_framed` in Listing 11) proves mathematically that appending a log record *cannot overwrite a single byte
   of earlier committed history*, while `page_free_bytes` proves upward-growing 8-byte slot directories never collide with
   downward-growing key/value payloads inside a 4 KiB slotted B+Tree page:

#arch-figure(caption: "4 KiB slotted B+Tree page invariant: upward 8-byte slots and downward payloads are proved disjoint via 32 + 8 * count <= data_floor <= 4096.")[
  #grid(
    columns: (1.05fr, 1.45fr, 1.15fr, 1.55fr),
    stroke: 0.6pt + c-indigo,
    inset: (x: 6pt, y: 7pt),
    align: center + horizon,
    fill: (x, _) => if x == 0 { c-indigo-soft } else if x == 1 { c-teal-soft } else if x == 2 { white } else { c-plum-soft },
    [
      #text(font: font-sans, size: 7.3pt, weight: "bold", fill: c-indigo)[PageHeader]
      #linebreak()
      #text(font: font-mono, size: 6.8pt, fill: c-muted)[`[0 .. 32)`]
    ],
    [
      #text(font: font-sans, size: 7.3pt, weight: "bold", fill: c-teal)[Slot Directory →]
      #linebreak()
      #text(font: font-mono, size: 6.8pt, fill: c-muted)[`[32 .. 32 + 8*count)`]
    ],
    [
      #text(font: font-sans, size: 7.3pt, fill: c-muted)[Free Space]
      #linebreak()
      #text(font: font-mono, size: 6.8pt, fill: c-muted)[`data_floor - (32 + 8*n)`]
    ],
    [
      #text(font: font-sans, size: 7.3pt, weight: "bold", fill: c-plum)[← Key/Val Payloads]
      #linebreak()
      #text(font: font-mono, size: 6.8pt, fill: c-muted)[`[data_floor .. 4096)`]
    ],
  )
]

   When payloads are compressed or striped across disks, `std.lz4` (`4 GB/s` SIMD block/frame codec) and `std.zstd` prove
   every back-reference distance stays in bounds and enforce zip-bomb output caps on untrusted inputs, while `storage.erasure`
   provides Galois-field Reed-Solomon shard reconstruction and `storage.columnar` packs analytical columns.
3. *Zero-Copy Memory-Mapped Model Files (`ml.safetensors`):* Validates JSON headers and 64-bit `(begin, end)` tensor
   offsets against truncated or overflowed files before returning zero-copy `Slice<u8>` views straight out of `mmap`.
4. *Schema-Compiled Protobuf & HTTP/2 gRPC (`godel protoc`, `std.protobuf`, `std.grpc`):* Compiles `.proto` files directly
   into `.gl` message codecs (with proved Varint/ZigZag round-trips) and full-duplex HTTP/2 `gRPC` clients and servers.

== 10.2 Problem 4: Timing-Safe Authentication & Anti-Replay Windows

Strong cryptographic primitives (`std.aead`, `std.aes_gcm`, `std.x25519`, `std.ed25519`, `std.blake3`, `std.tls13`,
`std.quic`) can still be undone by two classic implementation flaws: an early-exit tag comparison that leaks how many MAC
bytes matched via nanosecond timing differences, or an out-of-order packet sequence number that shifts a 64-bit replay
bitmap by `>= 64` bits.

Listing 11 closes both flaws at once:
- *`Secret` Types + Post-Optimizer `--verify-ct`:* `SecretMask8` and `SecretU8` (`std.secret`) forbid branching `==`/`<`
  operators. In `authenticate_16`, `Secret.ct_eq_slice` compares all 16 tag bytes unconditionally, and `body[i] & ok.mask`
  *branchlessly zeroizes every output byte* (`ok.mask == 0x00`) if the tag was forged—so unauthenticated plaintext can
  never leak to callers. Passing `--verify-ct` then audits the *final emitted machine instructions* to guarantee `0`
  variable-time divisions, `0` secret branches, and `0` secret-indexed memory loads.
- *Proved Sliding Replay Bounds:* `replay_offset_valid` proves across all 64-bit sequence numbers that any accepted
  packet yields `delta == max_seq - pkt_seq` with `delta < 64`, making out-of-range bit shifts impossible.

#code-listing(
  file: "examples/ch10_stdlib_storage_wire.gl",
  title: "Zero-padding @[repr(C)] WAL frame, Crc32c, slotted page math, CT zeroizing MAC, & anti-replay",
  status: "114/114 obligations proved · CT-verified",
  proved: true,
)
