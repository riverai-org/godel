# Godel AEAD Tunnel (`demos/aead_tunnel/`)

An end-to-end **assembly-verified `@[constant_time]` Encrypted Authenticated Network Tunnel** implementing a Noise-IK / WireGuard-inspired 1-RTT mutual handshake (`X25519` + `BLAKE3` KDF + `ChaCha20-Poly1305`) with a **`gkernel`-proved 64-packet sliding anti-replay window**, **forward-secrecy key-erasure epoch rekeying**, **forged-tag zeroization**, and a **compile-time certified stack bound (`< 64 KiB`)**.

Written in 100% pure Godel — zero C dependencies, zero unsafe assembly shims, zero heap allocations on the cryptographic handshake and transport data planes.

## Why This Showcase Matters

| Guarantee | What Is Verified | Tool |
| --- | --- | --- |
| **Formal Anti-Replay & Wire Framing** | `353/353` obligations checked in-process by `gkernel` (strictly increasing acceptance, unconditional duplicate & ancient `seq + 64 <= max_seq` rejection, out-of-order exact bit marking & sibling preservation, overflow-free packet bounds) | `./bin/godel prove demos/aead_tunnel/spec.gl` |
| **Assembly-Level Constant-Time Audit** | Post-optimizer `Mach` IR interprocedural taint audit across all 6 `@[constant_time]` cryptographic roots (`Handshake.initiate_ct`, `Handshake.respond_ct`, `Handshake.finalize_ct`, `Session.seal_ct`, `Session.open_ct`, `Session.rekey_ct`): **`0 divs, 0 secret-br, 0 secret-mem`** | `./bin/godel build ... --verify-ct` |
| **Exact Worst-Case Stack Bound** | Compile-time call-graph stack certification across all 148 compiled functions: **`34,336 B`** total (`< 65,536 B` limit); data-plane `Session.seal_ct = 1,808 B`, `Session.open_ct = 1,728 B`, full 4-DH `Handshake.respond_ct = 8,256 B` | `./bin/godel build ... --max-stack 65536 --print-stack` |
| **Memory & Forgery Safety** | `ChaCha20Poly1305.open_ct` + `Secret.ct_eq_slice` branchlessly zeroize every plaintext byte on any ciphertext bit-flip, MAC forgery, or AAD header mutation; `Secret.zeroize` clears all ephemeral keys, DH shared secrets, and intermediate KDF buffers | `selftest` + `godel test` |

## Architecture & Files

- [`spec.gl`](spec.gl) — Formal security specification (`gkernel`-verified):
  - Zero-padding `@[repr(C)]` headers (`deriving Eq, FromBytes, AsBytes`): `HandshakeInitHdr` (16 B), `HandshakeRespHdr` (16 B), `TransportHdr` (16 B).
  - Overflow-free framing bounds for `HandshakeInit` (96 B), `HandshakeResp` (64 B), and `TransportFrame` (`16 B header + ciphertext + 16 B Poly1305 tag`, max 4,128 B).
  - 64-packet sliding anti-replay window specification (`ReplaySpec.accept_slots`, `ReplaySpec.accept_in_window_at`, `ReplaySpec.verify_replay_after_advance`, `ReplaySpec.verify_replay_after_ooo`, `ReplaySpec.verify_ooo_sibling_still_accepted`) plus O(1) hardware `u64` bitmap `ReplayWindow`.
- [`handshake.gl`](handshake.gl) — `@[constant_time]` Noise-IK 1-RTT mutual authenticated handshake:
  - Performs all four RFC 7748 `X25519` Diffie-Hellman exchanges (`es`, `ss`, `ee`, `se`).
  - Encrypts the initiator's static public key under the `es`-derived AEAD key (passive identity hiding).
  - Authenticates the peer's static public key in constant time (`Secret.ct_eq_slice`), binds full transcript hashes into domain-separated `BLAKE3.derive_key` labels, derives directional `(tx_key, rx_key, tx_chain, rx_chain)`, branchlessly zeroizes keys on any mismatch, and erases ephemeral secrets before return.
- [`session.gl`](session.gl) — `@[constant_time]` bidirectional AEAD transport session (`TunnelSession`):
  - Directional `ChaCha20-Poly1305` (`Session.seal_ct`, `Session.open_ct`) with 64-bit monotonic counter nonces and the 16-byte `TransportHdr` authenticated as AAD.
  - Automatic forward-secrecy key-erasure epoch rekeying (`Session.rekey_ct`) via `BLAKE3.derive_key` every `rekey_interval` packets; old epoch keys are overwritten in place and stale-epoch frames are rejected (`stale_epoch`).
  - Anti-replay window and epoch ratchets are committed **only after** Poly1305 tag authentication succeeds, preventing forged-frame window pollution and spoofed epoch-jump DoS (`MAX_EPOCH_JUMP = 8`).
- [`main.gl`](main.gl) — Executable CLI (`selftest` and `bench`):
  - Real OS loopback TCP socket encrypted tunnel test (`127.0.0.1`) running full handshake + bidirectional multi-epoch encrypted frames.
  - 8-attack hostile adversarial simulation suite (ciphertext bit-flip, forged MAC tag, tampered AAD header, exact replay, out-of-order window reordering + duplicate OOO replay + ancient `delta >= 64` rejection, forged high-counter window pollution, wrong static peer key / MITM handshake forgery, and forward-secrecy stale-epoch + epoch-jump DoS defense).
  - Live handshake latency, AEAD data-plane, and loopback socket throughput benchmarks.

## Wire Formats

```
HandshakeInit (96 bytes):
  [0..16)   HandshakeInitHdr  (magic="GDT1", type=1, pad[3], sender_idx, flags)
  [16..48)  ephemeral_pub     (32 B X25519 initiator ephemeral public key)
  [48..80)  enc_static_pub    (32 B ChaCha20-encrypted initiator static public key)
  [80..96)  mac_tag           (16 B Poly1305 tag over AAD = h1 || hdr)

HandshakeResp (64 bytes):
  [0..16)   HandshakeRespHdr  (magic="GDT1", type=2, pad[3], sender_idx, receiver_idx)
  [16..48)  ephemeral_pub     (32 B X25519 responder ephemeral public key)
  [48..64)  mac_tag           (16 B Poly1305 confirmation tag over AAD = h3 || hdr)

TransportFrame (32 + payload_len bytes, max 4128 bytes):
  [0..16)               TransportHdr  (magic="GDT1", type=3, reserved=0, epoch:u16, counter:u64) [AAD]
  [16..16+N)            ciphertext    (ChaCha20 encrypted payload, nonce = "GT" || le16(epoch) || le64(counter))
  [16+N..32+N)          mac_tag       (16 B Poly1305 authentication tag)
```

## Quick Verification & Benchmark Commands

```sh
# 1. Type-, ownership-, effect-, and contract-check
./bin/godel check demos/aead_tunnel/main.gl

# 2. Prove all anti-replay & wire framing obligations in-process with gkernel
./bin/godel prove demos/aead_tunnel/spec.gl

# 3. Run built-in unit tests across all modules
./bin/godel test demos/aead_tunnel/spec.gl demos/aead_tunnel/handshake.gl \
                 demos/aead_tunnel/session.gl demos/aead_tunnel/main.gl

# 4. Build native AArch64 binary with Mach constant-time audit & <64 KiB stack certification
./bin/godel build demos/aead_tunnel/main.gl \
  --verify-ct --max-stack 65536 --print-stack -o ./aead_tunnel

# 5. Run live loopback socket tunnel + 8 hostile-attacker checks, then throughput benchmark
./aead_tunnel selftest
./aead_tunnel bench

# 6. Verify canonical formatting
./bin/godel fmt --check demos/aead_tunnel/*.gl
```

## Sample Machine Audit & Benchmark Output (AArch64)

```text
stack: CERTIFIED exact worst-case stack = 34336 bytes (main = 34320 B, trap = 112 B, total+trap = 34448 B)
  largest frame: run_benchmarks = 20496 bytes (148 functions analyzed)
ct: PASS Handshake_initiate_ct: 65 funcs, 5135 insts, 0 divs, 0 secret-br, 0 secret-mem, max_stack=7456 B
ct: PASS Handshake_respond_ct: 69 funcs, 5681 insts, 0 divs, 0 secret-br, 0 secret-mem, max_stack=8256 B
ct: PASS Handshake_finalize_ct: 64 funcs, 4917 insts, 0 divs, 0 secret-br, 0 secret-mem, max_stack=7296 B
ct: PASS Session_seal_ct: 35 funcs, 1603 insts, 0 divs, 0 secret-br, 0 secret-mem, max_stack=1808 B
ct: PASS Session_open_ct: 36 funcs, 1479 insts, 0 divs, 0 secret-br, 0 secret-mem, max_stack=1728 B
ct: PASS Session_rekey_ct: 16 funcs, 1396 insts, 0 divs, 0 secret-br, 0 secret-mem, max_stack=6048 B
```

```text
handshake_bench: handshakes=25 elapsed_ms=46 us_per_handshake=1840 handshakes_per_sec=543
transport_bench: packets=16384 bytes=16777216 epochs=3 elapsed_ms=1042 throughput_MB_s=15 packets_per_sec=15723 check=255
loopback_socket_bench: packets=2048 bytes=2097152 elapsed_ms=143 throughput_MB_s=13 packets_per_sec=14321
```
