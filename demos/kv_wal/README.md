# `demos/kv_wal` — Verified Crash-Safe `io_uring` B+Tree / WAL Key-Value Storage Engine

A reference-grade, formally verified Key-Value Storage Engine written in idiomatic Godel 1.0 (zero `<'a>` lifetimes, zero-padding `@[repr(C)]` wire/disk framing, linear-type `io_uring` DMA ring ownership, `gkernel`-checked contracts, and certified exact worst-case call stack).

## Architecture

| Module | Role |
|---|---|
| [`spec.gl`](spec.gl) | `gkernel`-checked formal proofs (`66/66` obligations): WAL record size/framing & committed-prefix preservation, 4 KiB slotted page non-overlap & space conservation, `O(log n)` sorted directory binary search, ACID durability monotonicity, all-or-nothing batch rollback, and ping-pong superblock safety. |
| [`format.gl`](format.gl) | Zero-copy `@[repr(C)]` (`deriving Eq, FromBytes, AsBytes`) wire/disk framing (`WalHeader` 24 B, `PageHeader` 32 B, `PageSlot` 8 B, `SuperBlock` 48 B) with `std.wire` (`LeU16`/`LeU32`/`LeU64`), streaming RFC 3720 `CRC32C` (`std.hash_fast.Crc32c`), and 4 KiB slotted B+Tree pages with `LawfulOrd` `O(log n)` binary search. |
| [`engine.gl`](engine.gl) | Linear-type `io_uring` DMA block device (`std.uring.RingPool`, `LeaseBuf`, `InFlightSqe`, `std.wire.IoUringCqe`) over a heap-allocated 256 KiB DMA arena (64 × 4 KiB slots); flat iterative 2-level B+Tree index; atomic multi-key `TxBatch` WAL commits; dual-slot ping-pong `SuperBlock` checkpoint compaction; and deterministic crash recovery. |
| [`crash_sim.gl`](crash_sim.gl) | Deterministic power-cut, torn-write, and 1-bit `CRC32C` corruption fault-injection suite over a conservation-checked multi-key bank ledger (`a0 + a1 + a2 + a3 = 10000`). |
| [`main.gl`](main.gl) | Native AArch64 CLI supporting `selftest`, `bench`, and `all` with first-class `f"..."` formatting. |

## On-Disk Binary Formats (`@[repr(C)]`, Zero Padding)

- **`WalHeader` (24 bytes, magic `0x4757414C` `"GWAL"`):** `magic: u32`, `op_kind: u8` (`PUT=1 | DEL=2 | COMMIT=3`), `flags: u8`, `key_len: u16`, `tx_seq: u64`, `val_len: u32`, `crc32c: u32`. Streaming `CRC32C` covers header bytes `[0..20)` + key payload + value payload.
- **`PageHeader` (32 bytes, magic `0x47504734` `"GPG4"`) + `PageSlot` (8 bytes) in 4 KiB (`4096 B`) pages:** Slot directory grows upward from byte `32`; payloads grow downward from byte `4096`. `CRC32C` covers `[0..28)` + `[32..4096)`. Keys are stored in strict ascending `LawfulOrd` byte order for `O(log n)` `page_binary_search`.
- **`SuperBlock` (48 bytes, magic `0x47534231` `"GSB1"`):** Dual-slot ping-pong (`super_a` for odd epochs, `super_b` for even epochs) with `CRC32C` over `[0..44)`. Tearing the inactive slot during a checkpoint always falls back cleanly to the previous valid epoch + WAL tail replay.

## Verification & Benchmarks

```bash
# 1. Type-, ownership-, effect-, and contract-check
./bin/godel check demos/kv_wal/main.gl

# 2. Prove all formal framing, page-layout, bsearch, and ACID specs in gkernel
./bin/godel prove demos/kv_wal/spec.gl

# 3. Run unit and fault-injection test blocks
./bin/godel test demos/kv_wal/*.gl

# 4. Build static native AArch64 ELF64 binary with certified stack bound and run
./bin/godel build demos/kv_wal/main.gl --max-stack 131072 --print-stack -o ./kv_wal
./kv_wal selftest
./kv_wal bench

# 5. Verify canonical formatting
./bin/godel fmt --check demos/kv_wal/*.gl
```

### Measured Results (AArch64 Linux, static native binary)

- **`godel prove demos/kv_wal/spec.gl`:** `66/66` obligations 100% `gkernel`-checked (`0` open, `0` refuted).
- **`godel test demos/kv_wal/*.gl`:** `8/8` tests passed (`0` failed).
- **Certified exact worst-case call stack (`--max-stack 131072 --print-stack`):** `17,888 B` (`18,000 B` including trap handler across 151 functions; limit `131,072 B`).
- **Exhaustive power-cut & corruption `selftest` (62 ms):**
  - `640` prefix byte cuts + `639` torn trailing byte cuts + `232` post-checkpoint WAL tail cuts = **`1,511` crash scenarios, `0` violations**, `489` uncommitted batches cleanly rolled back.
  - 1-bit `CRC32C` audit: **`54/54` WAL bytes, `4096/4096` 4 KiB page bytes, `48/48` SuperBlock bytes caught (`100%`)**.
  - Linear `io_uring` `RingPool` DMA slot conservation & cancellation safety: `64/64` free, `0` leased, `0` in-flight.
- **Native `bench` (`16,384` ops, `1,024` atomic transactions, 64 B values):**
  - Batched WAL write (`CRC32C` + `io_uring` DMA + fsync + B+Tree insert): **~780k ops/s (`72.5 MB/s`)**
  - B+Tree point reads (`16,384/16,384` hits): **~2.34M ops/s**
  - 4 KiB slotted checkpoint compaction (`328` pages, `1.34 MB`): **`128.1 MB/s`**
  - Direct `io_uring` DMA 4 KiB page reads (`CRC32C` verify + binary search): **51.2k pages/s**
  - Full crash recovery (`328` checkpoint pages + post-checkpoint WAL tail, `16,400` keys): **`11 ms`**
