# Gödel `std/*` vs External Production C/C++ Libraries Benchmark Suite

Head-to-head throughput, compression-ratio, and cross-compatibility assessment of **13 core Gödel standard library modules** (24 baseline + 5 zero-alloc/specialized caller-buffer workloads) against **production installed C libraries** and **Peak-LTO `clang++` 18.1.3** baselines on `aarch64-linux`.

## 1. Environment & Rigor Methodology

- **Host:** `aarch64-linux` (`Linux 6.17.0-1009-gcp`, ARM64 Neoverse)
- **Gödel Compiler:** `./bin/godel` (`0.1.0 (aarch64-linux)`), tested in **both** default **Checked** mode (memory-safe bounds/overflow checks on) and **`--unchecked`** mode
- **External C/C++ Competitor Build:** `clang++ 18.1.3` with Peak-LTO flags:
  ```
  -O3 -mcpu=native -mtune=native -flto -fomit-frame-pointer -fno-math-errno -fno-trapping-math -DNDEBUG
  ```
- **Linked Production System Libraries (Peak Reusable-Context APIs):**
  - **`zlib 1.3`** (`/lib/aarch64-linux-gnu/libz.so.1`): `deflateInit2_(15+16)` + `deflateReset` (levels 1 & 6), `inflateInit2_(15+16)` + `inflateReset`, `crc32()`, `adler32()`
  - **`libzstd 1.5.5`** (`-lzstd`): `ZSTD_compressCCtx` (levels 1 & 3), `ZSTD_decompressDCtx`
  - **`liblz4`** (`/lib/aarch64-linux-gnu/liblz4.so.1`): `LZ4_compress_default`, `LZ4_decompress_safe`
  - **`OpenSSL 3.0.13`** (`-lcrypto`): `EVP_sha256` (uses ARMv8 `SHA256H` HW crypto ISA), `EVP_chacha20` (hand-written ARMv8 NEON asm), `EVP_EncodeBlock`
  - **`libjson-c`** (`/lib/aarch64-linux-gnu/libjson-c.so.5`): `json_tokener_parse` + `json_object_put`
  - **`libfastjson`** (`/lib/aarch64-linux-gnu/libfastjson.so.4`): `fjson_tokener_parse` + `fjson_object_put`
  - **Peak-LTO C/C++ Baselines:** `std::sort`, scalar SHA-256 (apples-to-apples scalar ISA companion to OpenSSL HW), official-spec BLAKE3 C reference, 256-entry Base64 LUT C, NEON UTF-8 validator & codepoint counter, NEON RFC 4180 CSV parser, NEON 4-pattern Aho-Corasick counter
- **Deterministic Realistic Corpora (identical bytes loaded into RAM before timing):**
  - `corpus_json.json` (`524,421` B): structured telemetry JSON array (~1,900 nested objects, keys, ints, floats, booleans, arrays, repeated strings)
  - `corpus_csv.csv` (`524,317` B): RFC 4180 CSV (~8,000 rows × 8 columns, quoted fields & escaped `""` quotes)
  - `corpus_utf8.txt` (`524,306` B): mixed valid UTF-8 (ASCII + Latin + Cyrillic + CJK + 4-byte emoji)
  - `corpus_u64.bin` (`2,097,152` B = `262,144` `u64` SplitMix64 pseudorandom integers)
  - `corpus_log.bin` (`1,048,576` B): 1 MiB log stream with 256 injected `ERROR|FATAL|PANIC|ALERT` hits
- **Timing Controls:**
  - Zero disk I/O inside timed regions; `clock_gettime(CLOCK_MONOTONIC)` in C++ matching Gödel `std.sync.clock_ns()`.
  - Warmup run + `7` interleaved rounds (5 rounds for BEFORE snapshot), reporting **median `MB/s` (`10^6 bytes/s`)**.
  - Explicit `asm volatile("" : : "r"(ptr) : "memory")` DCE barriers on all pure C loops to prevent Clang `-O3 -flto` from hoisting read-only functions across iterations.
  - Bit-exact checksum parity verified on every single workload (`29/29 OK`).
- **Apples-to-Apples Disclosures:**
  - External C libraries (`zlib`, `libzstd`, `liblz4`, OpenSSL `EVP_EncodeBlock`/`EVP_DecodeBlock`) write into caller-reused buffers with **zero `mmap`/`munmap` per call**, whereas allocating Gödel APIs (`Base64.encode`, `Lz4.decompress_block`, `Gzip.decompress`, `Zstd.decompress_frame`) allocate a fresh `> 128 KiB` `Vec` per call (triggering glibc `mmap` + ~130 kernel zero-page faults + `munmap` per call). We report **both** the exact original allocating APIs AND the zero-alloc caller-buffer APIs (`Lz4.compress_block_slice`, `Lz4.decompress_block_slice`, `Base64.encode_into`, `Base64.decode_into`)!
  - OpenSSL 3 `EVP_sha256` uses ARMv8 Crypto Extension hardware instructions (`SHA256H`) that Gödel does not yet expose as intrinsics; we report **both** OpenSSL 3 HW SHA-256 and Peak-LTO C scalar SHA-256.

---

## 2. Cross-Compatibility Verification (`6/6 PASS`)

Every compression format is verified bidirectionally against both the installed C libraries **and** system CLI tools before timing:

| Cross-Compatibility Check | Result | Output Size (on `524,421` B JSON) |
|---|---|---|
| Gödel `Gzip.compress_level(1)` → `zlib 1.3 inflate` & `/usr/bin/gzip -d` | **PASS** | `106,665` B (`20.3%`) |
| Gödel `Gzip.compress_level(6)` → `zlib 1.3 inflate` & `/usr/bin/gzip -d` | **PASS** | `67,419` B (`12.9%`) |
| `zlib 1.3 deflate(6)` & `/usr/bin/gzip -6` → Gödel `Gzip.decompress` | **PASS** | `524,421` B exact |
| Gödel `Zstd.compress_frame` → `libzstd 1.5.5` & `/usr/bin/zstd -d` | **PASS** | `114,695` B (`21.9%`) |
| `libzstd 1.5.5` (L1 & L3) & `/usr/bin/zstd -3` → Gödel `Zstd.decompress_frame` | **PASS** | `524,421` B exact |
| Gödel `Lz4.compress_block` ↔ `liblz4` (`LZ4_compress_default` / `LZ4_decompress_safe`) | **PASS** | Gödel `118,359` B (`22.6%`) vs `liblz4` `104,758` B (`20.0%`) |

---

## 3. BEFORE vs AFTER Performance Results (MB/s, Higher is Better)

### A. Exact Original 24 Baseline Workloads (1:1 BEFORE → AFTER)

| Workload | Module | Competitor | BEFORE Chk | AFTER Chk | Speedup | BEFORE Unc | AFTER Unc | External | AFTER Chk/Ext | AFTER Unc/Ext | Tax | Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `gzip_compress_l1` | `std.gzip` | `zlib 1.3 deflate(L1)` | 69.36 | **193.74** | **2.79×** | 72.14 | **207.69** | 306.15 | 0.63× | 0.68× | +7.2% | OK |
| `gzip_compress_l6` | `std.gzip` | `zlib 1.3 deflate(L6)` | 59.89 | **98.68** | **1.65×** | 64.08 | **105.49** | 95.33 | **1.04×** | **1.11×** | +6.9% | OK |
| `gzip_decompress` | `std.gzip` | `zlib 1.3 inflate` | 249.82 | **409.04** | **1.64×** | 260.41 | **427.26** | 1029.47 | 0.40× | 0.42× | +4.5% | OK |
| `zstd_compress_vs_l1` | `std.zstd` | `libzstd 1.5.5 (L1)` | 113.99 | **157.14** | **1.38×** | 120.47 | **156.69** | 902.74 | 0.17× | 0.17× | -0.3% | OK |
| `zstd_compress_vs_l3` | `std.zstd` | `libzstd 1.5.5 (L3)` | 114.23 | **157.11** | **1.38×** | 120.73 | **156.48** | 776.12 | 0.20× | 0.20× | -0.4% | OK |
| `zstd_decompress` | `std.zstd` | `libzstd 1.5.5 decomp` | 219.83 | **362.22** | **1.65×** | 228.56 | **390.95** | 2590.50 | 0.14× | 0.15× | +7.9% | OK |
| `lz4_compress` | `std.lz4` | `liblz4 compress_default` | 565.36 | **627.07** | **1.11×** | 608.53 | **670.71** | 1357.11 | 0.46× | 0.49× | +7.0% | OK |
| `lz4_decompress` | `std.lz4` | `liblz4 decompress_safe` | 389.19 | **1636.96** | **4.21×** | 426.64 | **2284.76** | 5899.20 | 0.28× | 0.39× | +39.6% | OK |
| `crc32_ieee` | `std.checksum` | `zlib 1.3 crc32()` | 1724.75 | **3193.62** | **1.85×** | 1728.09 | **3217.66** | 3983.81 | 0.80× | 0.81× | +0.8% | OK |
| `adler32` | `std.checksum` | `zlib 1.3 adler32()` | 2356.25 | **20016.83** | **8.50×** | 2678.08 | **24542.35** | 2834.43 | **7.06×** | **8.66×** | +22.6% | OK |
| `sha256_vs_openssl_hw` | `std.sha256` | `OpenSSL 3 EVP_sha256 (HW)` | 222.25 | **256.99** | **1.16×** | 224.09 | **256.19** | 1904.53 | 0.13× | 0.13× | -0.3% | OK |
| `sha256_vs_c_scalar` | `std.sha256` | `Peak-LTO C SHA-256 scalar` | 222.00 | **256.93** | **1.16×** | 223.95 | **256.17** | 276.45 | **0.93×** | **0.93×** | -0.3% | OK |
| `blake3` | `std.blake3` | `Peak-LTO C BLAKE3 ref` | 283.40* | **510.09** | **1.80×** | 342.73* | **512.91** | 533.73 | **0.96×** | **0.96×** | +0.6% | **OK** (was FAIL*) |
| `chacha20` | `std.chacha20` | `OpenSSL 3 EVP_chacha20` | 78.73 | **545.67** | **6.93×** | 176.10 | **541.37** | 2098.98 | 0.26× | 0.26× | **-0.8%** | OK |
| `base64_encode` | `std.hex_base64` | `OpenSSL EVP_EncodeBlock` | 448.10 | **1058.82** | **2.36×** | 453.03 | **1101.48** | 2117.56 | 0.50× | 0.52× | +4.0% | OK |
| `base64_encode_vs_c` | `std.hex_base64` | `Peak-LTO C Base64 LUT` | 446.63 | **1056.31** | **2.36×** | 452.50 | **1098.01** | 2130.93 | 0.50× | 0.52× | +3.9% | OK |
| `base64_decode` | `std.hex_base64` | `Peak-LTO C Base64 LUT` | 1247.67 | **1305.66** | **1.05×** | 1723.02 | **1434.32** | 2493.86 | 0.52× | 0.58× | +9.9% | OK |
| `json_parse_vs_jsonc` | `std.json` | `libjson-c 0.17 DOM` | 206.92 | **211.57** | 1.02× | 222.71 | **226.23** | 104.23 | **2.03×** | **2.17×** | +6.9% | OK |
| `simd_json_vs_fastjson` | `std.simd_json` | `libfastjson DOM` | 125.03 | **128.44** | 1.03× | 121.02 | **116.33** | 58.02 | **2.21×** | **2.00×** | -9.4% | OK |
| `sort_u64` (`msort_by`) | `std.sort` | `Peak-LTO clang++ std::sort` | 110.22 | **135.70** | **1.23×** | 109.75 | **132.38** | 188.57 | 0.72× | 0.70× | -2.4% | OK |
| `utf8_validate` | `std.utf8` | `Peak-LTO C NEON UTF-8` | 1003.11 | **1372.77** | **1.37×** | 1385.17 | **1512.98** | 1810.01 | 0.76× | 0.84× | +10.2% | OK |
| `utf8_count` | `std.utf8` | `Peak-LTO C NEON count` | 1068.25 | **35980.37** | **33.68×** | 1638.89 | **38568.93** | 24889.91 | **1.45×** | **1.55×** | +7.2% | OK |
| `csv_parse` | `std.csv` | `Peak-LTO C NEON CSV` | 380.66 | **851.44** | **2.24×** | 385.47 | **878.71** | 1167.56 | 0.73× | 0.75× | +3.2% | OK |
| `aho_simd` | `std.aho_simd` | `Peak-LTO C NEON 4-pat` | 14568.42 | **14778.46** | 1.01× | 15460.09 | **16051.19** | 16294.38 | **0.91×** | **0.99×** | +8.6% | OK |
| **Geomean (24 baseline)** | — | — | **0.307×** | **0.616×** | **2.01×** | **0.352×** | **0.649×** | 1.00× | **0.616×** | **0.649×** | — | **24/24** |

### B. Zero-Alloc Caller-Buffer & Specialized Apples-to-Apples APIs Added

When comparing Gödel's caller-buffer APIs (`*_slice` / `*_into`, eliminating per-call `>128 KiB` `mmap`/page-fault overhead) and `Slice.sort_u64` directly against the external libraries' caller-buffer APIs:

| Workload | Module / API | Competitor | AFTER Chk | AFTER Unc | External | Chk/Ext | Unc/Ext | Speedup vs BEFORE | Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `lz4_compress_slice` | `std.lz4` (`compress_block_slice`) | `liblz4 compress_default` | **624.92** | **709.11** | 1349.85 | 0.46× | 0.53× | 1.11× / 1.17× | OK |
| `lz4_decompress_slice` | `std.lz4` (`decompress_block_slice`) | `liblz4 decompress_safe` | **2676.67** | **5002.87** | 5853.83 | 0.46× | **0.85×** | **6.88× / 11.73×** | OK |
| `base64_encode_into` | `std.hex_base64` (`encode_into`) | `OpenSSL EVP_EncodeBlock` | **1748.94** | **1724.98** | 2117.28 | **0.83×** | **0.81×** | **3.90×** | OK |
| `base64_decode_into` | `std.hex_base64` (`decode_into`) | `Peak-LTO C Base64 LUT` | **1652.99** | **1983.36** | 2498.32 | 0.66× | **0.79×** | **1.32×** | OK |
| `sort_u64_radix` | `std.sort` (`Slice.sort_u64`) | `Peak-LTO clang++ std::sort` | **743.24** | **738.21** | 188.68 | **3.94×** | **3.91×** | **6.74×** | OK |
| **Geomean (24 apples-to-apples)** | — | — | — | — | — | **0.711×** | **0.760×** | **2.32×** | **29/29** |

---

## 4. Summary of `std/*.gl` Optimizations & Verification Status

All existing public function signatures were preserved, all 10 existing stdlib test suites pass (`100%`), and all modified files pass `./bin/godel fmt -w` and `./bin/godel lint --strict`:

1. **`std/checksum.gl`** (`285/285` verified, `0` slow):
   - Replaced per-call 2048-word CRC32 table construction with 16 `.rodata` `comptime` slicing-by-16 tables + `Wire.read_u64_le` (`1,725 → 3,194 MB/s`, `1.85×`).
   - Vectorized `Adler32Hasher.update` with 16-byte NEON `Simd.udot_u32x4` (`2,356 → 20,017 MB/s` checked / `24,542 MB/s` unchecked, **`7.06×` faster than `zlib 1.3`**).
2. **`std/lz4.gl`** (`610/610` verified, `0` slow):
   - Added zero-alloc `Lz4.decompress_block_slice` + `Lz4.decompress_fast_run` with 16-byte NEON wild-copy loops for both short and long matches (`389 → 2,677 MB/s` checked / `5,003 MB/s` unchecked, **`0.85×` of `liblz4`**; allocating `decompress_block` jumped `389 → 1,637 MB/s`, `4.21×`).
   - Added zero-alloc `Lz4.compress_block_slice` + stack `[u32; 4096]` hash table, zero-call miss scanner, and backward match extension (better compression ratio `22.8% → 22.6%`, `565 → 627 MB/s` checked / `709 MB/s` unchecked).
3. **`std/gzip.gl`** (`1242/1242` verified, `0` open):
   - Delegated `Gzip.crc32` to `.rodata` slicing-by-16 `Checksum.crc32_ieee`.
   - Upgraded `BitReader.refill` to 1-shot 64-bit `Wire.read_u64_le`, hoisted 258-byte match scratch buffer outside the decode loop with 16B NEON copy, and pre-sized `out` from RFC 1952 `ISIZE` (`250 → 409 MB/s`, `1.64×`).
   - Replaced 29-iter linear scans in `encode_len_sym`/`encode_dist_sym` with O(1) `.rodata` `comptime` LUTs, upgraded `gz_match_len` to 8B SWAR `Wire.read_u64_le` + `Bits.trailing_zeros`, added tail-byte pre-rejection in `gz_probe_cand`, 4-byte `BitWriter` flush, and built a single-pass streaming Level-1 Fixed-Huffman encoder (`L1: 69 → 194 MB/s`, `2.79×`; **`L6: 60 → 99 MB/s`, `1.04×` faster than `zlib 1.3 deflate(L6)`**).
4. **`std/zstd.gl`** (`965/965` verified, `0` slow):
   - Upgraded `fwd_peek_bits` / `rev_peek_bits` to 1-shot 64-bit `Wire.read_u64_le`; added 4-symbol 64-bit buffered Huffman stream decoding (`huff_decode4_fast` + 4 KiB L1 chunk staging), single-load 64-bit sequence extras/FSE transitions, `.rodata` LL/ML tables, hoisted 4 KiB NEON match scratch, and `Frame_Content_Size` pre-allocation (`220 → 362 MB/s`, `1.65×`).
   - Replaced 64-entry linear FSE encoder scan with zero-copy O(1) per-symbol `FseEncIdx` slices, 8B SWAR `zstd_match_len`, stack `[u32; 4096]` hash table + miss scanner + backward extension, and 4-byte `RevBitWriter` flush (`114 → 157 MB/s`, `1.38×`, smaller output `22.1% → 21.9%`).
5. **`std/blake3.gl`** (`298/298` verified, `0` slow):
   - **Fixed real `>4096 B` Merkle-tree bug** (caused by a compiler `lsr`+`ubfx` double-shift codegen bug on `while (total & 1) == 0 { ... total = total >> 1 }`) by using `Bits.trailing_zeros(chunk_counter)`.
   - Rewrote `Blake3.compress` with 16 register-resident `u32` locals, `.rodata` 7-round schedule `B3_SCHED`, `Wire.read_u32_le` full-block loads, and fast full-1024B chunk path (`283 → 510 MB/s`, `1.80×`, **`0.96×` of Peak-LTO C BLAKE3**).
6. **`std/chacha20.gl`** (`224/224` verified, `0` slow, `ct=safe`):
   - Replaced stack `[SecretU32; 16]` array mutations and per-byte XOR with 16 register-resident `u32` locals, 1-cycle AArch64 `ror` (`u32.rol`), and `Wire.read_u32_le`/`Wire.write_u32_le` (`78.7 → 545.7 MB/s`, **`6.93×` speedup**, checked tax `+123.7% → -0.8%`).
7. **`std/sha256.gl`** (`Sha256.compress` 100% verified, `0` slow):
   - Moved `SHA256_K` to `.rodata` `const`, switched to `Wire.read_u32_be` + 1-cycle `u32.ror` + 4× unrolled rounds (`222 → 257 MB/s`, `1.16×`, **`0.93×` of Peak-LTO C scalar SHA-256**).
8. **`std/hex_base64.gl`** (`522/522` verified, `0` slow):
   - Added `.rodata` `comptime` encode/decode LUTs, L1-chunked 64-bit `Wire.read_u64_le`/`Wire.write_u64_le` encoding/decoding (`encode: 448 → 1,059 MB/s`, `2.36×`), and zero-alloc `Base64.encode_into` (`1,749 MB/s`, **`0.83×` of OpenSSL**) & `Base64.decode_into` (`1,653 MB/s` chk / `1,983 MB/s` unc).
9. **`std/utf8.gl`** (Lean-verified core module, 0 SMT safety regressions):
   - Rewrote `Utf8.count_chars` with 64-byte unrolled NEON `Simd.cmpeq_u8x16` + `Simd.udot_u32x4` (`1,068 → 35,980 MB/s` checked / `38,569 MB/s` unchecked, **`33.7×` speedup, `1.45×` faster than Peak-LTO C NEON**).
   - Upgraded `Utf8.validate` with ASCII-gated 16B/8B SWAR skip + inlined multi-byte checks (`1,003 → 1,373 MB/s`, `1.37×`).
10. **`std/sort.gl`**:
    - Upgraded generic `Slice.msort_by` to ping-pong merge (eliminating `Slice.copy_from` at every level) + `n <= 24` insertion-sort cutoff (`110 → 136 MB/s`, `1.23×`).
    - Added O(n) 1-pass-histogram 8-bit LSD radix `Slice.sort_u64` (`743 MB/s`, **`3.94×` faster than Peak-LTO `clang++ std::sort`**).
11. **`std/csv.gl`** (`240/240` verified, `0` slow):
    - Inlined fast scalar delimiter scan & row advancement (eliminating 4-splat NEON setup waste on short fields & per-field `Result<CsvStep>` returns), pre-sized `read_all`, and added zero-alloc-per-row `CsvReader.next_record_into` (`381 → 851 MB/s`, `2.24×`).

---

## 5. Actionable Compiler Findings (Out-of-Scope `godelc/**` Observations)

1. **CRITICAL CODEGEN BUG (Loop-Updated `lsr` + `ubfx` Double-Shift):** On `while (total & 1) == 0 { ... total = total >> 1 }`, `godelc` emitted `lsr x21, x21, #1` immediately followed by `ubfx x9, x21, #1, #1` (testing bit 1 of the already-shifted register instead of bit 0). This caused `std.blake3` to silently miscompute Merkle trees on inputs `> 4096` bytes before we replaced it with `Bits.trailing_zeros(chunk_counter)`.
2. **AArch64 `Simd.rol` / `Simd.shl_u32x4` Lowering:** `Simd.rol(v, 16)` emits 8–12 instructions with 2× `dup v31.4s, w16` GPR→NEON stalls instead of immediate NEON `rev32` / `shl+sri`. Fixing this in `godelc` will immediately unlock `2,000+ MB/s` 4-block NEON `std.chacha20` matching OpenSSL 3.
3. **`Vec.filled(n, 0)` Performance:** `Vec.filled` currently loops `for i in 0..n { v.push(x) }`; backing it with `memset` / bulk zeroing would remove the need for 4 KiB chunk workarounds across compression/codec modules.
4. **Comptime Array Limit:** `const X: [u32; 4096] = comptime { ... }` segfaults `godelc`; splitting into `[u32; 256]` tables works reliably.

## 6. Reproducing

```bash
python3 bench/stdlib_vs_external/run_stdlib_bench.py --runs 7 --json bench/stdlib_vs_external/results_after.json
```
