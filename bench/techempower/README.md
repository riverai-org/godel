# TechEmpower Framework Benchmarks (`TFB-7`) — Pure-Godel vs `clang -O3 -mcpu=native`

All **7 canonical TechEmpower Web Framework Benchmarks (`TFB`)** implemented as standalone, formally verified Pure-Godel CPU benchmarks (`bench/techempower/tfb01_*.gl` .. `tfb07_*.gl`), paired 1-for-1 with bit-exact C11 reference implementations (`bench/techempower/c_ref/tfb01_*.c` .. `tfb07_*.c`) executing identical HTTP/1.1 request parsing, routing, DB/cache/template logic, and RFC 9110/9112 wire serialization.

- **Compiler:** `godel 0.1.0 (pure self-hosted AArch64 native compiler, zero-Rust/zero-C)` @ `636cac7cc`
- **CPU Host:** `Neoverse-V2` (`aarch64`, `72` cores) vs `Ubuntu clang version 18.1.3 (1ubuntu1) -O3 -mcpu=native -lm`
- **Runner:** [`run_tfb.py`](run_tfb.py)
- **Machine-Readable Results:** [`results_tfb.json`](results_tfb.json)

---

## 1. Suite Scorecard (`7 / 7` Verified & Bit-Exact)

| Metric | Result |
|---|---|
| Benchmarks | **7 / 7** canonical TechEmpower tests (`Plaintext`, `JSON`, `Single Query`, `Multiple Queries`, `Fortunes`, `Updates`, `Cached Queries`) |
| Hygiene Gate (`! Div` / `fmt --check` / `lint --strict`) | **`0` `! Div`** · **`7 / 7` canonical** · **`0` warnings** |
| Formal Verification (`--no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`) | **`7 / 7` `100% PROVED+GKERNEL`** (`1,646 / 1,646` VCs, `0` open, `0` refuted, `0` slow) |
| Batch Proof Wall-Clock (single 7-file command, `--no-cache`) | **`0.443 s`** (`4,661 ms` cumulative per-file sum) |
| Cold Build (`godel build --no-cache`, 7 binaries) | **`1.228 s`** seq (`175.5 ms`/bin) · **`0.218 s`** parallel (`7w`, `5.64x`) vs **`0.206 s`** `clang -O3` (`7w`) |
| Warm Build (`godel build`, cached, 7 binaries) | **`0.023 s`** seq (`3.24 ms`/bin, **`54.1x`** cache speedup) · **`0.005 s`** parallel (`7w`) |
| Correctness / Parity Gate | **`7 / 7` bit-exact `checksum=<u64>`** across Godel Checked, Godel `--unchecked`, and `clang -O3 -mcpu=native` |
| **Geomean Performance vs `clang -O3 -mcpu=native`** | Checked: **`0.4161x`** · Unchecked: **`0.4937x`** · Checked Tax: **`+18.65%`** |

*(Ratio convention: `clang_time / godel_time`, so `1.00x` is parity with `clang -O3 -mcpu=native` and `> 1.00x` means Godel is faster. Median of 5 runs per binary.)*

---

## 2. Per-Benchmark Performance & Verification Results

### Runtime, Throughput (`req/s`), and Ratios (Median of 5 Runs)

| # | Benchmark | TFB Test | Requests | Chk (ms) | Unc (ms) | Clang (ms) | Chk/C | Unc/C | Tax | Chk req/s | Unc req/s | Clang req/s |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `tfb01_plaintext` | Test 6: Plaintext | 800,000 | 127.90 | 103.19 | 65.11 | **0.51x** | **0.63x** | +23.9% | 6,255,133 | 7,752,803 | 12,287,732 |
| 2 | `tfb02_json` | Test 1: JSON | 400,000 | 100.99 | 89.25 | 44.34 | **0.44x** | **0.50x** | +13.2% | 3,960,824 | 4,481,744 | 9,021,866 |
| 3 | `tfb03_db_single` | Test 2: Single Query | 300,000 | 59.64 | 50.87 | 27.70 | **0.46x** | **0.54x** | +17.2% | 5,030,537 | 5,896,906 | 10,831,444 |
| 4 | `tfb04_queries_20` | Test 3: Multiple Queries | 40,000 | 40.35 | 36.49 | 15.75 | **0.39x** | **0.43x** | +10.6% | 991,426 | 1,096,326 | 2,539,653 |
| 5 | `tfb05_fortunes` | Test 4: Fortunes | 60,000 | 197.95 | 164.31 | 56.74 | **0.29x** | **0.35x** | +20.5% | 303,112 | 365,169 | 1,057,492 |
| 6 | `tfb06_updates_20` | Test 5: Updates | 30,000 | 46.50 | 38.03 | 21.86 | **0.47x** | **0.57x** | +22.3% | 645,110 | 788,844 | 1,372,486 |
| 7 | `tfb07_cached_worlds` | Test 7: Cached Queries | 15,000 | 94.28 | 76.29 | 37.31 | **0.40x** | **0.49x** | +23.6% | 159,100 | 196,614 | 401,995 |
| — | **GEOMEAN** | **All 7 TFB Tests** | — | — | — | — | **0.4161x** | **0.4937x** | **+18.65%** | — | — | — |

### Verification, Build Times, and Bit-Exact Checksums

| Benchmark | VCs (`gkernel`) | Prove (ms) | Cold Build (s) | Warm Build (s) | Clang Build (s) | Bit-Exact `checksum=<u64>` |
|---|---:|---:|---:|---:|---:|---|
| `tfb01_plaintext` | 139 / 139 | 394 | 0.160 | 0.0033 | 0.120 | `1931495804456820525` |
| `tfb02_json` | 210 / 210 | 647 | 0.164 | 0.0032 | 0.150 | `8801801487435013771` |
| `tfb03_db_single` | 177 / 177 | 393 | 0.169 | 0.0032 | 0.156 | `5652989887745974086` |
| `tfb04_queries_20` | 228 / 228 | 549 | 0.171 | 0.0032 | 0.185 | `17787881023943727427` |
| `tfb05_fortunes` | 259 / 259 | 730 | 0.176 | 0.0033 | 0.153 | `8367750931568500389` |
| `tfb06_updates_20` | 301 / 301 | 1148 | 0.198 | 0.0032 | 0.184 | `14396860462399082766` |
| `tfb07_cached_worlds` | 332 / 332 | 800 | 0.192 | 0.0033 | 0.204 | `5163844354824014037` |
| **Total** | **1,646 / 1,646** | **0.443 s wall** | **1.228 s seq / 0.218 s par** | **0.023 s seq / 0.005 s par** | **0.206 s par** | **7 / 7 Exact Match** |

---

## 3. Canonical Workload Descriptions

1. **`tfb01_plaintext`** *(TechEmpower Test 6: Plaintext Pipelined)* — Parses `50,000` 16-deep pipelined raw HTTP/1.1 wire buffers (`800,000` `GET /plaintext HTTP/1.1` requests), validates method, path, HTTP/1.1 version, and required `Host:` header per RFC 9112, updates per-batch RFC 9110 `Date:` timestamps, and serializes full `text/plain` `Hello, World!` wire responses into a 4 KiB output buffer.
2. **`tfb02_json`** *(TechEmpower Test 1: JSON Serialization)* — Parses `400,000` `GET /json` HTTP/1.1 requests, dynamically escapes and serializes RFC 8259 JSON payloads (`{"message":...,"req":<counter>,"status":...}`, preventing static-literal folding), computes dynamic `Content-Length`, and frames full `application/json` HTTP/1.1 responses.
3. **`tfb03_db_single`** *(TechEmpower Test 2: Single-Query)* — Pre-populates the canonical 10,000-row `World { id: i32, randomNumber: i32 }` table backed by a 16,384-slot power-of-2 open-addressed primary-key hash index. Processes `300,000` `GET /db` requests: generates PRNG `id` in `1..=10000`, probes the hash index, serializes `{"id":<id>,"randomNumber":<num>}`, and frames HTTP/1.1 responses.
4. **`tfb04_queries_20`** *(TechEmpower Test 3: Multiple Queries)* — Parses `40,000` `GET /queries?queries=<N>` requests enforcing the full TFB spec clamping rules (`< 1 -> 1`, `> 500 -> 500`, negative/non-numeric/missing -> `1`, predominantly `queries=20` totaling `~780,000` hash-index row lookups), and serializes `[{"id":...,"randomNumber":...},...]` JSON arrays + HTTP/1.1 headers.
5. **`tfb05_fortunes`** *(TechEmpower Test 4: Fortunes)* — Loads the official 12-row UTF-8 `Fortune` table (including `<script>alert("This should not be displayed in a browser alert box.");</script>`, `フレームワークのベンチマーク`, single/double quotes, and `&`). On each of `60,000` `GET /fortunes` requests: appends `{ id: 0, message: "Additional fortune added at request time." }`, insertion-sorts all 13 rows lexicographically by UTF-8 `message`, HTML-escapes `& < > " '` into the canonical HTML table template, and frames `text/html; charset=utf-8` responses.
6. **`tfb06_updates_20`** *(TechEmpower Test 5: Database Updates)* — Processes `30,000` `GET /updates?queries=20` requests (`~580,000` row mutations): reads `N` random `World` rows via hash index, generates `N` distinct new `randomNumber` values in `1..=10000`, sorts the batch ascending by `id` (deadlock-free lock/commit order), appends mutations to a 4,096-entry power-of-2 ring-buffer WAL, commits write-backs to `World`, and serializes updated JSON arrays.
7. **`tfb07_cached_worlds`** *(TechEmpower Test 7: Cached Queries)* — Fronts a 10,000-row `CachedWorld` backing store with a bounded `8,192`-capacity O(1) LRU cache (doubly-linked list + 16,384-slot open-addressed hash table with tombstone-free backward-shift deletion on eviction). Processes `15,000` `GET /cached-worlds?count=100` requests (`~1,470,000` lookups with ~81.9% hit rate and ~18.1% miss eviction + backing reload) and serializes 100-element JSON arrays.

---

## 4. AArch64 Hotspot Notes (`./bin/godel asm` Audit)

Disassembling the hot paths on Neoverse-V2 explains both the `0.49x` unchecked gap vs `clang -O3` and the `+18.65%` checked tax, yielding five concrete targets for upcoming AArch64 backend passes:

1. **Short-literal `copy_slice_bounded` vector-prologue overhead (all 7 benchmarks, esp. `tfb01`, `tfb04`, `tfb06`, `tfb07`):**
   - Godel's auto-vectorizer lowers `copy_slice_bounded` to 16-byte NEON loads/stores (`ldr q16` / `str q16`), which is good for long headers, but emits **two** duplicate vector loops (`84` insts, `336 B`) plus redundant `cmp x1, x1; b.hi` self-checks and is not inlined at call sites.
   - For short JSON/HTML tokens (`{"id":`, `,`, `}`, `</td><td>`, `\r\n\r\n`, `1`–`15` bytes), every call pays the function-call + 12-instruction vector guard overhead before falling back to the scalar tail. `clang -O3` inlines `copy_slice` and lowers fixed-length literals to 1–2 unaligned `str x`/`str w` instructions.
2. **Out-of-line `write_html_byte` & per-byte bounds/overflow checks (`tfb05_fortunes`: `0.29x` checked / `0.35x` unchecked):**
   - `tfb05_fortunes` is the largest gap in the suite. `write_html_byte` compiles to `355` instructions (`1,420 B`) because checked codegen still emits per-byte `adds` overflow + `cmp x8, x2; b.hs` bounds traps for every byte of `&amp;`/`&lt;`/`&gt;`/`&quot;`/`&#x27;` despite `requires out + 6 <= dst.len`.
   - Furthermore, `write_html_byte` is called out-of-line (`bl`) on every byte of all 13 fortune strings across `60,000` requests (~50M calls). Inlining `write_html_byte` + `requires`-driven bounds elision + multi-byte constant stores (`str w`/`str x`) would close most of the `tfb05` gap.
3. **Dead stack-array zero-init & copy in `write_u32_dec_bounded` (`tfb02`, `tfb03`, `tfb04`, `tfb06`, `tfb07`):**
   - In `write_u32_dec_bounded` (`98` insts, `frame=32 B`), `var tmp: [u8; 10] = [0; 10]` emits a 10-iteration `strb wzr` zeroing loop followed by a stack-to-stack copy (`ldr x8; ldrh w9; str x8; strh w9`) on every formatted integer — even though `tmp[0..n]` is completely overwritten before being read!
   - Division by `10` is cleanly strength-reduced to magic-multiply `0xcccccccd` (`umull`), but 3 redundant trap checks (`subs` borrow + two `cmp ..., #255`) remain per digit. Eliminating dead local-array init/copy and redundant `u8` range checks will directly boost `tfb02`–`tfb07` (which format millions of integers).
4. **Hoisted hash-probe loop vs non-inlined LRU list helpers (`tfb07_cached_worlds`: `0.40x` checked / `0.49x` unchecked):**
   - Positive highlight: `lru_ht_find` completely hoists `16384 <= ht_key.len` and `16384 <= ht_node.len` out of the linear-probing loop, yielding a clean 8-instruction inner probe loop (`add`, `and #0x3fff`, `ldr w15, [x1, x12, lsl #2]`, `cmp`, `cbz`).
   - Remaining overhead comes from out-of-line calls (`lru_ht_find`, `lru_unlink`, `lru_push_front_new`, `lru_move_to_front`) inside `lru_get_or_load` across `1.47M` lookups, plus `+23.6%` checked tax in list pointer updates and `append_world_elem`.
5. **Scalar HTTP header scanning & leaf-helper inlining (`tfb01`, `tfb02`, `tfb03`):**
   - `parse_http_headers` invokes `find_lf`, `trim_cr`, `after_lf`, `find_byte`, and `starts_with_ci` per header line across `300K`–`800K` requests. Inlining small leaf scanners and lowering `eq_bytes` on short constant paths (`/db`, `/json`, `GET`, `HTTP/1.1`) to word loads/compares (`ldr w`/`ldr x`) matches `clang -O3`'s fast path.

---

## 5. Reproduction

```bash
# 1. Hygiene & single-command batch formal verification (7/7 PROVED+GKERNEL, 0 slow)
./bin/godel fmt --check bench/techempower/*.gl
./bin/godel lint --strict bench/techempower/*.gl
./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 bench/techempower/*.gl

# 2. Full verification, cold/warm build timing, and 5-run benchmark suite vs clang -O3
python3 bench/techempower/run_tfb.py --runs 5 --json bench/techempower/results_tfb.json
```
