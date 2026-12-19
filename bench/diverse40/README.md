# Diverse-40 CPU Benchmark Suite (`bench/diverse40/`)

> **Mandate (`89802836` + `d642328a`):**
> *"This might also be a good opportunity to add more CPU benchmarks. We want to add diverse examples, some using highly idiomatic Godel which is super optimized by the user, some which are naive and don't use any tricks."*
> *"Please be maximally rigorous in how you assess versus the competitors. Let's apply the best possible flags and compare apples to apples."*

**Host:** ARM Neoverse-V2 (`aarch64-linux`, 72 cores, Linux 7.0.0)
**Compilers:**
- **Gödel:** `./bin/godel` (`godel 0.1.0 (aarch64-linux)`, Checked & `--unchecked`, `--no-cache`)
- **Clang (Peak-LTO + `restrict` + `-Werror`):** `Ubuntu clang version 18.1.3 (1ubuntu1)` with:
  ```text
  -O3 -mcpu=native -mtune=native -flto -fomit-frame-pointer -fno-math-errno -fno-trapping-math -DNDEBUG -Wall -Wextra -Werror -lm
  ```

---

## 1. Executive Summary (Unvarnished Results)

Every single benchmark in Diverse-40 (`40/40`) passes **all mandatory rigor & formal-verification gates**:
- **Hygiene:** `0` `! Div` effects, `0` `axiom` declarations, `godel fmt --check` (`0` diffs), `godel lint --strict` (`0` warnings), and `40/40` C references compile cleanly with `0` warnings under `-Wall -Wextra -Werror`.
- **Formal Verification:** `40/40` **`100% PROVED+GKERNEL`** (`2,706` VCs proved in **`1.61 s`** wall time via `./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`, `0` open, `0` refuted, `0` slow VCs).
- **Parity:** **`40/40` bit-exact `checksum=<u64>` equality** across Checked Gödel, `--unchecked` Gödel, and Peak-LTO Clang across all 5 interleaved runs (`run_diverse40.py --runs 5`).

*(Ratio convention: `Clang_ns / Godel_ns`, so **`> 1.00×` means Gödel is faster** and **`< 1.00×` means Peak-LTO Clang is faster**.)*

| Partition | N | Checked vs Peak-LTO Clang | Checked Median | Unchecked vs Peak-LTO Clang | Checked Tax | Checked Wins (`>=1.00×`) | Checked `>=0.90×` | Unchecked Wins (`>=1.00×`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Part A: Naive-20** (`d01`–`d20`) | 20 | **`0.7614×`** | `0.7995×` | **`0.7807×`** | `+2.53%` | 5 / 20 | 7 / 20 | 5 / 20 |
| **Part B: Idiomatic-20** (`d21`–`d40`) | 20 | **`0.8047×`** | `0.8463×` | **`0.8504×`** | `+5.68%` | 4 / 20 | 7 / 20 | 6 / 20 |
| **Combined-40** (`d01`–`d40`) | **40** | **`0.7827×`** | `0.8448×` | **`0.8148×`** | `+4.09%` | **9 / 40** | **14 / 40** | **11 / 40** |

**Build throughput (`16` workers, cold `--no-cache`):** Checked Gödel `1.63 s`, `--unchecked` Gödel `1.29 s`, Peak-LTO Clang `0.35 s`.

---

## 2. Part A — Naive-20 (`naive/d01..d20_*.gl` vs `c_ref/d01..d20_*.c`)

Deliberately naive, untuned textbook implementations — **ZERO manual SIMD, ZERO manual unrolling, ZERO SWAR tricks** — paired 1:1 against equally clean textbook C compiled with Peak-LTO + `restrict`.

| # | Benchmark | Category | Scale | VCs | Checked (ms) | Unchecked (ms) | Peak Clang (ms) | Checked / C | Unchecked / C | Tax | Checksum |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | `d01_seidel_2d_naive` | PolyBench | `N=256, T=80` | 23 | 35.77 | 35.48 | 25.41 | `0.71×` | `0.72×` | `+0.8%` | `12955006865757608553` |
| 02 | `d02_floyd_warshall_naive` | PolyBench | `N=256 × 3` | 35 | 31.39 | 20.89 | 27.27 | `0.87×` | **`1.31×`** | `+50.3%` | `3804188742278225332` |
| 03 | `d03_lu_decomp_naive` | PolyBench | `N=256 × 6` | 43 | 27.06 | 24.20 | 22.87 | `0.85×` | `0.94×` | `+11.8%` | `10208311655630652517` |
| 04 | `d04_gramschmidt_naive` | PolyBench | `256×192 × 2` | 57 | 25.10 | 25.17 | 25.49 | **`1.02×`** | **`1.01×`** | `-0.3%` | `11926324458144853442` |
| 05 | `d05_adi_stencil_naive` | PolyBench | `N=256, T=25` | 65 | 38.35 | 38.19 | 25.18 | `0.66×` | `0.66×` | `+0.4%` | `12167994895262701117` |
| 06 | `d06_pagerank_csr_naive` | Graph | `N=100k, 12 iters` | 16 | 16.57 | 21.66 | 15.55 | `0.94×` | `0.72×` | `-23.5%` | `6182133522767454689` |
| 07 | `d07_dijkstra_heap_naive` | Graph | `N=32k, 6 srcs` | 150 | 23.31 | 22.37 | 25.55 | **`1.10×`** | **`1.14×`** | `+4.2%` | `9857454281404872486` |
| 08 | `d08_bfs_frontier_naive` | Graph | `N=65k, 16 srcs` | 62 | 32.25 | 47.53 | 33.99 | **`1.05×`** | `0.72×` | `-32.1%` | `15795743600465467995` |
| 09 | `d09_coremark_statemachine_list` | CoreMark | `1,200 iters` | 82 | 22.73 | 23.25 | 20.35 | `0.90×` | `0.88×` | `-2.2%` | `6836572188997969797` |
| 10 | `d10_dpll_sat_naive` | SAT | `24 × 3-SAT (40v)` | 221 | 20.39 | 19.75 | 13.46 | `0.66×` | `0.68×` | `+3.2%` | `5091104582042604966` |
| 11 | `d11_bytecode_vm_naive` | VM | `24 ops, 3 progs` | 98 | 19.60 | 18.23 | 12.64 | `0.64×` | `0.69×` | `+7.5%` | `17798744024717479883` |
| 12 | `d12_recursive_ast_eval_naive` | AST | `50k evals` | 15 | 21.42 | 21.58 | 15.02 | `0.70×` | `0.70×` | `-0.8%` | `3697575866672175541` |
| 13 | `d13_biquad_iir_cascade_naive` | DSP | `1M × 4 stages` | 8 | 15.66 | 15.65 | 17.28 | **`1.10×`** | **`1.10×`** | `+0.0%` | `17633911559635439000` |
| 14 | `d14_dct8x8_jpeg_naive` | Media | `8,192 blocks` | 37 | 17.70 | 17.87 | 8.71 | `0.49×` | `0.49×` | `-1.0%` | `18371465769506493989` |
| 15 | `d15_huffman_bitstream_naive` | Codec | `1.2M syms` | 99 | 21.65 | 19.94 | 16.32 | `0.75×` | `0.82×` | `+8.6%` | `13442700983271173810` |
| 16 | `d16_bvh_raytrace_naive` | Raytrace | `256 tri, 65k rays` | 55 | 20.98 | 20.59 | 12.59 | `0.60×` | `0.61×` | `+1.9%` | `6176604334988889264` |
| 17 | `d17_smith_waterman_dp_naive` | Bio DP | `1024×1024 × 8` | 35 | 34.47 | 34.25 | 11.63 | `0.34×` | `0.34×` | `+0.7%` | `8489763982793037990` |
| 18 | `d18_grid_astar_naive` | Search | `128×128, 640 q` | 132 | 21.33 | 15.12 | 11.57 | `0.54×` | `0.77×` | `+41.0%` | `12724148256231948197` |
| 19 | `d19_interval_merge_sort_naive` | Sort/AoC | `100k × 2` | 72 | 12.79 | 12.37 | 12.88 | **`1.01×`** | **`1.04×`** | `+3.4%` | `495317793064663149` |
| 20 | `d20_nqueens_backtrack_naive` | Search | `N=13 (73,712)` | 30 | 176.28 | 169.98 | 165.63 | `0.94×` | `0.97×` | `+3.7%` | `73712` |
| — | **Naive-20 Geomean** | — | — | **1,335** | — | — | — | **`0.7614×`** | **`0.7807×`** | **`+2.53%`** | **20/20 Exact** |

---

## 3. Part B — Idiomatic-20 (`idiomatic/d21..d40_*.gl` vs `c_ref/d21..d40_*.c`)

Idiomatic, user-optimized Gödel (`std.seq` `.zip`/`.filter`/`.map`/`.fold2`/`.sum()`, `Zone<G>`/`ZRef`, Perceus `Vec.into_filter_map`, power-of-two `requires` contracts, and SoA layout) paired 1:1 against **equally structured idiomatic C using the exact same algorithm and data layout**.

| # | Benchmark | Idiom / Domain | Scale | VCs | Checked (ms) | Unchecked (ms) | Peak Clang (ms) | Checked / C | Unchecked / C | Tax | Checksum |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | `d21_clickbench_filter_agg_seq` | `std.seq` `.filter().fold2()` + `.sum()` | `2M × 4` | 2 | 17.42 | 15.26 | 11.52 | `0.66×` | `0.75×` | `+14.2%` | `8664062557294887299` |
| 22 | `d22_clickbench_group_by_seq` | Pow2 `requires` + `std.seq` `.fold2()` | `1M × 5` | 45 | 14.67 | 14.20 | 12.89 | `0.88×` | `0.91×` | `+3.3%` | `7635594417583342415` |
| 23 | `d23_zone_arena_ast_eval` | `Zone<AstTag>` + `ZRef<AstTag, Expr>` | `50k evals` | 24 | 25.70 | 25.70 | 21.70 | `0.84×` | `0.84×` | `-0.0%` | `3697575866672175541` |
| 24 | `d24_myers_bitparallel_edist` | 64-bit Myers bit-parallel DP | `16 × 262k` | 26 | 15.78 | 15.85 | 16.84 | **`1.07×`** | **`1.06×`** | `-0.5%` | `11619113580804931672` |
| 25 | `d25_table_huffman_lut12` | 12-bit LUT (`requires len==4096`) | `4M syms` | 46 | 12.90 | 12.71 | 13.65 | **`1.06×`** | **`1.07×`** | `+1.5%` | `6285530050622444075` |
| 26 | `d26_fse_ans_decode` | 2-way `zstd` FSE (tANS, log=11) | `6M syms` | 55 | 12.10 | 11.93 | 10.55 | `0.87×` | `0.88×` | `+1.5%` | `4188538123257807966` |
| 27 | `d27_egraph_union_find` | Path-halving UF + hashcons + `.fold2()` | `32k × 10` | 68 | 13.36 | 12.75 | 10.68 | `0.80×` | `0.84×` | `+4.8%` | `17870055361398615853` |
| 28 | `d28_pikevm_thompson_nfa` | Bitset NFA PikeVM + `std.seq` `.fold()` | `4M bytes` | 25 | 27.68 | 27.72 | 21.63 | `0.78×` | `0.78×` | `-0.1%` | `23377507254278` |
| 29 | `d29_sat_2watched_literals` | 2-Watched-Literal SAT solver | `180 × 3-SAT (44v)` | 291 | 18.46 | 17.76 | 13.50 | `0.73×` | `0.76×` | `+4.0%` | `13952048133317029523` |
| 30 | `d30_bvh_soa_packet_ray` | SoA BVH + 4-ray packet + `.fold()` | `256 tri, 65k rays` | 136 | 19.30 | 21.32 | 8.00 | `0.41×` | `0.38×` | `-9.5%` | `14606709019574700244` |
| 31 | `d31_monotone_convex_hull` | Andrew's hull + `std.seq` `.fold2()` | `100k × 2` | 90 | 15.33 | 14.74 | 15.77 | **`1.03×`** | **`1.07×`** | `+4.0%` | `15861487040457006556` |
| 32 | `d32_hadamard_satd_8x8` | Separable 8×8 WHT + `std.seq` `.sum()` | `200k blocks` | 53 | 14.57 | 13.97 | 12.35 | `0.85×` | `0.88×` | `+4.2%` | `8237300247723207523` |
| 33 | `d33_shiloach_vishkin_cc` | Shiloach-Vishkin CC + `std.seq` `.fold2()` | `131k / 524k × 4` | 38 | 31.24 | 31.02 | 20.18 | `0.65×` | `0.65×` | `+0.7%` | `18206781018333775797` |
| 34 | `d34_direction_opt_bfs` | Beamer top-down/bottom-up BFS + `.sum()` | `N=65k, 16 srcs` | 109 | 17.97 | 18.01 | 18.26 | **`1.02×`** | **`1.01×`** | `-0.2%` | `15795743600465467995` |
| 35 | `d35_tiled_floyd_warshall` | 16×16 Venkataraman tiled FW + `.fold()` | `N=256 × 3` | 56 | 32.62 | 20.04 | 23.98 | `0.74×` | **`1.20×`** | `+62.7%` | `3804188742278225332` |
| 36 | `d36_separable_dct8x8_aan` | Separable AAN 8×8 DCT + `std.seq` `.sum()` | `131k blocks` | 52 | 14.16 | 12.94 | 9.20 | `0.65×` | `0.71×` | `+9.5%` | `4092114496635642661` |
| 37 | `d37_bitboard_nqueens` | Bitboard N-Queens (`avail & -avail`) | `N=14 (365,596)` | 9 | 164.87 | 163.41 | 153.31 | `0.93×` | `0.94×` | `+0.9%` | `365596` |
| 38 | `d38_pratt_bytecode_compiler` | Pratt parser + bytecode compiler + VM | `120k exprs` | 146 | 22.64 | 18.43 | 22.24 | `0.98×` | **`1.21×`** | `+22.8%` | `13763405954541271470` |
| 39 | `d39_columnar_rle_bitpack_seq` | RLE + 4-bit unpack + `.zip().map().sum()` | `2M × 6` | 68 | 16.36 | 15.59 | 9.90 | `0.61×` | `0.64×` | `+4.9%` | `7782449372996506557` |
| 40 | `d40_csv_numeric_rollup_seq` | CSV + Perceus `into_filter_map` + `.fold2()` | `300k rows × 3` | 32 | 16.96 | 16.89 | 15.90 | `0.94×` | `0.94×` | `+0.4%` | `17774783424093236144` |
| — | **Idiomatic-20 Geomean** | — | — | **1,371** | — | — | — | **`0.8047×`** | **`0.8504×`** | **`+5.68%`** | **20/20 Exact** |

---

## 4. Algorithmic & Idiomatic Pair Comparisons (Same Domain, Naive → Idiomatic)

Eight pairs in Diverse-40 solve the same underlying problem (several with **identical bit-exact checksums** across Naive and Idiomatic!):

| Domain | Naive Benchmark | Idiomatic Benchmark | Throughput / Runtime Gain (Checked Gödel) | Notes |
|---|---|---|---|---|
| **JPEG 8×8 DCT** | `d14_dct8x8_jpeg_naive` (`463k blk/s`) | `d36_separable_dct8x8_aan` (`9.26M blk/s`) | **`20.0×`** higher throughput | Separable AAN butterfly (`80` vs `4,096` muls/block) |
| **3-SAT Solver** | `d10_dpll_sat_naive` (`24` insts, `N=40`, `20.4 ms`) | `d29_sat_2watched_literals` (`180` insts, `N=44`, `18.5 ms`) | **`8.3×`** instances/sec on larger formulas | Per-literal 2-watched-literal propagation |
| **Huffman Decode** | `d15_huffman_bitstream_naive` (`55.4M sym/s`) | `d25_table_huffman_lut12` (`310.1M sym/s`) | **`5.60×`** higher throughput | 12-bit LUT (`1.06×` faster than Peak-LTO Clang!) |
| **N-Queens** | `d20_nqueens_backtrack_naive` (`N=13`, `73.7k` in `176.3 ms`) | `d37_bitboard_nqueens` (`N=14`, `365.6k` in `164.9 ms`) | **`5.3×`** solutions/sec (`N+1` board faster!) | Bitmask `avail & (0 -% avail)` (`+0.9%` tax) |
| **Graph BFS** | `d08_bfs_frontier_naive` (`32.25 ms`, exact ck) | `d34_direction_opt_bfs` (`17.97 ms`, **identical ck!**) | **`1.79×`** speedup | Beamer bottom-up bitmap pull (`1.02×` vs Clang) |
| **BVH Raytracing** | `d16_bvh_raytrace_naive` (`20.98 ms`) | `d30_bvh_soa_packet_ray` (`19.30 ms` Gödel / `8.00 ms` C) | `1.09×` Gödel (`1.57×` Clang) | Exposes Gödel SoA packet inlining/NEON gap |
| **Floyd-Warshall** | `d02_floyd_warshall_naive` (`31.39 ms` chk / `20.89 ms` unc) | `d35_tiled_floyd_warshall` (`32.62 ms` chk / `20.04 ms` unc, **identical ck!**) | `1.04×` unc (`1.14×` Clang) | Exposes `+50%`–`+63%` 2D flat-array checked tax |
| **AST Evaluation** | `d12_recursive_ast_eval_naive` (`21.42 ms`, exact ck) | `d23_zone_arena_ast_eval` (`25.70 ms`, **identical ck!**) | `0.83×` (Zone `e.is_live` + index tax) | Honest measurement of `Zone<G>`/`ZRef` per-deref check |

---

## 5. Key Compiler Gaps Exposed by Diverse-40 (Prioritized Roadmap)

1. **2D Flat-Slice Checked-Mode Bounds-Check Elimination (`+41%` to `+63%` tax):**
   - `d35_tiled_floyd_warshall` (`0.74×` chk vs **`1.20×` unc**, `+62.7%` tax), `d02_floyd_warshall_naive` (`0.87×` chk vs **`1.31×` unc**, `+50.3%` tax), `d18_grid_astar_naive` (`+41.0%` tax), `d38_pratt_bytecode_compiler` (`0.98×` chk vs **`1.21×` unc**, `+22.8%` tax).
   - Eliminating redundant loop-invariant slice bounds checks on `i * N + j` and small fixed-capacity slices (`TOK_CAP == 64`, `CODE_CAP == 64`) directly converts 3–4 losses into decisive Checked wins over Peak-LTO Clang.
2. **Branchless DP / `csel` & Inner-Loop Auto-Vectorization (`0.34×`–`0.65×`):**
   - `d17_smith_waterman_dp_naive` (`0.34×`): Clang compiles the 4-way max recurrence into branchless `csel`/`smax` + unrolled/vectorized inner loops.
   - `d30_bvh_soa_packet_ray` (`0.41×`) & `d14_dct8x8_jpeg_naive` (`0.49×`): Clang vectorizes `f64x2` NEON inner loops (`fmla.2d`, `fminnm.2d`, `fmaxnm.2d`) and aggressively inlines multi-parameter helpers.
   - `d39_columnar_rle_bitpack_seq` (`0.61×`) & `d36_separable_dct8x8_aan` (`0.65×`): bit-unpacking vectorization & constant-stride butterfly scheduling.
3. **Dense `switch`/Jump-Table Lowering for VM Dispatch (`0.64×`):**
   - `d11_bytecode_vm_naive` (`0.64×`): lowering contiguous integer `if op == 0 ... else if op == 23` chains into an AArch64 jump table (`adr + ldrh/ldrsw + br`) removes linear branch cascades.
4. **Loop Alignment & Branch Layout Stability (`-23%` to `-32%` negative tax anomalies):**
   - `d08_bfs_frontier_naive` (`32.25 ms` chk vs `47.53 ms` unc) and `d06_pagerank_csr_naive` (`16.57 ms` chk vs `21.66 ms` unc) show large sensitivity to hot-loop code alignment on Neoverse-V2; enforcing 16-byte/32-byte `.p2align` on hot loop headers stabilizes both modes.

---

## 6. Part C — Allocator, Page-Fault, Slab-Wave, Multicore `mmap_lock`, & Clock Pack (`alloc/d41..d48_*.gl` vs `c_ref/d41..d48_*.c`)

Added to close the blind spot where pre-allocated buffers in `d01..d40` hid `> 64 KiB` `SYS_mmap -> clear_page minor page fault -> SYS_munmap -> mm->mmap_lock` regressions and `SYS_clock_gettime` syscall overhead. All `8 / 8` benchmarks pass `0 ! Div`, `0` axioms, `0` `sorry`, `godel fmt --check`, `godel lint --strict`, `100% PROVED+GKERNEL` (`255` VCs in `0.32 s`), and `8 / 8` bit-exact `checksum=<u64>` parity against Peak-LTO `clang -O3 -mcpu=native -flto -pthread -lm`.

*(Pre-`R2_TRACK_A` baseline, unified zero-trap Gödel vs Peak-LTO Clang, median of 3 interleaved runs + `os.wait4` `ru_minflt` + `strace -f -c` syscall audit):*

| # | Benchmark | Domain | VCs | Gödel (ms) | Peak Clang (ms) | Gödel / C | Gödel `ru_minflt` | Clang `ru_minflt` | Gödel `mmap+munmap` | Clang `mmap+munmap` | Gödel `clock_gettime` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 41 | `d41_vec_growth_churn_512k` | `>64K` Vec growth churn | 12 | 52.58 | 16.46 | `0.31×` | 41,906 | 508 | 1,207 | 19 | 2 |
| 42 | `d42_compiler_pass_arena_1m` | 3-table IR pass churn | 37 | 55.32 | 18.55 | `0.34×` | 33,138 | 862 | 723 | 23 | 2 |
| 43 | `d43_hashmap_rehash_storm` | 64K→1M rehash storm | 39 | 310.88 | 133.03 | `0.43×` | 96,939 | 2,867 | 804 | 25 | 2 |
| 44 | `d44_streaming_frame_scratch_512k` | 192K–640K 2-frame window | 28 | 98.05 | 62.70 | `0.64×` | 53,661 | 21,626 | 1,005 | 45 | 2 |
| 45 | `d45_sawtooth_mixed_large` | 8-slot 96K–1344K ring | 41 | 118.39 | 66.44 | `0.56×` | 54,274 | 25,460 | 819 | 35 | 2 |
| 46 | `d46_slab_superblock_wave_64k` | 64×64K slab wave churn | 43 | 567.39 | 112.05 | `0.20×` | 119,835 | 60,330 | 238,265 | 15 | 2 |
| 47 | `d47_multithread_mmap_lock_8t` | 8T `mm->mmap_lock` churn | 43 | 5,966.99 | 8.74 | `0.0015×` | 149,730 | 2,506 | 5,012 | 60 | 2 |
| 48 | `d48_monotonic_clock_interleave` | 200k `clock_ns` + 96K | 12 | 50.03 | 9.84 | `0.20×` | 5,034 | 105 | 403 | 15 | 200,002 |
| — | **Alloc/Runtime-8 Geomean / Sum** | — | **255** | — | — | **`0.18×`** | **554,517** | **114,264** | **248,238** | **237** | **200,016** |

*(Full 48-benchmark unified zero-trap run: Naive-20 `0.9867×` [`10,782` vs `11,769` `ru_minflt`], Idiomatic-20 `1.0276×` [`52,493` vs `53,232` `ru_minflt`], Alloc/Runtime-8 `0.1745×` [`554,512` vs `114,102` `ru_minflt`], Combined-48 `0.7519×`, `48/48` `100% PROVED+GKERNEL` [`2,961` VCs in `1.07 s`], `48/48` bit-exact checksum parity.)*

---

## 7. Reproducing Results

```bash
# Run full 48-benchmark hygiene + formal prove + unified zero-trap Godel vs Peak-LTO Clang suite
python3 bench/diverse40/run_diverse40.py --runs 3

# Run only Part C (d41..d48) or filter by regex
python3 bench/diverse40/run_diverse40.py --part alloc --runs 3
python3 bench/diverse40/run_diverse40.py --filter d4 --runs 3

# Run page-fault, ru_minflt, & strace syscall diagnostic regression suite
python3 tests/pagefault_alloc_bench/run_tests.py --runs 3
python3 tests/pagefault_alloc_bench/run_tests.py --runs 3 --strict-pagefaults

# Run hygiene + formal verification gates only
python3 bench/diverse40/run_diverse40.py --prove-only
```
