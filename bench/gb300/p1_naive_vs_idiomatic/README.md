# GB300 Pack 1 (`gb01..gb15`): Naive vs. Idiomatic GPU Compiler-Intelligence Suite

Inspired by [`bench/diverse40/`](../../diverse40/README.md) (CPU Naive-20 + Idiomatic-20), Pack 1 evaluates **15 formally verified Pure-Gödel NVIDIA GB300 (`sm_103a`, PTX ISA 8.8) GPU kernels**:
- **Part A (`gb01..gb10`) — 10 Deliberately Naive / Untuned Textbook Kernels:** Written in plain scalar Gödel (`DevMem.ld_global_f32`/`u32`, `st_global_f32`/`u32`, `ld_shared_f32`/`st_shared_f32`, `Block.sync()`, standard arithmetic, `if/else`, `for`/`while` loops — **ZERO** manual `Vec4`, `ld_nc`/`ld_cs`, `Warp.shfl_*`, `Swizzle128B`, `fast_exp2`/`rsqrt_f32`, or manual unrolling) paired 1:1 against equally naive textbook CUDA C++, plus `Triton 3.7.1` and `PyTorch 2.13`.
- **Part B (`gb11..gb15`) — 5 Idiomatic / Hand-Optimized Counterparts Solving the Exact Same Problems as `gb01..gb05`:** Using full idiomatic `std.gpu` (`Vec4F32`/`Vec4U32`, `ld_cs_v4_f32`/`ld_nc_v4_f32`/`st_cs_v4_f32`, `Warp.shfl_xor`, `Swizzle128B` `swizzle_bank_idx`, `Gpu.fast_exp2_f32`/`fast_rsqrt_f32`/`fast_rcp_f32`, `DevMem.fma_rn_f32`, tight `requires` contracts) paired 1:1 against idiomatic `float4`+warp-shuffle CUDA C++, `Triton 3.7.1`, and `PyTorch 2.13`.

---

## 1. Hardware, Methodology & Verification Gate

- **Target Hardware:** NVIDIA GB300 (`sm_103a`, `284,208 MiB` HBM3e, `8,000 GB/s` peak HBM3e bandwidth, `129 MiB` L2 cache) on `gb300-gpu-node`.
- **Compilers & Runtimes:**
  - **Pure Gödel:** `./bin/ptx_cli` (PTX ISA 8.8, `sm_103a`) + pure-Gödel AArch64 host driver `host_p1.gl` (`./bin/godel build --emit obj` + `cc -lcuda -lm`), audited by `/usr/local/cuda/bin/ptxas -arch=sm_103a -O3 -v`.
  - **Bar A (CUDA & Triton):** `nvcc 13.1.115 -O3 -arch=sm_103a --use_fast_math -Xptxas -O3` (`cuda_p1.cu`) and `Triton 3.7.1` (`competitors_p1.py`).
  - **Bar B (SOTA Framework & Roofline):** `PyTorch 2.13.0+cu130` (`ATen`/`cuBLASLt`, IEEE FP32 with `allow_tf32 = False`) + `%` of `8,000 GB/s` HBM3e roofline.
- **Cold-L2 Timing & Accuracy Protocol:** Bit-identical dyadic deterministic inputs across all four frameworks; **`256 MiB` L2 cache scrub** (`cuMemsetD32Async` / `cudaMemsetAsync` / `l2_scrub.zero_()`) executed before every launch outside the `(ev0, ev1)` CUDA hardware event window; median of **50** timed launches after **10** warmup launches; verified against CPU `f64` reference (`max_err <= 1e-4`, bit-exact `0` on transpose and histogram).
- **100% Formal Verification & Zero-Spill Gate (All 16 `.gl` Files: `gb01..gb15` + `host_p1.gl`):**
  - **Hygiene:** `0` `! Div` effects, `0` `axiom`s, `./bin/godel fmt --check` (`0` diffs), `./bin/godel lint --strict` (`0` warnings).
  - **Proof:** **`380 / 380` VCs `100% PROVED+GKERNEL`** in **`2.27 s`** wall time via `./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500` (`0` open, `0` refuted, `0` slow VCs).
  - **Spills:** **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads** across all 15 PTX modules (17 entry functions) in both `ptx_cli` and `ptxas -arch=sm_103a -O3 -v`.

---

## 2. Executive Summary (Unvarnished Results)

*(Speedup convention: `Competitor_us / Godel_us`, so **`> 1.00×` means Pure-Gödel PTX is faster**.)*

| Partition | N | Geomean vs `nvcc 13.1` (Bar A) | Geomean vs `Triton 3.7.1` (Bar A) | Geomean vs `PyTorch 2.13` (Bar B) | Avg `%` HBM3e | Spills |
|---|---:|---:|---:|---:|---:|---:|
| **Part A: Naive (`gb01..gb10`)** | 10 | `0.8364×` *(ex-hist `1.12×`)* | `0.3317×` | **`1.0150×`** | `22.7%` | **`0 B`** |
| **Part B: Idiomatic (`gb11..gb15`)** | 5 | `0.7950×` *(ex-hist `0.975×`)* | `0.9460×` | **`1.6886×`** *(5/5 wins!)* | **`54.8%`** | **`0 B`** |
| **Combined (`gb01..gb15`)** | **15** | `0.8224×` | — | — | — | **`0 B`** |
| **Idiomatic vs Naive Geomean (`gb11..gb15` / `gb01..gb05`)** | **5 pairs** | **`4.22×`** Gödel speedup | — | **5/5 `pair_diff = 0.000000`** | — | — |

---

## 3. Part A — 10 Deliberately Naive Kernels (`gb01..gb10`)

| # | Kernel (`sm_103a`) | Shape / Workload | VCs | Gödel (µs) | `nvcc` (µs) | Triton (µs) | PyTorch (µs) | G / `nvcc` | G / Tri | G / PT | GB/s (`%` HBM3e) | Regs (G/C) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | `gb01_row_softmax_naive` | `[16384, 2048]` 3-pass SMEM | 16 | 112.99 | 100.93 | 45.50 | 69.02 | `0.89×` | `0.40×` | `0.61×` | 2,375.7 (`29.7%`) | 21 / 17 |
| 02 | `gb02_layernorm_affine_naive` | `[16384, 2048]` 3-pass SMEM | 16 | 108.91 | 104.80 | 46.53 | 70.05 | `0.96×` | `0.43×` | `0.64×` | 2,464.8 (`30.8%`) | 24 / 20 |
| 03 | `gb03_dense_gemv_naive` | `[8192, 8192]` 1-thr/row | 6 | 1063.33 | 1055.20 | 67.01 | 75.87 | `0.99×` | `0.06×` | `0.07×` | 252.5 (`3.2%`) | 30 / 30 |
| 04 | `gb04_matrix_transpose_naive` | `[8192, 8192]` direct 2D | 3 | 248.19 | 248.16 | 87.49 | 272.83 | **`1.00×`** | `0.35×` | **`1.10×`** | 2,163.1 (`27.0%`) | 10 / 10 |
| 05 | `gb05_histogram256_naive` | `[64M] u32` -> 256 bins | 13 | 1134.96 | 63.94 | 167.36 | 376.22 | `0.06×` | `0.15×` | `0.33×` | 236.5 (`3.0%`) | 26 / 32 |
| 06 | `gb06_stencil2d_5pt_naive` | `[4096, 4096]` 5-pt Jacobi | 3 | 63.54 | 63.60 | 34.22 | 282.05 | **`1.00×`** | `0.54×` | **`4.44×`** | 2,112.5 (`26.4%`) | 18 / 20 |
| 07 | `gb07_inclusive_scan_naive` | `[16384, 1024]` Hillis-Steele | 6 | 98.64 | 98.69 | 30.11 | 75.15 | **`1.00×`** | `0.31×` | `0.76×` | 1,360.7 (`17.0%`) | 11 / 12 |
| 08 | `gb08_branchy_gelu_clamp_naive` | `[64M]` branchy GeLU+clamp | 6 | 164.19 | 164.19 | 92.61 | 583.10 | **`1.00×`** | `0.56×` | **`3.55×`** | 3,269.8 (`40.9%`) | 14 / 14 |
| 09 | `gb09_absmax_int8_quant_naive` | `[16384, 2048]` INT8x4 pack | 11 | 84.35 | 82.19 | 42.53 | 536.59 | `0.97×` | `0.50×` | **`6.36×`** | 1,989.7 (`24.9%`) | 19 / 18 |
| 10 | `gb10_batched_matmul32_naive` | `[4096, 32, 32]` 3-loop GEMM | 22 | **29.31** | 104.83 | 17.95 | 43.54 | **`3.58×`** | `0.61×` | **`1.49×`** | 1,717.1 (`21.5%`) | 32 / 48 |

---

## 4. Part B — 5 Idiomatic Counterparts (`gb11..gb15`)

| # | Kernel (`sm_103a`) | Key `std.gpu` Idioms | VCs | Gödel (µs) | `nvcc` (µs) | Triton (µs) | PyTorch (µs) | G / `nvcc` | G / Tri | G / PT | GB/s (`%` HBM3e) | Regs (G/C) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | `gb11_row_softmax_idiom` | `Vec4F32` `ld_cs`/`st_cs` + `Warp.shfl_xor` online + `fast_exp2` | 4 | **45.41** | 45.44 | 45.50 | 69.02 | **`1.00×`** | **`1.00×`** | **`1.52×`** | **5,911.6 (`73.9%`)** | 31 / 32 |
| 12 | `gb12_layernorm_affine_idiom` | `Vec4F32` 1-pass `(s1, s2)` + `Warp.shfl_xor` + `fast_rsqrt` | 4 | **53.63** | 51.58 | 46.53 | 70.05 | `0.96×` | `0.87×` | **`1.31×`** | **5,005.4 (`62.6%`)** | 32 / 32 |
| 13 | `gb13_dense_gemv_idiom` | 1-warp/row `Vec4F32` `ld_cs` + L1 `ld_nc` + 2× FMA + `shfl_xor` | 8 | **65.98** | 61.82 | 67.01 | 75.87 | `0.94×` | **`1.02×`** | **`1.15×`** | **4,069.2 (`50.9%`)** | 40 / 46 |
| 14 | `gb14_matrix_transpose_idiom` | `32×32` `Swizzle128B` (`swizzle_bank_idx`) + `Vec4F32` `ld_cs`/`st_cs` | 5 | **100.77** | 100.70 | 87.49 | 272.83 | **`1.00×`** | `0.87×` | **`2.71×`** | **5,327.8 (`66.6%`)** | 23 / 23 |
| 15 | `gb15_histogram256_idiom` | `Vec4U32` + 0-atomic 0-bank-conflict lane-private `u16x2` SMEM | 16 | **169.36** | 59.68 | 167.36 | 376.22 | `0.35×` | **`0.99×`** | **`2.22×`** | 1,585.0 (`19.8%`) | 32 / 32 |

---

## 5. Naive → Idiomatic Paired Speedups & Verified Output Parity

Every Part B kernel executes on the **exact same GPU input buffers** as its Part A counterpart and is cross-checked inside `host_p1.gl`:

| Pair | Problem | Gödel Naive → Idiomatic | Gödel Speedup | `nvcc` Naive → Idiomatic | `nvcc` Speedup | Verified `max_pair_diff` |
|---|---|---:|---:|---:|---:|---:|
| `gb01 → gb11` | Row Softmax `[16384, 2048]` | `112.99 → 45.41 µs` | **`2.49×`** | `100.93 → 45.44 µs` | `2.22×` | `0.000000` (`<= 1e-4`) |
| `gb02 → gb12` | LayerNorm + Affine `[16384, 2048]` | `108.91 → 53.63 µs` | **`2.03×`** | `104.80 → 51.58 µs` | `2.03×` | `0.000000` (`<= 1e-4`) |
| `gb03 → gb13` | Dense GEMV `[8192, 8192]` | `1063.33 → 65.98 µs` | **`16.12×`** | `1055.20 → 61.82 µs` | `17.07×` | `0.000000` (`<= 1e-4`) |
| `gb04 → gb14` | Matrix Transpose `[8192, 8192]` | `248.19 → 100.77 µs` | **`2.46×`** | `248.16 → 100.70 µs` | `2.46×` | **`0.000000` (bit-exact `64M/64M`)** |
| `gb05 → gb15` | Histogram-256 `[67108864]` | `1134.96 → 169.36 µs` | **`6.70×`** | `63.94 → 59.68 µs` | `1.07×` | **`0.000000` (bit-exact `256/256`)** |
| **Geomean** | **5 Naive → Idiomatic Pairs** | — | **`4.22×`** | — | `3.36×` | **5/5 Verified** |

---

## 6. Key Compiler-Intelligence Findings & Exposed Gaps

1. **Automatic Loop Unrolling, FMA Fusion, & `.v4` Vectorization on Naive Code (`gb10`, `gb09`):**
   - On `gb10_batched_matmul32_naive` (triple-nested scalar `for dr / for dc / for k in 0..32`), `godelc/codegen/ptx.gl` + `ptx_opt.gl` automatically unrolled the `k` loop, fused all `128` MACs into `fma.rn.f32`, and auto-vectorized `32` contiguous scalar loads into `ld.global.nc.v4.b32` in just **32 hardware registers (`0 B` spills)** — achieving **`29.31 µs` (`9.16 TFLOP/s` FP32)**, **`3.58×` faster than `nvcc 13.1 -O3 --use_fast_math` (`104.83 µs`, 48 regs)** and **`1.49×` faster than `PyTorch 2.13 torch.bmm` (`43.54 µs`)**!
   - On `gb09_absmax_int8_quant_naive`, `ptx_opt` automatically coalesced the 4 scalar `DevMem.ld_global_f32` loads per INT8x4 word into a single 128-bit `ld.global.nc.v4` (`84.35 µs` vs `nvcc 82.19 µs`, **`6.36×` faster than PyTorch**).
2. **Branchless `selp` If-Conversion Parity (`gb08`):**
   - On `gb08_branchy_gelu_clamp_naive`, `opt_if_convert_pass` matched `nvcc 13.1 -O3 --use_fast_math` to the exact `0.00 µs` (`164.19 µs` vs `164.19 µs`, `14` regs each, `3,269.8 GB/s`, **`3.55×` faster than PyTorch**).
3. **Idiomatic `std.gpu` Reaches 51–74% of 8 TB/s HBM3e and Beats `PyTorch 2.13` on 5/5 Workloads (`1.69×` Geomean):**
   - `gb11_row_softmax_idiom` hits **`5,911.6 GB/s` (`73.9%` HBM3e)**, matching both `nvcc` (`1.00×`) and `Triton` (`1.00×`) while beating `PyTorch 2.13` by **`1.52×`**.
   - `gb13_dense_gemv_idiom` (`4,069.2 GB/s`) beats both `Triton` (`1.02×`) and `cuBLASLt` `torch.mv` (`1.15×`).
   - `gb14_matrix_transpose_idiom` uses `gkernel`-proved bank-conflict-free `Swizzle128B` (`5,327.8 GB/s`, `66.6%` HBM3e), matching hand-written swizzled `nvcc` (`1.00×`) and beating PyTorch `.T.contiguous()` by **`2.71×`** with bit-exact `0.0` error.
4. **Honest Compiler/Stdlib Gap Exposed — Hardware Shared/Global Atomics (`gb05`, `gb15`):**
   - `std.gpu` / `godelc/codegen/ptx.gl` does not yet expose `atom.shared.add.u32` or `red.global.add.u32`. Without hardware SMEM atomics, `gb05_histogram256_naive` must scan `smem[0..256]` per bin (`1134.96 µs` vs `nvcc 63.94 µs`).
   - Our idiomatic zero-atomic lane-private packed `u16x2` SMEM histogram (`gb15_histogram256_idiom`, `gkernel`-proved `0` bank conflicts and `0` carry overflow) recovers **`6.70×`** speedup (`169.36 µs`), **matches `Triton 3.7.1` (`167.36 µs`, `0.99×`)**, and **beats `PyTorch 2.13 torch.bincount` (`376.22 µs`) by `2.22×`**, while quantifying the exact **`2.84×`** gap vs hardware-atomic CUDA (`59.68 µs`). Adding verified `DevMem.atomic_add_shared_u32` / `atomic_add_global_u32` intrinsics to `std.gpu` + `ptx.gl` will close this gap directly.

---

## 7. Reproduction

```bash
# Full hygiene + 100% formal verification + PTX sm_103a build + live GB300 Two-Bar benchmark:
python3 bench/gb300/p1_naive_vs_idiomatic/run_p1.py

# Local-only verification + PTX emission + host_p1.o build (no GPU required):
python3 bench/gb300/p1_naive_vs_idiomatic/run_p1.py --local-only
```
