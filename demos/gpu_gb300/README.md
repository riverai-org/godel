# Pure-Godel Live 4× NVIDIA GB300 Blackwell Ultra (`sm_103`) Showcase & Benchmarks

End-to-end **100% pure-Godel host + device** GPU execution, multi-GPU 4× NVLink 5 scaling, formal `gkernel` verification, and head-to-head benchmarks against `nvcc -O3 -arch=sm_103` on live **4× NVIDIA GB300 Blackwell Ultra** silicon.

## Hardware Environment (4× NVIDIA GB300 Blackwell Ultra)

| Property | Measured Value |
|---|---|
| Host CPU / OS | Grace ARM64 (`aarch64`), 144 cores, Linux `6.14.0-1015-nvidia-64k` (64 KiB page size) |
| GPUs | **4 × NVIDIA GB300** (`compute_cap = 10.3`, `sm_103`) |
| SMs / GPU | 152 SMs per GPU (608 SMs total), 2,048 max threads/SM |
| HBM3e / GPU | 284,208 MiB (276.6 GiB) per GPU — **1.1 TiB aggregate HBM3e**, 7,936-bit bus, 129 MiB L2 |
| Interconnect | **NV18** (18-link NVLink 5 full mesh, **12/12 active bidirectional P2P pairs**) |
| CUDA Stack | Driver `595.91.07` (`libcuda.so.595.91.07`), CUDA Toolkit `13.1` (`V13.1.115`), PTX ISA `8.8` |

## Architecture (Zero C Glue Code)

1. **Device Kernels (`demos/gpu_gb300/kernels.gl`)**
   - Written in pure Godel with `@[gpu_kernel("sm_103")]`, `@[max_regs(...)]`, and `@[max_smem(...)]`.
   - Machine-proved **100% `PROVED+GKERNEL`** (`83/83 VCs`, `0` open VCs) alongside `std/gpu.gl` (`483/483 VCs`, `0` open VCs) — including the machine-checked `Swizzle128B` 32-bank conflict-freedom theorems (`swizzle128b_bank_conflict_free`, `swizzle128b_col_bank_conflict_free`) and algebraic register-tile decomposition theorems (`swizzle128b_tile4_decomp`, `swizzle128b_tile8_decomp`).
   - Compiled directly by Godel's pure-Godel PTX backend (`godelc/codegen/ptx.gl`) to **PTX ISA 8.8 (`.target sm_103`)** with static SIMT barrier-convergence auditing (`0` divergent `bar.sync 0`), zero `.local` stack spills, power-of-2 division/modulo strength reduction, Blackwell native 32-bit `.shared` state-space addressing, constant-bound inner-loop unrolling, and `[%rBase + imm]` shared-memory offset folding (allowing `ptxas` to vectorize shared loads into 128-bit `LDS.128`!).
2. **Host Launcher (`demos/gpu_gb300/main.gl`)**
   - Compiled via `./bin/godel build demos/gpu_gb300/main.gl --emit obj -o godel_gb300.o` (66 KiB AArch64 ELF64 `.o`) and linked directly with `cc godel_gb300.o -lcuda -lm -o godel_gb300` — **zero C source files**.
   - Calls `libcuda.so.1` directly via `std/gpu.gl` (`cuInit`, `cuDeviceGetCount`, `cuCtxCreate_v2`, `cuCtxSetCurrent`, `cuDeviceCanAccessPeer`, `cuCtxEnablePeerAccess`, `cuModuleLoadData`, `cuLaunchKernelEx`, `cuEventCreate`/`Record`/`Synchronize`/`ElapsedTime`).
   - Uses Godel's **linear `StreamTicket`** typestate on every launch (including 4 concurrent tickets `t0..t3` across all 4 GPUs simultaneously): forgetting to synchronize any GPU on any normal or early-return error path is a **compile-time linear-type error**.

## Live 4× GB300 Hardware Benchmarks (`Godel Pure-PTX 8.8` vs `nvcc -O3 -arch=sm_103`)

All timings are **CUDA hardware event `cuEventElapsedTime` medians over 50 timed launches after 10 warmup launches**, with CPU double-precision reference verification (`max_err < 1e-5` on every kernel).

| Benchmark & Workload | Godel PTX 8.8 Latency | Godel Throughput | Godel Regs / Spills (`ptxas`) | `nvcc -O3` Latency | `nvcc -O3` Throughput | `nvcc` Regs / Spills | Ratio (Godel / `nvcc`) | Max Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Stream Triad `v4`** (`N=67.1M` f32, 768 MiB) | **118.69 µs** | **6,785.07 GB/s** | `30` regs / `0 B` | 118.62 µs | 6,788.73 GB/s | `30` regs / `0 B` | **1.00×** | `0.000000` |
| **2. Fused RMSNorm + Residual** (`4096×4096`) | **32.96 µs** | **6,108.71 GB/s** | **`42` regs** / `0 B` | 33.20 µs | 6,064.55 GB/s | `48` regs / `0 B` | **1.01×** | `< 5e-7` |
| **3. Online Safe Softmax** (`4096×4096`, `+1000.0` logits) | **23.04 µs** | **5,825.42 GB/s** | `38` regs / `0 B` | 22.66 µs | 5,924.16 GB/s | `38` regs / `0 B` | **0.98×** | `< 1e-6` |
| **4a. Swizzled GEMM 4×4** (`2048³`, 17.18 GFLOP) | **479.36 µs** | **35.84 TFLOP/s** | **`64` regs** / `0 B` | 816.99 µs | 21.03 TFLOP/s | `128` regs / `0 B` | **1.70×** | `0.000000` |
| **4b. Swizzled GEMM 8×8** (`2048³`, vs idiomatic `swz32`) | **450.16 µs** | **38.16 TFLOP/s** | **`128` regs** / `0 B` | 768.21 µs | 22.36 TFLOP/s | `255` regs / `0 B` | **1.71×** | `0.000000` |
| **4c. Swizzled GEMM 8×8** (vs `nvcc` w/ Godel `decomp`) | **450.16 µs** | **38.16 TFLOP/s** | `128` regs / `0 B` | 444.51 µs | 38.65 TFLOP/s | `128` regs / `0 B` | **0.99×** | `0.000000` |
| **5a. 4× GB300 Multi-GPU Stream Triad** (`3.072 GB`/launch) | **119.04 µs** | **27.06 TB/s** (`3.99×`) | `30` regs / `0 B` | 119.20 µs | 27.02 TB/s (`3.98×`) | `30` regs / `0 B` | **1.00×** | Linear `StreamTicket` × 4 |
| **5b. 4× GB300 Multi-GPU GEMM 8×8** (`68.72 GFLOP`/launch) | **450.50 µs** | **152.54 TFLOP/s** (`4.00×`) | `128` regs / `0 B` | 444.91 µs | 154.46 TFLOP/s (`4.00×`) | `128` regs / `0 B` | **0.99×** | Linear `StreamTicket` × 4 |

### Why Godel Matches/Beats `nvcc -O3` on GEMM While Providing Formal Guarantees

- On `gemm_swizzled_8x8`, idiomatic CUDA C++ (`smem[ma_base + swz32(kk, m_c32 + i)]`) emits `244` scalar `LDS` + `307 LOP3` instructions and uses **255 hardware registers** (1 CTA/SM -> `22.36 TFLOP/s`).
- Godel proves `swizzle128b_tile8_decomp` (`35/35 VCs PROVED+GKERNEL` in `std/gpu.gl`), splitting `Swizzle128B` into 4 loop-invariant bases plus compile-time constant offsets. `godelc/codegen/ptx.gl`'s constant-folding + `[%rBase + imm]` lowering lets `ptxas` vectorize all 256 shared loads into **64 `LDS.128`** instructions with only **26 `LOP3`** and **128 hardware registers** (2 CTAs/SM -> **`38.16 TFLOP/s`** 1-GPU / **`152.54 TFLOP/s`** 4-GPU).
- Even when `nvcc -O3` is hand-upgraded with the exact same Godel-proved decomposition (`gemm_swizzled_8x8_decomp_cu`), Godel achieves **99% of `nvcc -O3`** while enforcing properties `nvcc` cannot check:
  1. **Zero 32-bank SRAM conflicts** (`gkernel`-proved `swizzle128b_bank_conflict_free`, `swizzle128b_tile8_decomp`).
  2. **Zero divergent `bar.sync 0`** (static SIMT uniformity pass in `godelc/codegen/ptx.gl`).
  3. **Zero `.local` spills & bounded SRAM/registers** (verified statically by `godelc/codegen/ptx.gl` and confirmed `0 B` by `ptxas -arch=sm_103 -O3 -v`).
  4. **Zero unsynchronized multi-GPU streams** (compile-time linear `StreamTicket` across all 4 GPUs).

## Reproducing

```bash
# Run full end-to-end verification + live 4x GB300 benchmark suite locally on a GB300 host
python3 demos/gpu_gb300/run_gb300_bench.py

# Or target a remote GB300 host over SSH
SSH_HOST=user@gpu-host python3 demos/gpu_gb300/run_gb300_bench.py

# Local formal proofs & formatting gates
./bin/godel fmt --check std/gpu.gl godelc/codegen/ptx.gl demos/gpu_gb300/kernels.gl demos/gpu_gb300/main.gl
./bin/godel prove --no-cache std/gpu.gl demos/gpu_gb300/kernels.gl
python3 tests/gpu_ptx/run_tests.py
```
