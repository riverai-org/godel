# GB300 Pack 2 (`gb16..gb30`): 15 Formally Verified Pure-Gödel Blackwell `sm_103a` Tensor Core (`tcgen05` / `mma.sync`) & TMA Benchmarks

End-to-end **100% Pure-Gödel host + device + PTX 8.8 compiler** Blackwell Ultra (`sm_103a`) Tensor Core & TMA benchmark suite (`gb16..gb30`) evaluated live on **NVIDIA GB300** silicon against two competitive bars:
- **Bar A:** Peak hand-written **CUDA C++** (`nvcc 13.1 -O3 -gencode arch=compute_103a,code=sm_103a --use_fast_math` using `mma.sync` / `tcgen05` / `ldmatrix` / `cp.async`) and **Triton 3.7.1** (`tl.dot` / `tl.dot_scaled` / FlashAttention-2 / Split-K).
- **Bar B (SOTA Libraries):** NVIDIA **cuBLASLt** (`torch.matmul`, `torch.bmm`, `torch._scaled_mm`), **CUTLASS 4.5.2** (plus **TRT-LLM** and **cuDNN** via `flashinfer.mm_fp4`), **FlashInfer 0.6.17** (`BatchPrefillWithRaggedKVCacheWrapper`), and **PyTorch cuDNN SDPA** (`F.scaled_dot_product_attention`).

## Hardware, Verification & Audit Summary

| Property | Measured / Verified Value |
|---|---|
| GPU | **NVIDIA GB300** (`sm_103a`, `152` SMs @ `2070 MHz` max boost, `1400 W` TDP, `297 GB` HBM3e @ `8.0 TB/s`) |
| Dense Tensor Core Rooflines | `2,500 TFLOP/s` BF16 dense · `5,000 TFLOP/s` FP8 dense · `7,500 TFLOP/s` NVFP4 dense (`15 PF/s` sparse / 2) |
| CUDA / Python Stack | CUDA Toolkit `13.1` (`V13.1.115`), PTX ISA `8.8`, PyTorch `2.13.0+cu130`, Triton `3.7.1`, FlashInfer `0.6.17`, CUTLASS `4.5.2` |
| Host Driver | Pure-Gödel [`host_p2.gl`](host_p2.gl) → AArch64 ELF64 `.o` (`72,632 B`, linked `-lcuda -lm`, zero C glue) |
| Formal Verification | **16 / 16 `.gl` files** (`gb16..gb30` + `host_p2.gl`): **783 / 783 VCs `PROVED+GKERNEL`**, `0` open, `0` slow (`--slow-vc-ms 500`), `0 ! Div`, `0` axioms |
| Format & Lint | `godel fmt --check` (`16/16` canonical) · `godel lint --strict` (`0` warnings) |
| Spill Audit (`ptx_cli` + `ptxas`) | **16 / 16 entry functions**: **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads** (`23–36` HW regs on all `tcgen05` kernels, `128` regs on FA2) |
| Timing & Accuracy Protocol | `10` warmup + `50` CUDA hardware event (`cuEventElapsedTime` / `torch.cuda.Event`) medians; verified against CPU `f64` references |

## Complete Two-Bar GB300 Results (`gb16..gb30`)

Ratios use `Godel_TFLOP/s / Competitor_TFLOP/s` (**`> 1.00×` means Pure-Gödel is faster**). `%Peak` is `%` of GB300 dense Tensor Core roofline (`%Eff` is `%` of effective `min(Compute, HBM3e * AI)` roofline for memory/launch-bounded shapes).

| ID | Deliverable & Shape | Regs | Gödel µs | **Gödel TF/s** | %Peak (%Eff) | CUDA TF/s | Triton 3.7 TF/s | SOTA Lib TF/s (Bar B) | **G/CUDA** | **G/Triton** | **G/SOTA** | MaxErr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gb16` | BF16 MLP-Up (`2048×14336×4096`) | 30 | 199.12 | **1,207.91** | 48.3% (48.3%) | 169.64 | 937.82 | 1,704.93 *(cuBLASLt)* | **7.12×** | **1.29×** | 0.71× | `0.001831` |
| `gb17` | BF16 MLP-Down (`2048×4096×14336`) | 30 | 189.09 | **1,271.99** | 50.9% (50.9%) | 147.67 | 905.84 | 1,581.69 *(cuBLASLt)* | **8.61×** | **1.40×** | 0.80× | `0.078369` |
| `gb18` | BF16 Small-M (`128×8192×8192`) | 23 | 55.54 | **309.35** | 12.4% (31.5%) | 65.93 | 208.82 | 334.08 *(cuBLASLt)* | **4.69×** | **1.48×** | **0.93×** | `0.015686` |
| `gb19` | BF16 Square (`8192×8192×8192`) | 30 | 785.09 | **1,400.49** | 56.0% (56.0%) | 175.04 | 1,067.49 | 1,869.56 *(cuBLASLt)* | **8.00×** | **1.31×** | 0.75× | `0.017578` |
| `gb20` | FP8 E4M3 MLP (`4096×14336×4096`) | 34 | 262.43 | **1,832.99** | 36.7% (36.7%) | 256.27 | 1,596.47 | 2,538.61 *(cuBLASLt)* | **7.15×** | **1.15×** | 0.72× | `0.000046` |
| `gb21` | FP8 E5M2×E4M3 dgrad (`4096×4096×14336`) | 34 | 206.27 | **2,332.05** | 46.6% (46.6%) | 259.16 | 1,796.20 | 2,570.96 *(cuBLASLt)* | **9.00×** | **1.30×** | **0.91×** | `0.003726` |
| `gb22` | NVFP4 Gate+Up (`2048×28672×4096`) | 30 | 231.87 | **2,074.58** | 27.7% (27.7%) | 1,802.23 | 966.43 | 2,415.23 *(CUTLASS 4.5)* | **1.15×** | **2.15×** | **0.86×** | `0.018066` |
| `gb23` | NVFP4 Square (`8192×8192×8192`) | 30 | 418.26 | **2,628.80** | 35.1% (35.1%) | 2,365.88 | 1,082.54 | 3,686.27 *(CUTLASS 4.5)* | **1.11×** | **2.43×** | 0.71× | `0.158691` |
| `gb24` | BF16 + Bias + SiLU (`2048×8192×4096`) | 32 | 139.46 | **985.54** | 39.4% (39.4%) | 164.45 | 772.13 | 906.49 *(cuBLASLt+SiLU)* | **5.99×** | **1.28×** | **1.09×** | `0.001953` |
| `gb25` | FP8 + Residual + BF16x2 (`4096³`) | 36 | 96.58 | **1,423.12** | 28.5% (28.5%) | 246.67 | 1,477.20 | 1,485.12 *(cuBLASLt+add)* | **5.77×** | 0.96× | **0.96×** | `0.003696` |
| `gb26` | BF16 Batched BMM (`64×512×512×512`) | 23 | 55.97 | **306.96** | 12.3% (30.0%) | 99.37 | 295.55 | 295.23 *(cuBLASLt bmm)* | **3.09×** | **1.04×** | **1.04×** | `0.000000` |
| `gb27` | Causal FlashAttn-2 (`B4,H32,S2048,D128`) | 128 | 455.01 | **302.06** | 12.1% (12.1%) | 300.57 | 408.13 | 320.03 *(FlashInfer 0.6)* | **1.00×** | 0.74× | **0.94×** | `0.000400` |
| `gb28` | GQA 8:1 Causal FA2 (`B4,Hq32,Hkv4,S2048,D128`) | 128 | 452.93 | **303.45** | 12.1% (12.1%) | 300.65 | 452.98 | 323.67 *(FlashInfer 0.6)* | **1.01×** | 0.67× | **0.94×** | `0.000394` |
| `gb29` | MLA `W_UK` BMM (`H64,2048×128×512`) | 26 | 61.46 | **279.55** | 11.2% (42.7%) | 98.77 | 269.72 | 261.51 *(cuBLASLt bmm)* | **2.83×** | **1.04×** | **1.07×** | `0.000000` |
| `gb30` | Split-K Tall-K (`256×256×32768`, `K=64`) | 23 | 23.90 | **179.68** | 7.2% (17.7%) | 75.51 | 65.46 | 99.98 *(cuBLASLt)* | **2.38×** | **2.74×** | **1.80×** | `0.001526` |
| — | **15-Deliverable Geometric Mean** | — | — | — | — | — | — | — | **3.49×** | **1.30×** | **0.92×** | **15/15 PASS** |

### Additional Bar B Breakdowns (NVFP4 Backends & PyTorch cuDNN SDPA)
- **`gb22` NVFP4 (`2048×28672×4096`)**: Pure-Gödel **`2,074.58 TF/s` (`231.87 µs`)** vs CUTLASS 4.5.2 **`2,415.23 TF/s`** (`199.17 µs`), **beats NVIDIA TRT-LLM (`1,903.32 TF/s`, `252.74 µs`, `1.09×`)** and **beats NVIDIA cuDNN (`1,771.75 TF/s`, `271.50 µs`, `1.17×`)**.
- **`gb23` NVFP4 (`8192×8192×8192`)**: Pure-Gödel **`2,628.80 TF/s` (`418.26 µs`)** vs CUTLASS 4.5.2 **`3,686.27 TF/s`** (`298.27 µs`), cuDNN **`3,505.02 TF/s`** (`313.70 µs`), TRT-LLM **`2,976.80 TF/s`** (`369.36 µs`), and Triton 3.7.1 **`1,082.54 TF/s`** (`2.43×` faster than Triton).
- **`gb27` / `gb28` Attention (`B4, S2048, D128`)**: Pure-Gödel warp-level `mma.sync.m16n8k16` (`302.06 / 303.45 TF/s`) matches identical padded `cp.async` CUDA C++ (`300.57 / 300.65 TF/s`, `1.00–1.01×`) and reaches **`94%`** of FlashInfer 0.6.17 (`320.03 / 323.67 TF/s`). Note that **PyTorch cuDNN SDPA** (`F.scaled_dot_product_attention`) dispatches a closed-source `tcgen05` FlashAttention-4 kernel at **`1,048.96 / 1,088.16 TF/s`** (`131.02 / 126.30 µs`), highlighting the ~3.5× headroom available once `tcgen05` FlashAttention is implemented in Gödel.

## Key Engineering Architecture & Transparency Notes
1. **4-Stage Overlapped `tcgen05` + TMA Ring Buffer (`gb16..gb26`, `gb29`, `gb30`):**
   - Uses 4 SMEM stages (`196 KiB` BF16/FP8, `221 KiB` NVFP4 with 4 disjoint TMEM scale-factor slots `tmem_base + 256 + stage*48 <= 512`, `98–131 KiB` for `128×64` and `128×128`), 3-ahead hardware `cp.async.bulk.shared::cta.global` prefetch, and independent per-stage TMA & MMA `mbarrier`s with closed-form parity `(ks >> 2) & 1` — eliminating inter-stage UMMA stalls (doubling `gb19` from `690 → 1,400 TFLOP/s` and lifting `gb21` to `2,332 TFLOP/s`!).
2. **Bank-Conflict-Free `cp.async` FlashAttention-2 (`gb27`, `gb28`):**
   - Uses `272 B` (`17 × 16 B`) padded SMEM stride (zero 32-bank SRAM conflicts on `ldmatrix.{x4,x2,x2.trans}`), 2-stage `cp.async.cg` K/V double-buffering, direct register-to-register `P` BF16 packing (zero SMEM roundtrip for softmax probabilities), reverse-causal wave ordering (`q_blk = 31 - (pid >> 7)`), and unmasked fast-path for interior tiles (boosting throughput `6.1×` from `49.6 → 303 TFLOP/s`).
3. **Layout Transparency (`tma_bulk_1d`):**
   - Because `godelc/codegen/ptx.gl` currently exposes 1D hardware TMA bulk copy (`cp.async.bulk.shared::cta.global`) rather than 2D tensor-map descriptors (`cp.async.bulk.tensor.2d`), `gb16..gb26`, `gb29`, and `gb30` consume matrices pre-packed into `tcgen05` core-matrix tiled layout (same byte footprint as dense row-major), while `cuda_p2.cu`'s `tcgen05` NVFP4 (`gb22`, `gb23`) uses the identical packed layout and Bar B (`cuBLASLt`, `CUTLASS`, `Triton`) uses standard row/col-major (or FlashInfer's 128×4 swizzled NVFP4 scale layout).

## Reproducing

```sh
python3 bench/gb300/p2_blackwell_tcgen05_tma/run_p2.py
```
