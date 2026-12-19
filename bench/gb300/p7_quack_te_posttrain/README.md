# GB300 Pack 7 (`gb91..gb105`): 15 Formally Verified Pure-Gödel Blackwell `sm_103a` Kernels vs `quack 0.5.0`, `TransformerEngine 2.16.0`, `fla 0.5.2`, `Triton 3.7`, & `PyTorch 2.13`

Head-to-head Cold-L2 evaluation on **NVIDIA GB300** (`sm_103a`, `152` SMs @ `2070 MHz`, `8.0 TB/s` HBM3e, `2,500 TFLOP/s` BF16 dense `tcgen05`) comparing **100% formally verified (`PROVED+GKERNEL`) Pure-Gödel PTX 8.8 (`--target nvptx64-sm103a`)** kernels against upstream:
- **Tri Dao's `quack 0.5.0`** (Blackwell `sm100/sm103` CuTe-DSL: `rmsnorm`, `layernorm_fwd`, `softmax`, `cross_entropy`, `topk`, `gemm_act`, `gemm_gated`)
- **NVIDIA `TransformerEngine 2.16.0+4220403e`** (`RMSNorm`, `LayerNorm`, `Float8CurrentScalingQuantizer`, `MXFP8Quantizer`, `NVFP4Quantizer`)
- **`fla 0.5.2`** (`FusedCrossEntropyLoss`, `fused_kl_div.kl_div_kernel`) & **`FlashInfer 0.6.17`** (`rmsnorm`, `silu_and_mul`, `mxfp8_quantize`, `nvfp4_quantize`)
- **Hand-Tuned `Triton 3.7.1`** (`Liger-GRPO`, `Liger-JSD`, `Liger-mRoPE`, `Liger-GeGLU`) & **`PyTorch 2.13.0+cu130` (`torch.compile` Inductor + `cuBLASLt`)**

## Verification, Hygiene & Timing Rigor Summary

| Gate | Verified Result |
|---|---|
| Formal Verification | **15 / 15 `.gl` files (`gb91..gb105`)**: **332 / 332 VCs `PROVED+GKERNEL`**, `0` open, `0` slow (`--slow-vc-ms 500`), `0 ! Div`, `0` axioms |
| Format & Strict Lint | `./bin/godel fmt --check` (`15/15` canonical) · `./bin/godel lint --strict` (`0` warnings) |
| Native PTX & Spill Gate | `./bin/godel build --target nvptx64-sm103a` -> `ptxas -arch=sm_103a -O3 -v`: **19 / 19 entry functions `0 B` stack, `0 B` spill stores, `0 B` spill loads** |
| Cold-L2 Timing Protocol | `256 MiB` HBM L2 scrub (`L2_SCRUB.zero_()`) + `torch.cuda._sleep(50_000)` before every CUDA hardware event (`ev0..ev1`) median; autotuning & JIT completed during warmup |
| Overall Head-to-Head Standing | **13 / 15 wins (`>= 1.00×`) vs Primary SOTA** (`1.37×` geomean) · **14 / 15 wins vs PyTorch/`torch.compile`** (`2.08×` geomean) |

## Complete Cold-L2 GB300 Results (`gb91..gb105`)

Speedup ratios are `Competitor_us / Godel_us` (**`> 1.00×` means Pure-Gödel is faster**; `< 1.00×` is an honest loss). Throughput shows **TFLOP/s** for `tcgen05` GEMMs (`gb96`, `gb97`, `%` of `2,500 TFLOP/s` BF16 peak) and algorithmic **GB/s** for memory-bound kernels (`%` of `8,000 GB/s` HBM3e peak).

| ID | Deliverable & Shape | Regs | Gödel µs | Throughput | %Roof | Primary SOTA (µs) | **G / Primary** | Runner-Up / Inductor (µs) | **G / 2nd** | MaxErr |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| `gb91` | RMSNorm BF16+FP32w (`[32768, 8192] BF16`) | 64 | 164.22 | **6538 GB/s** | 81.7% | `quack.rmsnorm` (252.74) | **1.54×** | `TE.RMSNorm` (1036.32) | **6.31×** | `0.015625` |
| `gb92` | LayerNorm BF16+FP32wb (`[32768, 8192] BF16`) | 64 | 194.94 | **5508 GB/s** | 68.9% | `quack.layernorm` (325.60) | **1.67×** | `TE.LayerNorm` (1064.96) | **5.46×** | `0.015625` |
| `gb93` | Online Row Softmax BF16 (`[32768, 8192] BF16`) | 56 | 160.10 | **6707 GB/s** | 83.8% | `quack.softmax` (175.10) | **1.09×** | `PyTorch.softmax` (924.13) | **5.77×** | `0.000008` |
| `gb94` | Cross-Entropy Fwd+InPlace Bwd (ls=0.1+z) (`[8192, 128256] BF16`) | 128 | 814.46 | **5160 GB/s** | 64.5% | `FLA.FusedCrossEntropy` (2056.58) | **2.52×** | `quack.cross_entropy(ls=0)` (1737.06) | **2.13×** | `0.000004` |
| `gb95` | Row-Wise Top-K (K=32) BF16 (`[32768, 4096] K=32 BF16`) | 64 | 338.30 | **812 GB/s** | 10.2% | `quack.topk` (289.66) | 0.86× | `PyTorch.topk` (1152.38) | **3.41×** | `0.000000` |
| `gb96` | tcgen05 2-CTA GEMM + GELU (`4096x4096x4096 BF16`) | 34 | 86.40 | **1590.7 TF/s** | 63.6% | `quack.gemm_act` (189.82) | **2.20×** | `cuBLASLt+GELU` (95.62) | **1.11×** | `0.001953` |
| `gb97` | tcgen05 2-CTA GEMM + SwiGLU (`4096x8192x4096->[4096,4096]`) | 64 | 147.87 | **1858.9 TF/s** | 74.4% | `quack.gemm_gated` (258.34) | **1.75×** | `cuBLASLt+silu_and_mul` (159.10) | **1.08×** | `0.000488` |
| `gb98` | TE FP8 Current-Scaling Cast+Amax (`[8192, 8192] BF16->E4M3`) | 33 | 60.80 | **3311 GB/s** | 41.4% | `TE.Float8CurrentScaling` (66.94) | **1.10×** | `torch.compile` (133.09) | **2.19×** | `0.015625` |
| `gb99` | TE MXFP8 Block-32 E8M0 Cast (`[8192, 8192] BF16->MXFP8`) | 46 | 35.20 | **5779 GB/s** | 72.2% | `TE.MXFP8Quantizer` (33.18) | 0.94× | `flashinfer.mxfp8_quantize` (39.33) | **1.12×** | `0.000000` |
| `gb100` | TE NVFP4 Block-16 E4M3 Cast (`[8192, 8192] BF16->NVFP4`) | 48 | 56.74 | **3031 GB/s** | 37.9% | `TE.NVFP4Quantizer` (58.78) | **1.04×** | `flashinfer.nvfp4_quantize(no_amax)` (36.26) | 0.64× | `0.906250` |
| `gb101` | DeepSeek-R1 GRPO Clipped+KL Fwd+Bwd (`[16384, 1024] BF16`) | 48 | 31.10 | **4319 GB/s** | 54.0% | `Triton3.7-LigerGRPO` (33.22) | **1.07×** | `torch.compile` (67.58) | **2.17×** | `0.000000` |
| `gb102` | Generalized JSD (beta=0.5) Fwd+Bwd (`[4096, 65536] BF16`) | 64 | 790.91 | **2036 GB/s** | 25.5% | `Triton3.7-LigerJSD` (1264.00) | **1.60×** | `torch.compile` (1788.80) | **2.26×** | `0.000000` |
| `gb103` | Fused KL-Div Fwd+InPlace Bwd (`[4096, 65536] BF16`) | 57 | 473.70 | **3400 GB/s** | 42.5% | `FLA.FusedKLDivKernel` (549.25) | **1.16×** | `torch.compile` (1206.66) | **2.55×** | `0.000000` |
| `gb104` | Qwen2-VL 3D mRoPE [16,24,24] Q+K (`[8,4096,28+4,128] BF16`) | 48 | 107.04 | **5023 GB/s** | 62.8% | `Triton3.7-LigerMRoPE` (242.34) | **2.26×** | `torch.compile` (169.82) | **1.59×** | `0.015625` |
| `gb105` | Fused GeGLU Fwd+Bwd (Recompute) (`[16384, 14336] BF16`) | 64 | 535.94 | **7012 GB/s** | 87.7% | `Triton3.7-LigerGeGLU` (541.09) | **1.01×** | `torch.compile` (586.75) | **1.09×** | `0.037451` |

## Architectural Highlights & Honest Engineering Notes

- **Single-Pass Register-Resident `Vec4U32` Reductions (`gb91..gb93`):** Each `256`-thread CTA holds all `8,192` BF16 elements of a row (`16 KiB`) in `16` `u32` registers (`4 x ld.global.nc.v4.u32`), avoiding any HBM re-read or shared-memory staging of `x`, with centered 2-stage register variance in `gb92` and 1-barrier Milakov-Gimelshein online `(max, sum_exp2)` combine in `gb93`.
- **2-Pass `red.shared.add.u32` Radix Top-32 (`gb95`):** Bijective order-preserving `u16` key mapping (`gb95_ord16_roundtrip` machine-proved in `gkernel`) + 2-digit `256`-bin shared histogram (`red.shared.add.u32`) + 5-stage Warp-0 `u32` bitonic sort (`32` HW registers, `0 B` spills, `0.000000` error).
- **Persistent `76`-Cluster `cta_group::2` `tcgen05` + 2D TMA (`gb96`, `gb97`):** 7-stage `224 KiB` SMEM pipeline with `SWIZZLE_128B` 2D TMA (`tma_load_2d_2cta`), double-buffered `2 x 256`-col TMEM, Blackwell SFU `tanh.approx.f32` GELU (`gb96`), and register-adjacent `(gate, up)` SwiGLU (`gb97`, eliminating `128 MiB` of pre-activation HBM traffic).
- **Branchless `f32_to_bits` `E8M0` & Hardware `e2m1x8` Casts (`gb98..gb100`):** Exact OCP MXFP8 `ceil(log2(amax / 448)) + 127` in 3 integer ops (`gb99`) and native Blackwell `cvt.rn.satfinite.e2m1x2.f32` (`gb100`), matching NVIDIA `TransformerEngine 2.16.0` dequantized outputs.
- **L1-SMEM Student Caching + Overflow-Proof JSD/KL Distillation (`gb102`, `gb103`):** Caches `student_logits[row]` (`128 KiB`) in L1 Shared Memory on Pass 1 while `teacher_logits[row]` (`19 MiB` active across 152 SMs) stays hot in L2, cutting `student` HBM reads from `2x -> 1x` with `0` materialized `[4096, 65536]` probability tensors. Note on `gb94`: Pure-Gödel and `fla.modules.FusedCrossEntropyLoss` both compute full `label_smoothing=0.1 + z_loss`, whereas `quack.cross_entropy` implements `label_smoothing=0, z_loss=0`.

## Reproducing

```sh
# Fast local verification + PTX 8.8 compilation gate (< 1.5 s):
python3 bench/gb300/p7_quack_te_posttrain/run_p7.py --local-only

# Full locked live GB300 Cold-L2 benchmark + results_p7.json + README.md generation:
python3 bench/gb300/p7_quack_te_posttrain/run_p7.py
```
