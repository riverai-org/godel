# GB300 Pack 8 (`gb106..gb120`): 15 Formally Verified Pure-Gödel PyTorch ATen, TorchVision, cuDNN, cuFFT & CUB Benchmarks

Head-to-head **100% Pure-Gödel (`nvptx64-sm103a`)** evaluation of 15 challenging vision, normalization, sparse recsys/GNN, optimizer, search, and signal-processing kernels on **NVIDIA GB300** (`sm_103a`) against upstream **PyTorch 2.13 ATen CUDA**, **TorchVision 0.28 C++/CUDA**, **cuDNN 9**, **cuFFT**, and **`torch.compile` (Triton 3.7.1)**.

## Hardware, Formal Verification & Cold-L2 Benchmarking Protocol

| Gate / Parameter | Verified / Measured Value |
|---|---|
| GPU | **NVIDIA GB300** (`sm_103a`, `152` SMs, `8,000 GB/s` HBM3e, `2,500 TF/s` BF16 TC, `1,250 TF/s` TF32 TC) |
| Upstream Stack | PyTorch `2.13.0+cu130`, TorchVision `0.28.0+cu130`, cuDNN `92101`, cuFFT, CUB |
| Formal Verification | **15 / 15 `.gl` files**: **336 / 336 VCs `PROVED+GKERNEL`**, `0` open, `0` slow (`--slow-vc-ms 500`), `0 ! Div`, `0` axioms |
| Static Hygiene | `godel fmt --check` (`15/15` canonical) · `godel lint --strict` (`0` warnings) |
| Native PTX + `ptxas` Audit | `./bin/godel build --target nvptx64-sm103a` + `ptxas -arch=sm_103a -O3 -v`: **19 / 19 entry functions `0 B` stack / `0 B` spills** |
| Cold-L2 Timing Protocol | **256 MiB L2 cache scrub** + `torch.cuda._sleep(50_000)` before every timed CUDA-event iteration (launch latency hidden) |
| Head-to-Head Summary | **2.40×** geomean speedup vs Upstream (`14/15` wins/ties) · **1.71×** geomean vs `torch.compile` (`6/8` wins/ties) |

## Cold-L2 GB300 Results Table (`gb106..gb120`)

Speedup ratios `> 1.00×` mean **Pure-Gödel is faster** (`Baseline µs / Gödel µs`). `%Roof` is `%` of effective GB300 hardware roofline `min(Compute_Peak, 8000 GB/s * AI)`.

| ID | Deliverable & Shape | Regs | Gödel µs | Upstream Baseline (µs) | `torch.compile` µs | Gödel GB/s | Gödel TF/s | %Roof | **vs Base** | **vs Compile** | MaxErr |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `gb106` | ConvNeXt 7x7 Depthwise Conv2d (`[32,768,56,56] k=7 g=768 FP32`) | 51 | **293.50** | 2051.46 *(cuDNN 9 (F.conv2d))* | 1445.89 | 2101.2 | 25.73 | 34.3% | **6.99×** | **4.93×** | `0.00e+00` |
| `gb107` | Implicit-GEMM 3x3 Conv2d TC (`[16,256,56,56]->256 k=3 BF16`) | 128 | **264.58** | 80.26 *(cuDNN 9 (F.conv2d))* | 125.66 | 198.7 | 223.72 | 8.9% | 0.30× | 0.47× | `3.12e-02` |
| `gb108` | 2D Bilinear grid_sample (`[32,128,256,256] + grid FP32`) | 108 | **1218.94** | 1907.07 *(ATen (F.grid_sample))* | 1376.22 | 1775.5 | 1.76 | 22.2% | **1.56×** | **1.13×** | `4.77e-07` |
| `gb109` | Mask R-CNN RoIAlign 7x7 (`[16,256,128,128] 65536 RoIs FP32`) | 124 | **8466.85** | 19413.03 *(torchvision.ops.roi_align)* | — | 420.2 | 3.11 | 5.2% | **2.29×** | — | `2.12e-05` |
| `gb110` | DCNv2 Deformable Conv2d 3x3 (`[16,128,64,64] k=3 off+mask TF32`) | 80 | **421.25** | 479.23 *(torchvision.ops.deform_conv2d)* | — | 177.5 | 47.31 | 3.8% | **1.14×** | — | `2.91e-04` |
| `gb111` | NMS 64x64 IoU Bitmask + Sweep (`16,384 boxes + scores IoU=0.5`) | 32 | **2212.26** | 8643.52 *(torchvision.ops.nms)* | — | 15.3 | 0.73 | 1.0% | **3.91×** | — | `0.00e+00` |
| `gb112` | Fused GroupNorm(32) + SiLU (`[32,512,64,64] G=32 BF16`) | 53 | **64.00** | 397.70 *(ATen (group_norm+silu))* | 157.66 | 4194.3 | 10.49 | 52.4% | **6.21×** | **2.46×** | `6.25e-02` |
| `gb113` | LayerNorm Backward (dx,dw,db) (`[32768,4096] FP32`) | 128 | **261.54** | 634.30 *(ATen (native_layer_norm_bwd))* | 317.15 | 6159.5 | 6.16 | 77.0% | **2.43×** | **1.21×** | `1.22e-04` |
| `gb114` | DLRM EmbeddingBag Sum (`tbl[1M,128] 262K bagsx32 FP32`) | 39 | **571.81** | 3630.46 *(ATen (F.embedding_bag))* | 3666.94 | 7867.0 | 1.88 | 98.3% | **6.35×** | **6.41×** | `1.14e-05` |
| `gb115` | GNN scatter_reduce / index_add_ (`src[8.39M,32]->out[262K,32] FP32`) | 64 | **250.24** | 1051.04 *(ATen (index_add_/scatter))* | — | 8849.9 | 1.07 | 110.6% | **4.20×** | — | `8.34e-07` |
| `gb116` | Batched L2 torch.cdist (`[16,2048,256]x[16,2048,256] TF32`) | 128 | **279.07** | 555.42 *(ATen (torch.cdist))* | 258.08 | 1202.4 | 124.08 | 15.0% | **1.99×** | 0.92× | `6.05e-03` |
| `gb117` | 2D Row-Wise Inclusive cumsum (`[32768,4096] dim=1 FP32`) | 40 | **158.11** | 485.76 *(ATen CUB (torch.cumsum))* | 241.66 | 6791.0 | 0.85 | 84.9% | **3.07×** | **1.53×** | `6.48e-05` |
| `gb118` | Fused AdamW (amsgrad=True) (`67,108,864 params (5xFP32)`) | 62 | **348.58** | 425.98 *(ATen (_fused_adamw_))* | — | 6930.8 | 2.69 | 86.6% | **1.22×** | — | `4.77e-07` |
| `gb119` | SMEM Branchless bucketize (`67.1M queries in 2048 bounds`) | 32 | **258.43** | 827.78 *(ATen (torch.bucketize))* | — | 3116.2 | 2.86 | 39.0% | **3.20×** | — | `0.00e+00` |
| `gb120` | Batched 2048-pt 1D C2C FFT (`[131072,2048] complex64 (2 GiB)`) | 37 | **813.63** | 1234.34 *(cuFFT (torch.fft.fft))* | — | 5278.8 | 18.15 | 66.0% | **1.52×** | — | `9.54e-06` |

## Additional Sub-Variant Breakdowns & Honest Engineering Notes

- **`gb106` (`ConvNeXt 7×7 Depthwise Conv2d`):** Full-channel `62×64` `.shared` halo caching + 4-pixel horizontal register sliding window (`293.50 µs`, **`6.99×`** vs `cuDNN 9`, **`4.93×`** vs `torch.compile`, `max_err = 0.00`).
- **`gb107` (`Implicit-GEMM 3×3 Conv2d BF16 TC` — Honest Loss Analysis):** 8-channel `10×12` `.shared` halo tiling + `cp.async` lifted Pure-Gödel warp-level `mma.sync.m16n8k16` from `491.94 → 264.58 µs` (`223.72 TFLOP/s`), vs closed-source `cuDNN 9` `tcgen05` 2D-TMA/Winograd SASS (`80.26 µs`, `0.30×`) and `torch.compile` (`125.66 µs`, `0.47×`).
- **`gb110` (`torchvision.ops.deform_conv2d`):** Eliminating upstream's `604 MiB` global `im2col` HBM round-trip via conflict-free 8-plane SoA descriptors + 3-CTA/SM `cp.async` TF32 `mma.sync` reaches `421.25 µs` (**`1.14×`** vs TorchVision FP32 `479.23 µs` / TF32 `479.23 µs`, `max_err = 2.91e-04`).
- **`gb111` (`torchvision.ops.nms`, `16,384` boxes):** Pure-Gödel 3-stage pipeline (in-SMEM `128 KiB` stable descending Bitonic sort + `64×64` SMEM IoU bitmask + `256`-thread 4-bit-MLP parallel wavefront sweep) produces **`exact_match = True`** (`7714` kept boxes, `0` index discrepancy vs `torchvision.ops.nms`, **`3.91×`** faster).
- **`gb113` (`LayerNorm` Backward `[32768, 4096]`):** Persistent single-HBM-pass kernel (`1.50 GiB` HBM traffic vs ATen's `2.50 GiB` 2-pass `dx` + `gamma_beta_backward`) with register-resident `dw, db` flushed once per CTA via hardware `red.global.add.f32` (`err_dx=4.77e-07, err_dw=1.22e-04, err_db=1.22e-04`).
- **`gb115` (`scatter_reduce` / `index_add_`):** Pure-Gödel `red.global.add.f32` + `Warp.shfl_idx` (`250.24 µs`) vs ATen `index_add_` (`1874.34 µs`, **`7.49×`**) and ATen `scatter_reduce_` (`1051.04 µs`, **`4.20×`**). Note: nominal algorithmic byte rate (`8849.9 GB/s`) exceeds `8,000 GB/s` HBM3e because `out_sum[262144, 32]` (`32 MiB`) stays resident in GB300's L2 cache under hardware ROP reductions while `src` (`1.0 GiB`) streams from HBM3e (`~4.58 TB/s` true HBM read).
- **`gb116` (`torch.cdist` `[16, 2048, 256]`):** Single-kernel fused FP32-norm + `75 KiB` double-buffered `cp.async` TF32 `mma.sync` (`279.07 µs`) beats ATen `torch.cdist` default FP32 (`558.46 µs`) and TF32 (`555.42 µs`) by **`1.99×`**, and reaches `0.92×` of `torch.compile` (`258.08 µs`).
- **`gb119` (`torch.bucketize` `67.1M` queries):** Multi-scale `.shared` bank dispersion `slot(i) = i + (i>>3) + (i>>6) + (i>>9)` + top-3-level register hoisting (`258.43 µs` `int64`, `237.95 µs` `int32`) beats ATen `torch.bucketize` (`827.78 µs` `int64`, `819.62 µs` `int32`) by **`3.20×`** (`int64`) / **`3.44×`** (`int32`) with `0` bucket mismatches.
- **`gb120` (`cuFFT` 2048-pt Batched 1D C2C FFT, `2 GiB`):** Mixed-radix `8×8×8×4` in-order Stockham autosort (`3` `Block.sync()` barriers, `33`-stride bank-conflict-free `.shared` planes, `.cs` streaming `v2` stores) runs in **`813.63 µs` (`5278.8 GB/s`)**, beating NVIDIA **`cuFFT`** (`1234.34 µs`) by **`1.52×`** (`max_err = 9.54e-06`).

## Reproducing

```sh
# Local static verification + PTX 8.8 spill audit only:
python3 bench/gb300/p8_pytorch_aten_vision_sci/run_p8.py --local-only

# Full locked GB300 hardware execution + results_p8.json + README.md generation:
python3 bench/gb300/p8_pytorch_aten_vision_sci/run_p8.py
```
