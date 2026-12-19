# Gödel NVIDIA GB300 (`sm_103a`) 120-Deliverable GPU Benchmark Suite

Pure-Gödel GPU benchmark and formal verification suite targeting **NVIDIA GB300 (`sm_103a`, PTX ISA 8.8, 152 SMs, 129.25 MiB L2, 228 KiB SMEM/SM, 8.0 TB/s HBM3e)** across 120 deliverables (`gb01..gb120`, Packs 1–8), compiled directly via `./bin/godel build --target nvptx64-sm103a` with **`6,333` proved obligations (`0 ! Div`, `0` axioms)** and **`0 B` stack / spill bytes** under `ptxas -arch=sm_103a -O3 -v`.

---

## Cold-L2 Scoreboard (`256 MiB` L2 Scrub + Pre-Event GPU Spin)

### Part I — 60 Open-Source Library Kernels (`gb61..gb120`, Packs 5–8)

Benchmarked 1:1 on identical tensors, layouts, and semantics against upstream Python/C++/CUDA/CuTe-DSL libraries (`torch.cuda._sleep(50_000)` before the start `cudaEvent` so Python enqueue overhead is excluded):

| Pack | Range | Upstream Open-Source Competitors | Obligations | **Gödel vs Upstream SOTA** | **Gödel vs `torch.compile`** |
|---|---|---|---|---:|---:|
| **[Pack 5](p5_flash_attn_flashinfer/README.md)** | `gb61..gb75` (15) | `flash_attn` 2.7.4 (FA2), `flash_attn.cute` (FA4 Blackwell), `FlashInfer` 0.6.17, `cuDNN` SDPA | `837/837` | **`1.123×`** | **`3.389×`** |
| **[Pack 6](p6_mamba_fla_ssm/README.md)** | `gb76..gb90` (15) | `mamba_ssm` 2.3.2, `causal_conv1d` 1.6.2, `fla` 0.5.2 | `1,546/1,546` | **`1.727×`** (`13/15` wins) | **`2.626×`** |
| **[Pack 7](p7_quack_te_posttrain/README.md)** | `gb91..gb105` (15) | `quack` 0.5.0 (CuTe-DSL `sm100`), NVIDIA `TransformerEngine` 2.16, `fla.modules`, `Triton 3.7` Liger | `332/332` | **`1.371×`** (`13/15` wins) | **`2.079×`** |
| **[Pack 8](p8_pytorch_aten_vision_sci/README.md)** | `gb106..gb120` (15) | `PyTorch 2.13` ATen CUDA, `torchvision.ops` 0.28, `cuDNN` 9.21, `cuFFT`, `CUB` | `336/336` | **`2.396×`** (`14/15` wins) | **`1.705×`** |
| **All-60 OSS Geomean** | **`gb61..gb120` (60)** | **All Upstream Open-Source Libraries** | **`3,051/3,051`** | **`1.589×`** (`47/60` wins, `4` ties) | **`2.370×`** |

### Part II — 60 Core Blackwell `tcgen05`, Non-LLM & Pipeline Deliverables (`gb01..gb60`, Packs 1–4)

| Pack | Range | Obligations | Headline Cold-L2 Ratios |
|---|---|---:|---|
| **[Pack 1: Naive AutoLift + Idiomatic](p1_naive_vs_idiomatic/README.md)** | `gb01..gb15` (15) | `387/387` | Naive AutoLift **`1.914×` vs `nvcc 13.1`**; Idiomatic **`1.164×` vs `Triton 3.7`**, **`2.089×` vs `PyTorch`** |
| **[Pack 2: 2-SM `cta_group::2` `tcgen05` & 2D TMA](p2_blackwell_tcgen05_tma/README.md)** | `gb16..gb30` (15) | `902/902` | **`4.217×` vs `nvcc`**, **`1.561×` vs `Triton 3.7`**, **`1.108×` vs `cuBLASLt` / `CUTLASS 4.5` / `FlashInfer`** |
| **[Pack 3: Non-LLM Domains](p3_non_llm_domains/README.md)** | `gb31..gb45` (15) | `833/833` | **`1.062×` vs `nvcc 13.1` (`12/15` wins)**, **`2.243×` vs `Triton 3.7`**, **`3.310×` vs `CUB` / `cuSPARSE` / `cuFFT`** |
| **[Pack 4: Connected Multi-Stage Pipelines](p4_connected_pipelines/README.md)** | `gb46..gb60` (15) | `1,160/1,160` | **`2.724×` vs Unfused `nvcc`**, **`1.375×` vs Fused `nvcc`**, **`2.452×` vs `Triton 3.7`**, **`5.232×` vs `torch.compile`** |

## Reproducing

```sh
python3 bench/gb300/run_gb300_suite.py --summary
python3 bench/gb300/run_gb300_suite.py --local-only
python3 bench/gb300/run_gb300_suite.py --pack p5 --live
```
