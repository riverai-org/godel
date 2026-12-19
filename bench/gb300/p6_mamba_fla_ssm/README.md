# GB300 Pack 6 (`gb76..gb90`): SSM, Mamba-2 & Flash-Linear-Attention Kernels in Pure Gödel vs Upstream

Fifteen real-world state-space / linear-attention kernels written in Gödel (`.gl`), compiled by `./bin/godel build --target nvptx64-sm103a` to PTX 8.8, assembled with `ptxas -arch=sm_103a -O3`, and timed on one NVIDIA GB300 against the actual upstream library functions (`causal_conv1d 1.6.2.post1`, `mamba_ssm 2.3.2.post1`, `fla 0.5.2`) plus PyTorch eager and `torch.compile` (`torch 2.13.0+cu130`, Triton `3.7.1`), all fed the identical tensors.

## Headline

- **13 wins, 0 ties, 2 losses** against the fastest upstream library implementation of each kernel; geomean speedup vs best upstream **1.73x**, vs `torch.compile` **2.63x** (8 kernels where it applies).
- Accuracy: 15/15 kernels within tolerance of an FP32 PyTorch reference of the exact upstream equations (upstream libraries are checked against the same reference; see `max_err` columns).
- Verification: 15/15 files `godel prove --no-cache --strict-slow --slow-vc-ms 500` **100% PROVED+GKERNEL** (1546 VCs, 0 open, 0 slow), `godel fmt --check`, `godel lint --strict` (0 warnings), `0 ! Div`, `0` axioms.
- `ptxas -arch=sm_103a -O3 -v`: **0 B stack / 0 B spill** on every entry (register counts in the table).

## Results (cold L2, median µs; speedup = upstream_µs / Gödel_µs, > 1 means Gödel is faster)

| ID | Kernel & shape | Gödel µs | GB/s | TFLOP/s | % roofline | Best upstream µs (impl) | **vs upstream** | vs torch.compile | Regs | Gödel rel. err | Upstream rel. err |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `gb76` | Causal Conv1d fwd (width 4, bias, SiLU) `x[B16,D4096,L4096] BF16` | 159.7 | 6,722 | 20.16 | 85% HBM (100% of STREAM) | 183.7 (`causal_conv1d`) | **1.15x** | 15.29x | 64 | 3.0e-03 | 3.0e-03 |
| `gb77` | Causal Conv1d decode update `x[B512,D4096], state[B,D,3] BF16` | 12.3 | 2,741 | 2.05 | 35% HBM (41% of STREAM) | 27.6 (`causal_conv1d_update`) | **2.25x** | 3.96x | 58 | 2.8e-03 | 2.8e-03 |
| `gb78` | Mamba-1 selective scan fwd (+z gate) `B8,D2048,L2048,N16 FP32 io / BF16` | 351.2 | 767 | 9.17 | 38% SFU (ex2/lg2/rcp) | 586.9 (`mamba_selective_scan_fn`) | **1.67x** | — | 156 | 2.1e-03 | 2.1e-03 |
| `gb79` | Mamba-2 selective_state_update (decode) `state[B256,H64,P64,N128] FP32` | 160.7 | 6,720 | 4.17 | 85% HBM (100% of STREAM) | 271.3 (`mamba_selective_state_update`) | **1.69x** | 1.63x | 64 | 2.1e-03 | 2.1e-03 |
| `gb80` | Mamba-2 SSD chunk_state (Tensor Core) `B8,nchunks64x256,H64,P64,N64` | 403.5 | 4,200 | 170.31 | 53% HBM (62% of STREAM) | 337.9 (`mamba_chunk_state_fwd`) | 0.84x | 2.87x | 100 | 1.5e-03 | 1.5e-03 |
| `gb81` | Mamba-2 SSD state_passing `states[B8,C128,H64,dim4096] FP32` | 353.3 | 6,103 | 1.52 | 77% HBM (91% of STREAM) | 326.1 (`mamba_state_passing_fwd`) | 0.92x | 6.50x | 56 | 1.7e-07 | 1.7e-07 |
| `gb82` | Gated RMSNorm  rmsnorm(x)*w*silu(z) `[N32768,D4096] BF16` | 126.0 | 6,392 | 10.65 | 81% HBM (95% of STREAM) | 143.4 (`fla_FusedRMSNormGated`) | **1.14x** | 1.24x | 64 | 3.0e-03 | 3.0e-03 |
| `gb83` | Gated DeltaNet fused recurrent fwd `B8,T2048,H32,K128,V128 BF16` | 1,766.4 | 306 | 29.18 | 36.2% FP32 | 5,850.6 (`fla_fused_recurrent_gdn`) | **3.31x** | — | 223 | 2.4e-03 | 2.4e-03 |
| `gb84` | GLA chunked fwd (Tensor Core) `B4,T4096,H16,K128,V128 BF16` | 522.7 | 770 | 41.08 | 1.6% BF16 TC / 10% HBM | 538.3 (`fla_chunk_gla`) | **1.03x** | — | 255 | 4.7e-03 | 4.0e-03 |
| `gb85` | Simple-GLA chunked fwd (Tensor Core) `B4,T8192,H32,K128,V128 BF16` | 639.0 | 1,687 | 134.43 | 5.4% BF16 TC / 21% HBM | 774.1 (`fla_chunk_simple_gla`) | **1.21x** | — | 194 | 4.3e-03 | 4.3e-03 |
| `gb86` | RetNet chunked retention fwd (Tensor Core) `B4,T8192,H32,K128,V128 BF16` | 507.0 | 2,118 | 169.42 | 6.8% BF16 TC / 27% HBM | 942.2 (`fla_chunk_retention`) | **1.86x** | — | 182 | 3.5e-03 | 3.5e-03 |
| `gb87` | RWKV-6 fused recurrent fwd `B8,T2048,H32,K64,V64 BF16` | 580.6 | 578 | 18.49 | 23.0% FP32 | 2,726.9 (`fla_fused_recurrent_rwkv6`) | **4.70x** | — | 128 | 3.3e-03 | 3.3e-03 |
| `gb88` | L2Norm fwd + bwd (fused) `[N65536,D128] BF16` | 17.4 | 3,855 | 3.85 | 49% HBM (57% of STREAM) | 19.5 (`fla_l2norm_fwd+bwd`) | **1.12x** | 0.94x | 32 | 2.0e-03 | 2.2e-03 |
| `gb89` | RWKV token-shift channel mix `[B16,T4096,D4096] BF16` | 159.7 | 6,722 | 5.04 | 85% HBM (100% of STREAM) | 814.1 (`fla_token_shift+addcmul`) | **5.10x** | 1.04x | 63 | 2.8e-03 | 5.6e-03 |
| `gb90` | Based 2nd-order Taylor linear attn `B8,T4096,H16,D16,V64 BF16` | 388.0 | 432 | 109.91 | 4.4% BF16 TC / 6% HBM | 1,071.1 (`fla_fused_chunk_based`) | **2.76x** | — | 254 | 2.7e-03 | 5.6e-03 |

Full per-implementation numbers (median / min / p90, host enqueue time and the spin actually used, max / mean / relative error, cosine similarity) are in [`results_p6.json`](results_p6.json).

## Every implementation timed

| ID | Implementation | median µs | Gödel speedup | rel. max err |
|---|---|---:|---:|---:|
| `gb76` | Pure-Godel PTX | 159.7 | — | 3.0e-03 |
| `gb76` | causal_conv1d 1.6.2 (Tri Dao CUDA) | 183.7 | 1.15x | 3.0e-03 |
| `gb76` | PyTorch eager (cuDNN F.conv1d) | 2,801.7 | 17.54x | 3.1e-03 |
| `gb76` | torch.compile (Inductor) | 2,442.4 | 15.29x | 5.6e-03 |
| `gb77` | Pure-Godel PTX | 12.3 | — | 2.8e-03 |
| `gb77` | causal_conv1d 1.6.2 (Tri Dao CUDA) | 27.6 | 2.25x | 2.8e-03 |
| `gb77` | PyTorch eager (causal_conv1d_update_ref) | 63.5 | 5.18x | 3.1e-03 |
| `gb77` | torch.compile (Inductor) | 48.6 | 3.96x | 4.8e-03 |
| `gb78` | Pure-Godel PTX | 351.2 | — | 2.1e-03 |
| `gb78` | mamba_ssm 2.3.2 selective_scan_fn (CUDA selective_scan_cuda) | 586.8 | 1.67x | 2.1e-03 |
| `gb78` | PyTorch eager (selective_scan_ref, L-step loop) | 207,642.9 | 591.19x | 3.9e-03 |
| `gb79` | Pure-Godel PTX | 160.7 | — | 2.1e-03 |
| `gb79` | mamba_ssm 2.3.2 selective_state_update (Triton) | 271.3 | 1.69x | 2.1e-03 |
| `gb79` | PyTorch eager (selective_state_update_ref) | 2,156.6 | 13.42x | 7.8e-03 |
| `gb79` | torch.compile (Inductor) | 262.2 | 1.63x | 3.5e-03 |
| `gb80` | Pure-Godel PTX (mma.sync BF16) | 403.5 | — | 1.5e-03 |
| `gb80` | mamba_ssm 2.3.2 _chunk_state_fwd (Triton tl.dot) | 337.9 | 0.84x | 1.5e-03 |
| `gb80` | PyTorch eager (chunk_state_ref, BF16 einsum) | 6,036.2 | 14.96x | 7.4e-03 |
| `gb80` | torch.compile (Inductor) | 1,158.2 | 2.87x | 2.7e-03 |
| `gb81` | Pure-Godel PTX | 353.3 | — | 1.7e-07 |
| `gb81` | mamba_ssm 2.3.2 _state_passing_fwd (Triton) | 326.0 | 0.92x | 1.7e-07 |
| `gb81` | PyTorch eager (state_passing_ref, einsum) | 3,117.8 | 8.83x | 3.2e-06 |
| `gb81` | torch.compile (Inductor) | 2,298.1 | 6.50x | 3.5e-06 |
| `gb82` | Pure-Godel PTX | 126.0 | — | 3.0e-03 |
| `gb82` | mamba_ssm 2.3.2 layernorm_gated.rmsnorm_fn (Triton) | 152.6 | 1.21x | 3.0e-03 |
| `gb82` | fla 0.5.2 FusedRMSNormGated (Triton) | 143.4 | 1.14x | 3.0e-03 |
| `gb82` | PyTorch eager (rms_norm_ref) | 2,092.0 | 16.61x | 3.0e-03 |
| `gb82` | torch.compile (Inductor) | 156.7 | 1.24x | 3.0e-03 |
| `gb83` | Pure-Godel PTX | 1,766.4 | — | 2.4e-03 |
| `gb83` | fla 0.5.2 fused_recurrent_gated_delta_rule (Triton) | 5,850.6 | 3.31x | 2.4e-03 |
| `gb83` | PyTorch eager (fla naive_recurrent_gated_delta_rule) | 598,470.1 | 338.81x | 0.0e+00 |
| `gb84` | Pure-Godel PTX (fused, mma.sync BF16) | 522.7 | — | 4.7e-03 |
| `gb84` | fla 0.5.2 chunk_gla (Triton) | 538.3 | 1.03x | 4.0e-03 |
| `gb84` | PyTorch eager (chunked FP32 reference) | 38,639.4 | 73.92x | 0.0e+00 |
| `gb85` | Pure-Godel PTX (fused, mma.sync BF16) | 639.0 | — | 4.3e-03 |
| `gb85` | fla 0.5.2 chunk_simple_gla (Triton, 3 kernels) | 774.1 | 1.21x | 4.3e-03 |
| `gb85` | PyTorch eager (fla naive_chunk_simple_gla, FP32) | 43,458.4 | 68.01x | 0.0e+00 |
| `gb86` | Pure-Godel PTX (fused, mma.sync BF16) | 507.0 | — | 3.5e-03 |
| `gb86` | fla 0.5.2 chunk_retention (Triton) | 942.2 | 1.86x | 3.5e-03 |
| `gb86` | PyTorch eager (chunked FP32, fixed gamma) | 44,109.3 | 87.00x | 0.0e+00 |
| `gb87` | Pure-Godel PTX | 580.6 | — | 3.3e-03 |
| `gb87` | fla 0.5.2 fused_recurrent_rwkv6 (Triton) | 2,726.9 | 4.70x | 3.3e-03 |
| `gb87` | PyTorch eager (fla naive_recurrent_rwkv6) | 245,924.6 | 423.54x | 3.3e-03 |
| `gb88` | Pure-Godel PTX | 17.4 | — | 2.0e-03 |
| `gb88` | fla 0.5.2 l2norm_fwd + l2norm_bwd (Triton) | 19.5 | 1.12x | 2.2e-03 |
| `gb88` | PyTorch eager | 216.2 | 12.42x | 2.0e-03 |
| `gb88` | torch.compile (Inductor) | 16.4 | 0.94x | 2.0e-03 |
| `gb89` | Pure-Godel PTX | 159.7 | — | 2.8e-03 |
| `gb89` | fla 0.5.2 token_shift (Triton) + torch.addcmul | 814.1 | 5.10x | 5.6e-03 |
| `gb89` | PyTorch eager | 1,545.9 | 9.68x | 5.6e-03 |
| `gb89` | torch.compile (Inductor) | 166.9 | 1.04x | 2.8e-03 |
| `gb90` | Pure-Godel PTX (fused chunked, mma.sync BF16) | 388.0 | — | 2.7e-03 |
| `gb90` | fla 0.5.2 fused_chunk_based (Triton) | 1,071.1 | 2.76x | 5.6e-03 |
| `gb90` | PyTorch eager (fla naive_parallel_based, quadratic) | 12,337.2 | 31.79x | 4.8e-03 |

## Kernel designs

- **`gb76` Causal Conv1d fwd (width 4, bias, SiLU)** — warp-per-row sweep, 4 x 16 B loads in flight per lane, 3-token halo via `shfl.sync.up/idx` (zero halo re-reads).
- **`gb77` Causal Conv1d decode update** — 8 channels / thread so the 8 x 3 BF16 state slice is exactly three 16 B vectors; bit-exact 16-bit lane shuffles for the shift.
- **`gb78` Mamba-1 selective scan fwd (+z gate)** — 1 thread = 1 channel with all 16 FP32 states in registers for L = 2048; 32-step blocks prefetched into registers and transposed into double-buffered SMEM. *Note:* torch.compile omitted: selective_scan_ref is a 2048-step Python loop (graph unrolls).
- **`gb79` Mamba-2 selective_state_update (decode)** — CTA per head, warp per 8 state rows, 8 x 512 B evict-first row loads in flight, transposing butterfly reduction (11 shuffles for 8 rows).
- **`gb80` Mamba-2 SSD chunk_state (Tensor Core)** — mma.sync m16n8k16: x^T A-fragments from paired `ldmatrix.x2.trans`, B scaled by exp(min(dA_last - dA, 0)) * dt and rounded to BF16 like upstream.
- **`gb81` Mamba-2 SSD state_passing** — 16 channels / thread, state in FP32 registers across 128 chunks, per-thread `cp.async` 3-slot SMEM ring keeps the next two chunks in flight, decays cached in SMEM.
- **`gb82` Gated RMSNorm  rmsnorm(x)*w*silu(z)** — CTA per row, single HBM pass of x (kept packed in registers across the block reduction).
- **`gb83` Gated DeltaNet fused recurrent fwd** — lane-local K = 128 state column (32 Vec4F32), lazy-decay scalar (`S = c R`) => 3 FMAs / element / step, fused update + o + next-step dot sweep, cp.async 8-step staging. *Note:* torch.compile omitted: reference is a 2048-step Python loop.
- **`gb84` GLA chunked fwd (Tensor Core)** — fused single kernel: in-SMEM gate cumsum, fla-style per-16-row reference decays folded into BF16 tiles, intra P on Tensor Cores, state S^T in accumulator registers. *Note:* GLA gates: logsigmoid(x) / 16 (fla GLA layer gate_logit_normalizer = 16); torch.compile omitted (64-iteration Python loop).
- **`gb85` Simple-GLA chunked fwd (Tensor Core)** — fused single kernel: S^T lives in mma.sync accumulators (== B-fragment layout of S), P = QK^T * 2^(Gi-Gj) once per chunk, 2-stage cp.async. *Note:* torch.compile omitted: chunked reference is a 128-iteration Python loop.
- **`gb86` RetNet chunked retention fwd (Tensor Core)** — gb85 structure with the per-head fixed RetNet decay (G_i = (i+1) * log2 gamma_h computed in-kernel). *Note:* torch.compile omitted: chunked reference is a 128-iteration Python loop.
- **`gb87` RWKV-6 fused recurrent fwd** — lane-local K = 64 state column, bonus term factorized to one warp-uniform scalar per step, cp.async 8-step staging. *Note:* torch.compile omitted: reference is a 2048-step Python loop.
- **`gb88` L2Norm fwd + bwd (fused)** — half-warp per 256 B row (two `shfl.sync.bfly` half-warp reductions), fwd + bwd from the same registers (y never round-trips HBM): 64 MiB vs 80 MiB upstream.
- **`gb89` RWKV token-shift channel mix** — 16-token strips per thread, 17 x 16 B loads in flight, previous row carried in registers.
- **`gb90` Based 2nd-order Taylor linear attn** — fused chunked Taylor features (288-wide phi) with the normalizer as an extra value column; 80 x 288 state in accumulator registers.

## Honest losses & caveats

- **`gb80`** loses to `mamba_chunk_state_fwd`: 403.5 µs vs 337.9 µs (0.84x) — the upstream Triton `_chunk_state_fwd` kernel is lowered by Triton 3.7 to Blackwell `tcgen05.mma` (verified: the cached PTX of 4 of its 5 autotune configs contains `tcgen05.mma`), while this Gödel kernel uses warp-level `mma.sync.m16n8k16`; at 170 TFLOP/s the 68.7 GFLOP chunk-state contraction is bound by `mma.sync` issue + `ldmatrix` traffic, not HBM (a `tcgen05` port with MN-major SMEM descriptors is the follow-up). Three pipeline variants were measured (single 256-token stage 409 µs, 2-stage 64-token `cp.async` 403 µs, 3-slot ring + register-prefetched `B` 455 µs).
- **`gb81`** loses to `mamba_state_passing_fwd`: 353.3 µs vs 326.1 µs (0.92x) — a pure 2 GiB streaming scan (6.0 TB/s vs Triton's 6.6 TB/s): the FP32 state of all 524,288 16-byte lanes must stay resident (`3449` lanes / SM), which caps per-SM loads in flight at ~2 chunks; Triton's software-pipelined loop keeps slightly more bytes in flight. Measured variants: register double-unroll 357 µs, `cp.async` 3-slot ring 351 µs, load-balanced 608-CTA persistent grid 383 µs.
- **`gb88`** is 0.94x of `torch.compile` — against `torch.compile` only: the fused 64 MiB pass runs at 3.9 TB/s and both are launch/ramp-latency dominated at ~17 µs (three CTA shapes measured: 17.4 / 18.4 / 17.4 µs); Gödel still beats fla's two-kernel `l2norm_fwd + l2norm_bwd`.
- `gb89`: fla's `token_shift` only returns `delta = x[t-1] - x[t]`; the RWKV mix `x + mu * delta` needs a second PyTorch kernel. The fair fused competitor is `torch.compile` of the whole expression (listed).
- `gb88`: Gödel fuses `l2norm_fwd` + `l2norm_bwd` into one pass and computes `dx` from FP32 `y` (upstream re-reads the BF16-rounded `y`), so it moves 64 MiB instead of 80 MiB.
- `gb83` / `gb84` / `gb85` / `gb86` / `gb87` / `gb90`: upstream fla returns outputs only (`output_final_state=False` here as well); `q`, `k` are pre-L2-normalized for GDN (`use_qk_l2norm_in_kernel=False`).
- `gb84` uses fla's sub-chunk reference-decay factorization (references every 16 rows, at the middle row); like upstream's BF16 `q~`, `k~` tiles, factors are bounded by 8 steps of decay, exact for any gate with `|sum of 8 log-gates| < 87` (always true for GLA's normalized log-sigmoid gates).
- Tensor Core kernels use warp-level `mma.sync.m16n8k16` (BF16 -> FP32), not `tcgen05`; % roofline is reported against the 2.5 PFLOP/s dense `tcgen05` peak and is therefore conservative.
- GB300 L2 is 129.25 MiB: every timing is cold (256 MiB scrub per iteration), so small working sets (`gb77`, `gb88`) are measured from HBM, not L2.

## Methodology

- Protocol: identical seeded tensors for every impl; per timed iteration: 256 MiB L2 scrub, torch.cuda._sleep(max(50k cycles, 3x measured host enqueue)) before the start event, CUDA events; 10 warmup + 50 timed, median.
- HBM roofline: 7.93 TB/s theoretical; 'STREAM' = 6.73 TB/s, the best cold-L2 STREAM triad measured on this GB300. SFU roofline (`gb78`): 5.03 T ex2/lg2/rcp per s.
- Every live run executes inside `` on `gb300-gpu-node`; remote scratch dirs `/tmp/godel_p6_*` are removed on exit.
- Gödel kernels are launched through the CUDA driver API (`cuModuleLoadData` + `cuLaunchKernel` via ctypes) on torch's current stream, on the same tensors as the upstream calls.
- Upstream sources were read from the packages installed on the devbox and each Gödel kernel implements the exact upstream recurrence / chunk equations (documented in each `.gl` header); the FP32 references are fla's / mamba's own naive implementations where they exist in FP32 (`naive_recurrent_gated_delta_rule`, `naive_chunk_simple_gla`, `naive_parallel_based`) or direct transcriptions of the upstream math.

## Reproduce

```sh
python3 bench/gb300/p6_mamba_fla_ssm/run_p6.py --local-only   # fmt / lint / prove / PTX build only
python3 bench/gb300/p6_mamba_fla_ssm/run_p6.py                # + ptxas audit + locked GB300 run -> results_p6.json, README.md
```
