# `demos/llm_infer` — Verified Zero-`NaN` NEON `Simd 4 f32` + Multicore `Task.par_for_mut` Transformer Inference Engine

A reference-grade, formally verified Llama-2-style Transformer inference engine written in idiomatic Godel 1.0 demonstrating how Godel eliminates the three classic ML systems failure modes:
1. **Silent `NaN` / `Inf` propagation** — machine-checked max-subtracted Softmax (`x_i - max_x <= 0`, `sum_exp >= exp(0) = 1 > 0`) and RMSNorm (`mean_sq + eps >= eps > 0`) invariants, zero-`libm` bit-deterministic `FiniteF64` math (`std.math`), `FiniteF64` total-order greedy `argmax`, and finiteness-enforced `.gllm` weight loading.
2. **Tensor shape & KV-cache out-of-bounds bugs** — machine-checked 4-D KV-cache `(layer, pos, head, d)` bounds, head-slice bounds, causal read safety (`t <= pos`), and position disjointness in `gkernel`, plus compiler-verified zero-padding `@[repr(C)] ModelHeader` (`FromBytes`, `AsBytes`, `std.wire.LeU32`).
3. **Non-deterministic multi-threaded reduction** — row-parallel NEON `Simd 4 f32` (`ldr q` + `fmla .4s` + `faddp`) matrix-vector multiplication over `Task.par_for_mut` (Chase-Lev work-stealing pool) that produces **100% bit-identical (`0` ULP) logits and tokens** across 1-worker and 8-worker execution.

## Architecture

| File | Role |
|---|---|
| [`spec.gl`](spec.gl) | `gkernel`-checked formal proofs (`335/335` obligations, `0` open): 32-byte zero-padding `@[repr(C)] ModelHeader` (`"GLLM"`, `LeU32`, `deriving Eq, FromBytes, AsBytes`), 4-D KV-cache bounds & causal disjointness (`kv_offset_in_bounds`, `kv_head_slice_in_bounds`, `kv_causal_read_in_bounds`, `kv_pos_disjoint`), row-major matvec disjointness (`stride_rows_disjoint`, `matvec_row_offset`), zero-`NaN` Softmax (`verified_argmax_i64`, `sum_exp_spec_ge_one`, `softmax_zero_nan_invariant`), and zero-`NaN` RMSNorm (`sum_sq_spec_nonneg`, `rmsnorm_denom_pos`). |
| [`neon_par.gl`](neon_par.gl) | Zero-capture raw-pointer bridge for hardware ARMv8-A NEON 8-wide unrolled `dot_f32_neon` (`ldr q` + `fmla .4s` + `faddp`) inside `Task.par_for_mut` worker fibers, bit-identical (`0` ULP) to `std.simd_vec.dot_f32_neon`. |
| [`kernels.gl`](kernels.gl) | Exact IEEE-754 `f32 <-> f64` bit conversions, scalar / NEON / 8-core `Task.par_for_mut` `matvec`, zero-`NaN` `rmsnorm_f32` (`l2_norm_sq_f32` + `Math.sqrt`), zero-`NaN` `softmax_f32` (`FiniteF64.lt` + `Math.exp`), RoPE (`Math.sin`/`Math.cos`), SwiGLU (`silu_mul_f32`), lawful `FiniteF64` `argmax_f32_lawful`, and seeded `Xoshiro256++` (`std.rand.Rng`) categorical sampling. |
| [`model.gl`](model.gl) | Lossless 128-token BPE tokenizer (96 ASCII/newline base tokens + 31 greedy BPE merge rules), procedural deterministic weight generator (`init_procedural_model`, zero external weight downloads), `.gllm` binary codec (`save_gllm_bytes`, `load_gllm_into`) rejecting corrupt headers and `NaN`/`Inf` weights, and zero-per-token-allocation effect-polymorphic Llama-2 forward pass (`forward_step_with`, `generate_tokens`). |
| [`main.gl`](main.gl) | Native AArch64 CLI supporting `selftest`, `bench`, and `all` with first-class `f"..."` formatting and certified static stack (`17,920 B < 131,072 B`). |

## Binary `.gllm` Format (`@[repr(C)]`, Zero Padding)

`ModelHeader` is a fixed 32-byte little-endian header (`magic = 0x474C4C4D` `"GLLM"`, `version = 1`, `dim`, `hidden_dim`, `n_layers`, `n_heads`, `vocab_size`, `max_seq_len`), followed immediately by `ModelConfig.weight_count` IEEE-754 little-endian `f32` scalars (`tok_emb`, `rms_att`, `wq`, `wk`, `wv`, `wo`, `rms_ffn`, `w1`, `w2`, `w3`, `rms_final`, `w_cls`). `load_gllm_into` verifies header magic/version/alignment (`dim % 4 = 0`, `dim % n_heads = 0`, `head_dim % 2 = 0`), exact file size (`32 + 4 * weight_count`), and `Float32.is_finite` on every weight before execution.

## Build, Verify & Run

```bash
# 1. Type-, ownership-, effect-, and contract-check
./bin/godel check demos/llm_infer/main.gl

# 2. Prove all tensor layout, KV-cache, and zero-NaN invariants in gkernel (no cache)
./bin/godel prove --no-cache demos/llm_infer/spec.gl

# 3. Run unit tests across all modules
./bin/godel test demos/llm_infer/*.gl

# 4. Build static native AArch64 binary with certified <= 128 KiB stack
./bin/godel build demos/llm_infer/main.gl --max-stack 131072 --print-stack -o ./llm_infer

# 5. Run self-test and scalar vs NEON vs 8-core benchmark
./llm_infer selftest
./llm_infer bench

# 6. Verify canonical formatting
./bin/godel fmt --check demos/llm_infer/*.gl
```

## Measured Verification & Performance (Native AArch64)

- **Formal Proofs (`godel prove --no-cache demos/llm_infer/spec.gl`):** `335/335` obligations `gkernel`-checked (`0` open, `0` refuted).
- **Certified Worst-Case Static Stack (`--max-stack 131072 --print-stack`):** `17,920` bytes (`18,032` B incl. trap frame, `239` functions analyzed, zero unbounded recursion).
- **Self-Test (`selftest`):**
  - `@[repr(C)]` 32 B `.gllm` header round-trip + `qNaN` weight & corrupt magic rejection (`ok=true`).
  - BPE tokenizer round-trip (`28 B -> 15 tokens`, exact byte match).
  - NEON `Simd 4 f32` vs scalar `128x128` `matvec` (`max_abs_diff = 2.38e-6`, all finite).
  - Extreme-logit `[-1e6, +1e6]` Softmax (`sum_p = 1.000000`, exact `argmax`) & RMSNorm on `[0.0; 64]` / `[1e4; 64]` (zero `NaN`/`Inf`).
  - 1-worker vs 8-worker Llama-2 (`2L`, `dim=128`, `hidden=256`): **`0` logit bit mismatches**, 100% identical greedy & `Xoshiro256++`-sampled tokens.
- **Benchmark (`bench`, 2-layer Llama-2 `dim=1024`, `hidden_dim=2560`, `heads=8`, `vocab=128`, `24.38M` weights, `48.50 MFLOPs/token`, `12` tokens):**
  - Single-core Scalar (`dot_f32`): `488 ms` — `24.56 tok/s` (`1.191 GFLOP/s`)
  - Single-core NEON `Simd 4 f32` (`fmla .4s`): `51 ms` — `232.14 tok/s` (`11.258 GFLOP/s`, **`9.45x`** vs scalar)
  - 8-core NEON + `Task.par_for_mut`: `22 ms` — **`541.78 tok/s`** (**`26.274 GFLOP/s`**, **`2.33x`** vs 1-core NEON, **`22.06x`** vs scalar, **`0` bit mismatches** vs 1-core NEON)
