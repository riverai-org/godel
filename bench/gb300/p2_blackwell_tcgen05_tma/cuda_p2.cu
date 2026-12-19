// GB300 Pack 2 — Bar A Competitor: Peak CUDA C++ (`nvcc 13.1 -O3 -arch=sm_103a --use_fast_math`)
// Genuine Tensor Core (`mma.sync.aligned.m16n8k16` BF16, `m16n8k32` FP8 E4M3/E5M2,
// `tcgen05.mma.block16` NVFP4, `ldmatrix` FlashAttention-2, and Split-K) across all 15
// deliverables (`gb16..gb30`), 10 warmup + 50 CUDA event launches, verified accuracy.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(err));                                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static inline uint32_t hash_u32(size_t idx, uint32_t salt) {
  uint32_t x = (uint32_t)idx + salt * 1000003u;
  return (x * 2654435761u) >> 16;
}

static inline float hash_f32(size_t idx, uint32_t salt) {
  uint32_t b = hash_u32(idx, salt) & 255u;
  return ((float)b - 128.0f) * 0.0078125f;
}

static inline uint32_t hash_e4m3_byte(size_t idx, uint32_t salt) {
  uint32_t h = hash_u32(idx, salt);
  return ((h & 1u) << 7) | ((3u + ((h >> 1) & 3u)) << 3) | ((h >> 3) & 7u);
}

static inline uint32_t hash_e5m2_byte(size_t idx, uint32_t salt) {
  uint32_t h = hash_u32(idx, salt);
  return ((h & 1u) << 7) | ((11u + ((h >> 1) & 3u)) << 2) | ((h >> 3) & 3u);
}

static inline uint32_t hash_ue4m3_sf(size_t idx, uint32_t salt) {
  uint32_t h = hash_u32(idx, salt);
  return ((5u + (h & 3u)) << 3) | ((h >> 2) & 7u);
}

static inline double f64_of_bf16(uint16_t h) {
  uint32_t u = ((uint32_t)h) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return (double)f;
}

static inline double f64_of_e4m3(uint8_t b) {
  double s = (b >> 7) ? -1.0 : 1.0;
  int e = (b >> 3) & 15;
  int m = b & 7;
  if (e == 0) return s * (double)m * 0.001953125;
  return s * exp2((double)(e - 7)) * (1.0 + (double)m * 0.125);
}

static inline double f64_of_e5m2(uint8_t b) {
  double s = (b >> 7) ? -1.0 : 1.0;
  int e = (b >> 2) & 31;
  int m = b & 3;
  if (e == 0) return s * (double)m * 0.0000152587890625;
  return s * exp2((double)(e - 15)) * (1.0 + (double)m * 0.25);
}

static inline double f64_of_e2m1(uint8_t nib) {
  static const double lut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  return ((nib & 8) ? -1.0 : 1.0) * lut[nib & 7];
}

// ---------------------------------------------------------------------------
// 1. Warp-Tiled `mma.sync.aligned.m16n8k16` BF16 GEMM (128x128 CTA, 8 warps,
//    2-stage `cp.async.cg`, `ldmatrix`, optional Bias+SiLU epilogue)
// ---------------------------------------------------------------------------
template <int EPILOGUE_SILU>
__global__ void cuda_bf16_gemm_mma(const uint32_t* __restrict__ A,
                                   const uint32_t* __restrict__ B,
                                   const float* __restrict__ bias,
                                   float* __restrict__ C,
                                   int M, int N, int K) {
  // 128x128 CTA, 8 warps = 256 threads (4x2 warp layout: each warp computes 32x64 = 2x8 m16n8)
  // K_tile = 32 BF16 = 64 B/row -> A_tile = 128*64 = 8 KiB, B_tile = 128*64 = 8 KiB -> 16 KiB/stage
  __shared__ __align__(128) uint32_t smem[2][4096]; // 2 stages * (2048 A + 2048 B) u32
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tgrp = lane & 3;
  int wm = wid >> 1; // 0..3 -> 32 M-rows per warp
  int wn = wid & 1;  // 0..1 -> 64 N-cols per warp

  int m_base = blockIdx.y * 128;
  int n_base = blockIdx.x * 128;
  int k_u32 = K >> 1;
  int n_stages = K >> 5;

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  // Each thread copies 2 x 16B for A and 2 x 16B for B per stage (256 * 32B = 8 KiB)
  int ld_r0 = tid >> 2;        // 0..63
  int ld_c4 = (tid & 3) << 2;  // 0, 4, 8, 12 u32 (16B chunks in 16 u32 row)

  auto load_stage = [&](int stage, int ks) {
    int k_off = ks << 4;
    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][2048]));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int r = ld_r0 + h * 64;
      const uint32_t* ga = A + (size_t)(m_base + r) * k_u32 + k_off + ld_c4;
      const uint32_t* gb = B + (size_t)(n_base + r) * k_u32 + k_off + ld_c4;
      uint32_t da = sa_base + (r * 16 + ld_c4) * 4;
      uint32_t db = sb_base + (r * 16 + ld_c4) * 4;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(ga));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(db), "l"(gb));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  load_stage(0, 0);
  for (int ks = 0; ks < n_stages; ++ks) {
    int cur = ks & 1;
    if (ks + 1 < n_stages) {
      load_stage(cur ^ 1, ks + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][2048]));
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      uint32_t fa[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r = wm * 32 + mi * 16 + (lane & 15);
        int c_b = sub * 32 + ((lane >> 4) << 4);
        uint32_t addr = sa_base + r * 64 + c_b;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[mi][0]), "=r"(fa[mi][1]), "=r"(fa[mi][2]), "=r"(fa[mi][3])
                     : "r"(addr));
      }
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        int r = wn * 64 + ni * 8 + (lane & 7);
        int c_b = sub * 32 + (((lane >> 3) & 1) << 4);
        uint32_t addr = sb_base + r * 64 + c_b;
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b0), "=r"(b1)
                     : "r"(addr));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
              : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r0 = m_base + wm * 32 + mi * 16 + gid;
    int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int c0 = n_base + wn * 64 + ni * 8 + tgrp * 2;
      float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1], v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
      if constexpr (EPILOGUE_SILU) {
        float b0 = bias[c0], b1 = bias[c0 + 1];
        v0 += b0; v1 += b1; v2 += b0; v3 += b1;
        v0 = v0 / (1.0f + __expf(-v0));
        v1 = v1 / (1.0f + __expf(-v1));
        v2 = v2 / (1.0f + __expf(-v2));
        v3 = v3 / (1.0f + __expf(-v3));
      }
      C[(size_t)r0 * N + c0] = v0;
      C[(size_t)r0 * N + c0 + 1] = v1;
      C[(size_t)r1 * N + c0] = v2;
      C[(size_t)r1 * N + c0 + 1] = v3;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Warp-Tiled `mma.sync.aligned.m16n8k32` FP8 (E4M3xE4M3 / E5M2xE4M3 + Residual BF16x2)
// ---------------------------------------------------------------------------
template <int A_E5M2, int RESIDUAL_BF16>
__global__ void cuda_fp8_gemm_mma(const uint32_t* __restrict__ A,
                                  const uint32_t* __restrict__ B,
                                  const float* __restrict__ SA,
                                  const float* __restrict__ SB,
                                  const uint32_t* __restrict__ Res,
                                  void* __restrict__ Out,
                                  int M, int N, int K) {
  // 128x128 CTA, 8 warps = 256 threads, K_tile = 64 FP8 = 64 B/row -> 16 KiB/stage
  __shared__ __align__(128) uint32_t smem[2][4096];
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tgrp = lane & 3;
  int wm = wid >> 1;
  int wn = wid & 1;

  int m_base = blockIdx.y * 128;
  int n_base = blockIdx.x * 128;
  int k_u32 = K >> 2;
  int n_stages = K >> 6;

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  int ld_r0 = tid >> 2;
  int ld_c4 = (tid & 3) << 2;

  auto load_stage = [&](int stage, int ks) {
    int k_off = ks << 4;
    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][2048]));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int r = ld_r0 + h * 64;
      const uint32_t* ga = A + (size_t)(m_base + r) * k_u32 + k_off + ld_c4;
      const uint32_t* gb = B + (size_t)(n_base + r) * k_u32 + k_off + ld_c4;
      uint32_t da = sa_base + (r * 16 + ld_c4) * 4;
      uint32_t db = sb_base + (r * 16 + ld_c4) * 4;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(ga));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(db), "l"(gb));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  load_stage(0, 0);
  for (int ks = 0; ks < n_stages; ++ks) {
    int cur = ks & 1;
    if (ks + 1 < n_stages) {
      load_stage(cur ^ 1, ks + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][2048]));
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      uint32_t fa[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int r = wm * 32 + mi * 16 + (lane & 15);
        int c_b = sub * 32 + ((lane >> 4) << 4);
        uint32_t addr = sa_base + r * 64 + c_b;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[mi][0]), "=r"(fa[mi][1]), "=r"(fa[mi][2]), "=r"(fa[mi][3])
                     : "r"(addr));
      }
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        int r = wn * 64 + ni * 8 + (lane & 7);
        int c_b = sub * 32 + (((lane >> 3) & 1) << 4);
        uint32_t addr = sb_base + r * 64 + c_b;
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b0), "=r"(b1)
                     : "r"(addr));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          if constexpr (A_E5M2) {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]), "r"(b0), "r"(b1));
          } else {
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]), "r"(b0), "r"(b1));
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    int r0 = m_base + wm * 32 + mi * 16 + gid;
    int r1 = r0 + 8;
    float sa0 = SA[r0], sa1 = SA[r1];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      int c0 = n_base + wn * 64 + ni * 8 + tgrp * 2;
      float sb0 = SB[c0], sb1 = SB[c0 + 1];
      float v0 = acc[mi][ni][0] * sa0 * sb0;
      float v1 = acc[mi][ni][1] * sa0 * sb1;
      float v2 = acc[mi][ni][2] * sa1 * sb0;
      float v3 = acc[mi][ni][3] * sa1 * sb1;
      if constexpr (RESIDUAL_BF16) {
        uint32_t* out_u = (uint32_t*)Out;
        size_t i0 = (size_t)r0 * (N >> 1) + (c0 >> 1);
        size_t i1 = (size_t)r1 * (N >> 1) + (c0 >> 1);
        __nv_bfloat162 rb0 = *reinterpret_cast<const __nv_bfloat162*>(&Res[i0]);
        __nv_bfloat162 rb1 = *reinterpret_cast<const __nv_bfloat162*>(&Res[i1]);
        float2 rf0 = __bfloat1622float2(rb0);
        float2 rf1 = __bfloat1622float2(rb1);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(v0 + rf0.x, v1 + rf0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(v2 + rf1.x, v3 + rf1.y);
        out_u[i0] = *reinterpret_cast<uint32_t*>(&o0);
        out_u[i1] = *reinterpret_cast<uint32_t*>(&o1);
      } else {
        float* C = (float*)Out;
        C[(size_t)r0 * N + c0] = v0;
        C[(size_t)r0 * N + c0 + 1] = v1;
        C[(size_t)r1 * N + c0] = v2;
        C[(size_t)r1 * N + c0 + 1] = v3;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. CUDA C++ `tcgen05.mma.block16` + TMA NVFP4 GEMM (128x256, sm_103a)
//    Direct apples-to-apples Bar A comparison vs Pure-Godel `tcgen05` NVFP4!
// ---------------------------------------------------------------------------
__global__ void cuda_nvfp4_tcgen05(const uint8_t* __restrict__ A,
                                   const uint8_t* __restrict__ B,
                                   const uint8_t* __restrict__ SFA,
                                   const uint8_t* __restrict__ SFB,
                                   float* __restrict__ C,
                                   int N_tiles, int K_stages, int N_cols) {
  extern __shared__ __align__(128) uint8_t smem_dyn[];
  int pid = blockIdx.x;
  int tid = threadIdx.x;
  int grp_sz = 8 * N_tiles;
  int grp = pid / grp_sz;
  int in_grp = pid - grp * grp_sz;
  int m_tile = grp * 8 + (in_grp & 7);
  int n_tile = in_grp >> 3;
  int m_base = m_tile * 128;
  int n_base = n_tile * 256;

  const uint8_t* a_tile = A + (size_t)m_tile * K_stages * 16384;
  const uint8_t* b_tile = B + (size_t)n_tile * K_stages * 32768;
  const uint8_t* sfa_tile = SFA + (size_t)m_tile * K_stages * 2048;
  const uint8_t* sfb_tile = SFB + (size_t)n_tile * K_stages * 4096;

  uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dyn));
  uint32_t mbar_mma = smem_base + 110592;
  uint32_t mbar_t0 = smem_base + 110600;
  uint32_t mbar_t1 = smem_base + 110608;
  uint32_t tmem_slot = smem_base + 110624;

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar_mma));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar_t0));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar_t1));
  }
  if (tid < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(tmem_slot));
  }
  __syncthreads();
  uint32_t tmem_base = *reinterpret_cast<uint32_t*>(smem_dyn + 110624);

  if (tid == 0) {
    auto wait_mbar = [](uint32_t mbar, uint32_t par) {
      uint32_t done = 0;
      while (!done) {
        asm volatile(
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
            : "=r"(done) : "r"(mbar), "r"(par));
      }
    };
    auto issue_tma = [&](uint32_t off, uint32_t mbar, int ks) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 55296;\n" :: "r"(mbar));
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 16384, [%2];\n"
                   :: "r"(smem_base + off), "l"(a_tile + (size_t)ks * 16384), "r"(mbar));
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 32768, [%2];\n"
                   :: "r"(smem_base + off + 16384), "l"(b_tile + (size_t)ks * 32768), "r"(mbar));
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 2048, [%2];\n"
                   :: "r"(smem_base + off + 49152), "l"(sfa_tile + (size_t)ks * 2048), "r"(mbar));
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];\n"
                   :: "r"(smem_base + off + 51200), "l"(sfb_tile + (size_t)ks * 4096), "r"(mbar));
    };

    issue_tma(0, mbar_t0, 0);
    uint32_t idesc = 138413184u;
    uint32_t desc_hi = 16392u;
    uint32_t par_mma = 0, par_t0 = 0, par_t1 = 0;

    for (int ks = 0; ks < K_stages; ++ks) {
      int cur = ks & 1;
      uint32_t cur_off = cur * 55296u;
      uint32_t nxt_off = (cur ^ 1) * 55296u;
      if (cur == 0) { wait_mbar(mbar_t0, par_t0); par_t0 ^= 1; }
      else { wait_mbar(mbar_t1, par_t1); par_t1 ^= 1; }
      if (ks > 0) { wait_mbar(mbar_mma, par_mma); par_mma ^= 1; }
      if (ks + 1 < K_stages) {
        issue_tma(nxt_off, cur == 0 ? mbar_t1 : mbar_t0, ks + 1);
      }
      asm volatile("tcgen05.fence::after_thread_sync;\n");
      uint32_t a0 = smem_base + cur_off;
      uint32_t b0 = a0 + 16384u;
      uint32_t sfa0 = a0 + 49152u;
      uint32_t sfb0 = a0 + 51200u;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        uint32_t t_sfa = tmem_base + 256u + sub * 4u;
        uint32_t t_sfb0 = tmem_base + 272u + sub * 8u;
        uint32_t t_sfb1 = t_sfb0 + 4u;
        uint64_t dsfa = ((uint64_t)desc_hi << 32) | (((sfa0 + sub * 512u) >> 4 & 16383u) | 524288u);
        uint64_t dsfb0 = ((uint64_t)desc_hi << 32) | (((sfb0 + sub * 1024u) >> 4 & 16383u) | 524288u);
        uint64_t dsfb1 = ((uint64_t)desc_hi << 32) | (((sfb0 + sub * 1024u + 512u) >> 4 & 16383u) | 524288u);
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(t_sfa), "l"(dsfa));
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(t_sfb0), "l"(dsfb0));
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n" :: "r"(t_sfb1), "l"(dsfb1));
        uint64_t da = ((uint64_t)desc_hi << 32) | (((a0 + sub * 4096u) >> 4 & 16383u) | 8388608u);
        uint64_t db = ((uint64_t)desc_hi << 32) | (((b0 + sub * 8192u) >> 4 & 16383u) | 16777216u);
        uint32_t acc_f = (ks == 0 && sub == 0) ? 0u : 1u;
        asm volatile(
            "{ .reg .pred p; setp.ne.u32 p, %6, 0; "
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p; }\n"
            :: "r"(tmem_base), "l"(da), "l"(db), "r"(idesc), "r"(t_sfa), "r"(t_sfb0), "r"(acc_f));
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" :: "r"(mbar_mma));
    }
    wait_mbar(mbar_mma, par_mma);
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;\n");
  uint32_t tmem_row = tmem_base + ((uint32_t)tid << 16);
  float4* c_row = reinterpret_cast<float4*>(C + (size_t)(m_base + tid) * N_cols + n_base);
  for (int col4 = 0; col4 < 64; ++col4) {
    float4 v;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(tmem_row + col4 * 4u));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
    c_row[col4] = v;
  }
  __syncthreads();
  if (tid < 32) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
  }
}

// ---------------------------------------------------------------------------
// 4. Batched BF16 BMM (`mma.sync.m16n8k16`, 64x64 CTA, 4 warps) for gb26 & gb29
// ---------------------------------------------------------------------------
__global__ void cuda_bf16_bmm_mma(const uint32_t* __restrict__ A,
                                  const uint32_t* __restrict__ B,
                                  float* __restrict__ C,
                                  int M, int N, int K) {
  __shared__ __align__(128) uint32_t smem[2][2048]; // 2 stages * (64*16 A + 64*16 B) u32
  int b = blockIdx.z;
  int m_base = blockIdx.y * 64;
  int n_base = blockIdx.x * 64;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tgrp = lane & 3;
  int k_u32 = K >> 1;
  int n_stages = K >> 5;

  const uint32_t* Ab = A + (size_t)b * M * k_u32;
  const uint32_t* Bb = B + (size_t)b * N * k_u32;
  float* Cb = C + (size_t)b * M * N;

  float acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[ni][c] = 0.0f;

  int ld_r0 = tid >> 2;
  int ld_c4 = (tid & 3) << 2;

  auto load_stage = [&](int stage, int ks) {
    int k_off = ks << 4;
    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][1024]));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int r = ld_r0 + h * 32;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(sa_base + (r * 16 + ld_c4) * 4), "l"(Ab + (size_t)(m_base + r) * k_u32 + k_off + ld_c4));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(sb_base + (r * 16 + ld_c4) * 4), "l"(Bb + (size_t)(n_base + r) * k_u32 + k_off + ld_c4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  load_stage(0, 0);
  for (int ks = 0; ks < n_stages; ++ks) {
    int cur = ks & 1;
    if (ks + 1 < n_stages) {
      load_stage(cur ^ 1, ks + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();
    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][1024]));
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      uint32_t a0, a1, a2, a3;
      int ra = wid * 16 + (lane & 15);
      int ca = sub * 32 + ((lane >> 4) << 4);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(sa_base + ra * 64 + ca));
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        uint32_t b0, b1;
        int rb = ni * 8 + (lane & 7);
        int cb = sub * 32 + (((lane >> 3) & 1) << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(sb_base + rb * 64 + cb));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }

  int r0 = m_base + wid * 16 + gid;
  int r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    int c0 = n_base + ni * 8 + tgrp * 2;
    Cb[(size_t)r0 * N + c0] = acc[ni][0];
    Cb[(size_t)r0 * N + c0 + 1] = acc[ni][1];
    Cb[(size_t)r1 * N + c0] = acc[ni][2];
    Cb[(size_t)r1 * N + c0 + 1] = acc[ni][3];
  }
}

// ---------------------------------------------------------------------------
// 5. CUDA C++ FlashAttention-2 Causal Prefill & GQA 8:1 (`mma.sync.m16n8k16`)
// ---------------------------------------------------------------------------
template <int GQA_DIV>
__global__ void cuda_flash_attn_tc(const uint8_t* __restrict__ Q,
                                   const uint8_t* __restrict__ K,
                                   const uint8_t* __restrict__ V,
                                   float* __restrict__ O) {
  extern __shared__ __align__(128) uint8_t smem_dyn[]; // Q[17408 B] + KV[2][17408 B] = 52224 B
  int pid = blockIdx.x;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tgrp = lane & 3;
  int bh_q, bh_kv, q_blk;
  if constexpr (GQA_DIV == 8) {
    int h_sub = pid & 7;
    bh_kv = (pid >> 3) & 15;
    bh_q = bh_kv * 8 + h_sub;
    q_blk = 31 - (pid >> 7);
  } else {
    bh_q = pid & 127;
    bh_kv = bh_q;
    q_blk = 31 - (pid >> 7);
  }
  int q_base = q_blk * 64;
  int ld_r = tid >> 4;
  int ld_cb = (tid & 15) * 16;
  uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dyn));
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    int row = r * 8 + ld_r;
    const uint8_t* gq = Q + (size_t)(bh_q * 2048 + q_base + row) * 256 + ld_cb;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_base + row * 272 + ld_cb), "l"(gq));
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    int row = r * 8 + ld_r;
    size_t go = (size_t)(bh_kv * 2048 + row) * 256 + ld_cb;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_base + 17408 + row * 272 + ld_cb), "l"(K + go));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_base + 26112 + row * 272 + ld_cb), "l"(V + go));
  }
  asm volatile("cp.async.commit_group;\n");

  float o[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int c = 0; c < 4; ++c) o[d][c] = 0.0f;
  float m0 = -1e6f, m1 = -1e6f, l0 = 0.0f, l1 = 0.0f;
  const float scale_l2e = 0.12751742f;
  int q_r0 = q_base + wid * 16 + gid;
  int q_r1 = q_r0 + 8;

  uint32_t q_ld = s_base + (wid * 16 + (lane & 15)) * 272 + (lane >> 4) * 16;
  uint32_t k_ld_rel = (lane & 7) * 272 + ((lane >> 3) & 1) * 16;
  uint32_t v_ld_rel = (lane & 15) * 272;

  int max_tiles = q_blk * 2 + 2;
  int full_tiles = q_blk * 2;
  for (int kt = 0; kt < max_tiles; ++kt) {
    int cur = kt & 1;
    uint32_t cur_kv = s_base + 17408 + cur * 17408;
    if (kt + 1 < max_tiles) {
      uint32_t nxt_kv = s_base + 17408 + (cur ^ 1) * 17408;
      int nk_base = (kt + 1) * 32;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        int row = r * 8 + ld_r;
        size_t go = (size_t)(bh_kv * 2048 + nk_base + row) * 256 + ld_cb;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(nxt_kv + row * 272 + ld_cb), "l"(K + go));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(nxt_kv + 8704 + row * 272 + ld_cb), "l"(V + go));
      }
      asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    uint32_t k_ld = cur_kv + k_ld_rel;
    uint32_t v_ld = cur_kv + 8704 + v_ld_rel;
    float s[4][4] = {{0}};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t a0, a1, a2, a3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(q_ld + ks * 32));
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b0), "=r"(b1) : "r"(k_ld + ni * 2176 + ks * 32));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(s[ni][0]), "+f"(s[ni][1]), "+f"(s[ni][2]), "+f"(s[ni][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }

    float r0[8], r1[8];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      r0[ni * 2] = s[ni][0] * scale_l2e;
      r0[ni * 2 + 1] = s[ni][1] * scale_l2e;
      r1[ni * 2] = s[ni][2] * scale_l2e;
      r1[ni * 2 + 1] = s[ni][3] * scale_l2e;
    }
    if (kt >= full_tiles) {
      int kc = kt * 32 + tgrp * 2;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        int c0 = kc + ni * 8;
        if (c0 > q_r0) r0[ni * 2] = -1e6f;
        if (c0 + 1 > q_r0) r0[ni * 2 + 1] = -1e6f;
        if (c0 > q_r1) r1[ni * 2] = -1e6f;
        if (c0 + 1 > q_r1) r1[ni * 2 + 1] = -1e6f;
      }
    }
    float tm0 = r0[0], tm1 = r1[0];
#pragma unroll
    for (int j = 1; j < 8; ++j) { tm0 = fmaxf(tm0, r0[j]); tm1 = fmaxf(tm1, r1[j]); }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2));
    float m0_new = fmaxf(m0, tm0), m1_new = fmaxf(m1, tm1);
    float a0 = exp2f(m0 - m0_new), a1 = exp2f(m1 - m1_new);
    m0 = m0_new; m1 = m1_new;

    float p0[8], p1[8];
    float tl0 = 0.0f, tl1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      p0[j] = exp2f(r0[j] - m0_new); tl0 += p0[j];
      p1[j] = exp2f(r1[j] - m1_new); tl1 += p1[j];
    }
    tl0 += __shfl_xor_sync(0xffffffff, tl0, 1);
    tl0 += __shfl_xor_sync(0xffffffff, tl0, 2);
    tl1 += __shfl_xor_sync(0xffffffff, tl1, 1);
    tl1 += __shfl_xor_sync(0xffffffff, tl1, 2);
    l0 = l0 * a0 + tl0;
    l1 = l1 * a1 + tl1;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      o[d][0] *= a0; o[d][1] *= a0; o[d][2] *= a1; o[d][3] *= a1;
    }
    auto pack_bf16 = [](float x, float y) -> uint32_t {
      __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
      return *reinterpret_cast<uint32_t*>(&v);
    };
    uint32_t pa0[4] = {pack_bf16(p0[0], p0[1]), pack_bf16(p1[0], p1[1]), pack_bf16(p0[2], p0[3]), pack_bf16(p1[2], p1[3])};
    uint32_t pa1[4] = {pack_bf16(p0[4], p0[5]), pack_bf16(p1[4], p1[5]), pack_bf16(p0[6], p0[7]), pack_bf16(p1[6], p1[7])};
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      uint32_t b0, b1, b2, b3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(b0), "=r"(b1) : "r"(v_ld + d * 16));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+f"(o[d][0]), "+f"(o[d][1]), "+f"(o[d][2]), "+f"(o[d][3])
                   : "r"(pa0[0]), "r"(pa0[1]), "r"(pa0[2]), "r"(pa0[3]), "r"(b0), "r"(b1));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                   : "=r"(b2), "=r"(b3) : "r"(v_ld + 4352 + d * 16));
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                   : "+f"(o[d][0]), "+f"(o[d][1]), "+f"(o[d][2]), "+f"(o[d][3])
                   : "r"(pa1[0]), "r"(pa1[1]), "r"(pa1[2]), "r"(pa1[3]), "r"(b2), "r"(b3));
    }
    __syncthreads();
  }

  float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
  int c0 = tgrp * 2;
  size_t or0 = (size_t)(bh_q * 2048 + q_r0) * 128 + c0;
  size_t or1 = (size_t)(bh_q * 2048 + q_r1) * 128 + c0;
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    O[or0 + d * 8] = o[d][0] * inv0;
    O[or0 + d * 8 + 1] = o[d][1] * inv0;
    O[or1 + d * 8] = o[d][2] * inv1;
    O[or1 + d * 8 + 1] = o[d][3] * inv1;
  }
}

// ---------------------------------------------------------------------------
// 6. Split-K Tall-K BF16 Tensor Core GEMM (gb30: M=256, N=256, K=32768, SplitK=64)
// ---------------------------------------------------------------------------
__global__ void cuda_splitk_gemm_mma(const uint32_t* __restrict__ A,
                                     const uint32_t* __restrict__ B,
                                     float* __restrict__ WS) {
  __shared__ __align__(128) uint32_t smem[2][2048];
  int split_id = blockIdx.z;
  int m_base = blockIdx.y * 64;
  int n_base = blockIdx.x * 64;
  int tid = threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;
  int gid = lane >> 2;
  int tgrp = lane & 3;
  int k_u32 = 16384; // K=32768 -> 16384 u32
  int k_split_u32 = 256; // 512 BF16 per split = 16 stages of 32
  int k_start = split_id * k_split_u32;

  float acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[ni][c] = 0.0f;

  int ld_r0 = tid >> 2;
  int ld_c4 = (tid & 3) << 2;

  auto load_stage = [&](int stage, int ks) {
    int k_off = k_start + (ks << 4);
    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[stage][1024]));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int r = ld_r0 + h * 32;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(sa_base + (r * 16 + ld_c4) * 4), "l"(A + (size_t)(m_base + r) * k_u32 + k_off + ld_c4));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :: "r"(sb_base + (r * 16 + ld_c4) * 4), "l"(B + (size_t)(n_base + r) * k_u32 + k_off + ld_c4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  load_stage(0, 0);
  for (int ks = 0; ks < 16; ++ks) {
    int cur = ks & 1;
    if (ks + 1 < 16) {
      load_stage(cur ^ 1, ks + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();
    uint32_t sa_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][0]));
    uint32_t sb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[cur][1024]));
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      uint32_t a0, a1, a2, a3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                   : "r"(sa_base + (wid * 16 + (lane & 15)) * 64 + sub * 32 + ((lane >> 4) << 4)));
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        uint32_t b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b0), "=r"(b1)
                     : "r"(sb_base + (ni * 8 + (lane & 7)) * 64 + sub * 32 + (((lane >> 3) & 1) << 4)));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                     : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }
  float* WSs = WS + (size_t)split_id * 65536;
  int r0 = m_base + wid * 16 + gid, r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    int c0 = n_base + ni * 8 + tgrp * 2;
    WSs[r0 * 256 + c0] = acc[ni][0];
    WSs[r0 * 256 + c0 + 1] = acc[ni][1];
    WSs[r1 * 256 + c0] = acc[ni][2];
    WSs[r1 * 256 + c0 + 1] = acc[ni][3];
  }
}

__global__ void cuda_splitk_reduce(const float4* __restrict__ WS, float4* __restrict__ C) {
  int idx = blockIdx.x * 128 + threadIdx.x;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 8
  for (int s = 0; s < 64; ++s) {
    float4 v = __ldg(&WS[s * 16384 + idx]);
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  C[idx] = acc;
}

// ---------------------------------------------------------------------------
// Host Helpers & Timing Harness (10 warmup + 50 CUDA event launches)
// ---------------------------------------------------------------------------
template <typename LaunchFn>
static double time_kernel(LaunchFn fn) {
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  for (int w = 0; w < 10; ++w) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> ms(50);
  for (int i = 0; i < 50; ++i) {
    CUDA_CHECK(cudaEventRecord(ev0));
    fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev0, ev1));
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  std::sort(ms.begin(), ms.end());
  return 0.5 * ((double)ms[24] + (double)ms[25]);
}

static void pack_tma_u32(const uint32_t* src, uint32_t* dst, size_t rows, size_t k_u32, size_t tile_r) {
  size_t n_tiles = rows / tile_r;
  size_t n_ks = k_u32 / 32;
  for (size_t t = 0; t < n_tiles; ++t)
    for (size_t ks = 0; ks < n_ks; ++ks) {
      size_t dt = (t * n_ks + ks) * tile_r * 32;
      for (size_t s = 0; s < 8; ++s)
        for (size_t r = 0; r < tile_r; ++r) {
          size_t sw = (t * tile_r + r) * k_u32 + ks * 32 + s * 4;
          size_t dw = dt + s * tile_r * 4 + r * 4;
          for (size_t w = 0; w < 4; ++w) dst[dw + w] = src[sw + w];
        }
    }
}

static void pack_tma_sfa(const uint32_t* src, uint32_t* dst, size_t rows, size_t n_ks) {
  for (size_t mt = 0; mt < rows / 128; ++mt)
    for (size_t ks = 0; ks < n_ks; ++ks) {
      size_t ds = (mt * n_ks + ks) * 512;
      for (size_t r = 0; r < 128; ++r) {
        size_t slot = (r % 32) * 4 + (r / 32);
        size_t sr = (mt * 128 + r) * (n_ks * 4) + ks * 4;
        for (size_t sub = 0; sub < 4; ++sub) dst[ds + sub * 128 + slot] = src[sr + sub];
      }
    }
}

static void pack_tma_sfb(const uint32_t* src, uint32_t* dst, size_t rows, size_t n_ks) {
  for (size_t nt = 0; nt < rows / 256; ++nt)
    for (size_t ks = 0; ks < n_ks; ++ks) {
      size_t ds = (nt * n_ks + ks) * 1024;
      for (size_t r = 0; r < 256; ++r) {
        size_t half = r / 128, rl = r % 128;
        size_t slot = half * 128 + (rl % 32) * 4 + (rl / 32);
        size_t sr = (nt * 256 + r) * (n_ks * 4) + ks * 4;
        for (size_t sub = 0; sub < 4; ++sub) dst[ds + sub * 256 + slot] = src[sr + sub];
      }
    }
}

static inline double max_err_finite(double cur, double d) {
  if (!std::isfinite(cur) || !std::isfinite(d)) return INFINITY;
  return d > cur ? d : cur;
}

static void run_bf16(const char* id, const char* name, int M, int N, int K, bool silu) {
  size_t k_u32 = K / 2;
  std::vector<uint32_t> hA(M * k_u32), hB(N * k_u32);
  std::vector<float> hBias(N), hC((size_t)M * N);
  for (size_t i = 0; i < hA.size(); ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 11), hash_f32(i * 2 + 1, 11));
    hA[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  for (size_t i = 0; i < hB.size(); ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 29), hash_f32(i * 2 + 1, 29));
    hB[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  for (int j = 0; j < N; ++j) hBias[j] = hash_f32(j, 61);
  uint32_t *dA, *dB; float *dBias, *dC;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
  CUDA_CHECK(cudaMalloc(&dBias, N * 4));
  CUDA_CHECK(cudaMalloc(&dC, hC.size() * 4));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dBias, hBias.data(), N * 4, cudaMemcpyHostToDevice));

  dim3 grid(N / 128, M / 128), block(256);
  double ms = time_kernel([&]() {
    if (silu) cuda_bf16_gemm_mma<1><<<grid, block>>>(dA, dB, dBias, dC, M, N, K);
    else cuda_bf16_gemm_mma<0><<<grid, block>>>(dA, dB, dBias, dC, M, N, K);
  });
  CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost));
  double max_err = 0.0;
  for (int s = 0; s < 32; ++s) {
    int r = (s * 137 + 13) % M, c = (s * 311 + 29) % N;
    double ref = 0.0;
    for (size_t ku = 0; ku < k_u32; ++ku) {
      uint32_t aw = hA[(size_t)r * k_u32 + ku], bw = hB[(size_t)c * k_u32 + ku];
      ref += f64_of_bf16(aw & 65535) * f64_of_bf16(bw & 65535) + f64_of_bf16(aw >> 16) * f64_of_bf16(bw >> 16);
    }
    if (silu) { ref += (double)hBias[c]; ref = ref / (1.0 + exp(-ref)); }
    max_err = max_err_finite(max_err, fabs((double)hC[(size_t)r * N + c] - ref));
  }
  double tflops = (2.0 * M * N * K) / (ms * 1e9);
  printf("CUDA_P2 id=%s kernel=%s median_us=%.2f tflops=%.2f max_err=%.6f\n", id, name, ms * 1000.0, tflops, max_err);
  cudaFree(dA); cudaFree(dB); cudaFree(dBias); cudaFree(dC);
}

static void run_fp8(const char* id, const char* name, int M, int N, int K, bool a_e5m2, bool res_bf16) {
  size_t k_u32 = K / 4;
  std::vector<uint32_t> hA(M * k_u32), hB(N * k_u32), hRes(res_bf16 ? (size_t)M * (N / 2) : 1);
  std::vector<float> hSA(M), hSB(N);
  for (size_t i = 0; i < hA.size(); ++i) {
    uint32_t w = 0;
    for (int l = 0; l < 4; ++l)
      w |= (a_e5m2 ? hash_e5m2_byte(i * 4 + l, 41) : hash_e4m3_byte(i * 4 + l, 41)) << (l * 8);
    hA[i] = w;
  }
  for (size_t i = 0; i < hB.size(); ++i) {
    uint32_t w = 0;
    for (int l = 0; l < 4; ++l) w |= hash_e4m3_byte(i * 4 + l, 73) << (l * 8);
    hB[i] = w;
  }
  for (int i = 0; i < M; ++i) hSA[i] = 0.5f + (float)(hash_u32(i, 97) & 63) * 0.015625f;
  for (int i = 0; i < N; ++i) hSB[i] = 0.5f + (float)(hash_u32(i, 131) & 63) * 0.015625f;
  if (res_bf16) {
    for (size_t i = 0; i < hRes.size(); ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 163), hash_f32(i * 2 + 1, 163));
      hRes[i] = *reinterpret_cast<uint32_t*>(&v);
    }
  }
  uint32_t *dA, *dB, *dRes; float *dSA, *dSB; void* dOut;
  size_t out_bytes = res_bf16 ? (size_t)M * N * 2 : (size_t)M * N * 4;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
  CUDA_CHECK(cudaMalloc(&dSA, M * 4));
  CUDA_CHECK(cudaMalloc(&dSB, N * 4));
  CUDA_CHECK(cudaMalloc(&dRes, hRes.size() * 4));
  CUDA_CHECK(cudaMalloc(&dOut, out_bytes));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dSA, hSA.data(), M * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dSB, hSB.data(), N * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dRes, hRes.data(), hRes.size() * 4, cudaMemcpyHostToDevice));

  dim3 grid(N / 128, M / 128), block(256);
  double ms = time_kernel([&]() {
    if (res_bf16) cuda_fp8_gemm_mma<0, 1><<<grid, block>>>(dA, dB, dSA, dSB, dRes, dOut, M, N, K);
    else if (a_e5m2) cuda_fp8_gemm_mma<1, 0><<<grid, block>>>(dA, dB, dSA, dSB, dRes, dOut, M, N, K);
    else cuda_fp8_gemm_mma<0, 0><<<grid, block>>>(dA, dB, dSA, dSB, dRes, dOut, M, N, K);
  });
  std::vector<uint8_t> hOut(out_bytes);
  CUDA_CHECK(cudaMemcpy(hOut.data(), dOut, out_bytes, cudaMemcpyDeviceToHost));
  double max_err = 0.0;
  for (int s = 0; s < 32; ++s) {
    int r = (s * 173 + 17) % M, c = (s * 293 + 31) % N;
    double ref = 0.0;
    for (size_t ku = 0; ku < k_u32; ++ku) {
      uint32_t aw = hA[(size_t)r * k_u32 + ku], bw = hB[(size_t)c * k_u32 + ku];
      for (int l = 0; l < 4; ++l) {
        uint8_t ab = (aw >> (l * 8)) & 255, bb = (bw >> (l * 8)) & 255;
        ref += (a_e5m2 ? f64_of_e5m2(ab) : f64_of_e4m3(ab)) * f64_of_e4m3(bb);
      }
    }
    ref *= (double)hSA[r] * (double)hSB[c];
    if (res_bf16) {
      uint32_t rw = hRes[(size_t)r * (N / 2) + c / 2];
      ref += f64_of_bf16((c & 1) ? (rw >> 16) : (rw & 65535));
      uint32_t ow = reinterpret_cast<uint32_t*>(hOut.data())[(size_t)r * (N / 2) + c / 2];
      double got = f64_of_bf16((c & 1) ? (ow >> 16) : (ow & 65535));
      max_err = max_err_finite(max_err, fabs(got - ref) / (1.0 + fabs(ref)));
    } else {
      double got = (double)reinterpret_cast<float*>(hOut.data())[(size_t)r * N + c];
      max_err = max_err_finite(max_err, fabs(got - ref));
    }
  }
  double tflops = (2.0 * M * N * K) / (ms * 1e9);
  printf("CUDA_P2 id=%s kernel=%s median_us=%.2f tflops=%.2f max_err=%.6f\n", id, name, ms * 1000.0, tflops, max_err);
  cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB); cudaFree(dRes); cudaFree(dOut);
}

static void run_nvfp4(const char* id, const char* name, int M, int N, int K) {
  size_t k_u32 = K / 8, n_ks = K / 256, sf_u32 = n_ks * 4;
  std::vector<uint32_t> hA(M * k_u32), hB(N * k_u32), hAt(M * k_u32), hBt(N * k_u32);
  std::vector<uint32_t> hSFA(M * sf_u32), hSFB(N * sf_u32), hSFAt(M * sf_u32), hSFBt(N * sf_u32);
  std::vector<float> hC((size_t)M * N);
  for (size_t i = 0; i < hA.size(); ++i) hA[i] = (hash_u32(i * 2, 53) & 65535u) | ((hash_u32(i * 2 + 1, 53) & 65535u) << 16);
  for (size_t i = 0; i < hB.size(); ++i) hB[i] = (hash_u32(i * 2, 89) & 65535u) | ((hash_u32(i * 2 + 1, 89) & 65535u) << 16);
  for (size_t i = 0; i < hSFA.size(); ++i) {
    uint32_t w = 0; for (int l = 0; l < 4; ++l) w |= hash_ue4m3_sf(i * 4 + l, 107) << (l * 8); hSFA[i] = w;
  }
  for (size_t i = 0; i < hSFB.size(); ++i) {
    uint32_t w = 0; for (int l = 0; l < 4; ++l) w |= hash_ue4m3_sf(i * 4 + l, 149) << (l * 8); hSFB[i] = w;
  }
  pack_tma_u32(hA.data(), hAt.data(), M, k_u32, 128);
  pack_tma_u32(hB.data(), hBt.data(), N, k_u32, 256);
  pack_tma_sfa(hSFA.data(), hSFAt.data(), M, n_ks);
  pack_tma_sfb(hSFB.data(), hSFBt.data(), N, n_ks);
  uint8_t *dA, *dB, *dSFA, *dSFB; float* dC;
  CUDA_CHECK(cudaMalloc(&dA, hAt.size() * 4));
  CUDA_CHECK(cudaMalloc(&dB, hBt.size() * 4));
  CUDA_CHECK(cudaMalloc(&dSFA, hSFAt.size() * 4));
  CUDA_CHECK(cudaMalloc(&dSFB, hSFBt.size() * 4));
  CUDA_CHECK(cudaMalloc(&dC, hC.size() * 4));
  CUDA_CHECK(cudaMemcpy(dA, hAt.data(), hAt.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hBt.data(), hBt.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dSFA, hSFAt.data(), hSFAt.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dSFB, hSFBt.data(), hSFBt.size() * 4, cudaMemcpyHostToDevice));

  CUDA_CHECK(cudaFuncSetAttribute(cuda_nvfp4_tcgen05, cudaFuncAttributeMaxDynamicSharedMemorySize, 114688));
  int grid_x = (M / 128) * (N / 256);
  double ms = time_kernel([&]() {
    cuda_nvfp4_tcgen05<<<grid_x, 128, 114688>>>(dA, dB, dSFA, dSFB, dC, N / 256, (int)n_ks, N);
  });
  CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost));
  const uint8_t* pA = reinterpret_cast<const uint8_t*>(hA.data());
  const uint8_t* pB = reinterpret_cast<const uint8_t*>(hB.data());
  const uint8_t* pSA = reinterpret_cast<const uint8_t*>(hSFA.data());
  const uint8_t* pSB = reinterpret_cast<const uint8_t*>(hSFB.data());
  double max_err = 0.0;
  for (int s = 0; s < 32; ++s) {
    int r = (s * 191 + 19) % M, c = (s * 337 + 37) % N;
    double ref = 0.0;
    for (int blk = 0; blk < K / 16; ++blk) {
      double sa = f64_of_e4m3(pSA[(size_t)r * (K / 16) + blk]);
      double sb = f64_of_e4m3(pSB[(size_t)c * (K / 16) + blk]);
      double sub = 0.0;
      for (int bi = 0; bi < 8; ++bi) {
        uint8_t ab = pA[(size_t)r * (K / 2) + blk * 8 + bi];
        uint8_t bb = pB[(size_t)c * (K / 2) + blk * 8 + bi];
        sub += f64_of_e2m1(ab & 15) * f64_of_e2m1(bb & 15) + f64_of_e2m1(ab >> 4) * f64_of_e2m1(bb >> 4);
      }
      ref += sub * sa * sb;
    }
    max_err = max_err_finite(max_err, fabs((double)hC[(size_t)r * N + c] - ref));
  }
  double tflops = (2.0 * M * N * K) / (ms * 1e9);
  printf("CUDA_P2 id=%s kernel=%s median_us=%.2f tflops=%.2f max_err=%.6f\n", id, name, ms * 1000.0, tflops, max_err);
  cudaFree(dA); cudaFree(dB); cudaFree(dSFA); cudaFree(dSFB); cudaFree(dC);
}

static void run_bmm(const char* id, const char* name, int B, int M, int N, int K) {
  size_t k_u32 = K / 2;
  std::vector<uint32_t> hA((size_t)B * M * k_u32), hB((size_t)B * N * k_u32);
  std::vector<float> hC((size_t)B * M * N);
  for (size_t i = 0; i < hA.size(); ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 23), hash_f32(i * 2 + 1, 23));
    hA[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  for (size_t i = 0; i < hB.size(); ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 47), hash_f32(i * 2 + 1, 47));
    hB[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  uint32_t *dA, *dB; float *dC;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
  CUDA_CHECK(cudaMalloc(&dC, hC.size() * 4));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
  dim3 grid(N / 64, M / 64, B), block(128);
  double ms = time_kernel([&]() { cuda_bf16_bmm_mma<<<grid, block>>>(dA, dB, dC, M, N, K); });
  CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * 4, cudaMemcpyDeviceToHost));
  double max_err = 0.0;
  for (int s = 0; s < 32; ++s) {
    int bi = s % B, r = (s * 71 + 7) % M, c = (s * 53 + 11) % N;
    double ref = 0.0;
    for (size_t ku = 0; ku < k_u32; ++ku) {
      uint32_t aw = hA[((size_t)bi * M + r) * k_u32 + ku];
      uint32_t bw = hB[((size_t)bi * N + c) * k_u32 + ku];
      ref += f64_of_bf16(aw & 65535) * f64_of_bf16(bw & 65535) + f64_of_bf16(aw >> 16) * f64_of_bf16(bw >> 16);
    }
    max_err = std::max(max_err, fabs((double)hC[((size_t)bi * M + r) * N + c] - ref));
  }
  double tflops = (2.0 * B * M * N * K) / (ms * 1e9);
  printf("CUDA_P2 id=%s kernel=%s median_us=%.2f tflops=%.2f max_err=%.6f\n", id, name, ms * 1000.0, tflops, max_err);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

static void run_attn(const char* id, const char* name, int bh_kv_total, int gqa_div) {
  size_t q_u32 = (size_t)128 * 2048 * 64, kv_u32 = (size_t)bh_kv_total * 2048 * 64;
  std::vector<uint32_t> hQ(q_u32), hK(kv_u32), hV(kv_u32);
  std::vector<float> hO((size_t)128 * 2048 * 128);
  for (size_t i = 0; i < q_u32; ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 31), hash_f32(i * 2 + 1, 31));
    hQ[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  for (size_t i = 0; i < kv_u32; ++i) {
    __nv_bfloat162 vk = __floats2bfloat162_rn(hash_f32(i * 2, 59), hash_f32(i * 2 + 1, 59));
    __nv_bfloat162 vv = __floats2bfloat162_rn(hash_f32(i * 2, 83), hash_f32(i * 2 + 1, 83));
    hK[i] = *reinterpret_cast<uint32_t*>(&vk);
    hV[i] = *reinterpret_cast<uint32_t*>(&vv);
  }
  uint8_t *dQ, *dK, *dV; float* dO;
  CUDA_CHECK(cudaMalloc(&dQ, q_u32 * 4));
  CUDA_CHECK(cudaMalloc(&dK, kv_u32 * 4));
  CUDA_CHECK(cudaMalloc(&dV, kv_u32 * 4));
  CUDA_CHECK(cudaMalloc(&dO, hO.size() * 4));
  CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), q_u32 * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dK, hK.data(), kv_u32 * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dV, hV.data(), kv_u32 * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaFuncSetAttribute(cuda_flash_attn_tc<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 53248));
  CUDA_CHECK(cudaFuncSetAttribute(cuda_flash_attn_tc<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 53248));
  double ms = time_kernel([&]() {
    if (gqa_div == 8) cuda_flash_attn_tc<8><<<4096, 128, 53248>>>(dQ, dK, dV, dO);
    else cuda_flash_attn_tc<1><<<4096, 128, 53248>>>(dQ, dK, dV, dO);
  });
  CUDA_CHECK(cudaMemcpy(hO.data(), dO, hO.size() * 4, cudaMemcpyDeviceToHost));
  double max_err = 0.0;
  const int pos[4] = {0, 63, 511, 2047};
  for (int t = 0; t < 4; ++t) {
    int bh_q = (t * 17 + 3) % 128, bh_kv = bh_q / gqa_div, qp = pos[t];
    std::vector<double> sc(qp + 1);
    double mx = -1e30;
    for (int kp = 0; kp <= qp; ++kp) {
      double dot = 0.0;
      for (int ku = 0; ku < 64; ++ku) {
        uint32_t qw = hQ[((size_t)bh_q * 2048 + qp) * 64 + ku];
        uint32_t kw = hK[((size_t)bh_kv * 2048 + kp) * 64 + ku];
        dot += f64_of_bf16(qw & 65535) * f64_of_bf16(kw & 65535) + f64_of_bf16(qw >> 16) * f64_of_bf16(kw >> 16);
      }
      sc[kp] = dot * 0.08838834764831845;
      mx = std::max(mx, sc[kp]);
    }
    double sp = 0.0;
    for (int kp = 0; kp <= qp; ++kp) { sc[kp] = exp(sc[kp] - mx); sp += sc[kp]; }
    for (int du = 0; du < 64; ++du) {
      double a0 = 0.0, a1 = 0.0;
      for (int kp = 0; kp <= qp; ++kp) {
        uint32_t vw = hV[((size_t)bh_kv * 2048 + kp) * 64 + du];
        a0 += sc[kp] * f64_of_bf16(vw & 65535);
        a1 += sc[kp] * f64_of_bf16(vw >> 16);
      }
      size_t ob = ((size_t)bh_q * 2048 + qp) * 128 + du * 2;
      max_err = std::max(max_err, fabs((double)hO[ob] - a0 / sp));
      max_err = std::max(max_err, fabs((double)hO[ob + 1] - a1 / sp));
    }
  }
  double tflops = 137438953472.0 / (ms * 1e9);
  printf("CUDA_P2 id=%s kernel=%s median_us=%.2f tflops=%.2f max_err=%.6f\n", id, name, ms * 1000.0, tflops, max_err);
  cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
}

static void run_splitk() {
  size_t k_u32 = 16384;
  std::vector<uint32_t> hA(256 * k_u32), hB(256 * k_u32);
  std::vector<float> hC(256 * 256);
  for (size_t i = 0; i < hA.size(); ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 67), hash_f32(i * 2 + 1, 67));
    hA[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  for (size_t i = 0; i < hB.size(); ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(hash_f32(i * 2, 113), hash_f32(i * 2 + 1, 113));
    hB[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  uint32_t *dA, *dB; float *dWS, *dC;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
  CUDA_CHECK(cudaMalloc(&dWS, (size_t)64 * 65536 * 4));
  CUDA_CHECK(cudaMalloc(&dC, 65536 * 4));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
  dim3 grid(4, 4, 64), block(128);
  double ms = time_kernel([&]() {
    cuda_splitk_gemm_mma<<<grid, block>>>(dA, dB, dWS);
    cuda_splitk_reduce<<<128, 128>>>(reinterpret_cast<float4*>(dWS), reinterpret_cast<float4*>(dC));
  });
  CUDA_CHECK(cudaMemcpy(hC.data(), dC, 65536 * 4, cudaMemcpyDeviceToHost));
  double max_err = 0.0;
  for (int s = 0; s < 32; ++s) {
    int r = (s * 29 + 5) % 256, c = (s * 43 + 11) % 256;
    double ref = 0.0;
    for (size_t ku = 0; ku < k_u32; ++ku) {
      uint32_t aw = hA[(size_t)r * k_u32 + ku], bw = hB[(size_t)c * k_u32 + ku];
      ref += f64_of_bf16(aw & 65535) * f64_of_bf16(bw & 65535) + f64_of_bf16(aw >> 16) * f64_of_bf16(bw >> 16);
    }
    max_err = std::max(max_err, fabs((double)hC[r * 256 + c] - ref));
  }
  double tflops = 4294967296.0 / (ms * 1e9);
  printf("CUDA_P2 id=gb30 kernel=gb30_splitk_tall_k_gemm_tc median_us=%.2f tflops=%.2f max_err=%.6f\n", ms * 1000.0, tflops, max_err);
  cudaFree(dA); cudaFree(dB); cudaFree(dWS); cudaFree(dC);
}

int main() {
  run_bf16("gb16", "gb16_bf16_gemm_mlp_up", 2048, 14336, 4096, false);
  run_bf16("gb17", "gb17_bf16_gemm_mlp_down", 2048, 4096, 14336, false);
  run_bf16("gb18", "gb18_bf16_gemm_small_m128", 128, 8192, 8192, false);
  run_bf16("gb19", "gb19_bf16_gemm_8192", 8192, 8192, 8192, false);
  run_fp8("gb20", "gb20_fp8_e4m3_gemm_mlp", 4096, 14336, 4096, false, false);
  run_fp8("gb21", "gb21_fp8_e5m2_bwd_dgrad", 4096, 4096, 14336, true, false);
  run_nvfp4("gb22", "gb22_nvfp4_gemm_mlp_gate_up", 2048, 28672, 4096);
  run_nvfp4("gb23", "gb23_nvfp4_gemm_8192", 8192, 8192, 8192);
  run_bf16("gb24", "gb24_bf16_gemm_bias_silu_epilogue", 2048, 8192, 4096, true);
  run_fp8("gb25", "gb25_fp8_gemm_residual_bf16_out", 4096, 4096, 4096, false, true);
  run_bmm("gb26", "gb26_bf16_batched_bmm", 64, 512, 512, 512);
  run_attn("gb27", "gb27_flash_attn_causal_prefill_tc", 128, 1);
  run_attn("gb28", "gb28_gqa_8to1_prefill_tc", 16, 8);
  run_bmm("gb29", "gb29_mla_latent_absorb_bmm_tc", 64, 2048, 128, 512);
  run_splitk();
  return 0;
}
