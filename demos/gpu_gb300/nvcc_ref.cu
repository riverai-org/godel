// Head-to-Head Idiomatic CUDA C++ Reference (`nvcc -O3 -arch=sm_103`)
// Matching exact workloads, precision, and hardware event timing (10 warmup + 50 timed median)
// against Godel's pure-PTX backend (`demos/gpu_gb300/kernels.gl` + `main.gl`).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(err));                                          \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel 1: 128-bit Vectorized `float4` Stream Triad (4x ILP)
// ---------------------------------------------------------------------------
__global__ void stream_triad_v4_cu(const float4 *__restrict__ a,
                                   const float4 *__restrict__ b,
                                   float4 *__restrict__ out,
                                   float alpha,
                                   uint32_t n_vec4) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t i0 = gid;
    uint32_t i1 = gid + stride;
    uint32_t i2 = i1 + stride;
    uint32_t i3 = i2 + stride;
    if (i1 < n_vec4) {
        float4 va0 = __ldg(&a[i0]);
        float4 vb0 = __ldg(&b[i0]);
        float4 va1 = __ldg(&a[i1]);
        float4 vb1 = __ldg(&b[i1]);
        out[i0] = make_float4(fmaf(alpha, vb0.x, va0.x), fmaf(alpha, vb0.y, va0.y),
                              fmaf(alpha, vb0.z, va0.z), fmaf(alpha, vb0.w, va0.w));
        out[i1] = make_float4(fmaf(alpha, vb1.x, va1.x), fmaf(alpha, vb1.y, va1.y),
                              fmaf(alpha, vb1.z, va1.z), fmaf(alpha, vb1.w, va1.w));
    } else if (i0 < n_vec4) {
        float4 va0 = __ldg(&a[i0]);
        float4 vb0 = __ldg(&b[i0]);
        out[i0] = make_float4(fmaf(alpha, vb0.x, va0.x), fmaf(alpha, vb0.y, va0.y),
                              fmaf(alpha, vb0.z, va0.z), fmaf(alpha, vb0.w, va0.w));
    }
    if (i3 < n_vec4) {
        float4 va2 = __ldg(&a[i2]);
        float4 vb2 = __ldg(&b[i2]);
        float4 va3 = __ldg(&a[i3]);
        float4 vb3 = __ldg(&b[i3]);
        out[i2] = make_float4(fmaf(alpha, vb2.x, va2.x), fmaf(alpha, vb2.y, va2.y),
                              fmaf(alpha, vb2.z, va2.z), fmaf(alpha, vb2.w, va2.w));
        out[i3] = make_float4(fmaf(alpha, vb3.x, va3.x), fmaf(alpha, vb3.y, va3.y),
                              fmaf(alpha, vb3.z, va3.z), fmaf(alpha, vb3.w, va3.w));
    } else if (i2 < n_vec4) {
        float4 va2 = __ldg(&a[i2]);
        float4 vb2 = __ldg(&b[i2]);
        out[i2] = make_float4(fmaf(alpha, vb2.x, va2.x), fmaf(alpha, vb2.y, va2.y),
                              fmaf(alpha, vb2.z, va2.z), fmaf(alpha, vb2.w, va2.w));
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Transformer RMSNorm + Residual (4096 x 4096)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_residual_4096_cu(const float4 *__restrict__ x_ptr,
                                         const float4 *__restrict__ res_ptr,
                                         const float4 *__restrict__ w_ptr,
                                         float4 *__restrict__ out_ptr,
                                         float inv_cols,
                                         float eps) {
    __shared__ float warp_sums[32];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint32_t wid = tid >> 5;
    uint32_t base = row * 1024U + tid;

    float4 x0 = __ldg(&x_ptr[base]);
    float4 r0 = __ldg(&res_ptr[base]);
    float4 x1 = __ldg(&x_ptr[base + 256U]);
    float4 r1 = __ldg(&res_ptr[base + 256U]);
    float4 x2 = __ldg(&x_ptr[base + 512U]);
    float4 r2 = __ldg(&res_ptr[base + 512U]);
    float4 x3 = __ldg(&x_ptr[base + 768U]);
    float4 r3 = __ldg(&res_ptr[base + 768U]);

    float4 h0 = make_float4(x0.x + r0.x, x0.y + r0.y, x0.z + r0.z, x0.w + r0.w);
    float4 h1 = make_float4(x1.x + r1.x, x1.y + r1.y, x1.z + r1.z, x1.w + r1.w);
    float4 h2 = make_float4(x2.x + r2.x, x2.y + r2.y, x2.z + r2.z, x2.w + r2.w);
    float4 h3 = make_float4(x3.x + r3.x, x3.y + r3.y, x3.z + r3.z, x3.w + r3.w);

    float sq = 0.0f;
    sq = fmaf(h0.x, h0.x, sq);
    sq = fmaf(h0.y, h0.y, sq);
    sq = fmaf(h0.z, h0.z, sq);
    sq = fmaf(h0.w, h0.w, sq);
    sq = fmaf(h1.x, h1.x, sq);
    sq = fmaf(h1.y, h1.y, sq);
    sq = fmaf(h1.z, h1.z, sq);
    sq = fmaf(h1.w, h1.w, sq);
    sq = fmaf(h2.x, h2.x, sq);
    sq = fmaf(h2.y, h2.y, sq);
    sq = fmaf(h2.z, h2.z, sq);
    sq = fmaf(h2.w, h2.w, sq);
    sq = fmaf(h3.x, h3.x, sq);
    sq = fmaf(h3.y, h3.y, sq);
    sq = fmaf(h3.z, h3.z, sq);
    sq = fmaf(h3.w, h3.w, sq);

    sq += __shfl_xor_sync(0xffffffffU, sq, 16);
    sq += __shfl_xor_sync(0xffffffffU, sq, 8);
    sq += __shfl_xor_sync(0xffffffffU, sq, 4);
    sq += __shfl_xor_sync(0xffffffffU, sq, 2);
    sq += __shfl_xor_sync(0xffffffffU, sq, 1);

    if (lane == 0) warp_sums[wid] = sq;
    __syncthreads();

    float total_sq = (warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) +
                     (warp_sums[4] + warp_sums[5] + warp_sums[6] + warp_sums[7]);
    float inv_rms = rsqrtf(fmaf(total_sq, inv_cols, eps));

    float4 w0 = __ldg(&w_ptr[tid]);
    float4 w1 = __ldg(&w_ptr[tid + 256U]);
    float4 w2 = __ldg(&w_ptr[tid + 512U]);
    float4 w3 = __ldg(&w_ptr[tid + 768U]);

    out_ptr[base]        = make_float4((h0.x * inv_rms) * w0.x, (h0.y * inv_rms) * w0.y,
                                       (h0.z * inv_rms) * w0.z, (h0.w * inv_rms) * w0.w);
    out_ptr[base + 256U] = make_float4((h1.x * inv_rms) * w1.x, (h1.y * inv_rms) * w1.y,
                                       (h1.z * inv_rms) * w1.z, (h1.w * inv_rms) * w1.w);
    out_ptr[base + 512U] = make_float4((h2.x * inv_rms) * w2.x, (h2.y * inv_rms) * w2.y,
                                       (h2.z * inv_rms) * w2.z, (h2.w * inv_rms) * w2.w);
    out_ptr[base + 768U] = make_float4((h3.x * inv_rms) * w3.x, (h3.y * inv_rms) * w3.y,
                                       (h3.z * inv_rms) * w3.z, (h3.w * inv_rms) * w3.w);
}

// ---------------------------------------------------------------------------
// Kernel 3: Single-Pass Online Safe Softmax (4096 x 4096)
// ---------------------------------------------------------------------------
__global__ void softmax_online_4096_cu(const float4 *__restrict__ x_ptr,
                                       float4 *__restrict__ out_ptr) {
    __shared__ float warp_scratch[32];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31U;
    uint32_t wid = tid >> 5;
    uint32_t base = row * 1024U + tid;

    float4 v0 = __ldg(&x_ptr[base]);
    float4 v1 = __ldg(&x_ptr[base + 256U]);
    float4 v2 = __ldg(&x_ptr[base + 512U]);
    float4 v3 = __ldg(&x_ptr[base + 768U]);

    float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
    float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
    float m2 = fmaxf(fmaxf(v2.x, v2.y), fmaxf(v2.z, v2.w));
    float m3 = fmaxf(fmaxf(v3.x, v3.y), fmaxf(v3.z, v3.w));
    float mv = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));

    mv = fmaxf(mv, __shfl_xor_sync(0xffffffffU, mv, 16));
    mv = fmaxf(mv, __shfl_xor_sync(0xffffffffU, mv, 8));
    mv = fmaxf(mv, __shfl_xor_sync(0xffffffffU, mv, 4));
    mv = fmaxf(mv, __shfl_xor_sync(0xffffffffU, mv, 2));
    mv = fmaxf(mv, __shfl_xor_sync(0xffffffffU, mv, 1));
    if (lane == 0) warp_scratch[wid] = mv;
    __syncthreads();

    float rm = fmaxf(fmaxf(fmaxf(warp_scratch[0], warp_scratch[1]),
                           fmaxf(warp_scratch[2], warp_scratch[3])),
                     fmaxf(fmaxf(warp_scratch[4], warp_scratch[5]),
                           fmaxf(warp_scratch[6], warp_scratch[7])));

    const float log2e = 1.44269504f;
    float e0x = exp2f((v0.x - rm) * log2e);
    float e0y = exp2f((v0.y - rm) * log2e);
    float e0z = exp2f((v0.z - rm) * log2e);
    float e0w = exp2f((v0.w - rm) * log2e);
    float e1x = exp2f((v1.x - rm) * log2e);
    float e1y = exp2f((v1.y - rm) * log2e);
    float e1z = exp2f((v1.z - rm) * log2e);
    float e1w = exp2f((v1.w - rm) * log2e);
    float e2x = exp2f((v2.x - rm) * log2e);
    float e2y = exp2f((v2.y - rm) * log2e);
    float e2z = exp2f((v2.z - rm) * log2e);
    float e2w = exp2f((v2.w - rm) * log2e);
    float e3x = exp2f((v3.x - rm) * log2e);
    float e3y = exp2f((v3.y - rm) * log2e);
    float e3z = exp2f((v3.z - rm) * log2e);
    float e3w = exp2f((v3.w - rm) * log2e);

    float sv = (e0x + e0y + e0z + e0w) + (e1x + e1y + e1z + e1w) +
               (e2x + e2y + e2z + e2w) + (e3x + e3y + e3z + e3w);
    sv += __shfl_xor_sync(0xffffffffU, sv, 16);
    sv += __shfl_xor_sync(0xffffffffU, sv, 8);
    sv += __shfl_xor_sync(0xffffffffU, sv, 4);
    sv += __shfl_xor_sync(0xffffffffU, sv, 2);
    sv += __shfl_xor_sync(0xffffffffU, sv, 1);
    if (lane == 0) warp_scratch[8 + wid] = sv;
    __syncthreads();

    float row_sum = (warp_scratch[8] + warp_scratch[9] + warp_scratch[10] + warp_scratch[11]) +
                    (warp_scratch[12] + warp_scratch[13] + warp_scratch[14] + warp_scratch[15]);
    float inv_sum = 1.0f / row_sum;

    out_ptr[base]        = make_float4(e0x * inv_sum, e0y * inv_sum, e0z * inv_sum, e0w * inv_sum);
    out_ptr[base + 256U] = make_float4(e1x * inv_sum, e1y * inv_sum, e1z * inv_sum, e1w * inv_sum);
    out_ptr[base + 512U] = make_float4(e2x * inv_sum, e2y * inv_sum, e2z * inv_sum, e2w * inv_sum);
    out_ptr[base + 768U] = make_float4(e3x * inv_sum, e3y * inv_sum, e3z * inv_sum, e3w * inv_sum);
}

// ---------------------------------------------------------------------------
// Swizzle128B helper matching std/gpu.gl (`row * 32 + ((col & 31) ^ (row & 31))`)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t swz32(uint32_t row, uint32_t col) {
    return row * 32U + ((col & 31U) ^ (row & 31U));
}

// ---------------------------------------------------------------------------
// Kernel 4a: Swizzled Shared-Memory Tiled FP32 GEMM (64x64x16, 4x4 thread tile)
// ---------------------------------------------------------------------------
__global__ void gemm_swizzled_4x4_cu(const float4 *__restrict__ a_ptr,
                                     const float4 *__restrict__ b_ptr,
                                     float4 *__restrict__ c_ptr,
                                     uint32_t m, uint32_t n, uint32_t k_dim) {
    __shared__ float smem[2048];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    uint32_t tid = ty * 16U + tx;

    uint32_t a_row_l = tid >> 2;
    uint32_t a_k4 = tid & 3U;
    uint32_t a_k0 = a_k4 * 4U;
    uint32_t a_base = (a_row_l >> 5) * 512U;
    uint32_t a_col32 = a_row_l & 31U;
    uint32_t a_row_g = by * 64U + a_row_l;

    uint32_t b_k_l = tid >> 4;
    uint32_t b_c4 = tid & 15U;
    uint32_t b_c0 = b_c4 * 4U;
    uint32_t b_base = 1024U + (b_c0 >> 5) * 512U;
    uint32_t b_c32 = b_c0 & 31U;
    uint32_t b_col_g4 = bx * 16U + b_c4;

    uint32_t m0 = ty * 4U;
    uint32_t ma_base = (m0 >> 5) * 512U;
    uint32_t m_c32 = m0 & 31U;
    uint32_t n0 = tx * 4U;
    uint32_t nb_base = 1024U + (n0 >> 5) * 512U;
    uint32_t n_c32 = n0 & 31U;

    uint32_t k_div4 = k_dim >> 2;
    uint32_t n_div4 = n >> 2;
    uint32_t num_tiles = k_dim >> 4;

    float c[4][4] = {};

    for (uint32_t t = 0; t < num_tiles; ++t) {
        float4 va = __ldg(&a_ptr[a_row_g * k_div4 + t * 4U + a_k4]);
        smem[a_base + swz32(a_k0 + 0U, a_col32)] = va.x;
        smem[a_base + swz32(a_k0 + 1U, a_col32)] = va.y;
        smem[a_base + swz32(a_k0 + 2U, a_col32)] = va.z;
        smem[a_base + swz32(a_k0 + 3U, a_col32)] = va.w;

        float4 vb = __ldg(&b_ptr[(t * 16U + b_k_l) * n_div4 + b_col_g4]);
        smem[b_base + swz32(b_k_l, b_c32 + 0U)] = vb.x;
        smem[b_base + swz32(b_k_l, b_c32 + 1U)] = vb.y;
        smem[b_base + swz32(b_k_l, b_c32 + 2U)] = vb.z;
        smem[b_base + swz32(b_k_l, b_c32 + 3U)] = vb.w;

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0; kk < 16U; ++kk) {
            float a_reg[4], b_reg[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i) a_reg[i] = smem[ma_base + swz32(kk, m_c32 + i)];
            #pragma unroll
            for (uint32_t j = 0; j < 4U; ++j) b_reg[j] = smem[nb_base + swz32(kk, n_c32 + j)];
            #pragma unroll
            for (uint32_t i = 0; i < 4U; ++i)
                #pragma unroll
                for (uint32_t j = 0; j < 4U; ++j)
                    c[i][j] = fmaf(a_reg[i], b_reg[j], c[i][j]);
        }
        __syncthreads();
    }

    uint32_t c_row0 = by * 64U + m0;
    uint32_t c_col4 = bx * 16U + tx;
    #pragma unroll
    for (uint32_t i = 0; i < 4U; ++i) {
        c_ptr[(c_row0 + i) * n_div4 + c_col4] = make_float4(c[i][0], c[i][1], c[i][2], c[i][3]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4b: Swizzled Shared-Memory Tiled FP32 GEMM (128x128x16, 8x8 thread tile)
// ---------------------------------------------------------------------------
__global__ void gemm_swizzled_8x8_cu(const float4 *__restrict__ a_ptr,
                                     const float4 *__restrict__ b_ptr,
                                     float4 *__restrict__ c_ptr,
                                     uint32_t m, uint32_t n, uint32_t k_dim) {
    __shared__ float smem[4096];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    uint32_t tid = ty * 16U + tx;

    uint32_t a_row0 = tid >> 2;
    uint32_t a_k4 = tid & 3U;
    uint32_t a_k0 = a_k4 * 4U;
    uint32_t a0_base = (a_row0 >> 5) * 512U;
    uint32_t a1_base = ((a_row0 + 64U) >> 5) * 512U;
    uint32_t a0_c32 = a_row0 & 31U;
    uint32_t a_row_g0 = by * 128U + a_row0;
    uint32_t a_row_g1 = a_row_g0 + 64U;

    uint32_t b_k0 = tid >> 5;
    uint32_t b_c4 = tid & 31U;
    uint32_t b_c0 = b_c4 * 4U;
    uint32_t b_base = 2048U + (b_c0 >> 5) * 512U;
    uint32_t b_c32 = b_c0 & 31U;
    uint32_t b_col_g4 = bx * 32U + b_c4;

    uint32_t m0 = ty * 8U;
    uint32_t ma_base = (m0 >> 5) * 512U;
    uint32_t m_c32 = m0 & 31U;
    uint32_t n0 = tx * 8U;
    uint32_t nb_base = 2048U + (n0 >> 5) * 512U;
    uint32_t n_c32 = n0 & 31U;

    uint32_t k_div4 = k_dim >> 2;
    uint32_t n_div4 = n >> 2;
    uint32_t num_tiles = k_dim >> 4;

    float c[8][8] = {};

    for (uint32_t t = 0; t < num_tiles; ++t) {
        uint32_t tk4 = t * 4U + a_k4;
        float4 va0 = __ldg(&a_ptr[a_row_g0 * k_div4 + tk4]);
        float4 va1 = __ldg(&a_ptr[a_row_g1 * k_div4 + tk4]);
        uint32_t s0 = swz32(a_k0 + 0U, a0_c32);
        uint32_t s1 = swz32(a_k0 + 1U, a0_c32);
        uint32_t s2 = swz32(a_k0 + 2U, a0_c32);
        uint32_t s3 = swz32(a_k0 + 3U, a0_c32);
        smem[a0_base + s0] = va0.x;
        smem[a0_base + s1] = va0.y;
        smem[a0_base + s2] = va0.z;
        smem[a0_base + s3] = va0.w;
        smem[a1_base + s0] = va1.x;
        smem[a1_base + s1] = va1.y;
        smem[a1_base + s2] = va1.z;
        smem[a1_base + s3] = va1.w;

        uint32_t br0 = t * 16U + b_k0;
        float4 vb0 = __ldg(&b_ptr[br0 * n_div4 + b_col_g4]);
        float4 vb1 = __ldg(&b_ptr[(br0 + 8U) * n_div4 + b_col_g4]);
        smem[b_base + swz32(b_k0, b_c32 + 0U)] = vb0.x;
        smem[b_base + swz32(b_k0, b_c32 + 1U)] = vb0.y;
        smem[b_base + swz32(b_k0, b_c32 + 2U)] = vb0.z;
        smem[b_base + swz32(b_k0, b_c32 + 3U)] = vb0.w;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 0U)] = vb1.x;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 1U)] = vb1.y;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 2U)] = vb1.z;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 3U)] = vb1.w;

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0; kk < 16U; ++kk) {
            float a_reg[8], b_reg[8];
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i) a_reg[i] = smem[ma_base + swz32(kk, m_c32 + i)];
            #pragma unroll
            for (uint32_t j = 0; j < 8U; ++j) b_reg[j] = smem[nb_base + swz32(kk, n_c32 + j)];
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i)
                #pragma unroll
                for (uint32_t j = 0; j < 8U; ++j)
                    c[i][j] = fmaf(a_reg[i], b_reg[j], c[i][j]);
        }
        __syncthreads();
    }

    uint32_t c_row0 = by * 128U + m0;
    uint32_t c_col4 = bx * 32U + tx * 2U;
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        c_ptr[(c_row0 + i) * n_div4 + c_col4]     = make_float4(c[i][0], c[i][1], c[i][2], c[i][3]);
        c_ptr[(c_row0 + i) * n_div4 + c_col4 + 1] = make_float4(c[i][4], c[i][5], c[i][6], c[i][7]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4c: Apples-to-Apples `nvcc -O3` GEMM 8x8 using Godel's proved
// `swizzle128b_tile8_decomp` formula (same LDS.128 vectorization opportunity)
// ---------------------------------------------------------------------------
__global__ void gemm_swizzled_8x8_decomp_cu(const float4 *__restrict__ a_ptr,
                                            const float4 *__restrict__ b_ptr,
                                            float4 *__restrict__ c_ptr,
                                            uint32_t m, uint32_t n, uint32_t k_dim) {
    __shared__ float smem[4096];
    uint32_t tx = threadIdx.x;
    uint32_t ty = threadIdx.y;
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    uint32_t tid = ty * 16U + tx;

    uint32_t a_row0 = tid >> 2;
    uint32_t a_k4 = tid & 3U;
    uint32_t a_k0 = a_k4 * 4U;
    uint32_t a0_base = (a_row0 >> 5) * 512U;
    uint32_t a1_base = ((a_row0 + 64U) >> 5) * 512U;
    uint32_t a0_c32 = a_row0 & 31U;
    uint32_t a_row_g0 = by * 128U + a_row0;
    uint32_t a_row_g1 = a_row_g0 + 64U;

    uint32_t b_k0 = tid >> 5;
    uint32_t b_c4 = tid & 31U;
    uint32_t b_c0 = b_c4 * 4U;
    uint32_t b_base = 2048U + (b_c0 >> 5) * 512U;
    uint32_t b_c32 = b_c0 & 31U;
    uint32_t b_col_g4 = bx * 32U + b_c4;

    uint32_t m0 = ty * 8U;
    uint32_t m_c32 = m0 & 31U;
    uint32_t ma_lo = (m0 >> 5) * 512U + m_c32;
    uint32_t ma_hi = (m0 >> 5) * 512U + (m_c32 ^ 8U);
    uint32_t n0 = tx * 8U;
    uint32_t n_c32 = n0 & 31U;
    uint32_t nb_lo = 2048U + (n0 >> 5) * 512U + n_c32;
    uint32_t nb_hi = 2048U + (n0 >> 5) * 512U + (n_c32 ^ 8U);

    uint32_t k_div4 = k_dim >> 2;
    uint32_t n_div4 = n >> 2;
    uint32_t num_tiles = k_dim >> 4;

    float c[8][8] = {};

    for (uint32_t t = 0; t < num_tiles; ++t) {
        uint32_t tk4 = t * 4U + a_k4;
        float4 va0 = __ldg(&a_ptr[a_row_g0 * k_div4 + tk4]);
        float4 va1 = __ldg(&a_ptr[a_row_g1 * k_div4 + tk4]);
        uint32_t s0 = swz32(a_k0 + 0U, a0_c32);
        uint32_t s1 = swz32(a_k0 + 1U, a0_c32);
        uint32_t s2 = swz32(a_k0 + 2U, a0_c32);
        uint32_t s3 = swz32(a_k0 + 3U, a0_c32);
        smem[a0_base + s0] = va0.x;
        smem[a0_base + s1] = va0.y;
        smem[a0_base + s2] = va0.z;
        smem[a0_base + s3] = va0.w;
        smem[a1_base + s0] = va1.x;
        smem[a1_base + s1] = va1.y;
        smem[a1_base + s2] = va1.z;
        smem[a1_base + s3] = va1.w;

        uint32_t br0 = t * 16U + b_k0;
        float4 vb0 = __ldg(&b_ptr[br0 * n_div4 + b_col_g4]);
        float4 vb1 = __ldg(&b_ptr[(br0 + 8U) * n_div4 + b_col_g4]);
        smem[b_base + swz32(b_k0, b_c32 + 0U)] = vb0.x;
        smem[b_base + swz32(b_k0, b_c32 + 1U)] = vb0.y;
        smem[b_base + swz32(b_k0, b_c32 + 2U)] = vb0.z;
        smem[b_base + swz32(b_k0, b_c32 + 3U)] = vb0.w;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 0U)] = vb1.x;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 1U)] = vb1.y;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 2U)] = vb1.z;
        smem[b_base + swz32(b_k0 + 8U, b_c32 + 3U)] = vb1.w;

        __syncthreads();

        #pragma unroll
        for (uint32_t kk = 0; kk < 8U; ++kk) {
            float a_reg[8], b_reg[8];
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i) a_reg[i] = smem[ma_lo + kk * 32U + (i ^ kk)];
            #pragma unroll
            for (uint32_t j = 0; j < 8U; ++j) b_reg[j] = smem[nb_lo + kk * 32U + (j ^ kk)];
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i)
                #pragma unroll
                for (uint32_t j = 0; j < 8U; ++j)
                    c[i][j] = fmaf(a_reg[i], b_reg[j], c[i][j]);
        }
        #pragma unroll
        for (uint32_t kk = 0; kk < 8U; ++kk) {
            float a_reg[8], b_reg[8];
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i) a_reg[i] = smem[ma_hi + (kk + 8U) * 32U + (i ^ kk)];
            #pragma unroll
            for (uint32_t j = 0; j < 8U; ++j) b_reg[j] = smem[nb_hi + (kk + 8U) * 32U + (j ^ kk)];
            #pragma unroll
            for (uint32_t i = 0; i < 8U; ++i)
                #pragma unroll
                for (uint32_t j = 0; j < 8U; ++j)
                    c[i][j] = fmaf(a_reg[i], b_reg[j], c[i][j]);
        }
        __syncthreads();
    }

    uint32_t c_row0 = by * 128U + m0;
    uint32_t c_col4 = bx * 32U + tx * 2U;
    #pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) {
        c_ptr[(c_row0 + i) * n_div4 + c_col4]     = make_float4(c[i][0], c[i][1], c[i][2], c[i][3]);
        c_ptr[(c_row0 + i) * n_div4 + c_col4 + 1] = make_float4(c[i][4], c[i][5], c[i][6], c[i][7]);
    }
}

static float median_of(std::vector<float> &v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
static float bench_median_ms(Fn launch, int warmup = 10, int iters = 50) {
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) launch();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(ev0));
        launch();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&times[i], ev0, ev1));
    }
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    return median_of(times);
}

int main() {
    int ndev = 0;
    CHECK_CUDA(cudaGetDeviceCount(&ndev));
    CHECK_CUDA(cudaSetDevice(0));

    // --- 1. Stream Triad (N = 67,108,864 floats = 256 MiB / tensor, 768 MiB traffic) ---
    {
        const uint32_t N = 67108864U;
        const uint32_t N4 = N / 4U;
        const size_t bytes = (size_t)N * sizeof(float);
        std::vector<float> ha(N), hb(N), hout(N);
        for (uint32_t i = 0; i < N; ++i) {
            ha[i] = (float)((i * 17U) % 97U) * 0.125f - 3.0f;
            hb[i] = (float)((i * 31U + 5U) % 89U) * 0.25f - 5.0f;
        }
        float4 *da, *db, *dout;
        CHECK_CUDA(cudaMalloc(&da, bytes));
        CHECK_CUDA(cudaMalloc(&db, bytes));
        CHECK_CUDA(cudaMalloc(&dout, bytes));
        CHECK_CUDA(cudaMemcpy(da, ha.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), bytes, cudaMemcpyHostToDevice));
        float alpha = 2.5f;
        float ms = bench_median_ms([&]() {
            stream_triad_v4_cu<<<16384, 256>>>(da, db, dout, alpha, N4);
        });
        CHECK_CUDA(cudaMemcpy(hout.data(), dout, bytes, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (uint32_t i = 0; i < N; i += 4099U) {
            float ref = ha[i] + alpha * hb[i];
            max_err = fmaxf(max_err, fabsf(hout[i] - ref));
        }
        double gb_s = (3.0 * (double)bytes / 1e9) / ((double)ms / 1e3);
        printf("NVCC_BENCH kernel=stream_triad_v4 median_us=%.2f bw_gbs=%.2f max_err=%.2e\n",
               ms * 1000.0, gb_s, max_err);
        CHECK_CUDA(cudaFree(da));
        CHECK_CUDA(cudaFree(db));
        CHECK_CUDA(cudaFree(dout));
    }

    // --- 2. Fused RMSNorm + Residual (4096 x 4096) ---
    {
        const uint32_t R = 4096U, C = 4096U;
        const size_t N = (size_t)R * C;
        const size_t bytes = N * sizeof(float);
        std::vector<float> hx(N), hr(N), hw(C), hout(N);
        for (size_t i = 0; i < N; ++i) {
            hx[i] = ((float)((i * 13U + 7U) % 101U) - 50.0f) * 0.05f;
            hr[i] = ((float)((i * 29U + 3U) % 97U) - 48.0f) * 0.04f;
        }
        for (uint32_t c = 0; c < C; ++c) hw[c] = 0.75f + 0.0001f * (float)c;
        float4 *dx, *dr, *dw, *dout;
        CHECK_CUDA(cudaMalloc(&dx, bytes));
        CHECK_CUDA(cudaMalloc(&dr, bytes));
        CHECK_CUDA(cudaMalloc(&dw, C * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dout, bytes));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dr, hr.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dw, hw.data(), C * sizeof(float), cudaMemcpyHostToDevice));
        float inv_cols = 1.0f / (float)C;
        float eps = 1e-5f;
        float ms = bench_median_ms([&]() {
            rmsnorm_residual_4096_cu<<<R, 256>>>(dx, dr, dw, dout, inv_cols, eps);
        });
        CHECK_CUDA(cudaMemcpy(hout.data(), dout, bytes, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (uint32_t r = 0; r < R; r += 257U) {
            double sum_sq = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double h = (double)hx[r * C + c] + (double)hr[r * C + c];
                sum_sq += h * h;
            }
            double inv_rms = 1.0 / sqrt(sum_sq / (double)C + (double)eps);
            for (uint32_t c = 0; c < C; ++c) {
                double h = (double)hx[r * C + c] + (double)hr[r * C + c];
                double ref = h * inv_rms * (double)hw[c];
                max_err = fmax(max_err, fabs((double)hout[r * C + c] - ref));
            }
        }
        // Traffic: read x (64 MiB) + read res (64 MiB) + read w (16 KiB) + write out (64 MiB)
        double total_bytes = 3.0 * (double)bytes + (double)C * sizeof(float);
        double gb_s = (total_bytes / 1e9) / ((double)ms / 1e3);
        printf("NVCC_BENCH kernel=rmsnorm_residual_4096 median_us=%.2f bw_gbs=%.2f max_err=%.2e\n",
               ms * 1000.0, gb_s, max_err);
        CHECK_CUDA(cudaFree(dx));
        CHECK_CUDA(cudaFree(dr));
        CHECK_CUDA(cudaFree(dw));
        CHECK_CUDA(cudaFree(dout));
    }

    // --- 3. Online Safe Softmax (4096 x 4096, large logits +1000.0) ---
    {
        const uint32_t R = 4096U, C = 4096U;
        const size_t N = (size_t)R * C;
        const size_t bytes = N * sizeof(float);
        std::vector<float> hx(N), hout(N);
        for (size_t i = 0; i < N; ++i) {
            hx[i] = 1000.0f + ((float)((i * 37U + 11U) % 83U) - 41.0f) * 0.1f;
        }
        float4 *dx, *dout;
        CHECK_CUDA(cudaMalloc(&dx, bytes));
        CHECK_CUDA(cudaMalloc(&dout, bytes));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
        float ms = bench_median_ms([&]() {
            softmax_online_4096_cu<<<R, 256>>>(dx, dout);
        });
        CHECK_CUDA(cudaMemcpy(hout.data(), dout, bytes, cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (uint32_t r = 0; r < R; r += 257U) {
            double mx = -1e30;
            for (uint32_t c = 0; c < C; ++c) mx = fmax(mx, (double)hx[r * C + c]);
            double denom = 0.0;
            for (uint32_t c = 0; c < C; ++c) denom += exp((double)hx[r * C + c] - mx);
            for (uint32_t c = 0; c < C; ++c) {
                double ref = exp((double)hx[r * C + c] - mx) / denom;
                max_err = fmax(max_err, fabs((double)hout[r * C + c] - ref));
            }
        }
        double total_bytes = 2.0 * (double)bytes;
        double gb_s = (total_bytes / 1e9) / ((double)ms / 1e3);
        printf("NVCC_BENCH kernel=softmax_online_4096 median_us=%.2f bw_gbs=%.2f max_err=%.2e\n",
               ms * 1000.0, gb_s, max_err);
        CHECK_CUDA(cudaFree(dx));
        CHECK_CUDA(cudaFree(dout));
    }

    // --- 4. Swizzled Shared-Memory Tiled FP32 GEMM (2048 x 2048 x 2048 = 17.18 GFLOP) ---
    {
        const uint32_t M = 2048U, N = 2048U, K = 2048U;
        const size_t bytes = (size_t)M * N * sizeof(float);
        std::vector<float> ha((size_t)M * K), hb((size_t)K * N), hc((size_t)M * N);
        for (size_t i = 0; i < (size_t)M * K; ++i)
            ha[i] = ((float)((i * 13U + 7U) % 19U) - 9.0f) * 0.0625f;
        for (size_t i = 0; i < (size_t)K * N; ++i)
            hb[i] = ((float)((i * 29U + 3U) % 23U) - 11.0f) * 0.0625f;
        float4 *da, *db, *dc;
        CHECK_CUDA(cudaMalloc(&da, bytes));
        CHECK_CUDA(cudaMalloc(&db, bytes));
        CHECK_CUDA(cudaMalloc(&dc, bytes));
        CHECK_CUDA(cudaMemcpy(da, ha.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), bytes, cudaMemcpyHostToDevice));
        const double flops = 2.0 * (double)M * (double)N * (double)K;

        dim3 blk(16, 16);
        dim3 grd4(N / 64, M / 64);
        float ms4 = bench_median_ms([&]() {
            gemm_swizzled_4x4_cu<<<grd4, blk>>>(da, db, dc, M, N, K);
        });
        CHECK_CUDA(cudaMemcpy(hc.data(), dc, bytes, cudaMemcpyDeviceToHost));
        double max_err4 = 0.0;
        for (uint32_t r = 0; r < M; r += 257U) {
            for (uint32_t c = 0; c < N; c += 257U) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += (double)ha[r * K + k] * (double)hb[k * N + c];
                max_err4 = fmax(max_err4, fabs((double)hc[r * N + c] - acc));
            }
        }
        printf("NVCC_BENCH kernel=gemm_swizzled_4x4 median_us=%.2f tflops=%.2f max_err=%.2e\n",
               ms4 * 1000.0, (flops / 1e12) / ((double)ms4 / 1e3), max_err4);

        dim3 grd8(N / 128, M / 128);
        float ms8 = bench_median_ms([&]() {
            gemm_swizzled_8x8_cu<<<grd8, blk>>>(da, db, dc, M, N, K);
        });
        CHECK_CUDA(cudaMemcpy(hc.data(), dc, bytes, cudaMemcpyDeviceToHost));
        double max_err8 = 0.0;
        for (uint32_t r = 0; r < M; r += 257U) {
            for (uint32_t c = 0; c < N; c += 257U) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += (double)ha[r * K + k] * (double)hb[k * N + c];
                max_err8 = fmax(max_err8, fabs((double)hc[r * N + c] - acc));
            }
        }
        printf("NVCC_BENCH kernel=gemm_swizzled_8x8 median_us=%.2f tflops=%.2f max_err=%.2e\n",
               ms8 * 1000.0, (flops / 1e12) / ((double)ms8 / 1e3), max_err8);

        float ms8d = bench_median_ms([&]() {
            gemm_swizzled_8x8_decomp_cu<<<grd8, blk>>>(da, db, dc, M, N, K);
        });
        CHECK_CUDA(cudaMemcpy(hc.data(), dc, bytes, cudaMemcpyDeviceToHost));
        double max_err8d = 0.0;
        for (uint32_t r = 0; r < M; r += 257U) {
            for (uint32_t c = 0; c < N; c += 257U) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += (double)ha[r * K + k] * (double)hb[k * N + c];
                max_err8d = fmax(max_err8d, fabs((double)hc[r * N + c] - acc));
            }
        }
        printf("NVCC_BENCH kernel=gemm_swizzled_8x8_decomp median_us=%.2f tflops=%.2f max_err=%.2e\n",
               ms8d * 1000.0, (flops / 1e12) / ((double)ms8d / 1e3), max_err8d);

        CHECK_CUDA(cudaFree(da));
        CHECK_CUDA(cudaFree(db));
        CHECK_CUDA(cudaFree(dc));
    }

    // --- 5. Multi-GPU 4x GB300 Parallel Scaling (Stream Triad + GEMM 8x8) ---
    if (ndev >= 4) {
        const int NG = 4;
        const uint32_t N = 67108864U;
        const uint32_t N4 = N / 4U;
        const size_t bytes = (size_t)N * sizeof(float);
        float4 *da[NG], *db[NG], *dout[NG];
        cudaStream_t st[NG];
        cudaEvent_t ev0[NG], ev1[NG];
        for (int g = 0; g < NG; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaStreamCreate(&st[g]));
            CHECK_CUDA(cudaEventCreate(&ev0[g]));
            CHECK_CUDA(cudaEventCreate(&ev1[g]));
            CHECK_CUDA(cudaMalloc(&da[g], bytes));
            CHECK_CUDA(cudaMalloc(&db[g], bytes));
            CHECK_CUDA(cudaMalloc(&dout[g], bytes));
            CHECK_CUDA(cudaMemsetAsync(da[g], 0x3f, bytes, st[g]));
            CHECK_CUDA(cudaMemsetAsync(db[g], 0x3e, bytes, st[g]));
        }
        for (int g = 0; g < NG; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaStreamSynchronize(st[g]));
        }
        // Warmup
        for (int w = 0; w < 10; ++w) {
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                stream_triad_v4_cu<<<16384, 256, 0, st[g]>>>(da[g], db[g], dout[g], 2.5f, N4);
            }
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaStreamSynchronize(st[g]));
            }
        }
        std::vector<float> max_ms(50);
        for (int it = 0; it < 50; ++it) {
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaEventRecord(ev0[g], st[g]));
                stream_triad_v4_cu<<<16384, 256, 0, st[g]>>>(da[g], db[g], dout[g], 2.5f, N4);
                CHECK_CUDA(cudaEventRecord(ev1[g], st[g]));
            }
            float slow = 0.0f;
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaEventSynchronize(ev1[g]));
                float ms_g = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms_g, ev0[g], ev1[g]));
                if (ms_g > slow) slow = ms_g;
            }
            max_ms[it] = slow;
        }
        float med_ms = median_of(max_ms);
        double agg_tbs = (4.0 * 3.0 * (double)bytes / 1e12) / ((double)med_ms / 1e3);
        printf("NVCC_BENCH kernel=multi4_stream_triad_v4 median_us=%.2f agg_tbs=%.2f\n",
               med_ms * 1000.0, agg_tbs);

        // Multi-GPU 4x GEMM 8x8 (both idiomatic & decomp)
        const uint32_t M = 2048U, K = 2048U;
        dim3 blk(16, 16), grd8(M / 128, M / 128);
        for (int w = 0; w < 10; ++w) {
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                gemm_swizzled_8x8_decomp_cu<<<grd8, blk, 0, st[g]>>>(da[g], db[g], dout[g], M, M, K);
            }
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaStreamSynchronize(st[g]));
            }
        }
        for (int it = 0; it < 50; ++it) {
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaEventRecord(ev0[g], st[g]));
                gemm_swizzled_8x8_decomp_cu<<<grd8, blk, 0, st[g]>>>(da[g], db[g], dout[g], M, M, K);
                CHECK_CUDA(cudaEventRecord(ev1[g], st[g]));
            }
            float slow = 0.0f;
            for (int g = 0; g < NG; ++g) {
                CHECK_CUDA(cudaSetDevice(g));
                CHECK_CUDA(cudaEventSynchronize(ev1[g]));
                float ms_g = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms_g, ev0[g], ev1[g]));
                if (ms_g > slow) slow = ms_g;
            }
            max_ms[it] = slow;
        }
        float med_gemm_ms = median_of(max_ms);
        double agg_tflops = (4.0 * 2.0 * (double)M * M * K / 1e12) / ((double)med_gemm_ms / 1e3);
        printf("NVCC_BENCH kernel=multi4_gemm_swizzled_8x8 median_us=%.2f agg_tflops=%.2f\n",
               med_gemm_ms * 1000.0, agg_tflops);

        for (int g = 0; g < NG; ++g) {
            CHECK_CUDA(cudaSetDevice(g));
            CHECK_CUDA(cudaFree(da[g]));
            CHECK_CUDA(cudaFree(db[g]));
            CHECK_CUDA(cudaFree(dout[g]));
            CHECK_CUDA(cudaEventDestroy(ev0[g]));
            CHECK_CUDA(cudaEventDestroy(ev1[g]));
            CHECK_CUDA(cudaStreamDestroy(st[g]));
        }
    }
    return 0;
}
