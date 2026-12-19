#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(_e));                                         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static int cmp_float(const void *a, const void *b) {
  float fa = *(const float *)a;
  float fb = *(const float *)b;
  return (fa > fb) - (fa < fb);
}

static float median_f32(float *arr, int n) {
  qsort(arr, (size_t)n, sizeof(float), cmp_float);
  if (n % 2 == 1) return arr[n / 2];
  return 0.5f * (arr[n / 2 - 1] + arr[n / 2]);
}

static inline float det_f32(uint64_t idx, uint64_t mul, uint64_t add,
                            uint64_t mod, float scale, float bias) {
  uint32_t r = (uint32_t)((idx * mul + add) % mod);
  return (float)r * scale + bias;
}

static inline uint32_t det_hist_u32(uint64_t idx) {
  return (uint32_t)(((idx * 2654435761ull + 1013904223ull) >> 16) & 255ull);
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

// ===========================================================================
// Part A (Naive #01..#10): Textbook Scalar CUDA (no float4 / __ldg / shfl)
// ===========================================================================

// gb01: 3-pass shared tree softmax [16384, 2048]
__global__ void gb01_row_softmax_naive_cu(const float *__restrict__ x,
                                          float *__restrict__ y, uint32_t rows,
                                          uint32_t cols) {
  __shared__ float smem[256];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t base = row * 2048u;
  float local_max = -1e9f;
  for (uint32_t c = tid; c < 2048u; c += 256u) {
    float v = x[base + c];
    if (v > local_max) local_max = v;
  }
  smem[tid] = local_max;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) {
      float a = smem[tid];
      float b = smem[tid + s];
      smem[tid] = (b > a) ? b : a;
    }
    __syncthreads();
  }
  float row_max = smem[0];
  __syncthreads();
  float local_sum = 0.0f;
  for (uint32_t c = tid; c < 2048u; c += 256u) {
    local_sum += expf(x[base + c] - row_max);
  }
  smem[tid] = local_sum;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) smem[tid] += smem[tid + s];
    __syncthreads();
  }
  float row_sum = smem[0];
  for (uint32_t c = tid; c < 2048u; c += 256u) {
    y[base + c] = expf(x[base + c] - row_max) / row_sum;
  }
}

// gb02: 3-pass shared tree layernorm + affine [16384, 2048]
__global__ void gb02_layernorm_affine_naive_cu(const float *__restrict__ x,
                                               const float *__restrict__ g,
                                               const float *__restrict__ b,
                                               float *__restrict__ y,
                                               uint32_t rows, uint32_t cols,
                                               float eps) {
  __shared__ float smem[256];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t base = row * 2048u;
  float local_sum = 0.0f;
  for (uint32_t c = tid; c < 2048u; c += 256u) local_sum += x[base + c];
  smem[tid] = local_sum;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) smem[tid] += smem[tid + s];
    __syncthreads();
  }
  float mean = smem[0] / 2048.0f;
  __syncthreads();
  float local_var = 0.0f;
  for (uint32_t c = tid; c < 2048u; c += 256u) {
    float d = x[base + c] - mean;
    local_var += d * d;
  }
  smem[tid] = local_var;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) smem[tid] += smem[tid + s];
    __syncthreads();
  }
  float var = smem[0] / 2048.0f;
  float inv_std = 1.0f / sqrtf(var + eps);
  for (uint32_t c = tid; c < 2048u; c += 256u) {
    y[base + c] = (x[base + c] - mean) * inv_std * g[c] + b[c];
  }
}

// gb03: naive 1-thread-per-row GEMV [8192, 8192]
__global__ void gb03_dense_gemv_naive_cu(const float *__restrict__ a,
                                         const float *__restrict__ x,
                                         float *__restrict__ y, uint32_t rows,
                                         uint32_t cols) {
  uint32_t row = blockIdx.x * 256u + threadIdx.x;
  if (row < 8192u) {
    uint32_t base = row * 8192u;
    float acc = 0.0f;
    for (uint32_t k = 0; k < 8192u; ++k) acc += a[base + k] * x[k];
    y[row] = acc;
  }
}

// gb04: naive direct 2D transpose [8192, 8192]
__global__ void gb04_matrix_transpose_naive_cu(const float *__restrict__ a,
                                               float *__restrict__ b,
                                               uint32_t n) {
  uint32_t col = blockIdx.x * 16u + threadIdx.x;
  uint32_t row = blockIdx.y * 16u + threadIdx.y;
  if (row < 8192u && col < 8192u) {
    b[col * 8192u + row] = a[row * 8192u + col];
  }
}

// gb05: naive textbook shared-memory atomicAdd histogram [67108864] -> 256
__global__ void gb05_histogram256_naive_cu(const uint32_t *__restrict__ x,
                                           uint32_t *__restrict__ out,
                                           uint32_t n) {
  __shared__ uint32_t shist[256];
  uint32_t tid = threadIdx.x;
  shist[tid] = 0u;
  __syncthreads();
  uint32_t blk_base = blockIdx.x * 65536u;
  for (uint32_t t = 0; t < 256u; ++t) {
    uint32_t v = x[blk_base + t * 256u + tid] & 255u;
    atomicAdd(&shist[v], 1u);
  }
  __syncthreads();
  atomicAdd(&out[tid], shist[tid]);
}

// gb06: naive 2D 5-point Jacobi stencil [4096, 4096]
__global__ void gb06_stencil2d_5pt_naive_cu(const float *__restrict__ in,
                                            float *__restrict__ out,
                                            uint32_t n) {
  uint32_t c = blockIdx.x * 16u + threadIdx.x;
  uint32_t r = blockIdx.y * 16u + threadIdx.y;
  if (r < 4096u && c < 4096u) {
    uint32_t idx = r * 4096u + c;
    float center = in[idx];
    if (r > 0u && r < 4095u && c > 0u && c < 4095u) {
      out[idx] = 0.2f * (center + in[idx - 4096u] + in[idx + 4096u] +
                         in[idx - 1u] + in[idx + 1u]);
    } else {
      out[idx] = center;
    }
  }
}

// gb07: naive Hillis-Steele shared inclusive scan [16384, 1024]
__global__ void gb07_inclusive_scan_naive_cu(const float *__restrict__ in,
                                             float *__restrict__ out,
                                             uint32_t rows, uint32_t cols) {
  __shared__ float smem[2048];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t idx = row * 1024u + tid;
  smem[tid] = in[idx];
  __syncthreads();
  uint32_t off = 1u;
  for (uint32_t step = 0; step < 10u; ++step) {
    uint32_t src = (step & 1u) * 1024u;
    uint32_t dst = ((step + 1u) & 1u) * 1024u;
    float cur = smem[src + tid];
    smem[dst + tid] = (tid >= off) ? (cur + smem[src + tid - off]) : cur;
    __syncthreads();
    off <<= 1;
  }
  out[idx] = smem[tid];
}

// gb08: naive branchy piecewise GeLU + clamp [67108864]
__global__ void gb08_branchy_gelu_clamp_naive_cu(const float *__restrict__ in,
                                                 float *__restrict__ out,
                                                 uint32_t n) {
  uint32_t gid = blockIdx.x * 256u + threadIdx.x;
  for (uint32_t i = gid; i < 67108864u; i += 16777216u) {
    float x = in[i];
    float y = 0.0f;
    if (x <= -3.0f) {
      y = 0.0f;
    } else if (x >= 3.0f) {
      y = 3.0f;
    } else {
      float z = 0.7978845608f * (x + 0.044715f * x * x * x);
      float g = 0.5f * x * (1.0f + tanhf(z));
      if (g > 3.0f)
        y = 3.0f;
      else if (g < -0.2f)
        y = -0.2f;
      else
        y = g;
    }
    out[i] = y;
  }
}

// gb09: naive absmax INT8x4 quantization [16384, 2048]
__global__ void gb09_absmax_int8_quant_naive_cu(const float *__restrict__ x,
                                                uint32_t *__restrict__ q,
                                                float *__restrict__ scales,
                                                uint32_t rows, uint32_t cols) {
  __shared__ float smem[256];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t row_base = row * 2048u;
  float local_amax = 0.0f;
  for (uint32_t c = tid; c < 2048u; c += 256u) {
    float av = fabsf(x[row_base + c]);
    if (av > local_amax) local_amax = av;
  }
  smem[tid] = local_amax;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) {
      float a = smem[tid];
      float b = smem[tid + s];
      smem[tid] = (b > a) ? b : a;
    }
    __syncthreads();
  }
  float amax = smem[0];
  float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1e-8f;
  float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
  if (tid == 0u) scales[row] = scale;
  uint32_t q_base = row * 512u;
  for (uint32_t g = tid; g < 512u; g += 256u) {
    uint32_t c0 = row_base + g * 4u;
    float f0 = x[c0] * inv_scale;
    float f1 = x[c0 + 1u] * inv_scale;
    float f2 = x[c0 + 2u] * inv_scale;
    float f3 = x[c0 + 3u] * inv_scale;
    float q0 = (f0 > 127.0f) ? 127.0f : ((f0 < -127.0f) ? -127.0f : f0);
    float q1 = (f1 > 127.0f) ? 127.0f : ((f1 < -127.0f) ? -127.0f : f1);
    float q2 = (f2 > 127.0f) ? 127.0f : ((f2 < -127.0f) ? -127.0f : f2);
    float q3 = (f3 > 127.0f) ? 127.0f : ((f3 < -127.0f) ? -127.0f : f3);
    uint32_t b0 = ((uint32_t)(q0 + 127.5f) - 127u) & 255u;
    uint32_t b1 = ((uint32_t)(q1 + 127.5f) - 127u) & 255u;
    uint32_t b2 = ((uint32_t)(q2 + 127.5f) - 127u) & 255u;
    uint32_t b3 = ((uint32_t)(q3 + 127.5f) - 127u) & 255u;
    q[q_base + g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
}

// gb10: naive triple-nested batched 32x32 matmul [4096, 32, 32]
__global__ void gb10_batched_matmul32_naive_cu(const float *__restrict__ a,
                                               const float *__restrict__ b,
                                               float *__restrict__ c,
                                               uint32_t batches) {
  uint32_t batch = blockIdx.x;
  uint32_t tx = threadIdx.x;
  uint32_t ty = threadIdx.y;
  uint32_t base = batch * 1024u;
  uint32_t r0 = ty * 2u;
  uint32_t c0 = tx * 2u;
  for (uint32_t dr = 0; dr < 2u; ++dr) {
    uint32_t r = r0 + dr;
    for (uint32_t dc = 0; dc < 2u; ++dc) {
      uint32_t col = c0 + dc;
      float acc = 0.0f;
      for (uint32_t k = 0; k < 32u; ++k) {
        acc += a[base + r * 32u + k] * b[base + k * 32u + col];
      }
      c[base + r * 32u + col] = acc;
    }
  }
}

// ===========================================================================
// Part B (Idiomatic #11..#15): Hand-Optimized float4 + Warp Shuffle + Swizzle
// ===========================================================================

// gb11: 1-pass online safe softmax [16384, 2048]
__global__ void gb11_row_softmax_idiom_cu(const float4 *__restrict__ x,
                                          float4 *__restrict__ y, uint32_t rows,
                                          uint32_t cols) {
  __shared__ float smem[16];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t lane = tid & 31u;
  uint32_t wid = tid >> 5;
  uint32_t base4 = row * 512u + tid * 2u;
  float4 x0 = x[base4];
  float4 x1 = x[base4 + 1u];
  float wm = fmaxf(fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w)),
                   fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w)));
  const float l2e = 1.44269504f;
  float e0x = exp2f((x0.x - wm) * l2e);
  float e0y = exp2f((x0.y - wm) * l2e);
  float e0z = exp2f((x0.z - wm) * l2e);
  float e0w = exp2f((x0.w - wm) * l2e);
  float e1x = exp2f((x1.x - wm) * l2e);
  float e1y = exp2f((x1.y - wm) * l2e);
  float e1z = exp2f((x1.z - wm) * l2e);
  float e1w = exp2f((x1.w - wm) * l2e);
  float tm = wm;
  float wd = (e0x + e0y + e0z + e0w) + (e1x + e1y + e1z + e1w);
  #pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    float om = __shfl_xor_sync(0xffffffffu, wm, mask);
    float od = __shfl_xor_sync(0xffffffffu, wd, mask);
    float nm = fmaxf(wm, om);
    wd = fmaf(wd, exp2f((wm - nm) * l2e), od * exp2f((om - nm) * l2e));
    wm = nm;
  }
  if (lane == 0u) {
    smem[wid] = wm;
    smem[wid + 8u] = wd;
  }
  __syncthreads();
  float rm0 = smem[0], rm1 = smem[1], rm2 = smem[2], rm3 = smem[3];
  float rm4 = smem[4], rm5 = smem[5], rm6 = smem[6], rm7 = smem[7];
  float row_m = fmaxf(fmaxf(fmaxf(rm0, rm1), fmaxf(rm2, rm3)),
                      fmaxf(fmaxf(rm4, rm5), fmaxf(rm6, rm7)));
  float row_d =
      smem[8] * exp2f((rm0 - row_m) * l2e) +
      smem[9] * exp2f((rm1 - row_m) * l2e) +
      smem[10] * exp2f((rm2 - row_m) * l2e) +
      smem[11] * exp2f((rm3 - row_m) * l2e) +
      smem[12] * exp2f((rm4 - row_m) * l2e) +
      smem[13] * exp2f((rm5 - row_m) * l2e) +
      smem[14] * exp2f((rm6 - row_m) * l2e) +
      smem[15] * exp2f((rm7 - row_m) * l2e);
  float sc = exp2f((tm - row_m) * l2e) / row_d;
  y[base4] = make_float4(e0x * sc, e0y * sc, e0z * sc, e0w * sc);
  y[base4 + 1u] = make_float4(e1x * sc, e1y * sc, e1z * sc, e1w * sc);
}

// gb12: 1-pass float4 LayerNorm + affine [16384, 2048]
__global__ void gb12_layernorm_affine_idiom_cu(const float4 *__restrict__ x,
                                               const float4 *__restrict__ g,
                                               const float4 *__restrict__ b,
                                               float4 *__restrict__ y,
                                               uint32_t rows, uint32_t cols,
                                               float eps) {
  __shared__ float smem[16];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t lane = tid & 31u;
  uint32_t wid = tid >> 5;
  uint32_t base4 = row * 512u + tid * 2u;
  uint32_t p4 = tid * 2u;
  float4 x0 = x[base4], x1 = x[base4 + 1u];
  float4 g0 = __ldg(&g[p4]), g1 = __ldg(&g[p4 + 1u]);
  float4 b0 = __ldg(&b[p4]), b1 = __ldg(&b[p4 + 1u]);
  float s1 = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
  float s2 = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
             (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
  s1 = warp_sum(s1);
  s2 = warp_sum(s2);
  if (lane == 0u) {
    smem[wid] = s1;
    smem[wid + 8u] = s2;
  }
  __syncthreads();
  float tot_s1 = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] +
                 smem[6] + smem[7];
  float tot_s2 = smem[8] + smem[9] + smem[10] + smem[11] + smem[12] + smem[13] +
                 smem[14] + smem[15];
  float inv_c = 1.0f / 2048.0f;
  float mean = tot_s1 * inv_c;
  float var = fmaxf(fmaf(tot_s2, inv_c, -mean * mean), 0.0f);
  float inv_std = rsqrtf(var + eps);
  y[base4] = make_float4(fmaf((x0.x - mean) * inv_std, g0.x, b0.x),
                         fmaf((x0.y - mean) * inv_std, g0.y, b0.y),
                         fmaf((x0.z - mean) * inv_std, g0.z, b0.z),
                         fmaf((x0.w - mean) * inv_std, g0.w, b0.w));
  y[base4 + 1u] = make_float4(fmaf((x1.x - mean) * inv_std, g1.x, b1.x),
                              fmaf((x1.y - mean) * inv_std, g1.y, b1.y),
                              fmaf((x1.z - mean) * inv_std, g1.z, b1.z),
                              fmaf((x1.w - mean) * inv_std, g1.w, b1.w));
}

// gb13: warp-coalesced float4 GEMV [8192, 8192]
__global__ void gb13_dense_gemv_idiom_cu(const float4 *__restrict__ a,
                                         const float4 *__restrict__ x,
                                         float *__restrict__ y, uint32_t rows,
                                         uint32_t cols) {
  uint32_t tid = threadIdx.x;
  uint32_t lane = tid & 31u;
  uint32_t wid = tid >> 5;
  uint32_t row = blockIdx.x * 8u + wid;
  uint32_t row_v4 = row * 2048u;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t step = 0; step < 32u; ++step) {
    uint32_t k0 = step * 64u + lane;
    uint32_t k1 = k0 + 32u;
    float4 a0 = a[row_v4 + k0];
    float4 x0 = __ldg(&x[k0]);
    float4 a1 = a[row_v4 + k1];
    float4 x1 = __ldg(&x[k1]);
    acc0 = fmaf(a0.x, x0.x, acc0);
    acc0 = fmaf(a0.y, x0.y, acc0);
    acc0 = fmaf(a0.z, x0.z, acc0);
    acc0 = fmaf(a0.w, x0.w, acc0);
    acc1 = fmaf(a1.x, x1.x, acc1);
    acc1 = fmaf(a1.y, x1.y, acc1);
    acc1 = fmaf(a1.z, x1.z, acc1);
    acc1 = fmaf(a1.w, x1.w, acc1);
  }
  float sum = warp_sum(acc0 + acc1);
  if (lane == 0u) y[row] = sum;
}

// gb14: 32x32 Swizzle128B float4 bank-conflict-free transpose [8192, 8192]
__global__ void gb14_matrix_transpose_idiom_cu(const float4 *__restrict__ a,
                                               float4 *__restrict__ b,
                                               uint32_t n) {
  __shared__ float smem[1024];
  uint32_t bx = blockIdx.x;
  uint32_t by = blockIdx.y;
  uint32_t tid = threadIdx.x;
  uint32_t r_loc = tid >> 3;
  uint32_t c4_loc = tid & 7u;
  uint32_t c_loc = c4_loc * 4u;
  float4 v = a[(by * 32u + r_loc) * 2048u + bx * 8u + c4_loc];
  smem[r_loc * 32u + ((c_loc + 0u) ^ r_loc)] = v.x;
  smem[r_loc * 32u + ((c_loc + 1u) ^ r_loc)] = v.y;
  smem[r_loc * 32u + ((c_loc + 2u) ^ r_loc)] = v.z;
  smem[r_loc * 32u + ((c_loc + 3u) ^ r_loc)] = v.w;
  __syncthreads();
  uint32_t tr_r0 = c4_loc * 4u;
  float t0 = smem[(tr_r0 + 0u) * 32u + (r_loc ^ (tr_r0 + 0u))];
  float t1 = smem[(tr_r0 + 1u) * 32u + (r_loc ^ (tr_r0 + 1u))];
  float t2 = smem[(tr_r0 + 2u) * 32u + (r_loc ^ (tr_r0 + 2u))];
  float t3 = smem[(tr_r0 + 3u) * 32u + (r_loc ^ (tr_r0 + 3u))];
  b[(bx * 32u + r_loc) * 2048u + by * 8u + c4_loc] = make_float4(t0, t1, t2, t3);
}

// gb15: idiomatic uint4 vectorized 4-way privatized shared-memory atomic histogram
__global__ void gb15_histogram256_idiom_cu(const uint4 *__restrict__ x,
                                           uint32_t *__restrict__ out,
                                           uint32_t n) {
  __shared__ uint32_t shist[4][256];
  uint32_t tid = threadIdx.x;
  uint32_t sub = tid & 3u;
  shist[0][tid] = 0u;
  shist[1][tid] = 0u;
  shist[2][tid] = 0u;
  shist[3][tid] = 0u;
  __syncthreads();
  uint32_t blk_v4 = blockIdx.x * 16384u;
  for (uint32_t s = 0; s < 64u; ++s) {
    uint4 v = __ldg(&x[blk_v4 + s * 256u + tid]);
    atomicAdd(&shist[sub][v.x & 255u], 1u);
    atomicAdd(&shist[sub][v.y & 255u], 1u);
    atomicAdd(&shist[sub][v.z & 255u], 1u);
    atomicAdd(&shist[sub][v.w & 255u], 1u);
  }
  __syncthreads();
  uint32_t tot = shist[0][tid] + shist[1][tid] + shist[2][tid] + shist[3][tid];
  atomicAdd(&out[tid], tot);
}

static void scrub_l2(uint32_t *d_scrub, size_t n_u32, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(d_scrub, 0, n_u32 * sizeof(uint32_t), stream));
}

template <typename F>
static double time_kernel(F launch, uint32_t *d_scrub, size_t scrub_u32,
                          cudaStream_t stream, cudaEvent_t ev0,
                          cudaEvent_t ev1) {
  for (int i = 0; i < 10; ++i) {
    scrub_l2(d_scrub, scrub_u32, stream);
    launch();
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  float samples[50];
  for (int i = 0; i < 50; ++i) {
    scrub_l2(d_scrub, scrub_u32, stream);
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    launch();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&samples[i], ev0, ev1));
  }
  return (double)median_f32(samples, 50);
}

static void report(const char *name, double med_ms, double bytes,
                   double max_err) {
  double bw = (bytes * 1e-6) / med_ms;
  printf("NVCC_BENCH kernel=%s us=%.2f bw_gbs=%.2f max_err=%.6f\n", name,
         med_ms * 1000.0, bw, max_err);
}

int main(void) {
  cudaStream_t stream;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  const size_t N64M = 67108864ull;
  const size_t N32M = 33554432ull;
  const size_t N4M = 4194304ull;
  const size_t SCRUB_U32 = 67108864ull; // 256 MiB L2 scrub (> 129 MiB GB300 L2)

  float *h_xnorm = (float *)malloc(N32M * sizeof(float));
  float *h_gamma = (float *)malloc(2048 * sizeof(float));
  float *h_beta = (float *)malloc(2048 * sizeof(float));
  float *h_mata = (float *)malloc(N64M * sizeof(float));
  float *h_vecx = (float *)malloc(8192 * sizeof(float));
  float *h_matb = (float *)malloc(N4M * sizeof(float));
  float *h_gelu = (float *)malloc(N64M * sizeof(float));
  uint32_t *h_hist = (uint32_t *)malloc(N64M * sizeof(uint32_t));
  float *h_out = (float *)malloc(N64M * sizeof(float));
  uint32_t *h_uout = (uint32_t *)malloc(8388608ull * sizeof(uint32_t));
  float *h_scales = (float *)malloc(16384 * sizeof(float));

  for (size_t i = 0; i < N32M; ++i)
    h_xnorm[i] = det_f32(i, 1315423911ull, 2654435761ull, 1024ull, 0.005859375f, -3.0f);
  for (size_t i = 0; i < 2048; ++i) {
    h_gamma[i] = det_f32(i, 7919ull, 104729ull, 256ull, 0.00390625f, 0.5f);
    h_beta[i] = det_f32(i, 6151ull, 98317ull, 256ull, 0.001953125f, -0.25f);
  }
  for (size_t i = 0; i < N64M; ++i) {
    h_mata[i] = det_f32(i, 2654435761ull, 1013904223ull, 256ull, 0.0009765625f, -0.125f);
    h_gelu[i] = det_f32(i, 1315423911ull, 2654435761ull, 1024ull, 0.0078125f, -4.0f);
    h_hist[i] = det_hist_u32(i);
  }
  for (size_t i = 0; i < 8192; ++i)
    h_vecx[i] = det_f32(i, 2246822519ull, 3266489917ull, 256ull, 0.0009765625f, -0.125f);
  for (size_t i = 0; i < N4M; ++i)
    h_matb[i] = det_f32(i, 3266489917ull, 668265263ull, 256ull, 0.0009765625f, -0.125f);

  float *d_xnorm, *d_gamma, *d_beta, *d_mata, *d_vecx, *d_matb, *d_gelu, *d_out, *d_scales;
  uint32_t *d_hist, *d_uout, *d_scrub;
  CUDA_CHECK(cudaMalloc(&d_xnorm, N32M * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gamma, 2048 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_beta, 2048 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mata, N64M * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_vecx, 8192 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_matb, N4M * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gelu, N64M * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_hist, N64M * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_out, N64M * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_uout, 8388608ull * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_scales, 16384 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_scrub, SCRUB_U32 * sizeof(uint32_t)));

  CUDA_CHECK(cudaMemcpy(d_xnorm, h_xnorm, N32M * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma, 2048 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_beta, h_beta, 2048 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mata, h_mata, N64M * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_vecx, h_vecx, 8192 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_matb, h_matb, N4M * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gelu, h_gelu, N64M * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_hist, h_hist, N64M * sizeof(uint32_t), cudaMemcpyHostToDevice));

  // Precompute CPU histogram reference once
  uint32_t ref_hist[256] = {0};
  for (size_t i = 0; i < N64M; ++i) ref_hist[h_hist[i] & 255u]++;

  // gb01
  {
    double ms = time_kernel(
        [&]() { gb01_row_softmax_naive_cu<<<16384, 256, 0, stream>>>(d_xnorm, d_out, 16384, 2048); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N32M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 16384; r += 1023) {
      double mx = -1e30;
      for (size_t c = 0; c < 2048; ++c) if (h_xnorm[r * 2048 + c] > mx) mx = h_xnorm[r * 2048 + c];
      double s = 0.0;
      for (size_t c = 0; c < 2048; ++c) s += exp((double)h_xnorm[r * 2048 + c] - mx);
      for (size_t c = 0; c < 2048; ++c) {
        double ref = exp((double)h_xnorm[r * 2048 + c] - mx) / s;
        double d = fabs((double)h_out[r * 2048 + c] - ref);
        if (d > err) err = d;
      }
    }
    report("gb01_row_softmax_naive", ms, 268435456.0, err);
  }

  // gb02
  {
    double ms = time_kernel(
        [&]() { gb02_layernorm_affine_naive_cu<<<16384, 256, 0, stream>>>(d_xnorm, d_gamma, d_beta, d_out, 16384, 2048, 1e-5f); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N32M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 16384; r += 1023) {
      double s = 0.0;
      for (size_t c = 0; c < 2048; ++c) s += h_xnorm[r * 2048 + c];
      double mean = s / 2048.0;
      double v = 0.0;
      for (size_t c = 0; c < 2048; ++c) { double d = h_xnorm[r * 2048 + c] - mean; v += d * d; }
      double inv = 1.0 / sqrt(v / 2048.0 + 1e-5);
      for (size_t c = 0; c < 2048; ++c) {
        double ref = (h_xnorm[r * 2048 + c] - mean) * inv * h_gamma[c] + h_beta[c];
        double d = fabs((double)h_out[r * 2048 + c] - ref);
        if (d > err) err = d;
      }
    }
    report("gb02_layernorm_affine_naive", ms, 268451840.0, err);
  }

  // gb03
  {
    double ms = time_kernel(
        [&]() { gb03_dense_gemv_naive_cu<<<32, 256, 0, stream>>>(d_mata, d_vecx, d_out, 8192, 8192); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, 8192 * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 8192; r += 257) {
      double acc = 0.0;
      for (size_t k = 0; k < 8192; ++k) acc += (double)h_mata[r * 8192 + k] * (double)h_vecx[k];
      double d = fabs((double)h_out[r] - acc);
      if (d > err) err = d;
    }
    report("gb03_dense_gemv_naive", ms, 268500992.0, err);
  }

  // gb04
  {
    dim3 g(512, 512, 1), b(16, 16, 1);
    double ms = time_kernel(
        [&]() { gb04_matrix_transpose_naive_cu<<<g, b, 0, stream>>>(d_mata, d_out, 8192); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N64M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 8192; r += 127)
      for (size_t c = 0; c < 8192; c += 131) {
        double d = fabs((double)h_out[c * 8192 + r] - (double)h_mata[r * 8192 + c]);
        if (d > err) err = d;
      }
    report("gb04_matrix_transpose_naive", ms, 536870912.0, err);
  }

  // gb05
  {
    double ms = time_kernel(
        [&]() {
          CUDA_CHECK(cudaMemsetAsync(d_uout, 0, 256 * sizeof(uint32_t), stream));
          gb05_histogram256_naive_cu<<<1024, 256, 0, stream>>>(d_hist, d_uout, 67108864);
        },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_uout, d_uout, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (int i = 0; i < 256; ++i) {
      double d = fabs((double)h_uout[i] - (double)ref_hist[i]);
      if (d > err) err = d;
    }
    report("gb05_histogram256_naive", ms, 268436480.0, err);
  }

  // gb06
  {
    dim3 g(256, 256, 1), b(16, 16, 1);
    double ms = time_kernel(
        [&]() { gb06_stencil2d_5pt_naive_cu<<<g, b, 0, stream>>>(d_mata, d_out, 4096); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, 16777216ull * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 4096; r += 63)
      for (size_t c = 0; c < 4096; c += 67) {
        size_t idx = r * 4096 + c;
        double ref = (r > 0 && r < 4095 && c > 0 && c < 4095)
                         ? 0.2 * ((double)h_mata[idx] + h_mata[idx - 4096] + h_mata[idx + 4096] + h_mata[idx - 1] + h_mata[idx + 1])
                         : (double)h_mata[idx];
        double d = fabs((double)h_out[idx] - ref);
        if (d > err) err = d;
      }
    report("gb06_stencil2d_5pt_naive", ms, 134217728.0, err);
  }

  // gb07
  {
    double ms = time_kernel(
        [&]() { gb07_inclusive_scan_naive_cu<<<16384, 1024, 0, stream>>>(d_mata, d_out, 16384, 1024); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, 16777216ull * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 16384; r += 511) {
      double acc = 0.0;
      for (size_t c = 0; c < 1024; ++c) {
        acc += (double)h_mata[r * 1024 + c];
        double d = fabs((double)h_out[r * 1024 + c] - acc);
        if (d > err) err = d;
      }
    }
    report("gb07_inclusive_scan_naive", ms, 134217728.0, err);
  }

  // gb08
  {
    double ms = time_kernel(
        [&]() { gb08_branchy_gelu_clamp_naive_cu<<<65536, 256, 0, stream>>>(d_gelu, d_out, 67108864); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N64M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t i = 0; i < N64M; i += 4099) {
      double x = h_gelu[i];
      double ref = 0.0;
      if (x <= -3.0) ref = 0.0;
      else if (x >= 3.0) ref = 3.0;
      else {
        double z = 0.7978845608 * (x + 0.044715 * x * x * x);
        double g = 0.5 * x * (1.0 + tanh(z));
        ref = (g > 3.0) ? 3.0 : ((g < -0.2) ? -0.2 : g);
      }
      double d = fabs((double)h_out[i] - ref);
      if (d > err) err = d;
    }
    report("gb08_branchy_gelu_clamp_naive", ms, 536870912.0, err);
  }

  // gb09
  {
    double ms = time_kernel(
        [&]() { gb09_absmax_int8_quant_naive_cu<<<16384, 256, 0, stream>>>(d_xnorm, d_uout, d_scales, 16384, 2048); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_uout, d_uout, 8388608ull * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales, d_scales, 16384 * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 16384; r += 1023) {
      double amax = 0.0;
      for (size_t c = 0; c < 2048; ++c) {
        double a = fabs((double)h_xnorm[r * 2048 + c]);
        if (a > amax) amax = a;
      }
      double sc = (amax > 1e-8) ? (amax / 127.0) : 1e-8;
      double dsc = fabs((double)h_scales[r] - sc);
      if (dsc > err) err = dsc;
      double inv = (amax > 1e-8) ? (127.0 / amax) : 0.0;
      for (size_t g = 0; g < 512; ++g) {
        uint32_t got = h_uout[r * 512 + g];
        for (int k = 0; k < 4; ++k) {
          int8_t qb = (int8_t)((got >> (k * 8)) & 255u);
          double ref_f = (double)h_xnorm[r * 2048 + g * 4 + k] * inv;
          if (ref_f > 127.0) ref_f = 127.0;
          if (ref_f < -127.0) ref_f = -127.0;
          int ref_i = (int)floor(ref_f + 0.5);
          int diff = abs((int)qb - ref_i);
          if (diff > 1) err = (double)diff;
        }
      }
    }
    report("gb09_absmax_int8_quant_naive", ms, 167837696.0, err);
  }

  // gb10
  {
    dim3 g(4096, 1, 1), b(16, 16, 1);
    double ms = time_kernel(
        [&]() { gb10_batched_matmul32_naive_cu<<<g, b, 0, stream>>>(d_mata, d_matb, d_out, 4096); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N4M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t bt = 0; bt < 4096; bt += 257) {
      size_t base = bt * 1024;
      for (size_t r = 0; r < 32; r += 5)
        for (size_t c = 0; c < 32; c += 7) {
          double acc = 0.0;
          for (size_t k = 0; k < 32; ++k)
            acc += (double)h_mata[base + r * 32 + k] * (double)h_matb[base + k * 32 + c];
          double d = fabs((double)h_out[base + r * 32 + c] - acc);
          if (d > err) err = d;
        }
    }
    report("gb10_batched_matmul32_naive", ms, 50331648.0, err);
  }

  // gb11
  {
    double ms = time_kernel(
        [&]() { gb11_row_softmax_idiom_cu<<<16384, 256, 0, stream>>>((const float4 *)d_xnorm, (float4 *)d_out, 16384, 2048); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N32M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 16384; r += 1023) {
      double mx = -1e30;
      for (size_t c = 0; c < 2048; ++c) if (h_xnorm[r * 2048 + c] > mx) mx = h_xnorm[r * 2048 + c];
      double s = 0.0;
      for (size_t c = 0; c < 2048; ++c) s += exp((double)h_xnorm[r * 2048 + c] - mx);
      for (size_t c = 0; c < 2048; ++c) {
        double ref = exp((double)h_xnorm[r * 2048 + c] - mx) / s;
        double d = fabs((double)h_out[r * 2048 + c] - ref);
        if (d > err) err = d;
      }
    }
    report("gb11_row_softmax_idiom", ms, 268435456.0, err);
  }

  // gb12
  {
    double ms = time_kernel(
        [&]() { gb12_layernorm_affine_idiom_cu<<<16384, 256, 0, stream>>>((const float4 *)d_xnorm, (const float4 *)d_gamma, (const float4 *)d_beta, (float4 *)d_out, 16384, 2048, 1e-5f); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N32M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 16384; r += 1023) {
      double s = 0.0;
      for (size_t c = 0; c < 2048; ++c) s += h_xnorm[r * 2048 + c];
      double mean = s / 2048.0;
      double v = 0.0;
      for (size_t c = 0; c < 2048; ++c) { double d = h_xnorm[r * 2048 + c] - mean; v += d * d; }
      double inv = 1.0 / sqrt(v / 2048.0 + 1e-5);
      for (size_t c = 0; c < 2048; ++c) {
        double ref = (h_xnorm[r * 2048 + c] - mean) * inv * h_gamma[c] + h_beta[c];
        double d = fabs((double)h_out[r * 2048 + c] - ref);
        if (d > err) err = d;
      }
    }
    report("gb12_layernorm_affine_idiom", ms, 268451840.0, err);
  }

  // gb13
  {
    double ms = time_kernel(
        [&]() { gb13_dense_gemv_idiom_cu<<<1024, 256, 0, stream>>>((const float4 *)d_mata, (const float4 *)d_vecx, d_out, 8192, 8192); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, 8192 * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 8192; r += 257) {
      double acc = 0.0;
      for (size_t k = 0; k < 8192; ++k) acc += (double)h_mata[r * 8192 + k] * (double)h_vecx[k];
      double d = fabs((double)h_out[r] - acc);
      if (d > err) err = d;
    }
    report("gb13_dense_gemv_idiom", ms, 268500992.0, err);
  }

  // gb14
  {
    dim3 g(256, 256, 1), b(256, 1, 1);
    double ms = time_kernel(
        [&]() { gb14_matrix_transpose_idiom_cu<<<g, b, 0, stream>>>((const float4 *)d_mata, (float4 *)d_out, 8192); },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N64M * sizeof(float), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (size_t r = 0; r < 8192; r += 127)
      for (size_t c = 0; c < 8192; c += 131) {
        double d = fabs((double)h_out[c * 8192 + r] - (double)h_mata[r * 8192 + c]);
        if (d > err) err = d;
      }
    report("gb14_matrix_transpose_idiom", ms, 536870912.0, err);
  }

  // gb15
  {
    double ms = time_kernel(
        [&]() {
          CUDA_CHECK(cudaMemsetAsync(d_uout, 0, 256 * sizeof(uint32_t), stream));
          gb15_histogram256_idiom_cu<<<1024, 256, 0, stream>>>((const uint4 *)d_hist, d_uout, 67108864);
        },
        d_scrub, SCRUB_U32, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpy(h_uout, d_uout, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    double err = 0.0;
    for (int i = 0; i < 256; ++i) {
      double d = fabs((double)h_uout[i] - (double)ref_hist[i]);
      if (d > err) err = d;
    }
    report("gb15_histogram256_idiom", ms, 268436480.0, err);
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  cudaStreamDestroy(stream);
  cudaFree(d_xnorm); cudaFree(d_gamma); cudaFree(d_beta);
  cudaFree(d_mata); cudaFree(d_vecx); cudaFree(d_matb);
  cudaFree(d_gelu); cudaFree(d_hist); cudaFree(d_out);
  cudaFree(d_uout); cudaFree(d_scales); cudaFree(d_scrub);
  free(h_xnorm); free(h_gamma); free(h_beta);
  free(h_mata); free(h_vecx); free(h_matb);
  free(h_gelu); free(h_hist); free(h_out);
  free(h_uout); free(h_scales);
  return 0;
}
