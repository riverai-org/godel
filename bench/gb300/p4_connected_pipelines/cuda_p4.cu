// Bar A Reference Benchmark for GB300 Pack 4 (`gb46`..`gb60`):
// Compares BOTH Unfused Multi-Launch CUDA C++ (`NVCC_UNFUSED_BENCH`) AND
// Hand-Tuned Fused CUDA C++ (`NVCC_FUSED_BENCH`) compiled with:
//   nvcc -O3 -arch=sm_103a --use_fast_math -Xptxas -O3 -Xptxas -v -DNDEBUG --extended-lambda
//
// Auto-dispatches on visible device count:
//   - `ngpu == 1`: single-GPU pipelines `gb46..gb56`
//   - `ngpu >= 3`: multi-GPU NVLink-5 pipelines `gb57..gb60` (3 or 4 GPUs)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(err__));                                    \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

static inline float det_val(uint64_t idx, uint64_t mul, uint64_t add, uint64_t md,
                            float scale, float bias) {
  return float((idx * mul + add) % md) * scale + bias;
}

static inline uint16_t f32_to_bf16_bits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  uint32_t lsb = (u >> 16) & 1u;
  return uint16_t((u + 0x7fffu + lsb) >> 16);
}

static float median_ms(std::vector<float> &v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2 == 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

template <typename Fn>
static double time_gpu_single(cudaStream_t st, cudaEvent_t e0, cudaEvent_t e1, Fn &&fn) {
  for (int i = 0; i < 10; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<float> samples(50);
  for (int i = 0; i < 50; ++i) {
    CUDA_CHECK(cudaEventRecord(e0, st));
    fn();
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&samples[i], e0, e1));
  }
  return double(median_ms(samples));
}

static void report(const char *tag, const char *name, double med_ms, double bytes, double err) {
  double bw = (med_ms > 0.0) ? (bytes * 1e-6 / med_ms) : 0.0;
  printf("%s kernel=%s us=%.2f bw_gbs=%.2f max_err=%.6f\n", tag, name, med_ms * 1000.0, bw, err);
  fflush(stdout);
}

// ============================================================================
// Device helpers
// ============================================================================
__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

__device__ __forceinline__ float d_sigmoid(float x) {
  return __frcp_rn(1.0f + exp2f(x * -1.44269504f));
}

__device__ __forceinline__ float d_silu(float x) {
  return x * d_sigmoid(x);
}

__device__ __forceinline__ float d_clamped_swiglu(float g, float u) {
  float gc = fminf(fmaxf(g, -7.0f), 7.0f);
  float uc = fminf(fmaxf(u, -7.0f), 7.0f);
  return d_silu(gc) * uc;
}

__device__ __forceinline__ uint32_t cvt_bf16x2(float lo, float hi) {
  uint32_t res;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(lo), "f"(hi));
  return res;
}

__device__ __forceinline__ uint32_t cvt_e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return uint32_t(lo) | (uint32_t(hi) << 16);
}

// ============================================================================
// GB46: Pre-RMSNorm -> QK-RMSNorm -> Interleaved RoPE -> Paged KV Write
// ============================================================================
__global__ void gb46_fused_cu(
    const float4 *__restrict__ x_in, const float4 *__restrict__ v_in,
    const float4 *__restrict__ pre_w, const float4 *__restrict__ q_w,
    const float4 *__restrict__ k_w, const float *__restrict__ inv_freq,
    const uint32_t *__restrict__ positions, const uint32_t *__restrict__ page_table,
    float4 *__restrict__ q_out, float4 *__restrict__ k_cache, float4 *__restrict__ v_cache,
    float eps) {
  __shared__ float smem[8];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t lane = tid & 31u;
  uint32_t wid = tid >> 5;
  uint32_t hg = wid * 4u;
  uint32_t rbase = row * 1024u + hg * 32u + lane;
  uint32_t pbase = hg * 32u + lane;
  float4 x[4];
  float ws = 0.0f;
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    x[h] = __ldcs(&x_in[rbase + h * 32u]);
    ws = fmaf(x[h].w, x[h].w, fmaf(x[h].z, x[h].z, fmaf(x[h].y, x[h].y, fmaf(x[h].x, x[h].x, ws))));
  }
  ws = warp_sum(ws);
  if (lane == 0) smem[wid] = ws;
  __syncthreads();
  float ts = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
  float inv_pre = rsqrtf(fmaf(ts, 0.000244140625f, eps));
  float pos_f = float(__ldg(&positions[row]));
  float t0 = pos_f * __ldg(&inv_freq[lane * 2u]);
  float t1 = pos_f * __ldg(&inv_freq[lane * 2u + 1u]);
  float c0 = cosf(t0), sn0 = sinf(t0);
  float c1 = cosf(t1), sn1 = sinf(t1);
  uint32_t pg = __ldg(&page_table[row >> 4]) & 1023u;
  uint32_t dbase = (pg * 16u + (row & 15u)) * 1024u + hg * 32u + lane;
  float4 qw = __ldg(&q_w[lane]);
  float4 kw = __ldg(&k_w[lane]);
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float4 pw = __ldg(&pre_w[pbase + h * 32u]);
    float hx = x[h].x * inv_pre * pw.x;
    float hy = x[h].y * inv_pre * pw.y;
    float hz = x[h].z * inv_pre * pw.z;
    float hw = x[h].w * inv_pre * pw.w;
    float qks = warp_sum(fmaf(hw, hw, fmaf(hz, hz, fmaf(hy, hy, hx * hx))));
    float iq = rsqrtf(fmaf(qks, 0.0078125f, eps));
    float q0 = hx * iq * qw.x, q1 = hy * iq * qw.y, q2 = hz * iq * qw.z, q3 = hw * iq * qw.w;
    float k0 = hx * iq * kw.x, k1 = hy * iq * kw.y, k2 = hz * iq * kw.z, k3 = hw * iq * kw.w;
    __stcs(&q_out[rbase + h * 32u],
           make_float4(fmaf(q1, -sn0, q0 * c0), fmaf(q0, sn0, q1 * c0),
                       fmaf(q3, -sn1, q2 * c1), fmaf(q2, sn1, q3 * c1)));
    __stcs(&k_cache[dbase + h * 32u],
           make_float4(fmaf(k1, -sn0, k0 * c0), fmaf(k0, sn0, k1 * c0),
                       fmaf(k3, -sn1, k2 * c1), fmaf(k2, sn1, k3 * c1)));
    __stcs(&v_cache[dbase + h * 32u], __ldcs(&v_in[rbase + h * 32u]));
  }
}

// Unfused 4-stage GB46
__global__ void gb46_u1_prern(const float4 *__restrict__ x_in, const float4 *__restrict__ w,
                              float4 *__restrict__ tmp, float eps) {
  __shared__ float smem[8];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t b = row * 1024u + tid * 4u;
  float4 x[4]; float ws = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = __ldcs(&x_in[b + i]);
    ws = fmaf(x[i].w, x[i].w, fmaf(x[i].z, x[i].z, fmaf(x[i].y, x[i].y, fmaf(x[i].x, x[i].x, ws))));
  }
  ws = warp_sum(ws); if (lane == 0) smem[wid] = ws; __syncthreads();
  float ts = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
  float inv = rsqrtf(fmaf(ts, 0.000244140625f, eps));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 wi = __ldg(&w[tid * 4u + i]);
    __stcs(&tmp[b + i], make_float4(x[i].x * inv * wi.x, x[i].y * inv * wi.y, x[i].z * inv * wi.z, x[i].w * inv * wi.w));
  }
}

__global__ void gb46_u2_qknorm(const float4 *__restrict__ tmp, const float4 *__restrict__ qw,
                               const float4 *__restrict__ kw, float4 *__restrict__ qtmp,
                               float4 *__restrict__ ktmp, float eps) {
  uint32_t head_global = blockIdx.x * 4u + (threadIdx.x >> 5);
  uint32_t lane = threadIdx.x & 31u;
  uint32_t idx = head_global * 32u + lane;
  float4 h = __ldcs(&tmp[idx]);
  float s = warp_sum(fmaf(h.w, h.w, fmaf(h.z, h.z, fmaf(h.y, h.y, h.x * h.x))));
  float inv = rsqrtf(fmaf(s, 0.0078125f, eps));
  float4 qwi = __ldg(&qw[lane]), kwi = __ldg(&kw[lane]);
  __stcs(&qtmp[idx], make_float4(h.x * inv * qwi.x, h.y * inv * qwi.y, h.z * inv * qwi.z, h.w * inv * qwi.w));
  __stcs(&ktmp[idx], make_float4(h.x * inv * kwi.x, h.y * inv * kwi.y, h.z * inv * kwi.z, h.w * inv * kwi.w));
}

__global__ void gb46_u3_rope(const float4 *__restrict__ qin, const float4 *__restrict__ kin,
                             const float *__restrict__ inv_freq, const uint32_t *__restrict__ pos,
                             float4 *__restrict__ qout, float4 *__restrict__ ktmp) {
  uint32_t hg = blockIdx.x * 4u + (threadIdx.x >> 5);
  uint32_t row = hg >> 5;
  uint32_t lane = threadIdx.x & 31u;
  uint32_t idx = hg * 32u + lane;
  float pf = float(__ldg(&pos[row]));
  float t0 = pf * __ldg(&inv_freq[lane * 2u]), t1 = pf * __ldg(&inv_freq[lane * 2u + 1u]);
  float c0 = cosf(t0), s0 = sinf(t0), c1 = cosf(t1), s1 = sinf(t1);
  float4 q = __ldcs(&qin[idx]), k = __ldcs(&kin[idx]);
  __stcs(&qout[idx], make_float4(fmaf(q.y, -s0, q.x * c0), fmaf(q.x, s0, q.y * c0),
                                 fmaf(q.w, -s1, q.z * c1), fmaf(q.z, s1, q.w * c1)));
  __stcs(&ktmp[idx], make_float4(fmaf(k.y, -s0, k.x * c0), fmaf(k.x, s0, k.y * c0),
                                 fmaf(k.w, -s1, k.z * c1), fmaf(k.z, s1, k.w * c1)));
}

__global__ void gb46_u4_paged(const float4 *__restrict__ kin, const float4 *__restrict__ vin,
                              const uint32_t *__restrict__ pt, float4 *__restrict__ kc,
                              float4 *__restrict__ vc) {
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t pg = __ldg(&pt[row >> 4]) & 1023u;
  uint32_t sb = row * 1024u + tid * 4u;
  uint32_t db = (pg * 16u + (row & 15u)) * 1024u + tid * 4u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __stcs(&kc[db + i], __ldcs(&kin[sb + i]));
    __stcs(&vc[db + i], __ldcs(&vin[sb + i]));
  }
}

// ============================================================================
// GB47: MoE Sigmoid Top-4 Router -> Permute -> Clamped SwiGLU -> Combine + Resid
// ============================================================================
__global__ void gb47_fused_cu(
    const float *__restrict__ router_logits, const float4 *__restrict__ x_in,
    const float4 *__restrict__ gw, const float4 *__restrict__ uw, const float4 *__restrict__ eb,
    float4 *__restrict__ y_out, uint32_t *__restrict__ top_ids, float *__restrict__ top_w) {
  __shared__ float smem[40];
  __shared__ uint32_t s_ids[4];
  uint32_t tok = blockIdx.x, tid = threadIdx.x;
  if (tid < 32u) smem[tid] = d_sigmoid(__ldg(&router_logits[tok * 32u + tid]));
  __syncthreads();
  if (tid == 0) {
    float wsum = 0.0f;
    for (uint32_t k = 0; k < 4u; ++k) {
      float bv = -1.0f; uint32_t bi = 0;
      for (uint32_t e = 0; e < 32u; ++e) {
        if (smem[e] > bv) { bv = smem[e]; bi = e; }
      }
      smem[bi] = -2.0f;
      s_ids[k] = bi;
      smem[32u + k] = bv;
      wsum += bv;
    }
    float inv = __frcp_rn(wsum + 1e-6f);
    for (uint32_t k = 0; k < 4u; ++k) {
      smem[32u + k] *= inv;
      top_ids[tok * 4u + k] = s_ids[k];
      top_w[tok * 4u + k] = smem[32u + k];
    }
  }
  __syncthreads();
  uint32_t c0 = tid * 2u;
  uint32_t xb = tok * 512u + c0;
  float4 x0 = __ldcs(&x_in[xb]), x1 = __ldcs(&x_in[xb + 1u]);
  float4 a0 = x0, a1 = x1;
  for (uint32_t k = 0; k < 4u; ++k) {
    uint32_t eid = s_ids[k] & 31u;
    float wk = smem[32u + k];
    uint32_t ebase = eid * 512u + c0;
    float4 g0 = __ldg(&gw[ebase]), u0 = __ldg(&uw[ebase]), b0 = __ldg(&eb[ebase]);
    a0.x = fmaf(wk, d_clamped_swiglu(fmaf(x0.x, g0.x, b0.x), x0.x * u0.x), a0.x);
    a0.y = fmaf(wk, d_clamped_swiglu(fmaf(x0.y, g0.y, b0.y), x0.y * u0.y), a0.y);
    a0.z = fmaf(wk, d_clamped_swiglu(fmaf(x0.z, g0.z, b0.z), x0.z * u0.z), a0.z);
    a0.w = fmaf(wk, d_clamped_swiglu(fmaf(x0.w, g0.w, b0.w), x0.w * u0.w), a0.w);
    float4 g1 = __ldg(&gw[ebase + 1u]), u1 = __ldg(&uw[ebase + 1u]), b1 = __ldg(&eb[ebase + 1u]);
    a1.x = fmaf(wk, d_clamped_swiglu(fmaf(x1.x, g1.x, b1.x), x1.x * u1.x), a1.x);
    a1.y = fmaf(wk, d_clamped_swiglu(fmaf(x1.y, g1.y, b1.y), x1.y * u1.y), a1.y);
    a1.z = fmaf(wk, d_clamped_swiglu(fmaf(x1.z, g1.z, b1.z), x1.z * u1.z), a1.z);
    a1.w = fmaf(wk, d_clamped_swiglu(fmaf(x1.w, g1.w, b1.w), x1.w * u1.w), a1.w);
  }
  __stcs(&y_out[xb], a0);
  __stcs(&y_out[xb + 1u], a1);
}

// Unfused 4-stage GB47
__global__ void gb47_u1_router(const float *__restrict__ rl, uint32_t *__restrict__ ids, float *__restrict__ ws) {
  uint32_t tok = blockIdx.x * blockDim.x + threadIdx.x;
  if (tok >= 8192u) return;
  float sc[32];
  for (int e = 0; e < 32; ++e) sc[e] = d_sigmoid(__ldg(&rl[tok * 32u + e]));
  float wsum = 0.0f;
  for (int k = 0; k < 4; ++k) {
    float bv = -1.0f; uint32_t bi = 0;
    for (int e = 0; e < 32; ++e) if (sc[e] > bv) { bv = sc[e]; bi = e; }
    sc[bi] = -2.0f; ids[tok * 4u + k] = bi; ws[tok * 4u + k] = bv; wsum += bv;
  }
  float inv = __frcp_rn(wsum + 1e-6f);
  for (int k = 0; k < 4; ++k) ws[tok * 4u + k] *= inv;
}

__global__ void gb47_u2_permute(const float4 *__restrict__ x_in, float4 *__restrict__ perm_x) {
  uint32_t pair = blockIdx.x, tid = threadIdx.x;
  uint32_t tok = pair >> 2;
  uint32_t c0 = tid * 2u;
  __stcs(&perm_x[pair * 512u + c0], __ldcs(&x_in[tok * 512u + c0]));
  __stcs(&perm_x[pair * 512u + c0 + 1u], __ldcs(&x_in[tok * 512u + c0 + 1u]));
}

__global__ void gb47_u3_swiglu(const float4 *__restrict__ perm_x, const uint32_t *__restrict__ ids,
                               const float4 *__restrict__ gw, const float4 *__restrict__ uw,
                               const float4 *__restrict__ eb, float4 *__restrict__ exp_out) {
  uint32_t pair = blockIdx.x, tid = threadIdx.x;
  uint32_t eid = __ldg(&ids[pair]) & 31u;
  uint32_t c0 = tid * 2u;
  for (uint32_t r = 0; r < 2u; ++r) {
    float4 x = __ldcs(&perm_x[pair * 512u + c0 + r]);
    float4 g = __ldg(&gw[eid * 512u + c0 + r]), u = __ldg(&uw[eid * 512u + c0 + r]), b = __ldg(&eb[eid * 512u + c0 + r]);
    __stcs(&exp_out[pair * 512u + c0 + r],
           make_float4(d_clamped_swiglu(fmaf(x.x, g.x, b.x), x.x * u.x),
                       d_clamped_swiglu(fmaf(x.y, g.y, b.y), x.y * u.y),
                       d_clamped_swiglu(fmaf(x.z, g.z, b.z), x.z * u.z),
                       d_clamped_swiglu(fmaf(x.w, g.w, b.w), x.w * u.w)));
  }
}

__global__ void gb47_u4_combine(const float4 *__restrict__ exp_out, const float4 *__restrict__ x_in,
                                const float *__restrict__ ws, float4 *__restrict__ y_out) {
  uint32_t tok = blockIdx.x, tid = threadIdx.x, c0 = tid * 2u;
  float w0 = __ldg(&ws[tok * 4u]), w1 = __ldg(&ws[tok * 4u + 1u]),
        w2 = __ldg(&ws[tok * 4u + 2u]), w3 = __ldg(&ws[tok * 4u + 3u]);
  for (uint32_t r = 0; r < 2u; ++r) {
    float4 a = __ldcs(&x_in[tok * 512u + c0 + r]);
    float4 e0 = __ldcs(&exp_out[(tok * 4u + 0u) * 512u + c0 + r]);
    float4 e1 = __ldcs(&exp_out[(tok * 4u + 1u) * 512u + c0 + r]);
    float4 e2 = __ldcs(&exp_out[(tok * 4u + 2u) * 512u + c0 + r]);
    float4 e3 = __ldcs(&exp_out[(tok * 4u + 3u) * 512u + c0 + r]);
    __stcs(&y_out[tok * 512u + c0 + r],
           make_float4(a.x + w0 * e0.x + w1 * e1.x + w2 * e2.x + w3 * e3.x,
                       a.y + w0 * e0.y + w1 * e1.y + w2 * e2.y + w3 * e3.y,
                       a.z + w0 * e0.z + w1 * e1.z + w2 * e2.z + w3 * e3.z,
                       a.w + w0 * e0.w + w1 * e1.w + w2 * e2.w + w3 * e3.w));
  }
}

// ============================================================================
// GB48: GQA Split-KV Decode -> Online LSE Combine -> Output Projection Epilogue
// ============================================================================
__global__ void gb48_s1_fused_cu(const float4 *__restrict__ q_ptr, const float4 *__restrict__ k_ptr,
                                 const float4 *__restrict__ v_ptr, float4 *__restrict__ po_ptr,
                                 float *__restrict__ pm_ptr, float *__restrict__ pl_ptr, float scale) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x;
  uint32_t lane = tid & 31u, wid = tid >> 5;
  uint32_t kv_h = bx >> 6, split = bx & 63u;
  uint32_t q_h = kv_h * 4u + wid;
  float4 qv = __ldg(&q_ptr[q_h * 32u + lane]);
  float qx = qv.x * scale, qy = qv.y * scale, qz = qv.z * scale, qw = qv.w * scale;
  float m_w = -1e6f, l_w = 0.0f, ox = 0.0f, oy = 0.0f, oz = 0.0f, ow = 0.0f;
  const float l2e = 1.44269504f;
  uint32_t start = kv_h * 8192u + split * 128u;
  for (uint32_t t = 0; t < 128u; ++t) {
    uint32_t idx4 = (start + t) * 32u + lane;
    float4 kv = __ldcs(&k_ptr[idx4]);
    float dot = warp_sum(fmaf(qw, kv.w, fmaf(qz, kv.z, fmaf(qy, kv.y, qx * kv.x))));
    float mn = fmaxf(m_w, dot);
    float al = exp2f((m_w - mn) * l2e);
    float p = exp2f((dot - mn) * l2e);
    l_w = fmaf(l_w, al, p);
    float4 vv = __ldcs(&v_ptr[idx4]);
    ox = fmaf(p, vv.x, ox * al);
    oy = fmaf(p, vv.y, oy * al);
    oz = fmaf(p, vv.z, oz * al);
    ow = fmaf(p, vv.w, ow * al);
    m_w = mn;
  }
  float inv = __frcp_rn(l_w);
  uint32_t slot = q_h * 64u + split;
  __stcs(&po_ptr[slot * 32u + lane], make_float4(ox * inv, oy * inv, oz * inv, ow * inv));
  if (lane == 0) { pm_ptr[slot] = m_w; pl_ptr[slot] = l_w; }
}

__global__ void gb48_s2_fused_cu(const float4 *__restrict__ po_ptr, const float *__restrict__ pm_ptr,
                                 const float *__restrict__ pl_ptr, const float4 *__restrict__ pw_ptr,
                                 const float4 *__restrict__ pb_ptr, const float4 *__restrict__ resid_ptr,
                                 float4 *__restrict__ out_o, float *__restrict__ out_lse, float eps) {
  __shared__ float sm[128];
  __shared__ float4 so[128];
  uint32_t qh = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  const float l2e = 1.44269504f;
  if (tid < 64u) {
    sm[tid] = __ldg(&pm_ptr[qh * 64u + tid]);
    sm[64u + tid] = __ldg(&pl_ptr[qh * 64u + tid]);
  }
  __syncthreads();
  if (tid == 0) {
    float mm = sm[0];
    for (int s = 1; s < 64; ++s) mm = fmaxf(mm, sm[s]);
    float lt = 0.0f;
    for (int s = 0; s < 64; ++s) {
      float w = sm[64 + s] * exp2f((sm[s] - mm) * l2e);
      sm[s] = w; lt += w;
    }
    float inv = __frcp_rn(lt);
    for (int s = 0; s < 64; ++s) sm[s] *= inv;
    out_lse[qh] = mm + logf(lt);
  }
  __syncthreads();
  float4 a = make_float4(0, 0, 0, 0);
  uint32_t ss = wid * 16u, pb = qh * 2048u;
  for (uint32_t k = 0; k < 16u; ++k) {
    float w = sm[ss + k];
    float4 pv = __ldcs(&po_ptr[pb + (ss + k) * 32u + lane]);
    a.x = fmaf(w, pv.x, a.x); a.y = fmaf(w, pv.y, a.y);
    a.z = fmaf(w, pv.z, a.z); a.w = fmaf(w, pv.w, a.w);
  }
  so[wid * 32u + lane] = a;
  __syncthreads();
  if (wid == 0) {
    float4 v0 = so[lane], v1 = so[32u + lane], v2 = so[64u + lane], v3 = so[96u + lane];
    float cx = v0.x + v1.x + v2.x + v3.x, cy = v0.y + v1.y + v2.y + v3.y;
    float cz = v0.z + v1.z + v2.z + v3.z, cw = v0.w + v1.w + v2.w + v3.w;
    float sq = warp_sum(fmaf(cw, cw, fmaf(cz, cz, fmaf(cy, cy, cx * cx))));
    float ir = rsqrtf(fmaf(sq, 0.0078125f, eps));
    float4 pw = __ldg(&pw_ptr[lane]), pbv = __ldg(&pb_ptr[lane]), rv = __ldg(&resid_ptr[qh * 32u + lane]);
    __stcs(&out_o[qh * 32u + lane],
           make_float4(fmaf(cx * ir, pw.x, pbv.x + rv.x), fmaf(cy * ir, pw.y, pbv.y + rv.y),
                       fmaf(cz * ir, pw.z, pbv.z + rv.z), fmaf(cw * ir, pw.w, pbv.w + rv.w)));
  }
}

// Unfused Stage 3 epilogue for GB48
__global__ void gb48_u3_outproj(const float4 *__restrict__ o_in, const float4 *__restrict__ pw_ptr,
                                const float4 *__restrict__ pb_ptr, const float4 *__restrict__ resid_ptr,
                                float4 *__restrict__ out_o, float eps) {
  uint32_t qh = blockIdx.x, lane = threadIdx.x;
  float4 v = __ldcs(&o_in[qh * 32u + lane]);
  float sq = warp_sum(fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x))));
  float ir = rsqrtf(fmaf(sq, 0.0078125f, eps));
  float4 pw = __ldg(&pw_ptr[lane]), pb = __ldg(&pb_ptr[lane]), rv = __ldg(&resid_ptr[qh * 32u + lane]);
  __stcs(&out_o[qh * 32u + lane],
         make_float4(fmaf(v.x * ir, pw.x, pb.x + rv.x), fmaf(v.y * ir, pw.y, pb.y + rv.y),
                     fmaf(v.z * ir, pw.z, pb.z + rv.z), fmaf(v.w * ir, pw.w, pb.w + rv.w)));
}

// ============================================================================
// GB49: Causal Conv1D (k=4+SiLU) -> Recurrent KDA State Step -> Gated RMSNorm
// ============================================================================
__global__ void gb49_fused_cu(
    const float *__restrict__ conv_hist, const float *__restrict__ conv_w,
    const float *__restrict__ conv_b, const float4 *__restrict__ s_in,
    const float *__restrict__ q_ptr, const float4 *__restrict__ v_ptr,
    const float *__restrict__ g_ptr, const float *__restrict__ beta_ptr,
    const float4 *__restrict__ z_gate, const float4 *__restrict__ norm_w,
    float4 *__restrict__ s_out, float4 *__restrict__ y_out, float scale, float eps) {
  __shared__ float sm[912];
  uint32_t bh = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t hb = bh * 512u + tid;
  float acc = fmaf(__ldg(&conv_w[384u + tid]), __ldg(&conv_hist[hb + 384u]),
              fmaf(__ldg(&conv_w[256u + tid]), __ldg(&conv_hist[hb + 256u]),
              fmaf(__ldg(&conv_w[128u + tid]), __ldg(&conv_hist[hb + 128u]),
              fmaf(__ldg(&conv_w[tid]), __ldg(&conv_hist[hb]), __ldg(&conv_b[tid])))));
  float k_raw = d_silu(acc);
  uint32_t vi = bh * 128u + tid;
  float q_raw = __ldg(&q_ptr[vi]), g_raw = __ldg(&g_ptr[vi]);
  const float l2e = 1.44269504f;
  float dec = exp2f(-5.0f * d_sigmoid(g_raw) * l2e);
  float qs = warp_sum(q_raw * q_raw), ks = warp_sum(k_raw * k_raw);
  if (lane == 0) { sm[896u + wid] = qs; sm[900u + wid] = ks; }
  __syncthreads();
  float q_inv = rsqrtf(sm[896] + sm[897] + sm[898] + sm[899] + 1e-6f);
  float k_inv = rsqrtf(sm[900] + sm[901] + sm[902] + sm[903] + 1e-6f);
  sm[tid] = q_raw * q_inv; sm[128u + tid] = k_raw * k_inv; sm[256u + tid] = dec;
  __syncthreads();
  float bs = d_sigmoid(__ldg(&beta_ptr[bh]));
  float4 vv = __ldg(&v_ptr[bh * 32u + lane]);
  float bvx = bs * vv.x, bvy = bs * vv.y, bvz = bs * vv.z, bvw = bs * vv.w;
  float ox = 0.0f, oy = 0.0f, oz = 0.0f, ow = 0.0f;
  uint32_t ds = wid * 32u, sb4 = bh * 4096u + lane;
  for (uint32_t di = 0; di < 32u; di += 4u) {
#pragma unroll
    for (uint32_t u = 0; u < 4u; ++u) {
      uint32_t d = ds + di + u;
      uint32_t off = sb4 + d * 32u;
      float4 sv = __ldcs(&s_in[off]);
      float dc = sm[256u + d], kd = sm[128u + d], qd = sm[d];
      float4 nv = make_float4(fmaf(dc, sv.x, kd * bvx), fmaf(dc, sv.y, kd * bvy),
                              fmaf(dc, sv.z, kd * bvz), fmaf(dc, sv.w, kd * bvw));
      __stcs(&s_out[off], nv);
      ox = fmaf(qd, nv.x, ox); oy = fmaf(qd, nv.y, oy);
      oz = fmaf(qd, nv.z, oz); ow = fmaf(qd, nv.w, ow);
    }
  }
  ((float4 *)sm)[96u + wid * 32u + lane] = make_float4(ox, oy, oz, ow);
  __syncthreads();
  if (wid == 0) {
    float4 o0 = ((float4 *)sm)[96u + lane], o1 = ((float4 *)sm)[128u + lane],
           o2 = ((float4 *)sm)[160u + lane], o3 = ((float4 *)sm)[192u + lane];
    float rx = (o0.x + o1.x + o2.x + o3.x) * scale, ry = (o0.y + o1.y + o2.y + o3.y) * scale;
    float rz = (o0.z + o1.z + o2.z + o3.z) * scale, rw = (o0.w + o1.w + o2.w + o3.w) * scale;
    float sq = warp_sum(fmaf(rw, rw, fmaf(rz, rz, fmaf(ry, ry, rx * rx))));
    float ir = rsqrtf(fmaf(sq, 0.0078125f, eps));
    float4 nw = __ldg(&norm_w[lane]), zv = __ldg(&z_gate[bh * 32u + lane]);
    __stcs(&y_out[bh * 32u + lane],
           make_float4(rx * ir * nw.x * d_silu(zv.x), ry * ir * nw.y * d_silu(zv.y),
                       rz * ir * nw.z * d_silu(zv.z), rw * ir * nw.w * d_silu(zv.w)));
  }
}

__global__ void gb49_u1_conv(const float *__restrict__ ch, const float *__restrict__ cw,
                             const float *__restrict__ cb, float *__restrict__ k_out) {
  uint32_t bh = blockIdx.x, tid = threadIdx.x;
  uint32_t hb = bh * 512u + tid;
  float acc = fmaf(__ldg(&cw[384u + tid]), __ldg(&ch[hb + 384u]),
              fmaf(__ldg(&cw[256u + tid]), __ldg(&ch[hb + 256u]),
              fmaf(__ldg(&cw[128u + tid]), __ldg(&ch[hb + 128u]),
              fmaf(__ldg(&cw[tid]), __ldg(&ch[hb]), __ldg(&cb[tid])))));
  k_out[bh * 128u + tid] = d_silu(acc);
}

__global__ void gb49_u2_kda(const float4 *__restrict__ s_in, const float *__restrict__ q_ptr,
                            const float *__restrict__ k_ptr, const float4 *__restrict__ v_ptr,
                            const float *__restrict__ g_ptr, const float *__restrict__ beta_ptr,
                            float4 *__restrict__ s_out, float4 *__restrict__ o_tmp, float scale) {
  __shared__ float sm[912];
  uint32_t bh = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t vi = bh * 128u + tid;
  float q_raw = __ldg(&q_ptr[vi]), k_raw = __ldg(&k_ptr[vi]), g_raw = __ldg(&g_ptr[vi]);
  const float l2e = 1.44269504f;
  float dec = exp2f(-5.0f * d_sigmoid(g_raw) * l2e);
  float qs = warp_sum(q_raw * q_raw), ks = warp_sum(k_raw * k_raw);
  if (lane == 0) { sm[896u + wid] = qs; sm[900u + wid] = ks; }
  __syncthreads();
  sm[tid] = q_raw * rsqrtf(sm[896] + sm[897] + sm[898] + sm[899] + 1e-6f);
  sm[128u + tid] = k_raw * rsqrtf(sm[900] + sm[901] + sm[902] + sm[903] + 1e-6f);
  sm[256u + tid] = dec;
  __syncthreads();
  float bs = d_sigmoid(__ldg(&beta_ptr[bh]));
  float4 vv = __ldg(&v_ptr[bh * 32u + lane]);
  float bvx = bs * vv.x, bvy = bs * vv.y, bvz = bs * vv.z, bvw = bs * vv.w;
  float ox = 0, oy = 0, oz = 0, ow = 0;
  uint32_t ds = wid * 32u, sb4 = bh * 4096u + lane;
  for (uint32_t di = 0; di < 32u; ++di) {
    uint32_t d = ds + di, off = sb4 + d * 32u;
    float4 sv = __ldcs(&s_in[off]);
    float dc = sm[256u + d], kd = sm[128u + d], qd = sm[d];
    float4 nv = make_float4(fmaf(dc, sv.x, kd * bvx), fmaf(dc, sv.y, kd * bvy),
                            fmaf(dc, sv.z, kd * bvz), fmaf(dc, sv.w, kd * bvw));
    __stcs(&s_out[off], nv);
    ox = fmaf(qd, nv.x, ox); oy = fmaf(qd, nv.y, oy);
    oz = fmaf(qd, nv.z, oz); ow = fmaf(qd, nv.w, ow);
  }
  ((float4 *)sm)[96u + wid * 32u + lane] = make_float4(ox, oy, oz, ow);
  __syncthreads();
  if (wid == 0) {
    float4 o0 = ((float4 *)sm)[96u + lane], o1 = ((float4 *)sm)[128u + lane],
           o2 = ((float4 *)sm)[160u + lane], o3 = ((float4 *)sm)[192u + lane];
    __stcs(&o_tmp[bh * 32u + lane],
           make_float4((o0.x + o1.x + o2.x + o3.x) * scale, (o0.y + o1.y + o2.y + o3.y) * scale,
                       (o0.z + o1.z + o2.z + o3.z) * scale, (o0.w + o1.w + o2.w + o3.w) * scale));
  }
}

__global__ void gb49_u3_grmsnorm(const float4 *__restrict__ o_in, const float4 *__restrict__ z_gate,
                                 const float4 *__restrict__ nw, float4 *__restrict__ y_out, float eps) {
  uint32_t bh = blockIdx.x, lane = threadIdx.x;
  float4 v = __ldcs(&o_in[bh * 32u + lane]);
  float sq = warp_sum(fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x))));
  float ir = rsqrtf(fmaf(sq, 0.0078125f, eps));
  float4 w = __ldg(&nw[lane]), zv = __ldg(&z_gate[bh * 32u + lane]);
  __stcs(&y_out[bh * 32u + lane],
         make_float4(v.x * ir * w.x * d_silu(zv.x), v.y * ir * w.y * d_silu(zv.y),
                     v.z * ir * w.z * d_silu(zv.z), v.w * ir * w.w * d_silu(zv.w)));
}

// ============================================================================
// GB50: Logit Tanh Softcap -> Online Safe LSE CE Fwd -> In-Place dLogits Bwd
// ============================================================================
__global__ void gb50_u1_softcap(const float4 *__restrict__ logits, float4 *__restrict__ tmp,
                                float cap, float inv_cap) {
  uint32_t row = blockIdx.x, tid = threadIdx.x;
  uint32_t b = row * 1024u + tid * 4u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 z = __ldcs(&logits[b + i]);
    __stcs(&tmp[b + i], make_float4(cap * tanhf(z.x * inv_cap), cap * tanhf(z.y * inv_cap),
                                    cap * tanhf(z.z * inv_cap), cap * tanhf(z.w * inv_cap)));
  }
}

__global__ void gb50_u2_ce_fb(const float4 *__restrict__ tmp, const uint32_t *__restrict__ targets,
                              float *__restrict__ lse_out, float *__restrict__ loss_out,
                              float4 *__restrict__ dlogits, float inv_cap, float grad_scale) {
  __shared__ float sm[20];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t b = row * 1024u + tid * 4u;
  float4 s[4];
  float wm = -1e6f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s[i] = __ldcs(&tmp[b + i]);
    wm = fmaxf(wm, fmaxf(fmaxf(s[i].x, s[i].y), fmaxf(s[i].z, s[i].w)));
  }
  uint32_t tgt = __ldg(&targets[row]) & 4095u;
  uint32_t col0 = tid * 16u;
  if (tgt >= col0 && tgt < col0 + 16u) {
    uint32_t lo = tgt - col0;
    float *sf = (float *)s;
    sm[16] = sf[lo];
  }
  wm = warp_max(wm);
  if (lane == 0) sm[wid] = wm;
  __syncthreads();
  float rmax = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                     fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  const float l2e = 1.44269504f;
  float4 ev[4];
  float ws = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ev[i].x = exp2f((s[i].x - rmax) * l2e); ev[i].y = exp2f((s[i].y - rmax) * l2e);
    ev[i].z = exp2f((s[i].z - rmax) * l2e); ev[i].w = exp2f((s[i].w - rmax) * l2e);
    ws += ev[i].x + ev[i].y + ev[i].z + ev[i].w;
  }
  ws = warp_sum(ws);
  if (lane == 0) sm[8u + wid] = ws;
  __syncthreads();
  float ts = sm[8] + sm[9] + sm[10] + sm[11] + sm[12] + sm[13] + sm[14] + sm[15];
  if (tid == 0) {
    float lse = rmax + logf(ts);
    lse_out[row] = lse;
    loss_out[row] = lse - sm[16];
  }
  float inv_s = __frcp_rn(ts);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t c = col0 + i * 4u;
    auto dg = [&](float e, float sv, uint32_t ci) {
      float t = sv * inv_cap;
      return (e * inv_s - (ci == tgt ? 1.0f : 0.0f)) * fmaf(-t, t, 1.0f) * grad_scale;
    };
    __stcs(&dlogits[b + i], make_float4(dg(ev[i].x, s[i].x, c), dg(ev[i].y, s[i].y, c + 1u),
                                        dg(ev[i].z, s[i].z, c + 2u), dg(ev[i].w, s[i].w, c + 3u)));
  }
}

__global__ void gb50_fused_cu(const float4 *__restrict__ logits, const uint32_t *__restrict__ targets,
                              float *__restrict__ lse_out, float *__restrict__ loss_out,
                              float4 *__restrict__ dlogits, float cap, float inv_cap, float grad_scale) {
  __shared__ float sm[20];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t b = row * 1024u + tid * 4u;
  float4 s[4];
  float wm = -1e6f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 z = __ldcs(&logits[b + i]);
    s[i] = make_float4(cap * tanhf(z.x * inv_cap), cap * tanhf(z.y * inv_cap),
                       cap * tanhf(z.z * inv_cap), cap * tanhf(z.w * inv_cap));
    wm = fmaxf(wm, fmaxf(fmaxf(s[i].x, s[i].y), fmaxf(s[i].z, s[i].w)));
  }
  uint32_t tgt = __ldg(&targets[row]) & 4095u;
  uint32_t col0 = tid * 16u;
  if (tgt >= col0 && tgt < col0 + 16u) {
    float *sf = (float *)s;
    sm[16] = sf[tgt - col0];
  }
  wm = warp_max(wm);
  if (lane == 0) sm[wid] = wm;
  __syncthreads();
  float rmax = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                     fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  const float l2e = 1.44269504f;
  float4 ev[4];
  float ws = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    ev[i].x = exp2f((s[i].x - rmax) * l2e); ev[i].y = exp2f((s[i].y - rmax) * l2e);
    ev[i].z = exp2f((s[i].z - rmax) * l2e); ev[i].w = exp2f((s[i].w - rmax) * l2e);
    ws += ev[i].x + ev[i].y + ev[i].z + ev[i].w;
  }
  ws = warp_sum(ws);
  if (lane == 0) sm[8u + wid] = ws;
  __syncthreads();
  float ts = sm[8] + sm[9] + sm[10] + sm[11] + sm[12] + sm[13] + sm[14] + sm[15];
  if (tid == 0) {
    float lse = rmax + logf(ts);
    lse_out[row] = lse;
    loss_out[row] = lse - sm[16];
  }
  float inv_s = __frcp_rn(ts);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t c = col0 + i * 4u;
    auto dg = [&](float e, float sv, uint32_t ci) {
      float t = sv * inv_cap;
      return (e * inv_s - (ci == tgt ? 1.0f : 0.0f)) * fmaf(-t, t, 1.0f) * grad_scale;
    };
    __stcs(&dlogits[b + i], make_float4(dg(ev[i].x, s[i].x, c), dg(ev[i].y, s[i].y, c + 1u),
                                        dg(ev[i].z, s[i].z, c + 2u), dg(ev[i].w, s[i].w, c + 3u)));
  }
}

// ============================================================================
// GB51: Row L2 Grad Norm -> AGC Clip -> FP32 Master AdamW -> Dual BF16 + FP8 Emit
// ============================================================================
__global__ void gb51_fused_cu(
    const float4 *__restrict__ w_in, const float4 *__restrict__ g_in,
    const float4 *__restrict__ m_in, const float4 *__restrict__ v_in,
    float4 *__restrict__ w_out, float4 *__restrict__ m_out, float4 *__restrict__ v_out,
    uint4 *__restrict__ bf16_out, uint4 *__restrict__ fp8_out, float *__restrict__ fp8_sc,
    float clip_f, float min_n, float lr, float wd_s, float b1, float b2, float ib1, float ib2, float eps) {
  __shared__ float sm[24];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t b = row * 1024u + tid * 4u;
  float4 w[4], g[4];
  float wsq = 0.0f, gsq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[i] = __ldcs(&w_in[b + i]); g[i] = __ldcs(&g_in[b + i]);
    wsq = fmaf(w[i].w, w[i].w, fmaf(w[i].z, w[i].z, fmaf(w[i].y, w[i].y, fmaf(w[i].x, w[i].x, wsq))));
    gsq = fmaf(g[i].w, g[i].w, fmaf(g[i].z, g[i].z, fmaf(g[i].y, g[i].y, fmaf(g[i].x, g[i].x, gsq))));
  }
  wsq = warp_sum(wsq); gsq = warp_sum(gsq);
  if (lane == 0) { sm[wid] = wsq; sm[8u + wid] = gsq; }
  __syncthreads();
  float tw = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
  float tg = sm[8] + sm[9] + sm[10] + sm[11] + sm[12] + sm[13] + sm[14] + sm[15];
  float agc = fminf(clip_f * fmaxf(sqrtf(fmaxf(tw, 1e-12f)), min_n) * rsqrtf(fmaxf(tg, 1e-12f)), 1.0f);
  float omb1 = 1.0f - b1, omb2 = 1.0f - b2;
  float4 nw[4];
  float wm = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 m = __ldcs(&m_in[b + i]), v = __ldcs(&v_in[b + i]);
    auto step = [&](float wi, float gi, float mi, float vi, float &mo, float &vo) {
      float cg = gi * agc;
      mo = fmaf(b1, mi, omb1 * cg);
      vo = fmaf(b2, vi, omb2 * (cg * cg));
      float vh = fmaxf(vo * ib2, 1e-16f);
      return fmaf(wi, wd_s, -lr * mo * ib1 * __frcp_rn(vh * rsqrtf(vh) + eps));
    };
    float4 om, ov;
    nw[i].x = step(w[i].x, g[i].x, m.x, v.x, om.x, ov.x);
    nw[i].y = step(w[i].y, g[i].y, m.y, v.y, om.y, ov.y);
    nw[i].z = step(w[i].z, g[i].z, m.z, v.z, om.z, ov.z);
    nw[i].w = step(w[i].w, g[i].w, m.w, v.w, om.w, ov.w);
    __stcs(&m_out[b + i], om); __stcs(&v_out[b + i], ov); __stcs(&w_out[b + i], nw[i]);
    wm = fmaxf(wm, fmaxf(fmaxf(fabsf(nw[i].x), fabsf(nw[i].y)), fmaxf(fabsf(nw[i].z), fabsf(nw[i].w))));
  }
  bf16_out[row * 512u + tid * 2u] = make_uint4(
      cvt_bf16x2(nw[0].x, nw[0].y), cvt_bf16x2(nw[0].z, nw[0].w),
      cvt_bf16x2(nw[1].x, nw[1].y), cvt_bf16x2(nw[1].z, nw[1].w));
  bf16_out[row * 512u + tid * 2u + 1u] = make_uint4(
      cvt_bf16x2(nw[2].x, nw[2].y), cvt_bf16x2(nw[2].z, nw[2].w),
      cvt_bf16x2(nw[3].x, nw[3].y), cvt_bf16x2(nw[3].z, nw[3].w));
  wm = warp_max(wm);
  if (lane == 0) sm[16u + wid] = wm;
  __syncthreads();
  float bm = fmaxf(fmaxf(fmaxf(sm[16], sm[17]), fmaxf(sm[18], sm[19])),
                   fmaxf(fmaxf(sm[20], sm[21]), fmaxf(sm[22], sm[23])));
  float sc = fmaxf(bm * 0.002232142857f, 1e-6f);
  if (tid == 0) fp8_sc[row] = sc;
  float isc = __frcp_rn(sc);
  fp8_out[row * 256u + tid] = make_uint4(
      cvt_e4m3x4(nw[0].x * isc, nw[0].y * isc, nw[0].z * isc, nw[0].w * isc),
      cvt_e4m3x4(nw[1].x * isc, nw[1].y * isc, nw[1].z * isc, nw[1].w * isc),
      cvt_e4m3x4(nw[2].x * isc, nw[2].y * isc, nw[2].z * isc, nw[2].w * isc),
      cvt_e4m3x4(nw[3].x * isc, nw[3].y * isc, nw[3].z * isc, nw[3].w * isc));
}

// Unfused 4-stage GB51
__global__ void gb51_u1_agc(const float4 *__restrict__ w_in, const float4 *__restrict__ g_in,
                            float4 *__restrict__ gc_out, float clip_f, float min_n) {
  __shared__ float sm[16];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t b = row * 1024u + tid * 4u;
  float4 w[4], g[4]; float ws = 0, gs = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w[i] = __ldcs(&w_in[b + i]); g[i] = __ldcs(&g_in[b + i]);
    ws = fmaf(w[i].w, w[i].w, fmaf(w[i].z, w[i].z, fmaf(w[i].y, w[i].y, fmaf(w[i].x, w[i].x, ws))));
    gs = fmaf(g[i].w, g[i].w, fmaf(g[i].z, g[i].z, fmaf(g[i].y, g[i].y, fmaf(g[i].x, g[i].x, gs))));
  }
  ws = warp_sum(ws); gs = warp_sum(gs);
  if (lane == 0) { sm[wid] = ws; sm[8u + wid] = gs; }
  __syncthreads();
  float tw = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
  float tg = sm[8]+sm[9]+sm[10]+sm[11]+sm[12]+sm[13]+sm[14]+sm[15];
  float sc = fminf(clip_f * fmaxf(sqrtf(fmaxf(tw, 1e-12f)), min_n) * rsqrtf(fmaxf(tg, 1e-12f)), 1.0f);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    __stcs(&gc_out[b + i], make_float4(g[i].x * sc, g[i].y * sc, g[i].z * sc, g[i].w * sc));
}

__global__ void gb51_u2_adamw(const float4 *__restrict__ w_in, const float4 *__restrict__ g_in,
                              const float4 *__restrict__ m_in, const float4 *__restrict__ v_in,
                              float4 *__restrict__ w_out, float4 *__restrict__ m_out, float4 *__restrict__ v_out,
                              float lr, float wd_s, float b1, float b2, float ib1, float ib2, float eps) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  float4 w = __ldcs(&w_in[i]), g = __ldcs(&g_in[i]), m = __ldcs(&m_in[i]), v = __ldcs(&v_in[i]);
  float omb1 = 1.0f - b1, omb2 = 1.0f - b2;
  auto step = [&](float wi, float gi, float mi, float vi, float &mo, float &vo) {
    mo = fmaf(b1, mi, omb1 * gi); vo = fmaf(b2, vi, omb2 * gi * gi);
    float vh = fmaxf(vo * ib2, 1e-16f);
    return fmaf(wi, wd_s, -lr * mo * ib1 * __frcp_rn(vh * rsqrtf(vh) + eps));
  };
  float4 om, ov, ow;
  ow.x = step(w.x, g.x, m.x, v.x, om.x, ov.x); ow.y = step(w.y, g.y, m.y, v.y, om.y, ov.y);
  ow.z = step(w.z, g.z, m.z, v.z, om.z, ov.z); ow.w = step(w.w, g.w, m.w, v.w, om.w, ov.w);
  __stcs(&m_out[i], om); __stcs(&v_out[i], ov); __stcs(&w_out[i], ow);
}

__global__ void gb51_u3_bf16(const float4 *__restrict__ w_in, uint4 *__restrict__ bf_out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  float4 a = __ldcs(&w_in[i * 2u]), b = __ldcs(&w_in[i * 2u + 1u]);
  bf_out[i] = make_uint4(cvt_bf16x2(a.x, a.y), cvt_bf16x2(a.z, a.w),
                         cvt_bf16x2(b.x, b.y), cvt_bf16x2(b.z, b.w));
}

__global__ void gb51_u4_fp8(const float4 *__restrict__ w_in, uint4 *__restrict__ fp8_out, float *__restrict__ sc_out) {
  __shared__ float sm[8];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t b = row * 1024u + tid * 4u;
  float4 x[4]; float wm = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = __ldcs(&w_in[b + i]);
    wm = fmaxf(wm, fmaxf(fmaxf(fabsf(x[i].x), fabsf(x[i].y)), fmaxf(fabsf(x[i].z), fabsf(x[i].w))));
  }
  wm = warp_max(wm); if (lane == 0) sm[wid] = wm; __syncthreads();
  float bm = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                   fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  float sc = fmaxf(bm * 0.002232142857f, 1e-6f);
  if (tid == 0) sc_out[row] = sc;
  float isc = __frcp_rn(sc);
  fp8_out[row * 256u + tid] = make_uint4(
      cvt_e4m3x4(x[0].x * isc, x[0].y * isc, x[0].z * isc, x[0].w * isc),
      cvt_e4m3x4(x[1].x * isc, x[1].y * isc, x[1].z * isc, x[1].w * isc),
      cvt_e4m3x4(x[2].x * isc, x[2].y * isc, x[2].z * isc, x[2].w * isc),
      cvt_e4m3x4(x[3].x * isc, x[3].y * isc, x[3].z * isc, x[3].w * isc));
}

// ============================================================================
// GB52: Muon Nesterov Momentum -> Quintic Gram Poly (NS-5) -> Hyperball L2 Renorm
// ============================================================================
__global__ void gb52_fused_cu(
    const float4 *__restrict__ w_in, const float4 *__restrict__ g_in, const float4 *__restrict__ buf_in,
    float4 *__restrict__ w_out, float4 *__restrict__ buf_out,
    float beta, float ca, float cb, float cc, float lr, float radius, float eps) {
  __shared__ float4 sx[1024];
  __shared__ float4 sg[256];
  __shared__ float4 sp[256];
  __shared__ float sm[16];
  uint32_t b = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t bb = b * 1024u;
  float4 x[4]; float fsq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t off = bb + tid + i * 256u;
    float4 gv = __ldcs(&g_in[off]), mv = __ldcs(&buf_in[off]);
    float4 bn = make_float4(fmaf(beta, mv.x, gv.x), fmaf(beta, mv.y, gv.y),
                            fmaf(beta, mv.z, gv.z), fmaf(beta, mv.w, gv.w));
    __stcs(&buf_out[off], bn);
    x[i] = make_float4(fmaf(beta, bn.x, gv.x), fmaf(beta, bn.y, gv.y),
                       fmaf(beta, bn.z, gv.z), fmaf(beta, bn.w, gv.w));
    fsq = fmaf(x[i].w, x[i].w, fmaf(x[i].z, x[i].z, fmaf(x[i].y, x[i].y, fmaf(x[i].x, x[i].x, fsq))));
  }
  fsq = warp_sum(fsq); if (lane == 0) sm[wid] = fsq; __syncthreads();
  float ft = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
  float inv_f = rsqrtf(ft + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    sx[tid + i * 256u] = make_float4(x[i].x * inv_f, x[i].y * inv_f, x[i].z * inv_f, x[i].w * inv_f);
  __syncthreads();
  uint32_t gi = tid >> 3, gj4 = tid & 7u, gj0 = gj4 * 4u;
  float gr0 = 0, gr1 = 0, gr2 = 0, gr3 = 0;
  for (uint32_t k4 = 0; k4 < 32u; ++k4) {
    float4 xi = sx[gi * 32u + k4];
    float4 x0 = sx[gj0 * 32u + k4], x1 = sx[(gj0 + 1u) * 32u + k4],
           x2 = sx[(gj0 + 2u) * 32u + k4], x3 = sx[(gj0 + 3u) * 32u + k4];
    gr0 = fmaf(xi.w, x0.w, fmaf(xi.z, x0.z, fmaf(xi.y, x0.y, fmaf(xi.x, x0.x, gr0))));
    gr1 = fmaf(xi.w, x1.w, fmaf(xi.z, x1.z, fmaf(xi.y, x1.y, fmaf(xi.x, x1.x, gr1))));
    gr2 = fmaf(xi.w, x2.w, fmaf(xi.z, x2.z, fmaf(xi.y, x2.y, fmaf(xi.x, x2.x, gr2))));
    gr3 = fmaf(xi.w, x3.w, fmaf(xi.z, x3.z, fmaf(xi.y, x3.y, fmaf(xi.x, x3.x, gr3))));
  }
  sg[tid] = make_float4(gr0, gr1, gr2, gr3);
  __syncthreads();
  const float *sgf = (const float *)sg;
  float gg0 = 0, gg1 = 0, gg2 = 0, gg3 = 0;
  for (uint32_t kk = 0; kk < 32u; ++kk) {
    float gik = sgf[gi * 32u + kk];
    float4 gkv = sg[kk * 8u + gj4];
    gg0 = fmaf(gik, gkv.x, gg0); gg1 = fmaf(gik, gkv.y, gg1);
    gg2 = fmaf(gik, gkv.z, gg2); gg3 = fmaf(gik, gkv.w, gg3);
  }
  sp[tid] = make_float4(fmaf(cc, gg0, cb * gr0), fmaf(cc, gg1, cb * gr1),
                        fmaf(cc, gg2, cb * gr2), fmaf(cc, gg3, cb * gr3));
  __syncthreads();
  const float *spf = (const float *)sp;
  uint32_t col4 = tid & 31u, rb = (tid >> 5) * 4u;
  float4 u[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float4 xo = sx[(rb + r) * 32u + col4];
    u[r] = make_float4(ca * xo.x, ca * xo.y, ca * xo.z, ca * xo.w);
  }
  for (uint32_t kp = 0; kp < 32u; ++kp) {
    float4 xk = sx[kp * 32u + col4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float p = spf[(rb + r) * 32u + kp];
      u[r].x = fmaf(p, xk.x, u[r].x); u[r].y = fmaf(p, xk.y, u[r].y);
      u[r].z = fmaf(p, xk.z, u[r].z); u[r].w = fmaf(p, xk.w, u[r].w);
    }
  }
  float4 wn[4]; float wsq = 0.0f;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float4 wi = __ldcs(&w_in[bb + (rb + r) * 32u + col4]);
    wn[r] = make_float4(fmaf(-lr, u[r].x, wi.x), fmaf(-lr, u[r].y, wi.y),
                        fmaf(-lr, u[r].z, wi.z), fmaf(-lr, u[r].w, wi.w));
    wsq = fmaf(wn[r].w, wn[r].w, fmaf(wn[r].z, wn[r].z, fmaf(wn[r].y, wn[r].y, fmaf(wn[r].x, wn[r].x, wsq))));
  }
  wsq = warp_sum(wsq); if (lane == 0) sm[8u + wid] = wsq; __syncthreads();
  float wt = sm[8]+sm[9]+sm[10]+sm[11]+sm[12]+sm[13]+sm[14]+sm[15];
  float hsc = radius * rsqrtf(fmaxf(wt, 1e-12f));
#pragma unroll
  for (int r = 0; r < 4; ++r)
    __stcs(&w_out[bb + (rb + r) * 32u + col4],
           make_float4(wn[r].x * hsc, wn[r].y * hsc, wn[r].z * hsc, wn[r].w * hsc));
}

// Unfused 4-stage GB52
__global__ void gb52_u1_mom(const float4 *__restrict__ g, const float4 *__restrict__ buf,
                            float4 *__restrict__ buf_o, float4 *__restrict__ x_out, float beta, float eps) {
  __shared__ float sm[8];
  uint32_t b = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5, bb = b * 1024u;
  float4 x[4]; float fs = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 gv = __ldcs(&g[bb + tid + i * 256u]), mv = __ldcs(&buf[bb + tid + i * 256u]);
    float4 bn = make_float4(fmaf(beta, mv.x, gv.x), fmaf(beta, mv.y, gv.y), fmaf(beta, mv.z, gv.z), fmaf(beta, mv.w, gv.w));
    __stcs(&buf_o[bb + tid + i * 256u], bn);
    x[i] = make_float4(fmaf(beta, bn.x, gv.x), fmaf(beta, bn.y, gv.y), fmaf(beta, bn.z, gv.z), fmaf(beta, bn.w, gv.w));
    fs = fmaf(x[i].w, x[i].w, fmaf(x[i].z, x[i].z, fmaf(x[i].y, x[i].y, fmaf(x[i].x, x[i].x, fs))));
  }
  fs = warp_sum(fs); if (lane == 0) sm[wid] = fs; __syncthreads();
  float inv = rsqrtf(sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7] + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    __stcs(&x_out[bb + tid + i * 256u], make_float4(x[i].x * inv, x[i].y * inv, x[i].z * inv, x[i].w * inv));
}

__global__ void gb52_u2_gram(const float4 *__restrict__ x, float *__restrict__ g_out) {
  uint32_t b = blockIdx.x, tid = threadIdx.x, i = tid >> 5, j = tid & 31u;
  // 256 threads handle 4 rows each
  for (uint32_t r = 0; r < 4u; ++r) {
    uint32_t row = (tid >> 5) * 4u + r;
    float dot = 0;
    for (uint32_t k4 = 0; k4 < 32u; ++k4) {
      float4 a = __ldcs(&x[(b * 32u + row) * 32u + k4]), c = __ldcs(&x[(b * 32u + j) * 32u + k4]);
      dot = fmaf(a.w, c.w, fmaf(a.z, c.z, fmaf(a.y, c.y, fmaf(a.x, c.x, dot))));
    }
    g_out[(b * 32u + row) * 32u + j] = dot;
  }
  (void)i;
}

__global__ void gb52_u3_poly(const float *__restrict__ g, const float4 *__restrict__ x,
                             float4 *__restrict__ u_out, float ca, float cb, float cc) {
  __shared__ float sp[1024];
  uint32_t b = blockIdx.x, tid = threadIdx.x;
  for (uint32_t r = 0; r < 4u; ++r) {
    uint32_t idx = tid + r * 256u;
    uint32_t i = idx >> 5, j = idx & 31u;
    float gg = 0;
    for (uint32_t k = 0; k < 32u; ++k) gg = fmaf(g[(b * 32u + i) * 32u + k], g[(b * 32u + k) * 32u + j], gg);
    sp[idx] = fmaf(cc, gg, cb * g[(b * 32u + i) * 32u + j]);
  }
  __syncthreads();
  uint32_t col4 = tid & 31u, rb = (tid >> 5) * 4u;
  for (uint32_t r = 0; r < 4u; ++r) {
    float4 xo = __ldcs(&x[(b * 32u + rb + r) * 32u + col4]);
    float4 u = make_float4(ca * xo.x, ca * xo.y, ca * xo.z, ca * xo.w);
    for (uint32_t k = 0; k < 32u; ++k) {
      float p = sp[(rb + r) * 32u + k];
      float4 xk = __ldcs(&x[(b * 32u + k) * 32u + col4]);
      u.x = fmaf(p, xk.x, u.x); u.y = fmaf(p, xk.y, u.y); u.z = fmaf(p, xk.z, u.z); u.w = fmaf(p, xk.w, u.w);
    }
    __stcs(&u_out[(b * 32u + rb + r) * 32u + col4], u);
  }
}

__global__ void gb52_u4_hyperball(const float4 *__restrict__ w_in, const float4 *__restrict__ u_in,
                                  float4 *__restrict__ w_out, float lr, float radius) {
  __shared__ float sm[8];
  uint32_t b = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5, bb = b * 1024u;
  float4 wn[4]; float wsq = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 wi = __ldcs(&w_in[bb + tid + i * 256u]), ui = __ldcs(&u_in[bb + tid + i * 256u]);
    wn[i] = make_float4(fmaf(-lr, ui.x, wi.x), fmaf(-lr, ui.y, wi.y), fmaf(-lr, ui.z, wi.z), fmaf(-lr, ui.w, wi.w));
    wsq = fmaf(wn[i].w, wn[i].w, fmaf(wn[i].z, wn[i].z, fmaf(wn[i].y, wn[i].y, fmaf(wn[i].x, wn[i].x, wsq))));
  }
  wsq = warp_sum(wsq); if (lane == 0) sm[wid] = wsq; __syncthreads();
  float sc = radius * rsqrtf(fmaxf(sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7], 1e-12f));
#pragma unroll
  for (int i = 0; i < 4; ++i)
    __stcs(&w_out[bb + tid + i * 256u], make_float4(wn[i].x * sc, wn[i].y * sc, wn[i].z * sc, wn[i].w * sc));
}

// ============================================================================
// GB53: Speculative Decoding Tree Verify Pipeline
// ============================================================================
__global__ void gb53_fused_clean_cu(
    const float4 *__restrict__ logits, const float *__restrict__ draft_probs,
    const uint32_t *__restrict__ draft_tokens, const uint32_t *__restrict__ tree_mask,
    const float *__restrict__ rand_u, uint32_t *__restrict__ acc_flag,
    float *__restrict__ acc_prob, uint32_t *__restrict__ res_top1, float *__restrict__ res_norm) {
  __shared__ float sv[256];
  __shared__ uint32_t si[256];
  __shared__ float s_sum[8];
  __shared__ float s_rmax;
  __shared__ float s_picked;
  __shared__ uint32_t s_top1;
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t node = row & 63u;
  uint32_t depth = __popc(__ldg(&tree_mask[node * 2u])) + __popc(__ldg(&tree_mask[node * 2u + 1u]));
  float inv_t = __frcp_rn(fmaf(float(depth), 0.02f, 1.0f));
  uint32_t b = row * 1024u + tid * 4u, col0 = tid * 16u;
  uint32_t dtok = __ldg(&draft_tokens[row]) & 4095u;
  float s[16];
  float bv = -1e30f; uint32_t bi = col0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 r = __ldcs(&logits[b + i]);
    s[i * 4 + 0] = r.x * inv_t; s[i * 4 + 1] = r.y * inv_t;
    s[i * 4 + 2] = r.z * inv_t; s[i * 4 + 3] = r.w * inv_t;
  }
  if (dtok >= col0 && dtok < col0 + 16u) s_picked = s[dtok - col0];
#pragma unroll
  for (int k = 0; k < 16; ++k) if (s[k] > bv) { bv = s[k]; bi = col0 + k; }
  sv[tid] = bv; si[tid] = bi;
  __syncthreads();
  if (tid < 32u) {
    float mv = sv[tid]; uint32_t mi = si[tid];
    for (uint32_t st = 32u; st < 256u; st += 32u) {
      float cv = sv[tid + st]; uint32_t ci = si[tid + st];
      if (cv > mv || (cv == mv && ci < mi)) { mv = cv; mi = ci; }
    }
    sv[tid] = mv; si[tid] = mi;
  }
  __syncthreads();
  if (tid == 0) {
    float gm = sv[0]; uint32_t gi = si[0];
    for (uint32_t k = 1u; k < 32u; ++k)
      if (sv[k] > gm || (sv[k] == gm && si[k] < gi)) { gm = sv[k]; gi = si[k]; }
    s_rmax = gm; s_top1 = gi;
  }
  __syncthreads();
  float rmax = s_rmax;
  const float l2e = 1.44269504f;
  float ws = 0.0f;
#pragma unroll
  for (int k = 0; k < 16; ++k) ws += exp2f((s[k] - rmax) * l2e);
  ws = warp_sum(ws);
  if (lane == 0) s_sum[wid] = ws;
  __syncthreads();
  if (tid == 0) {
    float se = s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3]+s_sum[4]+s_sum[5]+s_sum[6]+s_sum[7];
    float pd = exp2f((s_picked - rmax) * l2e) * __frcp_rn(se);
    float qd = fmaxf(__ldg(&draft_probs[row]), 1e-6f);
    float al = fminf(pd * __frcp_rn(qd), 1.0f);
    acc_flag[row] = (dtok == s_top1 || __ldg(&rand_u[row]) <= al) ? 1u : 0u;
    acc_prob[row] = al;
    res_top1[row] = s_top1;
    res_norm[row] = fmaxf(1.0f - pd, 0.0f) * inv_t;
  }
}

// Unfused 3-stage GB53
__global__ void gb53_u1_scale(const float4 *__restrict__ logits, const uint32_t *__restrict__ tm,
                              float4 *__restrict__ scaled) {
  uint32_t row = blockIdx.x, tid = threadIdx.x, node = row & 63u;
  float it = __frcp_rn(fmaf(float(__popc(__ldg(&tm[node * 2u])) + __popc(__ldg(&tm[node * 2u + 1u]))), 0.02f, 1.0f));
  uint32_t b = row * 1024u + tid * 4u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 r = __ldcs(&logits[b + i]);
    __stcs(&scaled[b + i], make_float4(r.x * it, r.y * it, r.z * it, r.w * it));
  }
}

__global__ void gb53_u2_softmax(const float4 *__restrict__ scaled, float4 *__restrict__ probs, uint32_t *__restrict__ top1) {
  __shared__ float sv[256], ss[8], srm; __shared__ uint32_t si[256];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5, b = row * 1024u + tid * 4u, col0 = tid * 16u;
  float s[16]; float bv = -1e30f; uint32_t bi = col0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 r = __ldcs(&scaled[b + i]);
    s[i*4]=r.x; s[i*4+1]=r.y; s[i*4+2]=r.z; s[i*4+3]=r.w;
  }
  for (int k = 0; k < 16; ++k) if (s[k] > bv) { bv = s[k]; bi = col0 + k; }
  sv[tid] = bv; si[tid] = bi; __syncthreads();
  if (tid == 0) {
    float gm = sv[0]; uint32_t gi = si[0];
    for (int k = 1; k < 256; ++k) if (sv[k] > gm || (sv[k] == gm && si[k] < gi)) { gm = sv[k]; gi = si[k]; }
    srm = gm; top1[row] = gi;
  }
  __syncthreads();
  float rm = srm, ws = 0; const float l2e = 1.44269504f;
  float e[16];
  for (int k = 0; k < 16; ++k) { e[k] = exp2f((s[k] - rm) * l2e); ws += e[k]; }
  ws = warp_sum(ws); if (lane == 0) ss[wid] = ws; __syncthreads();
  float inv = __frcp_rn(ss[0]+ss[1]+ss[2]+ss[3]+ss[4]+ss[5]+ss[6]+ss[7]);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    __stcs(&probs[b + i], make_float4(e[i*4]*inv, e[i*4+1]*inv, e[i*4+2]*inv, e[i*4+3]*inv));
}

__global__ void gb53_u3_verify(const float *__restrict__ probs, const float *__restrict__ dp,
                               const uint32_t *__restrict__ dt, const uint32_t *__restrict__ tm,
                               const float *__restrict__ ru, const uint32_t *__restrict__ top1,
                               uint32_t *__restrict__ af, float *__restrict__ ap, float *__restrict__ rn) {
  uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= 16384u) return;
  uint32_t node = row & 63u, dtok = dt[row] & 4095u;
  float it = __frcp_rn(fmaf(float(__popc(tm[node * 2u]) + __popc(tm[node * 2u + 1u])), 0.02f, 1.0f));
  float pd = probs[row * 4096u + dtok], qd = fmaxf(dp[row], 1e-6f);
  float al = fminf(pd * __frcp_rn(qd), 1.0f);
  af[row] = (dtok == top1[row] || ru[row] <= al) ? 1u : 0u;
  ap[row] = al; rn[row] = fmaxf(1.0f - pd, 0.0f) * it;
}

// ============================================================================
// GB54: Bitpack-8 Unpack -> Range Filter -> 256-Bucket Group-By Sum/Count (67.1M rows)
// ============================================================================
__global__ void gb54_s1_fused_cu(const uint4 *__restrict__ pkeys, const uint4 *__restrict__ pvals,
                                 uint32_t *__restrict__ psum, uint32_t *__restrict__ pcnt,
                                 uint32_t lo_val, uint32_t hi_val) {
  __shared__ uint32_t sm[8192];
  uint32_t cta = blockIdx.x, lane = threadIdx.x;
  for (uint32_t b = 0; b < 256u; ++b) sm[b * 32u + lane] = 0u;
  uint32_t base4 = cta * 2048u + lane;
  for (uint32_t it = 0; it < 64u; ++it) {
    uint4 kv = __ldg(&pkeys[base4 + it * 32u]);
    uint4 vv = __ldg(&pvals[base4 + it * 32u]);
    uint32_t ks[4] = {kv.x, kv.y, kv.z, kv.w};
    uint32_t vs[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        uint32_t v = (vs[w] >> (b * 8)) & 255u;
        if (v >= lo_val && v <= hi_val) {
          uint32_t k = (ks[w] >> (b * 8)) & 255u;
          sm[k * 32u + lane] += 1048576u + v;
        }
      }
    }
  }
  __syncwarp();
  for (uint32_t r = 0; r < 8u; ++r) {
    uint32_t b = r * 32u + lane, br = b * 32u;
    uint32_t st = 0, ct = 0;
    for (uint32_t j = 0; j < 32u; ++j) {
      uint32_t p = sm[br + (j ^ lane)];
      st += (p & 1048575u);
      ct += (p >> 20);
    }
    psum[cta * 256u + b] = st;
    pcnt[cta * 256u + b] = ct;
  }
}

__global__ void gb54_s2_fused_cu(const uint32_t *__restrict__ psum, const uint32_t *__restrict__ pcnt,
                                 uint32_t *__restrict__ osum, uint32_t *__restrict__ ocnt) {
  __shared__ uint32_t ss[256], sc[256];
  uint32_t b = blockIdx.x, tid = threadIdx.x;
  uint32_t ls = 0, lc = 0;
  for (uint32_t k = 0; k < 8u; ++k) {
    uint32_t c = k * 256u + tid;
    ls += __ldg(&psum[c * 256u + b]);
    lc += __ldg(&pcnt[c * 256u + b]);
  }
  ss[tid] = ls; sc[tid] = lc;
  __syncthreads();
  if (tid < 32u) {
    uint32_t rs = 0, rc = 0;
    for (uint32_t st = 0; st < 256u; st += 32u) { rs += ss[tid + st]; rc += sc[tid + st]; }
    ss[tid] = rs; sc[tid] = rc;
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t fs = 0, fc = 0;
    for (uint32_t j = 0; j < 32u; ++j) { fs += ss[j]; fc += sc[j]; }
    osum[b] = fs; ocnt[b] = fc;
  }
}

// Unfused 3-stage GB54 (unpack to u32 -> filter mask -> global atomic agg)
__global__ void gb54_u1_unpack(const uint32_t *__restrict__ pk, const uint32_t *__restrict__ pv,
                               uint32_t *__restrict__ uk, uint32_t *__restrict__ uv) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t k = __ldg(&pk[i]), v = __ldg(&pv[i]);
  uk[i * 4u + 0] = k & 255u; uv[i * 4u + 0] = v & 255u;
  uk[i * 4u + 1] = (k >> 8) & 255u; uv[i * 4u + 1] = (v >> 8) & 255u;
  uk[i * 4u + 2] = (k >> 16) & 255u; uv[i * 4u + 2] = (v >> 16) & 255u;
  uk[i * 4u + 3] = (k >> 24) & 255u; uv[i * 4u + 3] = (v >> 24) & 255u;
}

__global__ void gb54_u2_filter(const uint32_t *__restrict__ uv, uint32_t *__restrict__ mask,
                               uint32_t lo, uint32_t hi) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t v = uv[i];
  mask[i] = (v >= lo && v <= hi) ? 1u : 0u;
}

__global__ void gb54_u3_agg(const uint32_t *__restrict__ uk, const uint32_t *__restrict__ uv,
                            const uint32_t *__restrict__ mask, uint32_t *__restrict__ osum,
                            uint32_t *__restrict__ ocnt) {
  __shared__ uint32_t ss[256], sc[256];
  uint32_t tid = threadIdx.x;
  ss[tid] = 0u; sc[tid] = 0u;
  __syncthreads();
  uint32_t base = blockIdx.x * 16384u + tid;
  for (uint32_t s = 0; s < 16384u; s += 256u) {
    uint32_t i = base + s;
    if (mask[i]) {
      uint32_t k = uk[i] & 255u;
      atomicAdd(&ss[k], uv[i]);
      atomicAdd(&sc[k], 1u);
    }
  }
  __syncthreads();
  atomicAdd(&osum[tid], ss[tid]);
  atomicAdd(&ocnt[tid], sc[tid]);
}

// ============================================================================
// GB55: ViT Frontend: 2D Bilinear Resize -> Channel Norm -> 16x16 Patchify + 2D YaRN RoPE
// ============================================================================
__global__ void gb55_fused_cu(const float4 *__restrict__ img_in, const float4 *__restrict__ mean_p,
                              const float4 *__restrict__ istd_p, const float *__restrict__ inv_freq,
                              float4 *__restrict__ patch_out, float yarn_scale, float mscale) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x;
  uint32_t img = bx >> 8, pid = bx & 255u, py = pid >> 4, px = pid & 15u;
  uint32_t ly = tid >> 4, lx = tid & 15u;
  uint32_t sy = (py * 16u + ly) * 2u, sx = (px * 16u + lx) * 2u;
  uint32_t r0 = (img * 512u + sy) * 512u + sx, r1 = r0 + 512u;
  float4 p00 = __ldcs(&img_in[r0]), p01 = __ldcs(&img_in[r0 + 1u]);
  float4 p10 = __ldcs(&img_in[r1]), p11 = __ldcs(&img_in[r1 + 1u]);
  float4 mn = __ldg(mean_p), istd = __ldg(istd_p);
  float nx = ((p00.x + p01.x + p10.x + p11.x) * 0.25f - mn.x) * istd.x;
  float ny = ((p00.y + p01.y + p10.y + p11.y) * 0.25f - mn.y) * istd.y;
  float nz = ((p00.z + p01.z + p10.z + p11.z) * 0.25f - mn.z) * istd.z;
  float nw = ((p00.w + p01.w + p10.w + p11.w) * 0.25f - mn.w) * istd.w;
  uint32_t fp = tid & 127u;
  float pf = float((tid < 128u) ? py : px) * yarn_scale;
  float t0 = pf * __ldg(&inv_freq[fp * 2u]), t1 = pf * __ldg(&inv_freq[fp * 2u + 1u]);
  float c0 = cosf(t0) * mscale, s0 = sinf(t0) * mscale;
  float c1 = cosf(t1) * mscale, s1 = sinf(t1) * mscale;
  __stcs(&patch_out[bx * 256u + tid],
         make_float4(fmaf(ny, -s0, nx * c0), fmaf(nx, s0, ny * c0),
                     fmaf(nw, -s1, nz * c1), fmaf(nz, s1, nw * c1)));
}

// Unfused 4-stage GB55
__global__ void gb55_u1_resize(const float4 *__restrict__ in, float4 *__restrict__ out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t img = i >> 16, rem = i & 65535u, oy = rem >> 8, ox = rem & 255u;
  uint32_t r0 = (img * 512u + oy * 2u) * 512u + ox * 2u, r1 = r0 + 512u;
  float4 a = __ldcs(&in[r0]), b = __ldcs(&in[r0 + 1u]), c = __ldcs(&in[r1]), d = __ldcs(&in[r1 + 1u]);
  __stcs(&out[i], make_float4((a.x+b.x+c.x+d.x)*0.25f, (a.y+b.y+c.y+d.y)*0.25f,
                              (a.z+b.z+c.z+d.z)*0.25f, (a.w+b.w+c.w+d.w)*0.25f));
}
__global__ void gb55_u2_norm(const float4 *__restrict__ in, const float4 *__restrict__ mn,
                             const float4 *__restrict__ istd, float4 *__restrict__ out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  float4 p = __ldcs(&in[i]), m = __ldg(mn), s = __ldg(istd);
  __stcs(&out[i], make_float4((p.x - m.x) * s.x, (p.y - m.y) * s.y, (p.z - m.z) * s.z, (p.w - m.w) * s.w));
}
__global__ void gb55_u3_patch(const float4 *__restrict__ in, float4 *__restrict__ out) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x;
  uint32_t img = bx >> 8, pid = bx & 255u, py = pid >> 4, px = pid & 15u, ly = tid >> 4, lx = tid & 15u;
  __stcs(&out[bx * 256u + tid], __ldcs(&in[(img * 256u + py * 16u + ly) * 256u + px * 16u + lx]));
}
__global__ void gb55_u4_rope2d(const float4 *__restrict__ in, const float *__restrict__ inv_freq,
                               float4 *__restrict__ out, float ys, float ms) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x, pid = bx & 255u, py = pid >> 4, px = pid & 15u, fp = tid & 127u;
  float pf = float((tid < 128u) ? py : px) * ys;
  float t0 = pf * __ldg(&inv_freq[fp * 2u]), t1 = pf * __ldg(&inv_freq[fp * 2u + 1u]);
  float c0 = cosf(t0) * ms, s0 = sinf(t0) * ms, c1 = cosf(t1) * ms, s1 = sinf(t1) * ms;
  float4 n = __ldcs(&in[bx * 256u + tid]);
  __stcs(&out[bx * 256u + tid],
         make_float4(fmaf(n.y, -s0, n.x * c0), fmaf(n.x, s0, n.y * c0),
                     fmaf(n.w, -s1, n.z * c1), fmaf(n.z, s1, n.w * c1)));
}

// ============================================================================
// GB56: 8-Stage Fused SSM + SwiGLU Block Megakernel (1 launch vs 8!)
// ============================================================================
__global__ void gb56_fused_cu(
    const float4 *__restrict__ x_p, const float4 *__restrict__ r_p, const float4 *__restrict__ sp_p,
    const float4 *__restrict__ w1_p, const float4 *__restrict__ aw_p, const float4 *__restrict__ ab_p,
    const float4 *__restrict__ bw_p, const float4 *__restrict__ cw_p, const float4 *__restrict__ dw_p,
    const float4 *__restrict__ w2_p, const float4 *__restrict__ mg_p, const float4 *__restrict__ mu_p,
    const float4 *__restrict__ mub_p, const float4 *__restrict__ md_p,
    float4 *__restrict__ so_p, float4 *__restrict__ yo_p, float eps, float cap, float inv_cap) {
  __shared__ float sm[8];
  uint32_t row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t b = row * 1024u + tid * 4u, wb = tid * 4u;
  float4 h[4]; float ws1 = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 xv = __ldcs(&x_p[b + i]), rv = __ldcs(&r_p[b + i]);
    h[i] = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
    ws1 = fmaf(h[i].w, h[i].w, fmaf(h[i].z, h[i].z, fmaf(h[i].y, h[i].y, fmaf(h[i].x, h[i].x, ws1))));
  }
  ws1 = warp_sum(ws1); if (lane == 0) sm[wid] = ws1; __syncthreads();
  float inv1 = rsqrtf(fmaf(sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7], 0.000244140625f, eps));
  float4 p[4]; float ws2 = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 w1 = __ldg(&w1_p[wb + i]), aw = __ldg(&aw_p[wb + i]), ab = __ldg(&ab_p[wb + i]);
    float4 bw = __ldg(&bw_p[wb + i]), cw = __ldg(&cw_p[wb + i]), dw = __ldg(&dw_p[wb + i]);
    float4 sp = __ldcs(&sp_p[b + i]);
    auto sstep = [&](float hv, float w1v, float spv, float awv, float abv, float bwv, float cwv, float dwv, float &so) {
      float n1 = hv * inv1 * w1v;
      float g = d_sigmoid(fmaf(n1, awv, abv));
      so = fmaf(exp2f(-7.2134752f * g), spv, d_silu(n1 * bwv));
      return fmaf(so, cwv, fmaf(n1, dwv, hv));
    };
    float4 so;
    p[i].x = sstep(h[i].x, w1.x, sp.x, aw.x, ab.x, bw.x, cw.x, dw.x, so.x);
    p[i].y = sstep(h[i].y, w1.y, sp.y, aw.y, ab.y, bw.y, cw.y, dw.y, so.y);
    p[i].z = sstep(h[i].z, w1.z, sp.z, aw.z, ab.z, bw.z, cw.z, dw.z, so.z);
    p[i].w = sstep(h[i].w, w1.w, sp.w, aw.w, ab.w, bw.w, cw.w, dw.w, so.w);
    __stcs(&so_p[b + i], so);
    ws2 = fmaf(p[i].w, p[i].w, fmaf(p[i].z, p[i].z, fmaf(p[i].y, p[i].y, fmaf(p[i].x, p[i].x, ws2))));
  }
  ws2 = warp_sum(ws2); if (lane == 0) sm[wid] = ws2; __syncthreads();
  float inv2 = rsqrtf(fmaf(sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7], 0.000244140625f, eps));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 w2 = __ldg(&w2_p[wb + i]), mg = __ldg(&mg_p[wb + i]), mu = __ldg(&mu_p[wb + i]);
    float4 mub = __ldg(&mub_p[wb + i]), md = __ldg(&md_p[wb + i]);
    auto mlp = [&](float h2, float w2v, float mgv, float muv, float mubv, float mdv) {
      float n2 = h2 * inv2 * w2v;
      float m = d_clamped_swiglu(n2 * mgv, fmaf(n2, muv, mubv));
      return cap * tanhf(fmaf(m, mdv, h2) * inv_cap);
    };
    __stcs(&yo_p[b + i], make_float4(mlp(p[i].x, w2.x, mg.x, mu.x, mub.x, md.x),
                                     mlp(p[i].y, w2.y, mg.y, mu.y, mub.y, md.y),
                                     mlp(p[i].z, w2.z, mg.z, mu.z, mub.z, md.z),
                                     mlp(p[i].w, w2.w, mg.w, mu.w, mub.w, md.w)));
  }
}

// Unfused 8 separate launches for GB56
__global__ void gb56_u_add(const float4 *__restrict__ a, const float4 *__restrict__ b, float4 *__restrict__ o) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  float4 x = __ldcs(&a[i]), y = __ldcs(&b[i]);
  __stcs(&o[i], make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w));
}
__global__ void gb56_u_ssm_gate(const float4 *__restrict__ n1, const float4 *__restrict__ aw,
                                const float4 *__restrict__ ab, const float4 *__restrict__ bw,
                                float4 *__restrict__ dec_o, float4 *__restrict__ u_o) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, c = i & 1023u;
  float4 x = __ldcs(&n1[i]), a = __ldg(&aw[c]), b = __ldg(&ab[c]), w = __ldg(&bw[c]);
  __stcs(&dec_o[i], make_float4(exp2f(-7.2134752f * d_sigmoid(fmaf(x.x, a.x, b.x))),
                                exp2f(-7.2134752f * d_sigmoid(fmaf(x.y, a.y, b.y))),
                                exp2f(-7.2134752f * d_sigmoid(fmaf(x.z, a.z, b.z))),
                                exp2f(-7.2134752f * d_sigmoid(fmaf(x.w, a.w, b.w)))));
  __stcs(&u_o[i], make_float4(d_silu(x.x * w.x), d_silu(x.y * w.y), d_silu(x.z * w.z), d_silu(x.w * w.w)));
}
__global__ void gb56_u_ssm_step(const float4 *__restrict__ dec, const float4 *__restrict__ sp,
                                const float4 *__restrict__ u, const float4 *__restrict__ n1,
                                const float4 *__restrict__ cw, const float4 *__restrict__ dw,
                                float4 *__restrict__ s_out, float4 *__restrict__ y_out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, c = i & 1023u;
  float4 d = __ldcs(&dec[i]), s = __ldcs(&sp[i]), uv = __ldcs(&u[i]), nv = __ldcs(&n1[i]);
  float4 cv = __ldg(&cw[c]), dv = __ldg(&dw[c]);
  float4 sn = make_float4(fmaf(d.x, s.x, uv.x), fmaf(d.y, s.y, uv.y), fmaf(d.z, s.z, uv.z), fmaf(d.w, s.w, uv.w));
  __stcs(&s_out[i], sn);
  __stcs(&y_out[i], make_float4(fmaf(sn.x, cv.x, nv.x * dv.x), fmaf(sn.y, cv.y, nv.y * dv.y),
                                fmaf(sn.z, cv.z, nv.z * dv.z), fmaf(sn.w, cv.w, nv.w * dv.w)));
}
__global__ void gb56_u_swiglu(const float4 *__restrict__ n2, const float4 *__restrict__ mg,
                              const float4 *__restrict__ mu, const float4 *__restrict__ mub,
                              float4 *__restrict__ m_out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, c = i & 1023u;
  float4 x = __ldcs(&n2[i]), g = __ldg(&mg[c]), u = __ldg(&mu[c]), b = __ldg(&mub[c]);
  __stcs(&m_out[i], make_float4(d_clamped_swiglu(x.x * g.x, fmaf(x.x, u.x, b.x)),
                                d_clamped_swiglu(x.y * g.y, fmaf(x.y, u.y, b.y)),
                                d_clamped_swiglu(x.z * g.z, fmaf(x.z, u.z, b.z)),
                                d_clamped_swiglu(x.w * g.w, fmaf(x.w, u.w, b.w))));
}
__global__ void gb56_u_softcap_res(const float4 *__restrict__ h2, const float4 *__restrict__ m,
                                   const float4 *__restrict__ md, float4 *__restrict__ y_out,
                                   float cap, float inv_cap) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, c = i & 1023u;
  float4 hv = __ldcs(&h2[i]), mv = __ldcs(&m[i]), dv = __ldg(&md[c]);
  __stcs(&y_out[i], make_float4(cap * tanhf(fmaf(mv.x, dv.x, hv.x) * inv_cap),
                                cap * tanhf(fmaf(mv.y, dv.y, hv.y) * inv_cap),
                                cap * tanhf(fmaf(mv.z, dv.z, hv.z) * inv_cap),
                                cap * tanhf(fmaf(mv.w, dv.w, hv.w) * inv_cap)));
}

// ============================================================================
// Multi-GPU Kernels: GB57, GB58, GB59, GB60
// ============================================================================
__global__ void gb57_fused_cu(
    const float4 *__restrict__ in_local, const float4 *__restrict__ w_ptr,
    uint4 *__restrict__ o0, uint4 *__restrict__ o1, uint4 *__restrict__ o2, uint4 *__restrict__ o3,
    float *__restrict__ sc0, float *__restrict__ sc1, float *__restrict__ sc2, float *__restrict__ sc3,
    uint32_t shard_row_off, uint32_t ng, float eps) {
  __shared__ float sm[16];
  uint32_t lrow = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
  uint32_t lb = lrow * 1024u + tid * 4u, w4 = tid * 4u;
  float4 p[4]; float ws = 0, wm = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 x = __ldcs(&in_local[lb + i]), w = __ldg(&w_ptr[w4 + i]);
    ws = fmaf(x.w, x.w, fmaf(x.z, x.z, fmaf(x.y, x.y, fmaf(x.x, x.x, ws))));
    p[i] = make_float4(x.x * w.x, x.y * w.y, x.z * w.z, x.w * w.w);
    wm = fmaxf(wm, fmaxf(fmaxf(fabsf(p[i].x), fabsf(p[i].y)), fmaxf(fabsf(p[i].z), fabsf(p[i].w))));
  }
  ws = warp_sum(ws); wm = warp_max(wm);
  if (lane == 0) { sm[wid] = ws; sm[8u + wid] = wm; }
  __syncthreads();
  float ts = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
  float tm = fmaxf(fmaxf(fmaxf(sm[8], sm[9]), fmaxf(sm[10], sm[11])),
                   fmaxf(fmaxf(sm[12], sm[13]), fmaxf(sm[14], sm[15])));
  float inv_rms = rsqrtf(fmaf(ts, 0.000244140625f, eps));
  float sc = fmaxf(tm * inv_rms * 0.002232142857f, 1e-6f);
  uint32_t grow = shard_row_off + lrow;
  if (tid == 0) { sc0[grow] = sc; sc1[grow] = sc; sc2[grow] = sc; if (ng == 4u) sc3[grow] = sc; }
  float s8 = inv_rms * __frcp_rn(sc);
  uint4 qv = make_uint4(cvt_e4m3x4(p[0].x*s8, p[0].y*s8, p[0].z*s8, p[0].w*s8),
                        cvt_e4m3x4(p[1].x*s8, p[1].y*s8, p[1].z*s8, p[1].w*s8),
                        cvt_e4m3x4(p[2].x*s8, p[2].y*s8, p[2].z*s8, p[2].w*s8),
                        cvt_e4m3x4(p[3].x*s8, p[3].y*s8, p[3].z*s8, p[3].w*s8));
  uint32_t di = grow * 256u + tid;
  o0[di] = qv; o1[di] = qv; o2[di] = qv; if (ng == 4u) o3[di] = qv;
}

__global__ void gb57_u1_allgather(const float4 *__restrict__ in_l, float4 *__restrict__ g0,
                                  float4 *__restrict__ g1, float4 *__restrict__ g2, float4 *__restrict__ g3,
                                  uint32_t shard_off, uint32_t ng) {
  uint32_t lrow = blockIdx.x, tid = threadIdx.x;
  uint32_t lb = lrow * 1024u + tid * 4u, gb = (shard_off + lrow) * 1024u + tid * 4u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 v = __ldcs(&in_l[lb + i]);
    g0[gb + i] = v; g1[gb + i] = v; g2[gb + i] = v; if (ng == 4u) g3[gb + i] = v;
  }
}

__global__ void gb58_fused_cu(
    const float4 *__restrict__ p0, const float4 *__restrict__ p1,
    const float4 *__restrict__ p2, const float4 *__restrict__ p3,
    const float4 *__restrict__ w_in, const float4 *__restrict__ m_in, const float4 *__restrict__ v_in,
    float4 *__restrict__ w_out, float4 *__restrict__ m_out, float4 *__restrict__ v_out,
    uint4 *__restrict__ bf16_out, uint32_t shard_off, uint32_t ng, float inv_ng,
    float lr, float wd_s, float b1, float b2, float ib1, float ib2, float eps) {
  uint32_t lrow = blockIdx.x, tid = threadIdx.x;
  uint32_t gb = (shard_off + lrow) * 1024u + tid * 4u, lb = lrow * 1024u + tid * 4u;
  float omb1 = 1.0f - b1, omb2 = 1.0f - b2;
  float4 nw[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 a = __ldg(&p0[gb + i]), b = __ldg(&p1[gb + i]), c = __ldg(&p2[gb + i]);
    float4 g = make_float4(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z, a.w + b.w + c.w);
    if (ng == 4u) { float4 d = __ldg(&p3[gb + i]); g.x += d.x; g.y += d.y; g.z += d.z; g.w += d.w; }
    g.x *= inv_ng; g.y *= inv_ng; g.z *= inv_ng; g.w *= inv_ng;
    float4 w = __ldcs(&w_in[lb + i]), m = __ldcs(&m_in[lb + i]), v = __ldcs(&v_in[lb + i]);
    auto step = [&](float wi, float gi, float mi, float vi, float &mo, float &vo) {
      mo = fmaf(b1, mi, omb1 * gi); vo = fmaf(b2, vi, omb2 * gi * gi);
      float vh = fmaxf(vo * ib2, 1e-16f);
      return fmaf(wi, wd_s, -lr * mo * ib1 * __frcp_rn(vh * rsqrtf(vh) + eps));
    };
    float4 om, ov;
    nw[i].x = step(w.x, g.x, m.x, v.x, om.x, ov.x); nw[i].y = step(w.y, g.y, m.y, v.y, om.y, ov.y);
    nw[i].z = step(w.z, g.z, m.z, v.z, om.z, ov.z); nw[i].w = step(w.w, g.w, m.w, v.w, om.w, ov.w);
    __stcs(&m_out[lb + i], om); __stcs(&v_out[lb + i], ov); __stcs(&w_out[lb + i], nw[i]);
  }
  bf16_out[lrow * 512u + tid * 2u] = make_uint4(
      cvt_bf16x2(nw[0].x, nw[0].y), cvt_bf16x2(nw[0].z, nw[0].w),
      cvt_bf16x2(nw[1].x, nw[1].y), cvt_bf16x2(nw[1].z, nw[1].w));
  bf16_out[lrow * 512u + tid * 2u + 1u] = make_uint4(
      cvt_bf16x2(nw[2].x, nw[2].y), cvt_bf16x2(nw[2].z, nw[2].w),
      cvt_bf16x2(nw[3].x, nw[3].y), cvt_bf16x2(nw[3].z, nw[3].w));
}

__global__ void gb58_u1_rs(const float4 *__restrict__ p0, const float4 *__restrict__ p1,
                           const float4 *__restrict__ p2, const float4 *__restrict__ p3,
                           float4 *__restrict__ g_out, uint32_t shard_off, uint32_t ng, float inv_ng) {
  uint32_t lrow = blockIdx.x, tid = threadIdx.x;
  uint32_t gb = (shard_off + lrow) * 1024u + tid * 4u, lb = lrow * 1024u + tid * 4u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 a = __ldg(&p0[gb + i]), b = __ldg(&p1[gb + i]), c = __ldg(&p2[gb + i]);
    float4 g = make_float4(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z, a.w + b.w + c.w);
    if (ng == 4u) { float4 d = __ldg(&p3[gb + i]); g.x += d.x; g.y += d.y; g.z += d.z; g.w += d.w; }
    __stcs(&g_out[lb + i], make_float4(g.x * inv_ng, g.y * inv_ng, g.z * inv_ng, g.w * inv_ng));
  }
}

__global__ void gb59_fused_cu(
    const float4 *in0, const float4 *in1, const float4 *in2, const float4 *in3,
    const uint32_t *eid0, const uint32_t *eid1, const uint32_t *eid2, const uint32_t *eid3,
    const float *w0, const float *w1, const float *w2, const float *w3,
    float4 *out0, float4 *out1, float4 *out2, float4 *out3,
    const float4 *__restrict__ gw, const float4 *__restrict__ uw, const float4 *__restrict__ eb,
    uint32_t rank) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x;
  uint32_t sp = ((bx >> 11) + rank) & 3u, ltok = bx & 2047u, slot = rank * 2048u + ltok;
  const float4 *inp = (sp == 0) ? in0 : (sp == 1) ? in1 : (sp == 2) ? in2 : in3;
  const uint32_t *ep = (sp == 0) ? eid0 : (sp == 1) ? eid1 : (sp == 2) ? eid2 : eid3;
  const float *rwp = (sp == 0) ? w0 : (sp == 1) ? w1 : (sp == 2) ? w2 : w3;
  float4 *outp = (sp == 0) ? out0 : (sp == 1) ? out1 : (sp == 2) ? out2 : out3;
  uint32_t eid = __ldg(&ep[slot]) & 7u;
  float wk = __ldg(&rwp[slot]);
  uint32_t c0 = tid * 2u, tb = slot * 512u + c0, ebase = eid * 512u + c0;
#pragma unroll
  for (uint32_t r = 0; r < 2u; ++r) {
    float4 x = __ldg(&inp[tb + r]);
    float4 g = __ldg(&gw[ebase + r]), u = __ldg(&uw[ebase + r]), b = __ldg(&eb[ebase + r]);
    outp[tb + r] = make_float4(
        fmaf(wk, d_clamped_swiglu(fmaf(x.x, g.x, b.x), x.x * u.x), x.x),
        fmaf(wk, d_clamped_swiglu(fmaf(x.y, g.y, b.y), x.y * u.y), x.y),
        fmaf(wk, d_clamped_swiglu(fmaf(x.z, g.z, b.z), x.z * u.z), x.z),
        fmaf(wk, d_clamped_swiglu(fmaf(x.w, g.w, b.w), x.w * u.w), x.w));
  }
}

__global__ void gb59_u1_a2a_pull(const float4 *in0, const float4 *in1, const float4 *in2, const float4 *in3,
                                 float4 *__restrict__ local_recv, uint32_t rank) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x, sp = bx >> 11, ltok = bx & 2047u, slot = rank * 2048u + ltok;
  const float4 *inp = (sp == 0) ? in0 : (sp == 1) ? in1 : (sp == 2) ? in2 : in3;
  uint32_t c0 = tid * 2u;
  __stcs(&local_recv[bx * 512u + c0], __ldg(&inp[slot * 512u + c0]));
  __stcs(&local_recv[bx * 512u + c0 + 1u], __ldg(&inp[slot * 512u + c0 + 1u]));
}
__global__ void gb59_u2_swiglu(const float4 *__restrict__ recv,
                               const uint32_t *eid0, const uint32_t *eid1, const uint32_t *eid2, const uint32_t *eid3,
                               const float *w0, const float *w1, const float *w2, const float *w3,
                               const float4 *__restrict__ gw, const float4 *__restrict__ uw, const float4 *__restrict__ eb,
                               float4 *__restrict__ local_out, uint32_t rank) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x, sp = bx >> 11, ltok = bx & 2047u, slot = rank * 2048u + ltok;
  const uint32_t *ep = (sp == 0) ? eid0 : (sp == 1) ? eid1 : (sp == 2) ? eid2 : eid3;
  const float *rwp = (sp == 0) ? w0 : (sp == 1) ? w1 : (sp == 2) ? w2 : w3;
  uint32_t eid = __ldg(&ep[slot]) & 7u; float wk = __ldg(&rwp[slot]);
  uint32_t c0 = tid * 2u, ebase = eid * 512u + c0;
#pragma unroll
  for (uint32_t r = 0; r < 2u; ++r) {
    float4 x = __ldcs(&recv[bx * 512u + c0 + r]);
    float4 g = __ldg(&gw[ebase + r]), u = __ldg(&uw[ebase + r]), b = __ldg(&eb[ebase + r]);
    __stcs(&local_out[bx * 512u + c0 + r],
           make_float4(fmaf(wk, d_clamped_swiglu(fmaf(x.x, g.x, b.x), x.x * u.x), x.x),
                       fmaf(wk, d_clamped_swiglu(fmaf(x.y, g.y, b.y), x.y * u.y), x.y),
                       fmaf(wk, d_clamped_swiglu(fmaf(x.z, g.z, b.z), x.z * u.z), x.z),
                       fmaf(wk, d_clamped_swiglu(fmaf(x.w, g.w, b.w), x.w * u.w), x.w)));
  }
}
__global__ void gb59_u3_a2a_push(const float4 *__restrict__ local_out,
                                 float4 *out0, float4 *out1, float4 *out2, float4 *out3, uint32_t rank) {
  uint32_t bx = blockIdx.x, tid = threadIdx.x, sp = bx >> 11, ltok = bx & 2047u, slot = rank * 2048u + ltok;
  float4 *outp = (sp == 0) ? out0 : (sp == 1) ? out1 : (sp == 2) ? out2 : out3;
  uint32_t c0 = tid * 2u;
  outp[slot * 512u + c0] = __ldcs(&local_out[bx * 512u + c0]);
  outp[slot * 512u + c0 + 1u] = __ldcs(&local_out[bx * 512u + c0 + 1u]);
}

__global__ void gb60_gemm_bf16_cu(const uint4 *__restrict__ a_ptr, const uint4 *__restrict__ bt_ptr,
                                  float *__restrict__ c_ptr) {
  __shared__ uint32_t smem[4096];
  uint32_t bx = blockIdx.x, by = blockIdx.y, tid = threadIdx.x;
  uint32_t wid = tid >> 5, lane = tid & 31u, wm = wid >> 1, wn = wid & 1u;
  uint32_t gid = lane >> 2, t4 = lane & 3u, ld_r = tid >> 3, ld_c4 = tid & 7u;
  uint32_t swz = ld_c4 ^ (ld_r & 7u);
  uint32_t ar[4] = {by * 64u + ld_r, by * 64u + ld_r + 16u, by * 64u + ld_r + 32u, by * 64u + ld_r + 48u};
  uint32_t br[4] = {bx * 64u + ld_r, bx * 64u + ld_r + 16u, bx * 64u + ld_r + 32u, bx * 64u + ld_r + 48u};
  uint32_t sa[4] = {ld_r * 8u + swz, (ld_r + 16u) * 8u + swz, (ld_r + 32u) * 8u + swz, (ld_r + 48u) * 8u + swz};
  uint32_t g_swz = gid << 2;
  uint32_t ab0 = (wm * 32u + gid) * 32u, ab1 = (wm * 32u + 16u + gid) * 32u;
  uint32_t bb[4] = {2048u + (wn * 32u + gid) * 32u, 2048u + (wn * 32u + 8u + gid) * 32u,
                    2048u + (wn * 32u + 16u + gid) * 32u, 2048u + (wn * 32u + 24u + gid) * 32u};
  float c[2][4][4] = {};
  uint4 *sm4 = (uint4 *)smem;
  for (uint32_t kt = 0; kt < 32u; ++kt) {
    uint32_t kv4 = kt * 8u + ld_c4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sm4[sa[i]] = __ldg(&a_ptr[ar[i] * 256u + kv4]);
      sm4[512u + sa[i]] = __ldg(&bt_ptr[br[i] * 256u + kv4]);
    }
    __syncthreads();
#pragma unroll
    for (uint32_t ks = 0; ks < 4u; ++ks) {
      uint32_t klo = (t4 + ks * 8u) ^ g_swz, khi = (t4 + ks * 8u + 4u) ^ g_swz;
      uint32_t fa[2][4] = {
          {smem[ab0 + klo], smem[ab0 + 256u + klo], smem[ab0 + khi], smem[ab0 + 256u + khi]},
          {smem[ab1 + klo], smem[ab1 + 256u + klo], smem[ab1 + khi], smem[ab1 + 256u + khi]}};
      uint32_t fb[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j) { fb[j][0] = smem[bb[j] + klo]; fb[j][1] = smem[bb[j] + khi]; }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(c[i][j][0]), "+f"(c[i][j][1]), "+f"(c[i][j][2]), "+f"(c[i][j][3])
              : "r"(fa[i][0]), "r"(fa[i][1]), "r"(fa[i][2]), "r"(fa[i][3]),
                "r"(fb[j][0]), "r"(fb[j][1]));
        }
      }
    }
    __syncthreads();
  }
  uint32_t r0 = by * 64u + wm * 32u + gid, c0 = bx * 64u + wn * 32u + t4 * 2u;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    uint32_t ra = r0 + i * 16u, rb = ra + 8u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      c_ptr[ra * 2048u + c0 + j * 8u] = c[i][j][0];
      c_ptr[ra * 2048u + c0 + j * 8u + 1u] = c[i][j][1];
      c_ptr[rb * 2048u + c0 + j * 8u] = c[i][j][2];
      c_ptr[rb * 2048u + c0 + j * 8u + 1u] = c[i][j][3];
    }
  }
}

__global__ void gb60_allreduce_cu(const float4 *__restrict__ p0, const float4 *__restrict__ p1,
                                  const float4 *__restrict__ p2, const float4 *__restrict__ p3,
                                  float4 *__restrict__ o0, float4 *__restrict__ o1,
                                  float4 *__restrict__ o2, float4 *__restrict__ o3,
                                  uint32_t shard_off, uint32_t ng) {
  uint32_t lrow = blockIdx.x, tid = threadIdx.x;
  uint32_t b = (shard_off + lrow) * 1024u + tid * 4u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 x = __ldg(&p0[b + i]), y = __ldg(&p1[b + i]), z = __ldg(&p2[b + i]);
    float4 s = make_float4(x.x + y.x + z.x, x.y + y.y + z.y, x.z + y.z + z.z, x.w + y.w + z.w);
    if (ng == 4u) { float4 w = __ldg(&p3[b + i]); s.x += w.x; s.y += w.y; s.z += w.z; s.w += w.w; }
    o0[b + i] = s; o1[b + i] = s; o2[b + i] = s; if (ng == 4u) o3[b + i] = s;
  }
}

// ============================================================================
// Host Runners
// ============================================================================
static void run_single_gpu() {
  cudaStream_t st; cudaEvent_t e0, e1;
  CUDA_CHECK(cudaStreamCreate(&st));
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));

  const size_t N64 = 16384ull * 4096ull;
  std::vector<float> ha(N64), hb(N64), hc(N64), hv(N64);
  for (size_t i = 0; i < N64; ++i) {
    ha[i] = det_val(i, 17, 3, 97, 0.03f, -1.4f);
    hb[i] = det_val(i, 23, 5, 89, 0.025f, -1.1f);
    hc[i] = det_val(i, 29, 7, 83, 0.02f, -0.8f);
    hv[i] = det_val(i, 31, 11, 79, 0.01f, 0.05f);
  }
  float *da, *db, *dc, *dv, *do1, *do2, *do3, *dtmp1, *dtmp2, *dtmp3;
  CUDA_CHECK(cudaMalloc(&da, N64 * 4)); CUDA_CHECK(cudaMalloc(&db, N64 * 4));
  CUDA_CHECK(cudaMalloc(&dc, N64 * 4)); CUDA_CHECK(cudaMalloc(&dv, N64 * 4));
  CUDA_CHECK(cudaMalloc(&do1, N64 * 4)); CUDA_CHECK(cudaMalloc(&do2, N64 * 4));
  CUDA_CHECK(cudaMalloc(&do3, N64 * 4)); CUDA_CHECK(cudaMalloc(&dtmp1, N64 * 4));
  CUDA_CHECK(cudaMalloc(&dtmp2, N64 * 4)); CUDA_CHECK(cudaMalloc(&dtmp3, N64 * 4));
  CUDA_CHECK(cudaMemcpyAsync(da, ha.data(), N64 * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(db, hb.data(), N64 * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(dc, hc.data(), N64 * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(dv, hv.data(), N64 * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  // Small scratch buffers
  uint32_t *ds1, *ds2, *ds3;
  CUDA_CHECK(cudaMalloc(&ds1, 8388608 * 4));
  CUDA_CHECK(cudaMalloc(&ds2, 8388608 * 4));
  CUDA_CHECK(cudaMalloc(&ds3, 8388608 * 4));
  std::vector<uint32_t> hs(8388608);

  // GB46
  {
    float *hf = (float *)hs.data();
    for (int c = 0; c < 4096; ++c) hf[c] = det_val(c, 13, 1, 71, 0.015f, 0.6f);
    for (int d = 0; d < 128; ++d) { hf[4096 + d] = det_val(d, 11, 3, 53, 0.02f, 0.7f); hf[4224 + d] = det_val(d, 17, 5, 59, 0.02f, 0.5f); }
    for (int p = 0; p < 64; ++p) hf[4352 + p] = det_val(p, 7, 1, 64, 0.004f, 0.002f);
    for (int r = 0; r < 16384; ++r) hs[4416 + r] = (r * 7 + 3) % 512;
    for (int pg = 0; pg < 1024; ++pg) hs[20800 + pg] = (pg * 37 + 19) % 1024;
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 21824 * 4, cudaMemcpyHostToDevice, st));
    auto *pw = (float4 *)ds1, *qw = (float4 *)(ds1 + 4096), *kw = (float4 *)(ds1 + 4224);
    auto *invf = (float *)(ds1 + 4352);
    auto *pos = ds1 + 4416, *pt = ds1 + 20800;
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb46_u1_prern<<<16384, 256, 0, st>>>((float4 *)da, pw, (float4 *)dtmp1, 1e-5f);
      gb46_u2_qknorm<<<131072, 128, 0, st>>>((float4 *)dtmp1, qw, kw, (float4 *)dtmp2, (float4 *)dtmp3, 1e-5f);
      gb46_u3_rope<<<131072, 128, 0, st>>>((float4 *)dtmp2, (float4 *)dtmp3, invf, pos, (float4 *)do1, (float4 *)dtmp1);
      gb46_u4_paged<<<16384, 256, 0, st>>>((float4 *)dtmp1, (float4 *)db, pt, (float4 *)do2, (float4 *)do3);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb46_fused_cu<<<16384, 256, 0, st>>>((float4 *)da, (float4 *)db, pw, qw, kw, invf, pos, pt,
                                           (float4 *)do1, (float4 *)do2, (float4 *)do3, 1e-5f);
    });
    report("NVCC_UNFUSED_BENCH", "gb46_pipe_qknorm_rope_paged_kv", ms_u, 1342276864.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb46_pipe_qknorm_rope_paged_kv", ms_f, 1342276864.0, 0.0);
  }

  // GB47
  {
    float *hf = (float *)hs.data();
    for (int i = 0; i < 262144; ++i) hf[i] = det_val(i, 37, 13, 251, 0.02f, -2.5f);
    for (int i = 0; i < 65536; ++i) {
      hf[262144 + i] = det_val(i, 17, 3, 83, 0.02f, -0.8f);
      hf[327680 + i] = det_val(i, 23, 7, 79, 0.02f, -0.7f);
      hf[393216 + i] = det_val(i, 11, 5, 67, 0.01f, -0.3f);
    }
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 458752 * 4, cudaMemcpyHostToDevice, st));
    auto *rl = (float *)ds1;
    auto *gw = (float4 *)(ds1 + 262144), *uw = (float4 *)(ds1 + 327680), *eb = (float4 *)(ds1 + 393216);
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb47_u1_router<<<32, 256, 0, st>>>(rl, ds2, (float *)(ds2 + 32768));
      gb47_u2_permute<<<32768, 256, 0, st>>>((float4 *)da, (float4 *)dtmp1);
      gb47_u3_swiglu<<<32768, 256, 0, st>>>((float4 *)dtmp1, ds2, gw, uw, eb, (float4 *)dtmp2);
      gb47_u4_combine<<<8192, 256, 0, st>>>((float4 *)dtmp2, (float4 *)da, (float *)(ds2 + 32768), (float4 *)do1);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb47_fused_cu<<<8192, 256, 0, st>>>(rl, (float4 *)da, gw, uw, eb, (float4 *)do1, ds2, (float *)(ds2 + 32768));
    });
    report("NVCC_UNFUSED_BENCH", "gb47_pipe_moe_dispatch_swiglu_combine", ms_u, 136314880.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb47_pipe_moe_dispatch_swiglu_combine", ms_f, 136314880.0, 0.0);
  }

  // GB48
  {
    float *hf = (float *)hs.data();
    for (int i = 0; i < 32768; ++i) { hf[i] = det_val(i, 19, 3, 67, 0.015f, -0.5f); hf[33024 + i] = det_val(i, 29, 7, 73, 0.01f, -0.35f); }
    for (int d = 0; d < 128; ++d) { hf[32768 + d] = det_val(d, 13, 1, 53, 0.02f, 0.6f); hf[32896 + d] = det_val(d, 17, 5, 47, 0.01f, -0.2f); }
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 65792 * 4, cudaMemcpyHostToDevice, st));
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb48_s1_fused_cu<<<4096, 128, 0, st>>>((float4 *)ds1, (float4 *)da, (float4 *)db, (float4 *)do1, (float *)ds2, (float *)(ds2 + 16384), 0.0883883476f);
      gb48_s2_fused_cu<<<256, 128, 0, st>>>((float4 *)do1, (float *)ds2, (float *)(ds2 + 16384), (float4 *)(ds1 + 32768), (float4 *)(ds1 + 32896), (float4 *)(ds1 + 33024), (float4 *)dtmp1, (float *)ds3, 1e-5f);
      gb48_u3_outproj<<<256, 32, 0, st>>>((float4 *)dtmp1, (float4 *)(ds1 + 32768), (float4 *)(ds1 + 32896), (float4 *)(ds1 + 33024), (float4 *)do2, 1e-5f);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb48_s1_fused_cu<<<4096, 128, 0, st>>>((float4 *)ds1, (float4 *)da, (float4 *)db, (float4 *)do1, (float *)ds2, (float *)(ds2 + 16384), 0.0883883476f);
      gb48_s2_fused_cu<<<256, 128, 0, st>>>((float4 *)do1, (float *)ds2, (float *)(ds2 + 16384), (float4 *)(ds1 + 32768), (float4 *)(ds1 + 32896), (float4 *)(ds1 + 33024), (float4 *)do2, (float *)ds3, 1e-5f);
    });
    report("NVCC_UNFUSED_BENCH", "gb48_pipe_flash_decode_splitkv_lse", ms_u, 554304512.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb48_pipe_flash_decode_splitkv_lse", ms_f, 554304512.0, 0.0);
  }

  // GB49
  {
    float *hf = (float *)hs.data();
    for (int i = 0; i < 1050368; ++i) hf[i] = det_val(i, 17, 3, 73, 0.02f, -0.7f);
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 1050368 * 4, cudaMemcpyHostToDevice, st));
    auto *ch = (float *)ds1, *cw = ch + 524288, *cb = ch + 524800, *qp = ch + 524928;
    auto *vp = (float4 *)(ch + 656000), *zg = (float4 *)(ch + 919168), *nw = (float4 *)(ch + 1050240);
    auto *gp = ch + 787072, *bp = ch + 918144;
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb49_u1_conv<<<1024, 128, 0, st>>>(ch, cw, cb, (float *)ds2);
      gb49_u2_kda<<<1024, 128, 0, st>>>((float4 *)da, qp, (float *)ds2, vp, gp, bp, (float4 *)do1, (float4 *)ds3, 0.0883883476f);
      gb49_u3_grmsnorm<<<1024, 32, 0, st>>>((float4 *)ds3, zg, nw, (float4 *)do2, 1e-5f);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb49_fused_cu<<<1024, 128, 0, st>>>(ch, cw, cb, (float4 *)da, qp, vp, gp, bp, zg, nw,
                                          (float4 *)do1, (float4 *)do2, 0.0883883476f, 1e-5f);
    });
    report("NVCC_UNFUSED_BENCH", "gb49_pipe_hybrid_conv1d_kda_rmsnorm", ms_u, 138943488.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb49_pipe_hybrid_conv1d_kda_rmsnorm", ms_f, 138943488.0, 0.0);
  }

  // GB50
  {
    for (int r = 0; r < 16384; ++r) hs[r] = (r * 97 + 13) % 4096;
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 16384 * 4, cudaMemcpyHostToDevice, st));
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb50_u1_softcap<<<16384, 256, 0, st>>>((float4 *)da, (float4 *)dtmp1, 30.0f, 0.0333333333f);
      gb50_u2_ce_fb<<<16384, 256, 0, st>>>((float4 *)dtmp1, ds1, (float *)ds2, (float *)(ds2 + 16384),
                                           (float4 *)do1, 0.0333333333f, 0.00006103515625f);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb50_fused_cu<<<16384, 256, 0, st>>>((float4 *)da, ds1, (float *)ds2, (float *)(ds2 + 16384),
                                           (float4 *)do1, 30.0f, 0.0333333333f, 0.00006103515625f);
    });
    report("NVCC_UNFUSED_BENCH", "gb50_pipe_softcap_ce_fwd_bwd", ms_u, 537067520.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb50_pipe_softcap_ce_fwd_bwd", ms_f, 537067520.0, 0.0);
  }

  // GB51
  {
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb51_u1_agc<<<4096, 256, 0, st>>>((float4 *)da, (float4 *)db, (float4 *)dtmp1, 0.5f, 0.001f);
      gb51_u2_adamw<<<16384, 256, 0, st>>>((float4 *)da, (float4 *)dtmp1, (float4 *)dc, (float4 *)dv,
                                           (float4 *)do1, (float4 *)do2, (float4 *)do3,
                                           0.001f, 0.9999f, 0.9f, 0.999f, 1.11111111f, 1.001001f, 1e-8f);
      gb51_u3_bf16<<<8192, 256, 0, st>>>((float4 *)do1, (uint4 *)ds1);
      gb51_u4_fp8<<<4096, 256, 0, st>>>((float4 *)do1, (uint4 *)ds2, (float *)ds3);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb51_fused_cu<<<4096, 256, 0, st>>>((float4 *)da, (float4 *)db, (float4 *)dc, (float4 *)dv,
                                          (float4 *)do1, (float4 *)do2, (float4 *)do3,
                                          (uint4 *)ds1, (uint4 *)ds2, (float *)ds3,
                                          0.5f, 0.001f, 0.001f, 0.9999f, 0.9f, 0.999f, 1.11111111f, 1.001001f, 1e-8f);
    });
    report("NVCC_UNFUSED_BENCH", "gb51_pipe_agc_adamw_bf16_fp8_emit", ms_u, 520110080.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb51_pipe_agc_adamw_bf16_fp8_emit", ms_f, 520110080.0, 0.0);
  }

  // GB52
  {
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb52_u1_mom<<<1024, 256, 0, st>>>((float4 *)db, (float4 *)dc, (float4 *)do2, (float4 *)dtmp1, 0.95f, 1e-6f);
      gb52_u2_gram<<<1024, 256, 0, st>>>((float4 *)dtmp1, (float *)ds1);
      gb52_u3_poly<<<1024, 256, 0, st>>>((float *)ds1, (float4 *)dtmp1, (float4 *)dtmp2, 3.4445f, -4.775f, 2.0315f);
      gb52_u4_hyperball<<<1024, 256, 0, st>>>((float4 *)da, (float4 *)dtmp2, (float4 *)do1, 0.02f, 1.0f);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb52_fused_cu<<<1024, 256, 0, st>>>((float4 *)da, (float4 *)db, (float4 *)dc, (float4 *)do1, (float4 *)do2,
                                          0.95f, 3.4445f, -4.775f, 2.0315f, 0.02f, 1.0f, 1e-6f);
    });
    report("NVCC_UNFUSED_BENCH", "gb52_pipe_muon_momentum_ns5_hyperball", ms_u, 83886080.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb52_pipe_muon_momentum_ns5_hyperball", ms_f, 83886080.0, 0.0);
  }

  // GB53
  {
    float *hf = (float *)hs.data();
    for (int r = 0; r < 16384; ++r) {
      hf[r] = det_val(r, 17, 3, 97, 0.001f, 0.0002f);
      hs[16384 + r] = (r * 73 + 19) % 4096;
      hf[32896 + r] = det_val(r, 29, 7, 100, 0.009f, 0.05f);
    }
    for (int n = 0; n < 64; ++n) { hs[32768 + n * 2] = (1u << (n % 31)) | 1u; hs[32768 + n * 2 + 1] = n * 3u + 1u; }
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 49280 * 4, cudaMemcpyHostToDevice, st));
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb53_u1_scale<<<16384, 256, 0, st>>>((float4 *)da, ds1 + 32768, (float4 *)dtmp1);
      gb53_u2_softmax<<<16384, 256, 0, st>>>((float4 *)dtmp1, (float4 *)dtmp2, ds2 + 32768);
      gb53_u3_verify<<<64, 256, 0, st>>>((float *)dtmp2, (float *)ds1, ds1 + 16384, ds1 + 32768,
                                         (float *)(ds1 + 32896), ds2 + 32768, ds2, (float *)(ds2 + 16384), (float *)(ds2 + 49152));
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb53_fused_clean_cu<<<16384, 256, 0, st>>>((float4 *)da, (float *)ds1, ds1 + 16384, ds1 + 32768,
                                                 (float *)(ds1 + 32896), ds2, (float *)(ds2 + 16384),
                                                 ds2 + 32768, (float *)(ds2 + 49152));
    });
    report("NVCC_UNFUSED_BENCH", "gb53_pipe_spec_decode_tree_verify", ms_u, 268894720.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb53_pipe_spec_decode_tree_verify", ms_f, 268894720.0, 0.0);
  }

  // GB54
  {
    const size_t NW = 16777216ull;
    std::vector<uint32_t> hk(NW), hv2(NW);
    for (size_t i = 0; i < NW; ++i) {
      uint32_t x = uint32_t(i);
      hk[i] = (x * 1664525u + 1013904223u) ^ (x >> 3);
      hv2[i] = (x * 22695477u + 1u) ^ (x << 5);
    }
    CUDA_CHECK(cudaMemcpyAsync(do1, hk.data(), NW * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(do2, hv2.data(), NW * 4, cudaMemcpyHostToDevice, st));
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      CUDA_CHECK(cudaMemsetAsync(ds3, 0, 512 * 4, st));
      gb54_u1_unpack<<<65536, 256, 0, st>>>((uint32_t *)do1, (uint32_t *)do2, (uint32_t *)dtmp1, (uint32_t *)dtmp2);
      gb54_u2_filter<<<262144, 256, 0, st>>>((uint32_t *)dtmp2, (uint32_t *)dtmp3, 40u, 210u);
      gb54_u3_agg<<<4096, 256, 0, st>>>((uint32_t *)dtmp1, (uint32_t *)dtmp2, (uint32_t *)dtmp3, ds3, ds3 + 256);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb54_s1_fused_cu<<<2048, 32, 0, st>>>((uint4 *)do1, (uint4 *)do2, ds1, ds2, 40u, 210u);
      gb54_s2_fused_cu<<<256, 256, 0, st>>>(ds1, ds2, ds3, ds3 + 256);
    });
    report("NVCC_UNFUSED_BENCH", "gb54_pipe_analytics_unpack_filter_agg", ms_u, 142608384.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb54_pipe_analytics_unpack_filter_agg", ms_f, 142608384.0, 0.0);
  }

  // GB55
  {
    float *hf = (float *)hs.data();
    hf[0] = 0.485f; hf[1] = 0.456f; hf[2] = 0.406f; hf[3] = 0.5f;
    hf[4] = 4.3668f; hf[5] = 4.4643f; hf[6] = 4.4444f; hf[7] = 2.0f;
    for (int f = 0; f < 256; ++f) hf[8 + f] = det_val(f, 7, 1, 128, 0.003f, 0.001f);
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 264 * 4, cudaMemcpyHostToDevice, st));
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb55_u1_resize<<<16384, 256, 0, st>>>((float4 *)da, (float4 *)dtmp1);
      gb55_u2_norm<<<16384, 256, 0, st>>>((float4 *)dtmp1, (float4 *)ds1, (float4 *)(ds1 + 4), (float4 *)dtmp2);
      gb55_u3_patch<<<16384, 256, 0, st>>>((float4 *)dtmp2, (float4 *)dtmp3);
      gb55_u4_rope2d<<<16384, 256, 0, st>>>((float4 *)dtmp3, (float *)(ds1 + 8), (float4 *)do1, 0.5f, 1.07f);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb55_fused_cu<<<16384, 256, 0, st>>>((float4 *)da, (float4 *)ds1, (float4 *)(ds1 + 4),
                                           (float *)(ds1 + 8), (float4 *)do1, 0.5f, 1.07f);
    });
    report("NVCC_UNFUSED_BENCH", "gb55_pipe_vision_resize_norm_patch_rope2d", ms_u, 335545376.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb55_pipe_vision_resize_norm_patch_rope2d", ms_f, 335545376.0, 0.0);
  }

  // GB56
  {
    float *hf = (float *)hs.data();
    for (int k = 0; k < 11; ++k)
      for (int c = 0; c < 4096; ++c)
        hf[k * 4096 + c] = det_val(c, 11 + k * 2, 1 + k * 3, 67, 0.015f, (k == 0 || k == 6) ? 0.5f : -0.4f);
    CUDA_CHECK(cudaMemcpyAsync(ds1, hs.data(), 11 * 4096 * 4, cudaMemcpyHostToDevice, st));
    auto w = [&](int k) { return (float4 *)(ds1 + k * 4096); };
    double ms_u = time_gpu_single(st, e0, e1, [&]() {
      gb56_u_add<<<65536, 256, 0, st>>>((float4 *)da, (float4 *)db, (float4 *)dtmp1);
      gb46_u1_prern<<<16384, 256, 0, st>>>((float4 *)dtmp1, w(0), (float4 *)dtmp2, 1e-5f);
      gb56_u_ssm_gate<<<65536, 256, 0, st>>>((float4 *)dtmp2, w(1), w(2), w(3), (float4 *)dtmp3, (float4 *)do3);
      gb56_u_ssm_step<<<65536, 256, 0, st>>>((float4 *)dtmp3, (float4 *)dc, (float4 *)do3, (float4 *)dtmp2, w(4), w(5), (float4 *)do1, (float4 *)do2);
      gb56_u_add<<<65536, 256, 0, st>>>((float4 *)dtmp1, (float4 *)do2, (float4 *)dtmp3);
      gb46_u1_prern<<<16384, 256, 0, st>>>((float4 *)dtmp3, w(6), (float4 *)dtmp2, 1e-5f);
      gb56_u_swiglu<<<65536, 256, 0, st>>>((float4 *)dtmp2, w(7), w(8), w(9), (float4 *)do3);
      gb56_u_softcap_res<<<65536, 256, 0, st>>>((float4 *)dtmp3, (float4 *)do3, w(10), (float4 *)do2, 30.0f, 0.0333333333f);
    });
    double ms_f = time_gpu_single(st, e0, e1, [&]() {
      gb56_fused_cu<<<16384, 256, 0, st>>>((float4 *)da, (float4 *)db, (float4 *)dc,
                                           w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7), w(8), w(9), w(10),
                                           (float4 *)do1, (float4 *)do2, 1e-5f, 30.0f, 0.0333333333f);
    });
    report("NVCC_UNFUSED_BENCH", "gb56_megakernel_8stage_ssm_mlp", ms_u, 1342357504.0, 0.0);
    report("NVCC_FUSED_BENCH", "gb56_megakernel_8stage_ssm_mlp", ms_f, 1342357504.0, 0.0);
  }

  cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dv);
  cudaFree(do1); cudaFree(do2); cudaFree(do3);
  cudaFree(dtmp1); cudaFree(dtmp2); cudaFree(dtmp3);
  cudaFree(ds1); cudaFree(ds2); cudaFree(ds3);
  cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(st);
}

static void run_multi_gpu(int ng) {
  std::vector<cudaStream_t> sa(ng), sb(ng);
  std::vector<cudaEvent_t> e0(ng), e1(ng), eb1(ng);
  for (int g = 0; g < ng; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaStreamCreateWithFlags(&sa[g], cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&sb[g], cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&e0[g]));
    CUDA_CHECK(cudaEventCreate(&e1[g]));
    CUDA_CHECK(cudaEventCreate(&eb1[g]));
    for (int p = 0; p < ng; ++p) {
      if (p != g) {
        int can = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can, g, p));
        if (can) cudaDeviceEnablePeerAccess(p, 0);
      }
    }
  }

  auto time_ng = [&](auto &&launch_one) {
    for (int r = 0; r < 10; ++r) {
      for (int g = 0; g < ng; ++g) { CUDA_CHECK(cudaSetDevice(g)); launch_one(g); }
      for (int g = 0; g < ng; ++g) { CUDA_CHECK(cudaSetDevice(g)); CUDA_CHECK(cudaStreamSynchronize(sa[g])); }
    }
    std::vector<float> samples(50);
    for (int r = 0; r < 50; ++r) {
      for (int g = 0; g < ng; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaEventRecord(e0[g], sa[g]));
        launch_one(g);
        CUDA_CHECK(cudaEventRecord(e1[g], sa[g]));
      }
      float mx = 0.0f;
      for (int g = 0; g < ng; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaEventSynchronize(e1[g]));
        float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, e0[g], e1[g]));
        mx = std::max(mx, t);
      }
      samples[r] = mx;
    }
    return double(median_ms(samples));
  };

  // GB57 & GB58
  const size_t SN = 4096ull * 4096ull, FN = size_t(ng) * SN;
  std::vector<float *> d_in(ng), d_w(ng), d_g(ng), d_wm(ng), d_mm(ng), d_vm(ng), d_wo(ng), d_mo(ng), d_vo(ng), d_tmp(ng), d_tmp2(ng), d_sc(ng);
  std::vector<uint4 *> d_fp8(ng), d_bf(ng);
  for (int g = 0; g < ng; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    CUDA_CHECK(cudaMalloc(&d_in[g], SN * 4)); CUDA_CHECK(cudaMalloc(&d_w[g], 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_g[g], FN * 4)); CUDA_CHECK(cudaMalloc(&d_wm[g], SN * 4));
    CUDA_CHECK(cudaMalloc(&d_mm[g], SN * 4)); CUDA_CHECK(cudaMalloc(&d_vm[g], SN * 4));
    CUDA_CHECK(cudaMalloc(&d_wo[g], SN * 4)); CUDA_CHECK(cudaMalloc(&d_mo[g], SN * 4));
    CUDA_CHECK(cudaMalloc(&d_vo[g], SN * 4)); CUDA_CHECK(cudaMalloc(&d_tmp[g], FN * 4));
    CUDA_CHECK(cudaMalloc(&d_tmp2[g], FN * 4)); CUDA_CHECK(cudaMalloc(&d_sc[g], ng * 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_fp8[g], FN)); CUDA_CHECK(cudaMalloc(&d_bf[g], SN * 2));
  }
  {
    double b57 = double(ng) * (67108864.0 + double(ng) * 16777216.0 + 81920.0);
    double ms_u = time_ng([&](int g) {
      gb57_u1_allgather<<<4096, 256, 0, sa[g]>>>((float4 *)d_in[g], (float4 *)d_tmp[g], (float4 *)d_tmp[(g+1)%ng],
                                                 (float4 *)d_tmp[(g+2)%ng], (float4 *)d_tmp[(g+3)%ng], g * 4096u, ng);
      gb46_u1_prern<<<ng * 4096, 256, 0, sa[g]>>>((float4 *)d_tmp[g], (float4 *)d_w[g], (float4 *)d_tmp2[g], 1e-5f);
      gb51_u4_fp8<<<ng * 4096, 256, 0, sa[g]>>>((float4 *)d_tmp2[g], d_fp8[g], d_sc[g]);
    });
    double ms_f = time_ng([&](int g) {
      gb57_fused_cu<<<4096, 256, 0, sa[g]>>>((float4 *)d_in[g], (float4 *)d_w[g],
                                             d_fp8[g], d_fp8[(g+1)%ng], d_fp8[(g+2)%ng], d_fp8[(g+3)%ng],
                                             d_sc[g], d_sc[(g+1)%ng], d_sc[(g+2)%ng], d_sc[(g+3)%ng], g * 4096u, ng, 1e-5f);
    });
    report("NVCC_UNFUSED_BENCH", "gb57_nvlink5_p2p_allgather_rmsnorm_fp8", ms_u, b57, 0.0);
    report("NVCC_FUSED_BENCH", "gb57_nvlink5_p2p_allgather_rmsnorm_fp8", ms_f, b57, 0.0);
  }
  {
    double b58 = double(ng) * (double(ng) * 67108864.0 + 436207616.0);
    float inv_ng = 1.0f / float(ng);
    double ms_u = time_ng([&](int g) {
      gb58_u1_rs<<<4096, 256, 0, sa[g]>>>((float4 *)d_g[g], (float4 *)d_g[(g+1)%ng], (float4 *)d_g[(g+2)%ng],
                                          (float4 *)d_g[(g+3)%ng], (float4 *)d_tmp[g], g * 4096u, ng, inv_ng);
      gb51_u2_adamw<<<16384, 256, 0, sa[g]>>>((float4 *)d_wm[g], (float4 *)d_tmp[g], (float4 *)d_mm[g], (float4 *)d_vm[g],
                                              (float4 *)d_wo[g], (float4 *)d_mo[g], (float4 *)d_vo[g],
                                              0.001f, 0.9999f, 0.9f, 0.999f, 1.11111111f, 1.001001f, 1e-8f);
      gb51_u3_bf16<<<8192, 256, 0, sa[g]>>>((float4 *)d_wo[g], d_bf[g]);
    });
    double ms_f = time_ng([&](int g) {
      gb58_fused_cu<<<4096, 256, 0, sa[g]>>>((float4 *)d_g[g], (float4 *)d_g[(g+1)%ng], (float4 *)d_g[(g+2)%ng],
                                             (float4 *)d_g[(g+3)%ng], (float4 *)d_wm[g], (float4 *)d_mm[g], (float4 *)d_vm[g],
                                             (float4 *)d_wo[g], (float4 *)d_mo[g], (float4 *)d_vo[g], d_bf[g],
                                             g * 4096u, ng, inv_ng, 0.001f, 0.9999f, 0.9f, 0.999f, 1.11111111f, 1.001001f, 1e-8f);
    });
    report("NVCC_UNFUSED_BENCH", "gb58_nvlink5_p2p_reducescatter_adamw", ms_u, b58, 0.0);
    report("NVCC_FUSED_BENCH", "gb58_nvlink5_p2p_reducescatter_adamw", ms_f, b58, 0.0);
  }
  for (int g = 0; g < ng; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    cudaFree(d_in[g]); cudaFree(d_w[g]); cudaFree(d_g[g]); cudaFree(d_wm[g]); cudaFree(d_mm[g]); cudaFree(d_vm[g]);
    cudaFree(d_wo[g]); cudaFree(d_mo[g]); cudaFree(d_vo[g]); cudaFree(d_tmp[g]); cudaFree(d_tmp2[g]);
    cudaFree(d_sc[g]); cudaFree(d_fp8[g]); cudaFree(d_bf[g]);
  }

  // GB59
  {
    size_t tgpu = size_t(ng) * 2048ull, tf = tgpu * 2048ull;
    std::vector<float4 *> di(ng), dout(ng), dgw(ng), duw(ng), deb(ng), dr1(ng), dr2(ng);
    std::vector<uint32_t *> deid(ng);
    std::vector<float *> drw(ng);
    for (int g = 0; g < ng; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaMalloc(&di[g], tf * 4)); CUDA_CHECK(cudaMalloc(&dout[g], tf * 4));
      CUDA_CHECK(cudaMalloc(&dr1[g], tf * 4)); CUDA_CHECK(cudaMalloc(&dr2[g], tf * 4));
      CUDA_CHECK(cudaMalloc(&deid[g], tgpu * 4)); CUDA_CHECK(cudaMalloc(&drw[g], tgpu * 4));
      CUDA_CHECK(cudaMalloc(&dgw[g], 16384 * 4)); CUDA_CHECK(cudaMalloc(&duw[g], 16384 * 4));
      CUDA_CHECK(cudaMalloc(&deb[g], 16384 * 4));
    }
    auto p4 = [&](const auto &v, int i) { return v[i % ng]; };
    double b59 = double(ng) * (double(ng) * 33554432.0 + 196608.0);
    double ms_u = time_ng([&](int g) {
      gb59_u1_a2a_pull<<<tgpu, 256, 0, sa[g]>>>(p4(di,0), p4(di,1), p4(di,2), p4(di,3), dr1[g], g);
      gb59_u2_swiglu<<<tgpu, 256, 0, sa[g]>>>(dr1[g], p4(deid,0), p4(deid,1), p4(deid,2), p4(deid,3),
                                              p4(drw,0), p4(drw,1), p4(drw,2), p4(drw,3), dgw[g], duw[g], deb[g], dr2[g], g);
      gb59_u3_a2a_push<<<tgpu, 256, 0, sa[g]>>>(dr2[g], p4(dout,0), p4(dout,1), p4(dout,2), p4(dout,3), g);
    });
    double ms_f = time_ng([&](int g) {
      gb59_fused_cu<<<tgpu, 256, 0, sa[g]>>>(p4(di,0), p4(di,1), p4(di,2), p4(di,3),
                                             p4(deid,0), p4(deid,1), p4(deid,2), p4(deid,3),
                                             p4(drw,0), p4(drw,1), p4(drw,2), p4(drw,3),
                                             p4(dout,0), p4(dout,1), p4(dout,2), p4(dout,3),
                                             dgw[g], duw[g], deb[g], g);
    });
    report("NVCC_UNFUSED_BENCH", "gb59_nvlink5_ep_alltoall_moe_swiglu", ms_u, b59, 0.0);
    report("NVCC_FUSED_BENCH", "gb59_nvlink5_ep_alltoall_moe_swiglu", ms_f, b59, 0.0);
    for (int g = 0; g < ng; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      cudaFree(di[g]); cudaFree(dout[g]); cudaFree(dr1[g]); cudaFree(dr2[g]);
      cudaFree(deid[g]); cudaFree(drw[g]); cudaFree(dgw[g]); cudaFree(duw[g]); cudaFree(deb[g]);
    }
  }

  // GB60: Serial vs 2-Stream Overlap (BF16 mma.sync GEMM || NVLink-5 P2P AllReduce)
  {
    std::vector<float4 *> din(ng), dout(ng);
    std::vector<uint4 *> da(ng), dbt(ng);
    std::vector<float *> dc(ng);
    for (int g = 0; g < ng; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      CUDA_CHECK(cudaMalloc(&din[g], FN * 4)); CUDA_CHECK(cudaMalloc(&dout[g], FN * 4));
      CUDA_CHECK(cudaMalloc(&da[g], 2048 * 1024 * 4)); CUDA_CHECK(cudaMalloc(&dbt[g], 2048 * 1024 * 4));
      CUDA_CHECK(cudaMalloc(&dc[g], 2048 * 2048 * 4));
    }
    double b60 = double(ng) * (double(ng) * 134217728.0 + 33554432.0);
    dim3 g_gemm(32, 32, 1);
    double ms_ser = time_ng([&](int g) {
      gb60_gemm_bf16_cu<<<g_gemm, 128, 0, sa[g]>>>(da[g], dbt[g], dc[g]);
      gb60_allreduce_cu<<<4096, 256, 0, sa[g]>>>(din[g], din[(g+1)%ng], din[(g+2)%ng], din[(g+3)%ng],
                                                 dout[g], dout[(g+1)%ng], dout[(g+2)%ng], dout[(g+3)%ng], g * 4096u, ng);
    });
    for (int r = 0; r < 10; ++r) {
      for (int g = 0; g < ng; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        gb60_gemm_bf16_cu<<<g_gemm, 128, 0, sa[g]>>>(da[g], dbt[g], dc[g]);
        gb60_allreduce_cu<<<4096, 256, 0, sb[g]>>>(din[g], din[(g+1)%ng], din[(g+2)%ng], din[(g+3)%ng],
                                                   dout[g], dout[(g+1)%ng], dout[(g+2)%ng], dout[(g+3)%ng], g * 4096u, ng);
      }
      for (int g = 0; g < ng; ++g) { CUDA_CHECK(cudaSetDevice(g)); cudaStreamSynchronize(sa[g]); cudaStreamSynchronize(sb[g]); }
    }
    std::vector<float> ov(50);
    for (int r = 0; r < 50; ++r) {
      for (int g = 0; g < ng; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaEventRecord(e0[g], sa[g]));
        gb60_gemm_bf16_cu<<<g_gemm, 128, 0, sa[g]>>>(da[g], dbt[g], dc[g]);
        gb60_allreduce_cu<<<4096, 256, 0, sb[g]>>>(din[g], din[(g+1)%ng], din[(g+2)%ng], din[(g+3)%ng],
                                                   dout[g], dout[(g+1)%ng], dout[(g+2)%ng], dout[(g+3)%ng], g * 4096u, ng);
        CUDA_CHECK(cudaEventRecord(e1[g], sa[g]));
        CUDA_CHECK(cudaEventRecord(eb1[g], sb[g]));
      }
      float mx = 0.0f;
      for (int g = 0; g < ng; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaEventSynchronize(e1[g]));
        CUDA_CHECK(cudaEventSynchronize(eb1[g]));
        float ma = 0, mb = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ma, e0[g], e1[g]));
        CUDA_CHECK(cudaEventElapsedTime(&mb, e0[g], eb1[g]));
        mx = std::max(mx, std::max(ma, mb));
      }
      ov[r] = mx;
    }
    double ms_ov = double(median_ms(ov));
    report("NVCC_UNFUSED_BENCH", "gb60_nvlink5_overlap_gemm_allreduce", ms_ser, b60, 0.0);
    report("NVCC_FUSED_BENCH", "gb60_nvlink5_overlap_gemm_allreduce", ms_ov, b60, 0.0);
    for (int g = 0; g < ng; ++g) {
      CUDA_CHECK(cudaSetDevice(g));
      cudaFree(din[g]); cudaFree(dout[g]); cudaFree(da[g]); cudaFree(dbt[g]); cudaFree(dc[g]);
    }
  }
  for (int g = 0; g < ng; ++g) {
    CUDA_CHECK(cudaSetDevice(g));
    cudaEventDestroy(e0[g]); cudaEventDestroy(e1[g]); cudaEventDestroy(eb1[g]);
    cudaStreamDestroy(sa[g]); cudaStreamDestroy(sb[g]);
  }
}

int main() {
  int ng = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ng));
  if (ng == 1) run_single_gpu();
  else if (ng >= 3) run_multi_gpu(ng >= 4 ? 4 : 3);
  return 0;
}
