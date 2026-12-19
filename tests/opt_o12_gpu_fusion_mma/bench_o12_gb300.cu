// Live 4x NVIDIA GB300 (sm_103 / sm_103a) Verification & Benchmark Harness for Task O12_gpu:
//   1. Auto-.v4 Global Load/Store Vectorizer (`autovec_saxpy_v4`)
//   2. Native Blackwell sm_103 SFU Math (`blackwell_math_showcase`) + sm_103a NVFP4 e2m1x2 (`blackwell_nvfp4_e2m1_roundtrip`)
//   3. Cross-Kernel Producer-Consumer Megakernel Fusion (`prod_rmsnorm` + `cons_softcap_silu` vs `fused_rmsnorm_softcap_silu`)
//   4. Verified Blackwell Tensor Core Warp `mma.sync` GEMM (`2048x2048x2048` BF16 & TF32)

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CU(call)                                                                          \
  do {                                                                                          \
    CUresult _r = (call);                                                                       \
    if (_r != CUDA_SUCCESS) {                                                                   \
      const char* _s = nullptr;                                                                 \
      cuGetErrorString(_r, &_s);                                                                \
      fprintf(stderr, "CUDA Driver error %d (%s) at %s:%d\n", (int)_r, _s ? _s : "?", __FILE__, \
              __LINE__);                                                                        \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

#define CHECK_RT(call)                                                                      \
  do {                                                                                      \
    cudaError_t _r = (call);                                                                \
    if (_r != cudaSuccess) {                                                                \
      fprintf(stderr, "CUDA Runtime error %d (%s) at %s:%d\n", (int)_r,                     \
              cudaGetErrorString(_r), __FILE__, __LINE__);                                  \
      exit(1);                                                                              \
    }                                                                                       \
  } while (0)

// ---------------------------------------------------------------------------
// nvcc -O3 CUDA Reference Kernels
// ---------------------------------------------------------------------------
__global__ void nvcc_saxpy_scalar(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ out, uint32_t n, float alpha, float beta) {
  uint32_t base = (blockIdx.x * 256u + threadIdx.x) * 4u;
  if (base + 3u < n) {
    out[base + 0u] = fmaf(alpha, a[base + 0u], beta * b[base + 0u]);
    out[base + 1u] = fmaf(alpha, a[base + 1u], beta * b[base + 1u]);
    out[base + 2u] = fmaf(alpha, a[base + 2u], beta * b[base + 2u]);
    out[base + 3u] = fmaf(alpha, a[base + 3u], beta * b[base + 3u]);
  }
}

__global__ void nvcc_math_showcase(const float* __restrict__ x, float* __restrict__ out,
                                   uint32_t n, float cap, float inv_cap) {
  uint32_t base = (blockIdx.x * 256u + threadIdx.x) * 4u;
  if (base + 3u < n) {
    float4 xv = reinterpret_cast<const float4*>(x)[base >> 2];
    auto f = [&](float v) {
      float t = cap * tanhf(v * inv_cap);
      float s = sqrtf(fmaxf(v * v + 1.0f, 1.0f));
      float l = __log2f(s);
      float e = exp2f(-l);
      return t + e;
    };
    float4 ov = make_float4(f(xv.x), f(xv.y), f(xv.z), f(xv.w));
    reinterpret_cast<float4*>(out)[base >> 2] = ov;
  }
}

__global__ void nvcc_prod_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                                  float* __restrict__ tmp, uint32_t rows, uint32_t cols,
                                  float eps) {
  __shared__ float smem[8];
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t lane = tid & 31u;
  uint32_t wid = tid >> 5;
  uint32_t base4 = row * 1024u + tid * 4u;
  uint32_t wbase4 = tid * 4u;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  float4* t4 = reinterpret_cast<float4*>(tmp);
  float4 x0 = x4[base4], x1 = x4[base4 + 1], x2 = x4[base4 + 2], x3 = x4[base4 + 3];
  float4 w0 = w4[wbase4], w1 = w4[wbase4 + 1], w2 = w4[wbase4 + 2], w3 = w4[wbase4 + 3];
  float sq = x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w +
             x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w +
             x2.x * x2.x + x2.y * x2.y + x2.z * x2.z + x2.w * x2.w +
             x3.x * x3.x + x3.y * x3.y + x3.z * x3.z + x3.w * x3.w;
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, off);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  float ts = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
  float inv_rms = rsqrtf(fmaf(ts, 1.0f / 4096.0f, eps));
  t4[base4 + 0] = make_float4(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y,
                              x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w);
  t4[base4 + 1] = make_float4(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y,
                              x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w);
  t4[base4 + 2] = make_float4(x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y,
                              x2.z * inv_rms * w2.z, x2.w * inv_rms * w2.w);
  t4[base4 + 3] = make_float4(x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y,
                              x3.z * inv_rms * w3.z, x3.w * inv_rms * w3.w);
}

__global__ void nvcc_cons_softcap_silu(const float* __restrict__ tmp,
                                       const float* __restrict__ bias, float* __restrict__ out,
                                       uint32_t rows, uint32_t cols, float cap, float inv_cap) {
  uint32_t row = blockIdx.x;
  uint32_t tid = threadIdx.x;
  uint32_t base4 = row * 1024u + tid * 4u;
  uint32_t bbase4 = tid * 4u;
  const float4* t4 = reinterpret_cast<const float4*>(tmp);
  const float4* b4 = reinterpret_cast<const float4*>(bias);
  float4* o4 = reinterpret_cast<float4*>(out);
  auto act = [&](float v) {
    return cap * tanhf(v * inv_cap);
  };
  for (uint32_t s = 0; s < 4; ++s) {
    float4 tv = t4[base4 + s];
    float4 bv = b4[bbase4 + s];
    o4[base4 + s] = make_float4(act(tv.x + bv.x), act(tv.y + bv.y), act(tv.z + bv.z),
                                act(tv.w + bv.w));
  }
}

__global__ void nvcc_prod_affine_elem(const float* __restrict__ x, float* __restrict__ tmp,
                                      uint32_t n4, float scale, float bias) {
  uint32_t idx4 = blockIdx.x * 256u + threadIdx.x;
  if (idx4 < n4) {
    float4 xv = reinterpret_cast<const float4*>(x)[idx4];
    reinterpret_cast<float4*>(tmp)[idx4] =
        make_float4(fmaf(xv.x, scale, bias), fmaf(xv.y, scale, bias), fmaf(xv.z, scale, bias),
                    fmaf(xv.w, scale, bias));
  }
}

__global__ void nvcc_cons_softcap_elem(const float* __restrict__ tmp, float* __restrict__ out,
                                       uint32_t n4, float cap, float inv_cap) {
  uint32_t idx4 = blockIdx.x * 256u + threadIdx.x;
  if (idx4 < n4) {
    float4 tv = reinterpret_cast<const float4*>(tmp)[idx4];
    reinterpret_cast<float4*>(out)[idx4] =
        make_float4(cap * tanhf(tv.x * inv_cap), cap * tanhf(tv.y * inv_cap),
                    cap * tanhf(tv.z * inv_cap), cap * tanhf(tv.w * inv_cap));
  }
}

__global__ void nvcc_gemm_bf16_ref(const uint32_t* __restrict__ a_u32,
                                   const uint32_t* __restrict__ bt_u32,
                                   float* __restrict__ c, uint32_t M, uint32_t N, uint32_t K) {
  uint32_t col = blockIdx.x * 16u + threadIdx.x;
  uint32_t row = blockIdx.y * 16u + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.0f;
  const __nv_bfloat162* ar = reinterpret_cast<const __nv_bfloat162*>(a_u32 + row * (K / 2u));
  const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(bt_u32 + col * (K / 2u));
  for (uint32_t k2 = 0; k2 < K / 2u; ++k2) {
    float2 av = __bfloat1622float2(ar[k2]);
    float2 bv = __bfloat1622float2(br[k2]);
    acc = fmaf(av.x, bv.x, acc);
    acc = fmaf(av.y, bv.y, acc);
  }
  c[row * N + col] = acc;
}

__global__ void nvcc_gemm_tf32_ref(const float* __restrict__ a, const float* __restrict__ bt,
                                   float* __restrict__ c, uint32_t M, uint32_t N, uint32_t K) {
  uint32_t col = blockIdx.x * 16u + threadIdx.x;
  uint32_t row = blockIdx.y * 16u + threadIdx.y;
  if (row >= M || col >= N) return;
  auto to_tf32 = [](float x) {
    uint32_t u;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(u) : "f"(x));
    float y;
    memcpy(&y, &u, sizeof(float));
    return y;
  };
  float acc = 0.0f;
  for (uint32_t k = 0; k < K; ++k) {
    acc = fmaf(to_tf32(a[row * K + k]), to_tf32(bt[col * K + k]), acc);
  }
  c[row * N + col] = acc;
}

static std::vector<char> read_file(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "Failed to open %s\n", path);
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<char> buf((size_t)sz);
  if (fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
    fprintf(stderr, "Failed to read %s\n", path);
    exit(1);
  }
  fclose(f);
  return buf;
}

static float e2m1_ref(float x) {
  float a = fabsf(x);
  float q = (a > 5.0f)    ? 6.0f
            : (a >= 3.5f) ? 4.0f
            : (a > 2.5f)  ? 3.0f
            : (a >= 1.75f) ? 2.0f
            : (a > 1.25f)  ? 1.5f
            : (a >= 0.75f) ? 1.0f
            : (a > 0.25f)  ? 0.5f
                           : 0.0f;
  return (x < 0.0f) ? -q : q;
}

template <typename Fn>
static float time_us(Fn&& fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  CHECK_RT(cudaDeviceSynchronize());
  cudaEvent_t ev0, ev1;
  CHECK_RT(cudaEventCreate(&ev0));
  CHECK_RT(cudaEventCreate(&ev1));
  CHECK_RT(cudaEventRecord(ev0));
  for (int i = 0; i < iters; ++i) fn();
  CHECK_RT(cudaEventRecord(ev1));
  CHECK_RT(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CHECK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
  CHECK_RT(cudaEventDestroy(ev0));
  CHECK_RT(cudaEventDestroy(ev1));
  return (ms * 1000.0f) / (float)iters;
}

int main() {
  CHECK_CU(cuInit(0));
  CHECK_RT(cudaSetDevice(0));

  CUmodule mod_autovec, mod_e2m1, mod_fusion, mod_mma;
  auto b_autovec = read_file("kernels_autovec_math.cubin");
  auto b_e2m1 = read_file("kernel_e2m1_sm103a.cubin");
  auto b_fusion = read_file("kernels_fusion.cubin");
  auto b_mma = read_file("kernels_mma_gemm.cubin");
  CHECK_CU(cuModuleLoadData(&mod_autovec, b_autovec.data()));
  CHECK_CU(cuModuleLoadData(&mod_e2m1, b_e2m1.data()));
  CHECK_CU(cuModuleLoadData(&mod_fusion, b_fusion.data()));
  CHECK_CU(cuModuleLoadData(&mod_mma, b_mma.data()));

  CUfunction fn_saxpy, fn_math, fn_e2m1, fn_prod, fn_cons, fn_fused, fn_prod_e, fn_cons_e, fn_fused_e,
      fn_mma_bf16, fn_mma_tf32;
  CHECK_CU(cuModuleGetFunction(&fn_saxpy, mod_autovec, "autovec_saxpy_v4"));
  CHECK_CU(cuModuleGetFunction(&fn_math, mod_autovec, "blackwell_math_showcase"));
  CHECK_CU(cuModuleGetFunction(&fn_e2m1, mod_e2m1, "blackwell_nvfp4_e2m1_roundtrip"));
  CHECK_CU(cuModuleGetFunction(&fn_prod, mod_fusion, "prod_rmsnorm"));
  CHECK_CU(cuModuleGetFunction(&fn_cons, mod_fusion, "cons_bias_softcap"));
  CHECK_CU(cuModuleGetFunction(&fn_fused, mod_fusion, "fused_rmsnorm_softcap"));
  CHECK_CU(cuModuleGetFunction(&fn_prod_e, mod_fusion, "prod_affine_elem"));
  CHECK_CU(cuModuleGetFunction(&fn_cons_e, mod_fusion, "cons_softcap_elem"));
  CHECK_CU(cuModuleGetFunction(&fn_fused_e, mod_fusion, "fused_affine_softcap"));
  CHECK_CU(cuModuleGetFunction(&fn_mma_bf16, mod_mma, "gemm_mma_bf16_2048"));
  CHECK_CU(cuModuleGetFunction(&fn_mma_tf32, mod_mma, "gemm_mma_tf32_2048"));

  // =========================================================================
  // 1. Auto-.v4 Vectorizer Benchmark (67,108,864 f32 = 256 MiB x 3 = 768 MiB)
  // =========================================================================
  {
    const uint32_t N = 67108864u;
    const size_t bytes = (size_t)N * sizeof(float);
    std::vector<float> ha(N), hb(N), hout_g(N), hout_n(N);
    for (uint32_t i = 0; i < N; ++i) {
      ha[i] = ((float)(i % 1024) - 512.0f) * 0.005f;
      hb[i] = ((float)((i * 7u) % 1024) - 512.0f) * 0.004f;
    }
    float *da, *db, *do_g, *do_n;
    CHECK_RT(cudaMalloc(&da, bytes));
    CHECK_RT(cudaMalloc(&db, bytes));
    CHECK_RT(cudaMalloc(&do_g, bytes));
    CHECK_RT(cudaMalloc(&do_n, bytes));
    CHECK_RT(cudaMemcpy(da, ha.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(db, hb.data(), bytes, cudaMemcpyHostToDevice));
    uint64_t pa = (uint64_t)da, pb = (uint64_t)db, po = (uint64_t)do_g;
    uint32_t n_arg = N;
    float alpha = 1.75f, beta = -0.35f;
    void* params[] = {&pa, &pb, &po, &n_arg, &alpha, &beta};
    uint32_t grid = N / 1024u;

    float g_us = time_us(
        [&]() { CHECK_CU(cuLaunchKernel(fn_saxpy, grid, 1, 1, 256, 1, 1, 0, 0, params, nullptr)); },
        10, 50);
    float n_us = time_us(
        [&]() { nvcc_saxpy_scalar<<<grid, 256>>>(da, db, do_n, N, alpha, beta); }, 10, 50);

    CHECK_RT(cudaMemcpy(hout_g.data(), do_g, bytes, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaMemcpy(hout_n.data(), do_n, bytes, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; i += 17) {
      float e = fabsf(hout_g[i] - hout_n[i]);
      if (e > max_err) max_err = e;
    }
    double g_bw = (3.0 * (double)bytes) / (g_us * 1e3);
    double n_bw = (3.0 * (double)bytes) / (n_us * 1e3);
    printf("O12_BENCH test=autovec_saxpy_v4 godel_us=%.2f nvcc_us=%.2f ratio=%.4f godel_bw=%.2f nvcc_bw=%.2f max_err=%.2e\n",
           g_us, n_us, n_us / g_us, g_bw, n_bw, max_err);
    CHECK_RT(cudaFree(da));
    CHECK_RT(cudaFree(db));
    CHECK_RT(cudaFree(do_g));
    CHECK_RT(cudaFree(do_n));
  }

  // =========================================================================
  // 2a. Native Blackwell sm_103 SFU Math Showcase (16,777,216 f32)
  // =========================================================================
  {
    const uint32_t N = 16777216u;
    const size_t bytes = (size_t)N * sizeof(float);
    std::vector<float> hx(N), ho_g(N), ho_n(N);
    for (uint32_t i = 0; i < N; ++i) hx[i] = ((float)(i % 2048) - 1024.0f) * 0.01f;
    float *dx, *do_g, *do_n;
    CHECK_RT(cudaMalloc(&dx, bytes));
    CHECK_RT(cudaMalloc(&do_g, bytes));
    CHECK_RT(cudaMalloc(&do_n, bytes));
    CHECK_RT(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
    uint64_t px = (uint64_t)dx, po = (uint64_t)do_g;
    uint32_t n_arg = N;
    float cap = 10.0f, inv_cap = 0.1f;
    void* params[] = {&px, &po, &n_arg, &cap, &inv_cap};
    uint32_t grid = N / 1024u;

    float g_us = time_us(
        [&]() { CHECK_CU(cuLaunchKernel(fn_math, grid, 1, 1, 256, 1, 1, 0, 0, params, nullptr)); },
        10, 50);
    float n_us = time_us(
        [&]() { nvcc_math_showcase<<<grid, 256>>>(dx, do_n, N, cap, inv_cap); }, 10, 50);

    CHECK_RT(cudaMemcpy(ho_g.data(), do_g, bytes, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaMemcpy(ho_n.data(), do_n, bytes, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; i += 7) {
      float e = fabsf(ho_g[i] - ho_n[i]);
      if (e > max_err) max_err = e;
    }
    printf("O12_BENCH test=blackwell_math_sm103 godel_us=%.2f nvcc_us=%.2f ratio=%.4f max_err=%.2e\n",
           g_us, n_us, n_us / g_us, max_err);
    CHECK_RT(cudaFree(dx));
    CHECK_RT(cudaFree(do_g));
    CHECK_RT(cudaFree(do_n));
  }

  // =========================================================================
  // 2b. Native Blackwell sm_103a NVFP4 e2m1x2 Pack/Unpack Round-Trip (16M f32)
  // =========================================================================
  {
    const uint32_t N8 = 2097152u;
    const uint32_t N = N8 * 8u;
    std::vector<float> hx(N), hdq(N);
    for (uint32_t i = 0; i < N; ++i) {
      hx[i] = ((float)(i % 1500) - 750.0f) * 0.01f;  // [-7.5, +7.5] covering full E2M1 + saturation
    }
    float *dx, *ddq;
    uint32_t* dq;
    CHECK_RT(cudaMalloc(&dx, (size_t)N * sizeof(float)));
    CHECK_RT(cudaMalloc(&dq, (size_t)N8 * sizeof(uint32_t)));
    CHECK_RT(cudaMalloc(&ddq, (size_t)N * sizeof(float)));
    CHECK_RT(cudaMemcpy(dx, hx.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
    uint64_t px = (uint64_t)dx, pq = (uint64_t)dq, pdq = (uint64_t)ddq;
    uint32_t n8_arg = N8;
    void* params[] = {&px, &pq, &pdq, &n8_arg};
    uint32_t grid = N8 / 256u;

    float g_us = time_us(
        [&]() { CHECK_CU(cuLaunchKernel(fn_e2m1, grid, 1, 1, 256, 1, 1, 0, 0, params, nullptr)); },
        10, 50);
    CHECK_RT(cudaMemcpy(hdq.data(), ddq, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
      float e = fabsf(hdq[i] - e2m1_ref(hx[i]));
      if (e > max_err) max_err = e;
    }
    double bytes = (double)N * 4.0 + (double)N8 * 4.0 + (double)N * 4.0;
    printf("O12_BENCH test=nvfp4_e2m1_sm103a godel_us=%.2f godel_bw=%.2f max_err=%.2e\n", g_us,
           bytes / (g_us * 1e3), max_err);
    CHECK_RT(cudaFree(dx));
    CHECK_RT(cudaFree(dq));
    CHECK_RT(cudaFree(ddq));
  }

  // =========================================================================
  // 3. Cross-Kernel Producer-Consumer Megakernel Fusion (16384 x 4096 = 256 MiB)
  // =========================================================================
  {
    const uint32_t ROWS = 16384u, COLS = 4096u;
    const size_t N = (size_t)ROWS * COLS;
    const size_t bytes = N * sizeof(float);
    std::vector<float> hx(N), hw(COLS), hbias(COLS), ho_unfused(N), ho_fused(N), ho_nvcc(N);
    for (size_t i = 0; i < N; ++i) hx[i] = ((float)(i % 512) - 256.0f) * 0.015f;
    for (uint32_t c = 0; c < COLS; ++c) {
      hw[c] = 0.8f + 0.4f * (float)(c % 17) / 16.0f;
      hbias[c] = ((float)(c % 31) - 15.0f) * 0.02f;
    }
    float *dx, *dw, *dbias, *dtmp, *do_unf, *do_fus, *do_nv;
    CHECK_RT(cudaMalloc(&dx, bytes));
    CHECK_RT(cudaMalloc(&dw, COLS * sizeof(float)));
    CHECK_RT(cudaMalloc(&dbias, COLS * sizeof(float)));
    CHECK_RT(cudaMalloc(&dtmp, bytes));
    CHECK_RT(cudaMalloc(&do_unf, bytes));
    CHECK_RT(cudaMalloc(&do_fus, bytes));
    CHECK_RT(cudaMalloc(&do_nv, bytes));
    CHECK_RT(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dw, hw.data(), COLS * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_RT(cudaMemcpy(dbias, hbias.data(), COLS * sizeof(float), cudaMemcpyHostToDevice));

    uint64_t px = (uint64_t)dx, pw = (uint64_t)dw, pt = (uint64_t)dtmp, pb = (uint64_t)dbias;
    uint64_t po_u = (uint64_t)do_unf, po_f = (uint64_t)do_fus;
    uint32_t r_arg = ROWS, c_arg = COLS;
    float eps = 1e-6f, cap = 15.0f, inv_cap = 1.0f / 15.0f;
    void* prod_p[] = {&px, &pw, &pt, &r_arg, &c_arg, &eps};
    void* cons_p[] = {&pt, &pb, &po_u, &r_arg, &c_arg, &cap, &inv_cap};
    // Notice: param_tmp_ptr was completely eliminated from fused_rmsnorm_softcap_silu!
    void* fused_p[] = {&px, &pw, &r_arg, &c_arg, &eps, &pb, &po_f, &cap, &inv_cap};

    float unf_g_us = time_us(
        [&]() {
          CHECK_CU(cuLaunchKernel(fn_prod, ROWS, 1, 1, 256, 1, 1, 0, 0, prod_p, nullptr));
          CHECK_CU(cuLaunchKernel(fn_cons, ROWS, 1, 1, 256, 1, 1, 0, 0, cons_p, nullptr));
        },
        10, 50);
    float unf_n_us = time_us(
        [&]() {
          nvcc_prod_rmsnorm<<<ROWS, 256>>>(dx, dw, dtmp, ROWS, COLS, eps);
          nvcc_cons_softcap_silu<<<ROWS, 256>>>(dtmp, dbias, do_nv, ROWS, COLS, cap, inv_cap);
        },
        10, 50);
    float fus_g_us = time_us(
        [&]() {
          CHECK_CU(cuLaunchKernel(fn_fused, ROWS, 1, 1, 256, 1, 1, 0, 0, fused_p, nullptr));
        },
        10, 50);

    CHECK_RT(cudaMemcpy(ho_unfused.data(), do_unf, bytes, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaMemcpy(ho_fused.data(), do_fus, bytes, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaMemcpy(ho_nvcc.data(), do_nv, bytes, cudaMemcpyDeviceToHost));
    float max_err_vs_unf = 0.0f, max_err_vs_nv = 0.0f;
    for (size_t i = 0; i < N; i += 13) {
      float e1 = fabsf(ho_fused[i] - ho_unfused[i]);
      float e2 = fabsf(ho_fused[i] - ho_nvcc[i]);
      if (e1 > max_err_vs_unf) max_err_vs_unf = e1;
      if (e2 > max_err_vs_nv) max_err_vs_nv = e2;
    }
    printf(
        "O12_BENCH test=megakernel_fusion fused_us=%.2f unfused_godel_us=%.2f unfused_nvcc_us=%.2f "
        "speedup_vs_nvcc=%.4f speedup_vs_unfused=%.4f err_vs_unf=%.2e err_vs_nvcc=%.2e\n",
        fus_g_us, unf_g_us, unf_n_us, unf_n_us / fus_g_us, unf_g_us / fus_g_us, max_err_vs_unf,
        max_err_vs_nv);

    // 3b. Elementwise Producer-Consumer Megakernel Fusion (67,108,864 f32 = 256 MiB)
    uint32_t n4_arg = (uint32_t)(N / 4u);
    uint32_t egrid = n4_arg / 256u;
    float sc_arg = 1.25f, bs_arg = -0.15f;
    void* pe_p[] = {&px, &pt, &n4_arg, &sc_arg, &bs_arg};
    void* ce_p[] = {&pt, &po_u, &n4_arg, &cap, &inv_cap};
    void* fe_p[] = {&px, &n4_arg, &sc_arg, &bs_arg, &po_f, &cap, &inv_cap};

    float e_unf_g = time_us(
        [&]() {
          CHECK_CU(cuLaunchKernel(fn_prod_e, egrid, 1, 1, 256, 1, 1, 0, 0, pe_p, nullptr));
          CHECK_CU(cuLaunchKernel(fn_cons_e, egrid, 1, 1, 256, 1, 1, 0, 0, ce_p, nullptr));
        },
        10, 50);
    float e_unf_n = time_us(
        [&]() {
          nvcc_prod_affine_elem<<<egrid, 256>>>(dx, dtmp, n4_arg, sc_arg, bs_arg);
          nvcc_cons_softcap_elem<<<egrid, 256>>>(dtmp, do_nv, n4_arg, cap, inv_cap);
        },
        10, 50);
    float e_fus_g = time_us(
        [&]() {
          CHECK_CU(cuLaunchKernel(fn_fused_e, egrid, 1, 1, 256, 1, 1, 0, 0, fe_p, nullptr));
        },
        10, 50);
    CHECK_RT(cudaMemcpy(ho_unfused.data(), do_unf, bytes, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaMemcpy(ho_fused.data(), do_fus, bytes, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaMemcpy(ho_nvcc.data(), do_nv, bytes, cudaMemcpyDeviceToHost));
    float ee1 = 0.0f, ee2 = 0.0f;
    for (size_t i = 0; i < N; i += 13) {
      float d1 = fabsf(ho_fused[i] - ho_unfused[i]);
      float d2 = fabsf(ho_fused[i] - ho_nvcc[i]);
      if (d1 > ee1) ee1 = d1;
      if (d2 > ee2) ee2 = d2;
    }
    printf(
        "O12_BENCH test=elem_megakernel_fusion fused_us=%.2f unfused_godel_us=%.2f "
        "unfused_nvcc_us=%.2f speedup_vs_nvcc=%.4f speedup_vs_unfused=%.4f err_vs_unf=%.2e "
        "err_vs_nvcc=%.2e\n",
        e_fus_g, e_unf_g, e_unf_n, e_unf_n / e_fus_g, e_unf_g / e_fus_g, ee1, ee2);
    CHECK_RT(cudaFree(dx));
    CHECK_RT(cudaFree(dw));
    CHECK_RT(cudaFree(dbias));
    CHECK_RT(cudaFree(dtmp));
    CHECK_RT(cudaFree(do_unf));
    CHECK_RT(cudaFree(do_fus));
    CHECK_RT(cudaFree(do_nv));
  }

  // =========================================================================
  // 4. Live Verified Blackwell Tensor Core Warp mma.sync GEMM (2048 x 2048 x 2048)
  // =========================================================================
  {
    const uint32_t M = 2048u, N = 2048u, K = 2048u;
    const double flops = 2.0 * (double)M * (double)N * (double)K;

    // 4a. BF16 m16n8k16 GEMM
    {
      std::vector<uint32_t> ha((size_t)M * (K / 2)), hbt((size_t)N * (K / 2));
      for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t k2 = 0; k2 < K / 2; ++k2) {
          float v0 = ((float)(((r * 13u + k2 * 7u) % 64u)) - 32.0f) * 0.03125f;
          float v1 = ((float)(((r * 17u + k2 * 11u) % 64u)) - 32.0f) * 0.03125f;
          __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
          uint32_t w;
          memcpy(&w, &p, sizeof(uint32_t));
          ha[(size_t)r * (K / 2) + k2] = w;
        }
      }
      for (uint32_t c = 0; c < N; ++c) {
        for (uint32_t k2 = 0; k2 < K / 2; ++k2) {
          float v0 = ((float)(((c * 19u + k2 * 5u) % 64u)) - 32.0f) * 0.03125f;
          float v1 = ((float)(((c * 23u + k2 * 3u) % 64u)) - 32.0f) * 0.03125f;
          __nv_bfloat162 p = __floats2bfloat162_rn(v0, v1);
          uint32_t w;
          memcpy(&w, &p, sizeof(uint32_t));
          hbt[(size_t)c * (K / 2) + k2] = w;
        }
      }
      uint32_t *da, *dbt;
      float *dc_g, *dc_ref;
      CHECK_RT(cudaMalloc(&da, ha.size() * sizeof(uint32_t)));
      CHECK_RT(cudaMalloc(&dbt, hbt.size() * sizeof(uint32_t)));
      CHECK_RT(cudaMalloc(&dc_g, (size_t)M * N * sizeof(float)));
      CHECK_RT(cudaMalloc(&dc_ref, (size_t)M * N * sizeof(float)));
      CHECK_RT(cudaMemcpy(da, ha.data(), ha.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CHECK_RT(cudaMemcpy(dbt, hbt.data(), hbt.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      uint64_t pa = (uint64_t)da, pbt = (uint64_t)dbt, pc = (uint64_t)dc_g;
      uint32_t ma = M, na = N, ka = K;
      void* params[] = {&pa, &pbt, &pc, &ma, &na, &ka};

      float g_us = time_us(
          [&]() {
            CHECK_CU(cuLaunchKernel(fn_mma_bf16, 32, 32, 1, 128, 1, 1, 0, 0, params, nullptr));
          },
          10, 50);
      nvcc_gemm_bf16_ref<<<dim3(N / 16, M / 16), dim3(16, 16)>>>(da, dbt, dc_ref, M, N, K);
      CHECK_RT(cudaDeviceSynchronize());

      std::vector<float> hc_g((size_t)M * N), hc_r((size_t)M * N);
      CHECK_RT(cudaMemcpy(hc_g.data(), dc_g, hc_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_RT(cudaMemcpy(hc_r.data(), dc_ref, hc_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
      float max_err = 0.0f;
      for (size_t i = 0; i < hc_g.size(); ++i) {
        float e = fabsf(hc_g[i] - hc_r[i]);
        if (e > max_err) max_err = e;
      }
      double tflops = flops / (g_us * 1e6);
      printf("O12_BENCH test=mma_bf16_2048 godel_us=%.2f tflops=%.2f max_err=%.2e\n", g_us, tflops,
             max_err);
      CHECK_RT(cudaFree(da));
      CHECK_RT(cudaFree(dbt));
      CHECK_RT(cudaFree(dc_g));
      CHECK_RT(cudaFree(dc_ref));
    }

    // 4b. TF32 m16n8k8 GEMM
    {
      std::vector<float> ha((size_t)M * K), hbt((size_t)N * K);
      for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t k = 0; k < K; ++k) {
          ha[(size_t)r * K + k] = ((float)(((r * 13u + k * 7u) % 64u)) - 32.0f) * 0.03125f;
        }
      }
      for (uint32_t c = 0; c < N; ++c) {
        for (uint32_t k = 0; k < K; ++k) {
          hbt[(size_t)c * K + k] = ((float)(((c * 19u + k * 5u) % 64u)) - 32.0f) * 0.03125f;
        }
      }
      float *da, *dbt, *dc_g, *dc_ref;
      CHECK_RT(cudaMalloc(&da, ha.size() * sizeof(float)));
      CHECK_RT(cudaMalloc(&dbt, hbt.size() * sizeof(float)));
      CHECK_RT(cudaMalloc(&dc_g, (size_t)M * N * sizeof(float)));
      CHECK_RT(cudaMalloc(&dc_ref, (size_t)M * N * sizeof(float)));
      CHECK_RT(cudaMemcpy(da, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice));
      CHECK_RT(cudaMemcpy(dbt, hbt.data(), hbt.size() * sizeof(float), cudaMemcpyHostToDevice));
      uint64_t pa = (uint64_t)da, pbt = (uint64_t)dbt, pc = (uint64_t)dc_g;
      uint32_t ma = M, na = N, ka = K;
      void* params[] = {&pa, &pbt, &pc, &ma, &na, &ka};

      float g_us = time_us(
          [&]() {
            CHECK_CU(cuLaunchKernel(fn_mma_tf32, 32, 32, 1, 128, 1, 1, 0, 0, params, nullptr));
          },
          10, 50);
      nvcc_gemm_tf32_ref<<<dim3(N / 16, M / 16), dim3(16, 16)>>>(da, dbt, dc_ref, M, N, K);
      CHECK_RT(cudaDeviceSynchronize());

      std::vector<float> hc_g((size_t)M * N), hc_r((size_t)M * N);
      CHECK_RT(cudaMemcpy(hc_g.data(), dc_g, hc_g.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_RT(cudaMemcpy(hc_r.data(), dc_ref, hc_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
      float max_err = 0.0f;
      for (size_t i = 0; i < hc_g.size(); ++i) {
        float e = fabsf(hc_g[i] - hc_r[i]);
        if (e > max_err) max_err = e;
      }
      double tflops = flops / (g_us * 1e6);
      printf("O12_BENCH test=mma_tf32_2048 godel_us=%.2f tflops=%.2f max_err=%.2e\n", g_us, tflops,
             max_err);
      CHECK_RT(cudaFree(da));
      CHECK_RT(cudaFree(dbt));
      CHECK_RT(cudaFree(dc_g));
      CHECK_RT(cudaFree(dc_ref));
    }
  }

  CHECK_CU(cuModuleUnload(mod_autovec));
  CHECK_CU(cuModuleUnload(mod_e2m1));
  CHECK_CU(cuModuleUnload(mod_fusion));
  CHECK_CU(cuModuleUnload(mod_mma));
  return 0;
}
