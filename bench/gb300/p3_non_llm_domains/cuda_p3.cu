#include <cub/cub.cuh>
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

static uint64_t checksum_u32(const uint32_t *buf, size_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) {
    h = (h ^ (uint64_t)buf[i]) * 1099511628211ULL;
  }
  return h;
}

static void build_csr(uint32_t *row_ptr, uint32_t *col_idx, size_t rows,
                      uint32_t col_mask) {
  size_t half = rows / 2;
  uint32_t acc = 0;
  row_ptr[0] = 0;
  for (size_t k = 0; k < half; ++k) {
    uint32_t ku = (uint32_t)k;
    uint32_t d0 = 8u + (((ku * 2654435761u) >> 16) % 17u);
    uint32_t d1 = 32u - d0;
    acc += d0;
    row_ptr[k * 2 + 1] = acc;
    acc += d1;
    row_ptr[k * 2 + 2] = acc;
  }
  for (uint32_t e = 0; e < acc; ++e) {
    col_idx[e] = ((e * 1103515245u + 12345u) >> 4) & col_mask;
  }
}

template <typename F>
static double time_kernel_scrub(F launch, void *d_l2, cudaStream_t stream,
                                cudaEvent_t ev0, cudaEvent_t ev1) {
  float samples[50];
  for (int w = 0; w < 10; ++w) {
    CUDA_CHECK(cudaMemsetAsync(d_l2, w & 255, 256ULL << 20, stream));
    launch();
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  for (int r = 0; r < 50; ++r) {
    CUDA_CHECK(cudaMemsetAsync(d_l2, (r + 100) & 255, 256ULL << 20, stream));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    launch();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaEventElapsedTime(&samples[r], ev0, ev1));
  }
  return (double)median_f32(samples, 50);
}

static void report(const char *tag, const char *name, double med_ms,
                   double bytes, double max_err, uint64_t cksum) {
  double bw = (med_ms > 0.0) ? (bytes * 1e-6 / med_ms) : 0.0;
  printf("%s kernel=%s us=%.2f bw_gbs=%.2f max_err=%.6f cksum=%llu\n", tag,
         name, med_ms * 1000.0, bw, max_err, (unsigned long long)cksum);
  fflush(stdout);
}

// =========================================================================
// GB31: CSR SpMV Warp-per-Row
// =========================================================================
__global__ void gb31_csr_spmv_warp_cu(const uint32_t *__restrict__ row_ptr,
                                      const uint32_t *__restrict__ col_idx,
                                      const float *__restrict__ vals,
                                      const float *__restrict__ x,
                                      float *__restrict__ y, uint32_t rows) {
  uint32_t sub_id = threadIdx.x >> 3;
  uint32_t lane = threadIdx.x & 7u;
  uint32_t row = blockIdx.x * 32u + sub_id;
  if (row < rows) {
    uint32_t rs = __ldg(&row_ptr[row]);
    uint32_t re = __ldg(&row_ptr[row + 1]);
    float acc = 0.0f;
    for (uint32_t p = rs + lane; p < re; p += 8u) {
      uint32_t c = __ldg(&col_idx[p]);
      acc = fmaf(__ldg(&vals[p]), __ldg(&x[c]), acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane == 0) y[row] = acc;
  }
}

// =========================================================================
// GB32: Graph BFS Frontier Pull Step (Peak CUDA w/ __ballot_sync)
// =========================================================================
__global__ void gb32_bfs_frontier_pull_push_cu(
    const uint32_t *__restrict__ row_ptr, const uint32_t *__restrict__ col_idx,
    const uint32_t *__restrict__ frontier_bits,
    const uint32_t *__restrict__ dist_in, uint32_t *__restrict__ dist_out,
    uint32_t *__restrict__ next_frontier, uint32_t num_verts,
    uint32_t next_level) {
  uint32_t lane = threadIdx.x & 31u;
  uint32_t v = blockIdx.x * 256u + threadIdx.x;
  uint32_t d = __ldg(&dist_in[v]);
  uint32_t found = 0u;
  uint32_t new_d = d;
  if (d == 0xffffffffu) {
    uint32_t rs = __ldg(&row_ptr[v]);
    uint32_t re = __ldg(&row_ptr[v + 1]);
    for (uint32_t e = rs; e < re; ++e) {
      uint32_t u = __ldg(&col_idx[e]);
      if ((__ldg(&frontier_bits[u >> 5]) >> (u & 31u)) & 1u) {
        found = 1u;
        new_d = next_level;
        break;
      }
    }
  }
  dist_out[v] = new_d;
  uint32_t mask = __ballot_sync(0xffffffffu, found != 0u);
  if (lane == 0) next_frontier[v >> 5] = mask;
}

// =========================================================================
// GB33: CSR PageRank Damped Pull Step
// =========================================================================
__global__ void gb33_csr_pagerank_step_cu(
    const uint32_t *__restrict__ row_ptr, const uint32_t *__restrict__ col_idx,
    const float *__restrict__ pr_over_deg, float *__restrict__ pr_out,
    uint32_t num_verts, float damping, float base_val) {
  uint32_t sub_id = threadIdx.x >> 3;
  uint32_t lane = threadIdx.x & 7u;
  uint32_t v = blockIdx.x * 32u + sub_id;
  if (v < num_verts) {
    uint32_t rs = __ldg(&row_ptr[v]);
    uint32_t re = __ldg(&row_ptr[v + 1]);
    float acc = 0.0f;
    for (uint32_t p = rs + lane; p < re; p += 8u) {
      acc += __ldg(&pr_over_deg[__ldg(&col_idx[p])]);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane == 0) pr_out[v] = fmaf(damping, acc, base_val);
  }
}

// =========================================================================
// GB34: 4-Bit Radix Sort Tile Histogram + Local Rank Scatter Pass (Peak CUDA)
// =========================================================================
__global__ void gb34_radix_sort_4bit_pass_cu(
    const uint4 *__restrict__ keys_in, uint4 *__restrict__ keys_out,
    uint32_t *__restrict__ tile_hist, uint32_t shift) {
  __shared__ uint32_t smem_keys[1024];
  __shared__ uint32_t warp_hist[128];
  __shared__ uint32_t bin_totals[16];
  __shared__ uint32_t bin_offsets[16];
  uint32_t tid = threadIdx.x;
  uint32_t wid = tid >> 5;
  uint32_t lane = tid & 31u;
  uint32_t gid4 = blockIdx.x * 256u + tid;
  uint4 kv = __ldg(&keys_in[gid4]);
  uint32_t d[4] = {(kv.x >> shift) & 15u, (kv.y >> shift) & 15u,
                   (kv.z >> shift) & 15u, (kv.w >> shift) & 15u};
  uint32_t rk[4] = {0, 0, 0, 0};
  uint32_t lane_mask_lt = (1u << lane) - 1u;
#pragma unroll
  for (uint32_t b = 0; b < 16u; ++b) {
    uint32_t m0 = __ballot_sync(0xffffffffu, d[0] == b);
    uint32_t m1 = __ballot_sync(0xffffffffu, d[1] == b);
    uint32_t m2 = __ballot_sync(0xffffffffu, d[2] == b);
    uint32_t m3 = __ballot_sync(0xffffffffu, d[3] == b);
    uint32_t before = __popc(m0 & lane_mask_lt) + __popc(m1 & lane_mask_lt) +
                      __popc(m2 & lane_mask_lt) + __popc(m3 & lane_mask_lt);
    uint32_t c0 = (d[0] == b);
    uint32_t c1 = (d[1] == b);
    uint32_t c2 = (d[2] == b);
    if (d[0] == b) rk[0] = before;
    if (d[1] == b) rk[1] = before + c0;
    if (d[2] == b) rk[2] = before + c0 + c1;
    if (d[3] == b) rk[3] = before + c0 + c1 + c2;
    if (lane == 0) {
      warp_hist[wid * 16u + b] =
          __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
    }
  }
  __syncthreads();
  if (tid < 16u) {
    uint32_t acc = 0;
#pragma unroll
    for (uint32_t w = 0; w < 8u; ++w) {
      uint32_t c = warp_hist[w * 16u + tid];
      warp_hist[w * 16u + tid] = acc;
      acc += c;
    }
    bin_totals[tid] = acc;
    tile_hist[blockIdx.x * 16u + tid] = acc;
  }
  __syncthreads();
  if (tid < 32u) {
    uint32_t bt = (lane < 16u) ? bin_totals[lane] : 0u;
    uint32_t bs = bt;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, bs, off);
      if (lane >= (uint32_t)off) bs += n;
    }
    if (lane < 16u) bin_offsets[lane] = bs - bt;
  }
  __syncthreads();
  smem_keys[bin_offsets[d[0]] + warp_hist[wid * 16u + d[0]] + rk[0]] = kv.x;
  smem_keys[bin_offsets[d[1]] + warp_hist[wid * 16u + d[1]] + rk[1]] = kv.y;
  smem_keys[bin_offsets[d[2]] + warp_hist[wid * 16u + d[2]] + rk[2]] = kv.z;
  smem_keys[bin_offsets[d[3]] + warp_hist[wid * 16u + d[3]] + rk[3]] = kv.w;
  __syncthreads();
  keys_out[gid4] = reinterpret_cast<const uint4 *>(smem_keys)[tid];
}

// =========================================================================
// GB35: Shared-Memory Swizzled Bitonic Sort (32768 x 1024)
// =========================================================================
__global__ void gb35_bitonic_sort_1024_batched_cu(
    const uint32_t *__restrict__ keys_in, uint32_t *__restrict__ keys_out) {
  __shared__ uint32_t smem[1056];
  uint32_t tid = threadIdx.x;
  uint32_t base = blockIdx.x * 1024u;
  uint32_t i0 = tid, i1 = tid + 512u;
  smem[i0 + (i0 >> 5)] = __ldg(&keys_in[base + i0]);
  smem[i1 + (i1 >> 5)] = __ldg(&keys_in[base + i1]);
  __syncthreads();
  for (uint32_t stage = 1u; stage <= 10u; ++stage) {
    uint32_t k = 1u << stage;
    for (uint32_t sub = stage; sub > 0u; --sub) {
      uint32_t j = 1u << (sub - 1u);
      uint32_t mask = j - 1u;
      uint32_t lo = ((tid & ~mask) << 1) | (tid & mask);
      uint32_t hi = lo + j;
      bool dir = ((lo & k) == 0u);
      uint32_t slo = lo + (lo >> 5);
      uint32_t shi = hi + (hi >> 5);
      uint32_t a = smem[slo];
      uint32_t b = smem[shi];
      if (dir ? (a > b) : (a < b)) {
        smem[slo] = b;
        smem[shi] = a;
      }
      if (j >= 32u)
        __syncthreads();
      else
        __syncwarp();
    }
    if ((k >> 1) >= 32u || stage == 5u) __syncthreads();
  }
  __syncthreads();
  keys_out[base + i0] = smem[i0 + (i0 >> 5)];
  keys_out[base + i1] = smem[i1 + (i1 >> 5)];
}

// =========================================================================
// GB36: Predicate Filter + Warp/Block Prefix-Offset Stream Compaction
// =========================================================================
__global__ void gb36_stream_compact_filter_cu(
    const uint4 *__restrict__ in_keys, uint32_t *__restrict__ out_keys,
    uint32_t *__restrict__ block_counts, uint32_t lo_thresh,
    uint32_t hi_thresh) {
  __shared__ uint32_t warp_tot[8];
  __shared__ uint32_t warp_off[8];
  __shared__ uint32_t total_s;
  __shared__ uint32_t tile[1024];
  uint32_t tid = threadIdx.x;
  uint32_t wid = tid >> 5;
  uint32_t lane = tid & 31u;
  uint4 kv = __ldg(&in_keys[blockIdx.x * 256u + tid]);
  uint32_t p0 = (kv.x >= lo_thresh && kv.x <= hi_thresh && (kv.x & 1u) == 0u);
  uint32_t p1 = (kv.y >= lo_thresh && kv.y <= hi_thresh && (kv.y & 1u) == 0u);
  uint32_t p2 = (kv.z >= lo_thresh && kv.z <= hi_thresh && (kv.z & 1u) == 0u);
  uint32_t p3 = (kv.w >= lo_thresh && kv.w <= hi_thresh && (kv.w & 1u) == 0u);
  uint32_t cnt = p0 + p1 + p2 + p3;
  uint32_t w_incl = cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t n = __shfl_up_sync(0xffffffffu, w_incl, off);
    if (lane >= (uint32_t)off) w_incl += n;
  }
  uint32_t w_excl = w_incl - cnt;
  if (lane == 31u) warp_tot[wid] = w_incl;
  __syncthreads();
  if (tid < 32u) {
    uint32_t wt = (lane < 8u) ? warp_tot[lane] : 0u;
    uint32_t b_incl = wt;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, b_incl, off);
      if (lane >= (uint32_t)off) b_incl += n;
    }
    if (lane < 8u) warp_off[lane] = b_incl - wt;
    if (lane == 7u) {
      total_s = b_incl;
      block_counts[blockIdx.x] = b_incl;
    }
  }
  __syncthreads();
  uint32_t pos = warp_off[wid] + w_excl;
  if (p0) tile[pos++] = kv.x;
  if (p1) tile[pos++] = kv.y;
  if (p2) tile[pos++] = kv.z;
  if (p3) tile[pos++] = kv.w;
  __syncthreads();
  uint32_t tot = total_s;
  uint32_t out_base = blockIdx.x * 1024u;
#pragma unroll
  for (uint32_t s = 0; s < 4u; ++s) {
    uint32_t idx = tid + s * 256u;
    if (idx < tot) out_keys[out_base + idx] = tile[idx];
  }
}

struct CompactPred {
  uint32_t lo, hi;
  __device__ __forceinline__ bool operator()(const uint32_t &x) const {
    return x >= lo && x <= hi && (x & 1u) == 0u;
  }
};

// =========================================================================
// GB37: Hash-Join Linear Probe
// =========================================================================
__device__ __forceinline__ uint32_t
probe_one_cu(const uint32_t *__restrict__ ht_keys,
             const uint32_t *__restrict__ ht_vals, uint32_t key) {
  uint32_t h = (key ^ (key >> 16)) * 0x85ebca6bu;
  h = (h ^ (h >> 13)) * 0xc2b2ae35u;
  h = h ^ (h >> 16);
  uint32_t slot = h & 1048575u;
  for (uint32_t step = 0; step < 32u; ++step) {
    uint32_t k = __ldg(&ht_keys[slot]);
    if (k == key) return __ldg(&ht_vals[slot]);
    if (k == 0u) return 0u;
    slot = (slot + 1u) & 1048575u;
  }
  return 0u;
}

__global__ void gb37_hash_join_linear_probe_cu(
    const uint4 *__restrict__ probe_keys, const uint32_t *__restrict__ ht_keys,
    const uint32_t *__restrict__ ht_vals, uint4 *__restrict__ out_vals) {
  uint32_t gid4 = blockIdx.x * 256u + threadIdx.x;
  uint4 pk = __ldg(&probe_keys[gid4]);
  uint4 ov;
  ov.x = probe_one_cu(ht_keys, ht_vals, pk.x);
  ov.y = probe_one_cu(ht_keys, ht_vals, pk.y);
  ov.z = probe_one_cu(ht_keys, ht_vals, pk.z);
  ov.w = probe_one_cu(ht_keys, ht_vals, pk.w);
  out_vals[gid4] = ov;
}

// =========================================================================
// GB38: ClickBench Multi-Column Predicate Filter + Shared-Atomic Group-By
// (Gives CUDA native shared atomicAdd + 256 threads/CTA!)
// =========================================================================
__global__ void gb38_clickbench_filter_groupby_cu(
    const uint4 *__restrict__ col_grp, const uint4 *__restrict__ col_attr,
    const float4 *__restrict__ col_val, uint32_t *__restrict__ partial_cnt,
    float *__restrict__ partial_sum) {
  __shared__ uint32_t s_cnt[256];
  __shared__ float s_sum[256];
  uint32_t tid = threadIdx.x;
  s_cnt[tid] = 0u;
  s_sum[tid] = 0.0f;
  __syncthreads();
  // 2048 blocks x 256 threads x 16 Vec4 = 33,554,432 rows
  uint32_t blk_base4 = blockIdx.x * 4096u;
  for (uint32_t it = 0; it < 16u; ++it) {
    uint32_t idx4 = blk_base4 + it * 256u + tid;
    uint4 gv = __ldg(&col_grp[idx4]);
    uint4 av = __ldg(&col_attr[idx4]);
    float4 vv = __ldg(&col_val[idx4]);
    uint32_t gs[4] = {gv.x & 255u, gv.y & 255u, gv.z & 255u, gv.w & 255u};
    uint32_t as[4] = {av.x, av.y, av.z, av.w};
    float vs[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint32_t alo = as[k] & 255u;
      uint32_t ahi = (as[k] >> 8) & 255u;
      if (alo >= 32u && alo < 192u && ahi != 7u && vs[k] > 0.25f) {
        atomicAdd(&s_cnt[gs[k]], 1u);
        atomicAdd(&s_sum[gs[k]], vs[k]);
      }
    }
  }
  __syncthreads();
  partial_cnt[blockIdx.x * 256u + tid] = s_cnt[tid];
  partial_sum[blockIdx.x * 256u + tid] = s_sum[tid];
}

// =========================================================================
// GB39: ChaCha20 CTR 1 GiB
// =========================================================================
__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) {
  return (x << n) | (x >> (32 - n));
}
#define QR(a, b, c, d)                                                         \
  a += b;                                                                      \
  d = rotl32(d ^ a, 16);                                                       \
  c += d;                                                                      \
  b = rotl32(b ^ c, 12);                                                       \
  a += b;                                                                      \
  d = rotl32(d ^ a, 8);                                                        \
  c += d;                                                                      \
  b = rotl32(b ^ c, 7);

__global__ void gb39_chacha20_ctr_1gib_cu(const uint4 *__restrict__ plain,
                                          uint4 *__restrict__ cipher,
                                          const uint32_t *__restrict__ kn,
                                          uint32_t base_ctr) {
  uint32_t blk = blockIdx.x * 256u + threadIdx.x;
  uint32_t c0 = 0x61707865u, c1 = 0x3320646eu, c2 = 0x79622d32u,
           c3 = 0x6b206574u;
  uint32_t k0 = __ldg(&kn[0]), k1 = __ldg(&kn[1]), k2 = __ldg(&kn[2]),
           k3 = __ldg(&kn[3]);
  uint32_t k4 = __ldg(&kn[4]), k5 = __ldg(&kn[5]), k6 = __ldg(&kn[6]),
           k7 = __ldg(&kn[7]);
  uint32_t ctr = base_ctr + blk;
  uint32_t n0 = __ldg(&kn[8]), n1 = __ldg(&kn[9]), n2 = __ldg(&kn[10]);
  uint32_t x0 = c0, x1 = c1, x2 = c2, x3 = c3, x4 = k0, x5 = k1, x6 = k2,
           x7 = k3;
  uint32_t x8 = k4, x9 = k5, x10 = k6, x11 = k7, x12 = ctr, x13 = n0, x14 = n1,
           x15 = n2;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    QR(x0, x4, x8, x12);
    QR(x1, x5, x9, x13);
    QR(x2, x6, x10, x14);
    QR(x3, x7, x11, x15);
    QR(x0, x5, x10, x15);
    QR(x1, x6, x11, x12);
    QR(x2, x7, x8, x13);
    QR(x3, x4, x9, x14);
  }
  uint32_t b4 = blk * 4u;
  uint4 p0 = __ldg(&plain[b4]);
  uint4 p1 = __ldg(&plain[b4 + 1]);
  uint4 p2 = __ldg(&plain[b4 + 2]);
  uint4 p3 = __ldg(&plain[b4 + 3]);
  cipher[b4] = make_uint4(p0.x ^ (x0 + c0), p0.y ^ (x1 + c1), p0.z ^ (x2 + c2),
                          p0.w ^ (x3 + c3));
  cipher[b4 + 1] = make_uint4(p1.x ^ (x4 + k0), p1.y ^ (x5 + k1),
                              p1.z ^ (x6 + k2), p1.w ^ (x7 + k3));
  cipher[b4 + 2] = make_uint4(p2.x ^ (x8 + k4), p2.y ^ (x9 + k5),
                              p2.z ^ (x10 + k6), p2.w ^ (x11 + k7));
  cipher[b4 + 3] = make_uint4(p3.x ^ (x12 + ctr), p3.y ^ (x13 + n0),
                              p3.z ^ (x14 + n1), p3.w ^ (x15 + n2));
}

// =========================================================================
// GB40: BLAKE3 1024-Byte Chunk Tree Compression (1 GiB)
// =========================================================================
__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) {
  return (x >> n) | (x << (32 - n));
}
#define B3G(a, b, c, d, mx, my)                                                \
  a = a + b + mx;                                                              \
  d = rotr32(d ^ a, 16);                                                       \
  c = c + d;                                                                   \
  b = rotr32(b ^ c, 12);                                                       \
  a = a + b + my;                                                              \
  d = rotr32(d ^ a, 8);                                                        \
  c = c + d;                                                                   \
  b = rotr32(b ^ c, 7);

__global__ void gb40_blake3_chunk_compress_cu(
    const uint4 *__restrict__ chunks_in, uint4 *__restrict__ cvs_out) {
  uint32_t chunk = blockIdx.x * 256u + threadIdx.x;
  const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint32_t cv0 = iv[0], cv1 = iv[1], cv2 = iv[2], cv3 = iv[3];
  uint32_t cv4 = iv[4], cv5 = iv[5], cv6 = iv[6], cv7 = iv[7];
  uint32_t cv4_base = chunk * 64u;
  for (uint32_t b = 0; b < 16u; ++b) {
    uint4 w0 = __ldg(&chunks_in[cv4_base + b * 4u]);
    uint4 w1 = __ldg(&chunks_in[cv4_base + b * 4u + 1u]);
    uint4 w2 = __ldg(&chunks_in[cv4_base + b * 4u + 2u]);
    uint4 w3 = __ldg(&chunks_in[cv4_base + b * 4u + 3u]);
    uint32_t m0 = w0.x, m1 = w0.y, m2 = w0.z, m3 = w0.w;
    uint32_t m4 = w1.x, m5 = w1.y, m6 = w1.z, m7 = w1.w;
    uint32_t m8 = w2.x, m9 = w2.y, m10 = w2.z, m11 = w2.w;
    uint32_t m12 = w3.x, m13 = w3.y, m14 = w3.z, m15 = w3.w;
    uint32_t flags = (b == 0u) ? 1u : ((b == 15u) ? 2u : 0u);
    uint32_t s0 = cv0, s1 = cv1, s2 = cv2, s3 = cv3;
    uint32_t s4 = cv4, s5 = cv5, s6 = cv6, s7 = cv7;
    uint32_t s8 = iv[0], s9 = iv[1], s10 = iv[2], s11 = iv[3];
    uint32_t s12 = chunk, s13 = 0u, s14 = 64u, s15 = flags;
#pragma unroll
    for (int r = 0; r < 7; ++r) {
      B3G(s0, s4, s8, s12, m0, m1);
      B3G(s1, s5, s9, s13, m2, m3);
      B3G(s2, s6, s10, s14, m4, m5);
      B3G(s3, s7, s11, s15, m6, m7);
      B3G(s0, s5, s10, s15, m8, m9);
      B3G(s1, s6, s11, s12, m10, m11);
      B3G(s2, s7, s8, s13, m12, m13);
      B3G(s3, s4, s9, s14, m14, m15);
      uint32_t c0 = m0;
      m0 = m2;
      m2 = m3;
      m3 = m10;
      m10 = m12;
      m12 = m9;
      m9 = m11;
      m11 = m5;
      m5 = c0;
      uint32_t c1 = m1;
      m1 = m6;
      m6 = m4;
      m4 = m7;
      m7 = m13;
      m13 = m14;
      m14 = m15;
      m15 = m8;
      m8 = c1;
    }
    cv0 = s0 ^ s8;
    cv1 = s1 ^ s9;
    cv2 = s2 ^ s10;
    cv3 = s3 ^ s11;
    cv4 = s4 ^ s12;
    cv5 = s5 ^ s13;
    cv6 = s6 ^ s14;
    cv7 = s7 ^ s15;
  }
  cvs_out[chunk * 2u] = make_uint4(cv0, cv1, cv2, cv3);
  cvs_out[chunk * 2u + 1u] = make_uint4(cv4, cv5, cv6, cv7);
}

// =========================================================================
// GB41: FOR Delta + 8-Bit Bitpack Decompressor
// =========================================================================
__global__ void gb41_delta_bitpack8_decompress_cu(
    const uint32_t *__restrict__ packed_deltas,
    const uint32_t *__restrict__ frame_bases, uint4 *__restrict__ out_vals) {
  uint32_t wid = threadIdx.x >> 5;
  uint32_t lane = threadIdx.x & 31u;
  uint32_t f0 = ((blockIdx.y * 2048u + blockIdx.x) * 8u + wid) * 2u;
  uint32_t f1 = f0 + 1u;
  uint32_t w0 = f0 * 32u + lane;
  uint32_t w1 = w0 + 32u;
  uint32_t pk0 = __ldg(&packed_deltas[w0]);
  uint32_t pk1 = __ldg(&packed_deltas[w1]);
  uint32_t b0 = __ldg(&frame_bases[f0]);
  uint32_t b1 = __ldg(&frame_bases[f1]);
  uint32_t a0 = pk0 & 255u;
  uint32_t a1 = a0 + ((pk0 >> 8) & 255u);
  uint32_t a2 = a1 + ((pk0 >> 16) & 255u);
  uint32_t a3 = a2 + (pk0 >> 24);
  uint32_t c0 = pk1 & 255u;
  uint32_t c1 = c0 + ((pk1 >> 8) & 255u);
  uint32_t c2 = c1 + ((pk1 >> 16) & 255u);
  uint32_t c3 = c2 + (pk1 >> 24);
  uint32_t wa = a3, wb = c3;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t na = __shfl_up_sync(0xffffffffu, wa, off);
    uint32_t nb = __shfl_up_sync(0xffffffffu, wb, off);
    if (lane >= (uint32_t)off) {
      wa += na;
      wb += nb;
    }
  }
  uint32_t pa = b0 + (wa - a3);
  uint32_t pb = b1 + (wb - c3);
  out_vals[w0] = make_uint4(pa + a0, pa + a1, pa + a2, pa + a3);
  out_vals[w1] = make_uint4(pb + c0, pb + c1, pb + c2, pb + c3);
}

// =========================================================================
// GB42: 3D 7-Point Heat/Wave PDE Stencil (Double-Buffered Shared XY Halo)
// =========================================================================
__global__ void gb42_jacobi_3d_7pt_stencil_cu(const float *__restrict__ src,
                                              float *__restrict__ dst, float c0,
                                              float c1) {
  __shared__ float smem[720];
  uint32_t tx = threadIdx.x & 31u;
  uint32_t ty = threadIdx.x >> 5;
  uint32_t by = blockIdx.y & 63u;
  uint32_t bz = blockIdx.y >> 6;
  uint32_t gx = blockIdx.x * 32u + tx;
  uint32_t gy = by * 8u + ty;
  uint32_t z_start = bz * 64u;
  uint32_t xy_off = gy * 512u + gx;
  uint32_t xm = (gx > 0u) ? gx - 1u : 0u;
  uint32_t xp = (gx < 511u) ? gx + 1u : 511u;
  uint32_t ym = (gy > 0u) ? gy - 1u : 0u;
  uint32_t yp = (gy < 511u) ? gy + 1u : 511u;
  uint32_t sm0 = (ty + 1u) * 36u + (tx + 1u);
  uint32_t sm1 = 360u + sm0;
  uint32_t lrow = (ty + 1u) * 36u;
  uint32_t z_m1 = (z_start > 0u) ? z_start - 1u : 0u;
  float z_prev = __ldg(&src[z_m1 * 262144u + xy_off]);
  float z_curr = __ldg(&src[z_start * 262144u + xy_off]);
  for (uint32_t dz = 0; dz < 64u; dz += 2u) {
    uint32_t z0 = z_start + dz;
    float z_next0 = __ldg(&src[(z0 + 1u) * 262144u + xy_off]);
    uint32_t zb0 = z0 * 262144u;
    smem[sm0] = z_curr;
    if (tx == 0u) smem[lrow] = __ldg(&src[zb0 + gy * 512u + xm]);
    if (tx == 31u) smem[lrow + 33u] = __ldg(&src[zb0 + gy * 512u + xp]);
    if (ty == 0u) smem[tx + 1u] = __ldg(&src[zb0 + ym * 512u + gx]);
    if (ty == 7u) smem[324u + tx + 1u] = __ldg(&src[zb0 + yp * 512u + gx]);
    __syncthreads();
    float ns0 = smem[sm0 - 1u] + smem[sm0 + 1u] +
                (smem[sm0 - 36u] + smem[sm0 + 36u]) + (z_prev + z_next0);
    dst[zb0 + xy_off] = fmaf(c0, z_curr, c1 * ns0);
    z_prev = z_curr;
    z_curr = z_next0;
    uint32_t z1 = z0 + 1u;
    uint32_t z1p1 = (z1 < 255u) ? z1 + 1u : 255u;
    float z_next1 = __ldg(&src[z1p1 * 262144u + xy_off]);
    uint32_t zb1 = z1 * 262144u;
    smem[sm1] = z_curr;
    if (tx == 0u) smem[360u + lrow] = __ldg(&src[zb1 + gy * 512u + xm]);
    if (tx == 31u) smem[360u + lrow + 33u] = __ldg(&src[zb1 + gy * 512u + xp]);
    if (ty == 0u) smem[360u + tx + 1u] = __ldg(&src[zb1 + ym * 512u + gx]);
    if (ty == 7u) smem[684u + tx + 1u] = __ldg(&src[zb1 + yp * 512u + gx]);
    __syncthreads();
    float ns1 = smem[sm1 - 1u] + smem[sm1 + 1u] +
                (smem[sm1 - 36u] + smem[sm1 + 36u]) + (z_prev + z_next1);
    dst[zb1 + xy_off] = fmaf(c0, z_curr, c1 * ns1);
    z_prev = z_curr;
    z_curr = z_next1;
  }
}

// =========================================================================
// GB43: Batched 1024-Point Radix-4 Stockham Complex f32 FFT
// =========================================================================
__global__ void
gb43_stockham_fft_1024_batched_cu(const float *__restrict__ in_cpx,
                                  float *__restrict__ out_cpx) {
  __shared__ float smem[4224];
  uint32_t tid = threadIdx.x;
  uint32_t gbase = blockIdx.x * 2048u;
  uint32_t i0 = gbase + tid * 2u, i1 = i0 + 512u, i2 = i0 + 1024u,
           i3 = i0 + 1536u;
  float a0r = __ldg(&in_cpx[i0]), a0i = __ldg(&in_cpx[i0 + 1]);
  float a1r = __ldg(&in_cpx[i1]), a1i = __ldg(&in_cpx[i1 + 1]);
  float a2r = __ldg(&in_cpx[i2]), a2i = __ldg(&in_cpx[i2 + 1]);
  float a3r = __ldg(&in_cpx[i3]), a3i = __ldg(&in_cpx[i3 + 1]);
  float t0r = a0r + a2r, t0i = a0i + a2i, t1r = a0r - a2r, t1i = a0i - a2i;
  float t2r = a1r + a3r, t2i = a1i + a3i, t3r = a1r - a3r, t3i = a1i - a3i;
  uint32_t d0 = tid * 4u;
  uint32_t p0 = d0 + (d0 >> 5), p1 = d0 + 1u + ((d0 + 1u) >> 5),
           p2 = d0 + 2u + ((d0 + 2u) >> 5), p3 = d0 + 3u + ((d0 + 3u) >> 5);
  smem[p0] = t0r + t2r;
  smem[1056u + p0] = t0i + t2i;
  smem[p1] = t1r + t3i;
  smem[1056u + p1] = t1i - t3r;
  smem[p2] = t0r - t2r;
  smem[1056u + p2] = t0i - t2i;
  smem[p3] = t1r - t3i;
  smem[1056u + p3] = t1i + t3r;
  __syncthreads();
  uint32_t r0 = tid + (tid >> 5);
  uint32_t r1 = tid + 256u + ((tid + 256u) >> 5);
  uint32_t r2 = tid + 512u + ((tid + 512u) >> 5);
  uint32_t r3 = tid + 768u + ((tid + 768u) >> 5);
  const float steps[3] = {-0.3926990817f, -0.0981747704f, -0.0245436926f};
#pragma unroll
  for (uint32_t stage = 1u; stage <= 3u; ++stage) {
    uint32_t sh = stage * 2u;
    uint32_t m = 1u << sh;
    uint32_t k = tid & (m - 1u);
    uint32_t j = tid >> sh;
    uint32_t sr = (stage & 1u) ? 0u : 2112u, si = sr + 1056u;
    uint32_t dr = (stage & 1u) ? 2112u : 0u, di = dr + 1056u;
    float x0r = smem[sr + r0], x0i = smem[si + r0];
    float x1r = smem[sr + r1], x1i = smem[si + r1];
    float x2r = smem[sr + r2], x2i = smem[si + r2];
    float x3r = smem[sr + r3], x3i = smem[si + r3];
    float ang = steps[stage - 1u] * (float)k;
    float w1r, w1i;
    __sincosf(ang, &w1i, &w1r);
    float w2r = fmaf(w1r, w1r, -w1i * w1i), w2i = 2.0f * w1r * w1i;
    float w3r = fmaf(w2r, w1r, -w2i * w1i), w3i = fmaf(w2r, w1i, w2i * w1r);
    float b1r = fmaf(x1r, w1r, -x1i * w1i), b1i = fmaf(x1r, w1i, x1i * w1r);
    float b2r = fmaf(x2r, w2r, -x2i * w2i), b2i = fmaf(x2r, w2i, x2i * w2r);
    float b3r = fmaf(x3r, w3r, -x3i * w3i), b3i = fmaf(x3r, w3i, x3i * w3r);
    float u0r = x0r + b2r, u0i = x0i + b2i, u1r = x0r - b2r, u1i = x0i - b2i;
    float u2r = b1r + b3r, u2i = b1i + b3i, u3r = b1r - b3r, u3i = b1i - b3i;
    uint32_t db = j * (m * 4u) + k;
    uint32_t q0 = db + (db >> 5), q1 = db + m + ((db + m) >> 5),
             q2 = db + 2u * m + ((db + 2u * m) >> 5),
             q3 = db + 3u * m + ((db + 3u * m) >> 5);
    smem[dr + q0] = u0r + u2r;
    smem[di + q0] = u0i + u2i;
    smem[dr + q1] = u1r + u3i;
    smem[di + q1] = u1i - u3r;
    smem[dr + q2] = u0r - u2r;
    smem[di + q2] = u0i - u2i;
    smem[dr + q3] = u1r - u3i;
    smem[di + q3] = u1i + u3r;
    __syncthreads();
  }
  float f0r = smem[2112u + r0], f0i = smem[3168u + r0];
  float f1r = smem[2112u + r1], f1i = smem[3168u + r1];
  float f2r = smem[2112u + r2], f2i = smem[3168u + r2];
  float f3r = smem[2112u + r3], f3i = smem[3168u + r3];
  float v1r, v1i;
  __sincosf(-0.00613592315f * (float)tid, &v1i, &v1r);
  float v2r = fmaf(v1r, v1r, -v1i * v1i), v2i = 2.0f * v1r * v1i;
  float v3r = fmaf(v2r, v1r, -v2i * v1i), v3i = fmaf(v2r, v1i, v2i * v1r);
  float c1r = fmaf(f1r, v1r, -f1i * v1i), c1i = fmaf(f1r, v1i, f1i * v1r);
  float c2r = fmaf(f2r, v2r, -f2i * v2i), c2i = fmaf(f2r, v2i, f2i * v2r);
  float c3r = fmaf(f3r, v3r, -f3i * v3i), c3i = fmaf(f3r, v3i, f3i * v3r);
  float z0r = f0r + c2r, z0i = f0i + c2i, z1r = f0r - c2r, z1i = f0i - c2i;
  float z2r = c1r + c3r, z2i = c1i + c3i, z3r = c1r - c3r, z3i = c1i - c3i;
  out_cpx[i0] = z0r + z2r;
  out_cpx[i0 + 1] = z0i + z2i;
  out_cpx[i1] = z1r + z3i;
  out_cpx[i1 + 1] = z1i - z3r;
  out_cpx[i2] = z0r - z2r;
  out_cpx[i2 + 1] = z0i - z2i;
  out_cpx[i3] = z1r - z3i;
  out_cpx[i3 + 1] = z1i + z3r;
}

// =========================================================================
// GB44: SoA BVH Packet Ray-Triangle Moller-Trumbore Intersection
// =========================================================================
__global__ void gb44_bvh_ray_triangle_soa_cu(const float *__restrict__ rays_soa,
                                             const float *__restrict__ scene,
                                             float *__restrict__ hit_t_out,
                                             uint32_t *__restrict__ hit_tri_out) {
  __shared__ float smem[624];
  uint32_t tid = threadIdx.x;
  smem[tid] = __ldg(&scene[tid]);
  smem[tid + 256u] = __ldg(&scene[tid + 256u]);
  if (tid < 112u) smem[tid + 512u] = __ldg(&scene[tid + 512u]);
  __syncthreads();
  uint32_t rid = blockIdx.x * 256u + tid;
  const uint32_t stride = 4194304u;
  float ox = __ldg(&rays_soa[rid]);
  float oy = __ldg(&rays_soa[stride + rid]);
  float oz = __ldg(&rays_soa[stride * 2u + rid]);
  float dx = __ldg(&rays_soa[stride * 3u + rid]);
  float dy = __ldg(&rays_soa[stride * 4u + rid]);
  float dz = __ldg(&rays_soa[stride * 5u + rid]);
  float idx = __frcp_rn(dx), idy = __frcp_rn(dy), idz = __frcp_rn(dz);
  float best_t = 1e6f;
  uint32_t best_tri = 0xffffffffu;
  for (uint32_t leaf = 0; leaf < 8u; ++leaf) {
    uint32_t ab = leaf * 6u;
    float tx0 = (smem[ab] - ox) * idx, tx1 = (smem[ab + 3] - ox) * idx;
    float ty0 = (smem[ab + 1] - oy) * idy, ty1 = (smem[ab + 4] - oy) * idy;
    float tz0 = (smem[ab + 2] - oz) * idz, tz1 = (smem[ab + 5] - oz) * idz;
    float tmin = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fminf(tz0, tz1));
    float tmax = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fmaxf(tz0, tz1));
    if (tmax >= 0.0f && tmin <= tmax && tmin < best_t) {
      for (uint32_t lt = 0; lt < 8u; ++lt) {
        uint32_t tri_id = leaf * 8u + lt;
        uint32_t tb = 48u + tri_id * 9u;
        float v0x = smem[tb], v0y = smem[tb + 1], v0z = smem[tb + 2];
        float e1x = smem[tb + 3], e1y = smem[tb + 4], e1z = smem[tb + 5];
        float e2x = smem[tb + 6], e2y = smem[tb + 7], e2z = smem[tb + 8];
        float px = fmaf(dy, e2z, -dz * e2y);
        float py = fmaf(dz, e2x, -dx * e2z);
        float pz = fmaf(dx, e2y, -dy * e2x);
        float det = fmaf(e1z, pz, fmaf(e1y, py, e1x * px));
        if (fabsf(det) > 1e-6f) {
          float inv_det = __frcp_rn(det);
          float tvx = ox - v0x, tvy = oy - v0y, tvz = oz - v0z;
          float u = fmaf(tvz, pz, fmaf(tvy, py, tvx * px)) * inv_det;
          if (u >= 0.0f && u <= 1.0f) {
            float qx = fmaf(tvy, e1z, -tvz * e1y);
            float qy = fmaf(tvz, e1x, -tvx * e1z);
            float qz = fmaf(tvx, e1y, -tvy * e1x);
            float v = fmaf(dz, qz, fmaf(dy, qy, dx * qx)) * inv_det;
            if (v >= 0.0f && u + v <= 1.0f) {
              float t = fmaf(e2z, qz, fmaf(e2y, qy, e2x * qx)) * inv_det;
              if (t > 1e-4f && t < best_t) {
                best_t = t;
                best_tri = tri_id;
              }
            }
          }
        }
      }
    }
  }
  hit_t_out[rid] = best_t;
  hit_tri_out[rid] = best_tri;
}

// =========================================================================
// GB45: Shared-Memory Tiled All-Pairs Gravitational N-Body Step
// =========================================================================
__global__ void gb45_nbody_grav_tiled_cu(const float4 *__restrict__ pos_in,
                                         const float4 *__restrict__ vel_in,
                                         float4 *__restrict__ pos_out,
                                         float4 *__restrict__ vel_out, float dt,
                                         float eps2) {
  __shared__ float4 smem[64];
  uint32_t tid = threadIdx.x;
  uint32_t i = blockIdx.x * 64u + tid;
  float4 mp = __ldg(&pos_in[i]);
  float4 mv = __ldg(&vel_in[i]);
  float ax = 0.0f, ay = 0.0f, az = 0.0f;
  for (uint32_t tile = 0; tile < 512u; ++tile) {
    smem[tid] = __ldg(&pos_in[tile * 64u + tid]);
    __syncthreads();
#pragma unroll 4
    for (uint32_t j = 0; j < 64u; ++j) {
      float4 b = smem[j];
      float rx = b.x - mp.x, ry = b.y - mp.y, rz = b.z - mp.z;
      float d2 = fmaf(rz, rz, fmaf(ry, ry, fmaf(rx, rx, eps2)));
      float inv = rsqrtf(d2);
      float s = b.w * inv * inv * inv;
      ax = fmaf(rx, s, ax);
      ay = fmaf(ry, s, ay);
      az = fmaf(rz, s, az);
    }
    __syncthreads();
  }
  float nvx = fmaf(ax, dt, mv.x), nvy = fmaf(ay, dt, mv.y),
        nvz = fmaf(az, dt, mv.z);
  vel_out[i] = make_float4(nvx, nvy, nvz, mv.w);
  pos_out[i] = make_float4(fmaf(nvx, dt, mp.x), fmaf(nvy, dt, mp.y),
                           fmaf(nvz, dt, mp.z), mp.w);
}

static uint32_t murmur_h(uint32_t key) {
  uint32_t h = (key ^ (key >> 16)) * 0x85ebca6bu;
  h = (h ^ (h >> 13)) * 0xc2b2ae35u;
  return h ^ (h >> 16);
}

int main() {
  cudaStream_t stream;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaStreamCreate(&stream));
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  const size_t BIG = 1ULL << 30;
  const size_t MED = 128ULL << 20;
  void *d_big0, *d_big1, *d_l2, *d_m0, *d_m1, *d_m2, *d_m3;
  CUDA_CHECK(cudaMalloc(&d_big0, BIG));
  CUDA_CHECK(cudaMalloc(&d_big1, BIG));
  CUDA_CHECK(cudaMalloc(&d_l2, 256ULL << 20));
  CUDA_CHECK(cudaMalloc(&d_m0, MED));
  CUDA_CHECK(cudaMalloc(&d_m1, MED));
  CUDA_CHECK(cudaMalloc(&d_m2, MED));
  CUDA_CHECK(cudaMalloc(&d_m3, MED));
  uint32_t *h_big0 = (uint32_t *)calloc(BIG / 4, 4);
  uint32_t *h_big1 = (uint32_t *)calloc(BIG / 4, 4);
  uint32_t *h_m0 = (uint32_t *)calloc(MED / 4, 4);
  uint32_t *h_m1 = (uint32_t *)calloc(MED / 4, 4);
  uint32_t *h_m2 = (uint32_t *)calloc(MED / 4, 4);
  uint32_t *h_m3 = (uint32_t *)calloc(MED / 4, 4);

  // GB31: CSR SpMV
  {
    const size_t rows = 1048576, nnz = 16777216;
    build_csr(h_m0, h_m1, rows, 1048575u);
    float *h_vals = (float *)h_m2, *h_x = (float *)h_m3;
    for (size_t i = 0; i < nnz; ++i)
      h_vals[i] = (float)(((uint32_t)i * 17u + 3u) % 29u) * 0.05f - 0.7f;
    for (size_t r = 0; r < rows; ++r)
      h_x[r] = (float)(((uint32_t)r * 13u + 5u) % 23u) * 0.05f - 0.5f;
    CUDA_CHECK(cudaMemcpyAsync(d_m0, h_m0, (rows + 1) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_m1, h_m1, nnz * 4, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_m2, h_m2, nnz * 4, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_m3, h_m3, rows * 4, cudaMemcpyHostToDevice,
                               stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb31_csr_spmv_warp_cu<<<32768, 256, 0, stream>>>(
              (const uint32_t *)d_m0, (const uint32_t *)d_m1,
              (const float *)d_m2, (const float *)d_m3, (float *)d_big0,
              (uint32_t)rows);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big0, d_big0, rows * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double me = 0.0;
    const float *hy = (const float *)h_big0;
    for (size_t ri = 0; ri < 4096; ++ri) {
      size_t r = ri * 256;
      double ref = 0.0;
      for (uint32_t p = h_m0[r]; p < h_m0[r + 1]; ++p)
        ref += (double)h_vals[p] * (double)h_x[h_m1[p]];
      double e = fabs((double)hy[r] - ref);
      if (e > me) me = e;
    }
    report("CUDA_BENCH", "gb31_csr_spmv_warp", ms, 146800644.0, me, 0);
  }

  // GB32: BFS Pull Step (reuses CSR in d_m0, d_m1)
  {
    const size_t verts = 1048576, words = 32768;
    for (size_t w = 0; w < words; ++w) {
      uint32_t mask = 0;
      for (int b = 0; b < 32; ++b) {
        uint32_t v = (uint32_t)(w * 32 + b);
        uint32_t h = (v * 2654435761u) >> 24;
        uint32_t d = (h < 4u) ? 1u : ((h < 12u) ? 2u : 0xffffffffu);
        h_m3[v] = d;
        if (d == 2u) mask |= (1u << b);
      }
      h_m2[w] = mask;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_m2, h_m2, words * 4, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_m3, h_m3, verts * 4, cudaMemcpyHostToDevice,
                               stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb32_bfs_frontier_pull_push_cu<<<4096, 256, 0, stream>>>(
              (const uint32_t *)d_m0, (const uint32_t *)d_m1,
              (const uint32_t *)d_m2, (const uint32_t *)d_m3,
              (uint32_t *)d_big0, (uint32_t *)d_big1, (uint32_t)verts, 3u);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big0, d_big0, verts * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, words * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint64_t ck = checksum_u32(h_big1, words) ^ checksum_u32(h_big0, verts);
    report("CUDA_BENCH", "gb32_bfs_frontier_pull_push", ms, 79953924.0, 0.0,
           ck);
  }

  // GB33: PageRank Step
  {
    const size_t verts = 524288, edges = 8388608;
    build_csr(h_m0, h_m1, verts, 524287u);
    float *h_pr = (float *)h_m2;
    for (size_t v = 0; v < verts; ++v)
      h_pr[v] = (float)((((uint32_t)v * 19u + 7u) % 31u) + 1u) * 0.0001f;
    CUDA_CHECK(cudaMemcpyAsync(d_m0, h_m0, (verts + 1) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_m1, h_m1, edges * 4, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_m2, h_m2, verts * 4, cudaMemcpyHostToDevice,
                               stream));
    float damp = 0.85f, base_val = 0.000000286102294921875f;
    double ms = time_kernel_scrub(
        [&]() {
          gb33_csr_pagerank_step_cu<<<16384, 256, 0, stream>>>(
              (const uint32_t *)d_m0, (const uint32_t *)d_m1,
              (const float *)d_m2, (float *)d_big0, (uint32_t)verts, damp,
              base_val);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big0, d_big0, verts * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double me = 0.0;
    const float *ho = (const float *)h_big0;
    for (size_t vi = 0; vi < 4096; ++vi) {
      size_t v = vi * 128;
      double acc = 0.0;
      for (uint32_t p = h_m0[v]; p < h_m0[v + 1]; ++p) acc += (double)h_pr[h_m1[p]];
      double e = fabs((double)ho[v] - ((double)damp * acc + (double)base_val));
      if (e > me) me = e;
    }
    report("CUDA_BENCH", "gb33_csr_pagerank_step", ms, 39845892.0, me, 0);
  }

  // GB34: 4-Bit Radix Sort Pass (Bar A: CUDA tile pass + Bar B: CUB single 4-bit pass)
  {
    const size_t n = 67108864;
    for (size_t i = 0; i < n; ++i) {
      uint32_t iu = (uint32_t)i;
      h_big0[i] = (iu * 2654435761u) ^ ((iu >> 7) * 2246822519u) ^ 0x9e3779b9u;
    }
    CUDA_CHECK(
        cudaMemcpyAsync(d_big0, h_big0, n * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb34_radix_sort_4bit_pass_cu<<<65536, 256, 0, stream>>>(
              (const uint4 *)d_big0, (uint4 *)d_big1, (uint32_t *)d_m0, 4u);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, n * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(h_m0, d_m0, 1048576 * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint64_t ck = checksum_u32(h_big1, n) ^ checksum_u32(h_m0, 1048576);
    report("CUDA_BENCH", "gb34_radix_sort_4bit_pass", ms, 541065216.0, 0.0, ck);

    // Bar B: CUB DeviceRadixSort::SortKeys (single 4-bit pass bits [4..8))
    size_t tmp_bytes = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, tmp_bytes, (const uint32_t *)d_big0,
                                   (uint32_t *)d_big1, (int)n, 4, 8, stream);
    void *d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    double cub_ms = time_kernel_scrub(
        [&]() {
          cub::DeviceRadixSort::SortKeys(d_tmp, tmp_bytes,
                                         (const uint32_t *)d_big0,
                                         (uint32_t *)d_big1, (int)n, 4, 8,
                                         stream);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaFree(d_tmp));
    report("CUB_BENCH", "gb34_radix_sort_4bit_pass", cub_ms, 536870912.0, 0.0,
           0);
  }

  // GB35: Bitonic Sort 32768 x 1024 (Bar A: CUDA + Bar B: CUB SegmentedRadixSort)
  {
    const size_t n = 33554432;
    for (size_t i = 0; i < n; ++i) {
      uint32_t iu = (uint32_t)i;
      h_big0[i] = (iu * 2654435761u + 0x01234567u) ^ (iu >> 11);
    }
    CUDA_CHECK(
        cudaMemcpyAsync(d_big0, h_big0, n * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb35_bitonic_sort_1024_batched_cu<<<32768, 512, 0, stream>>>(
              (const uint32_t *)d_big0, (uint32_t *)d_big1);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, n * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint64_t ck = checksum_u32(h_big1, n);
    report("CUDA_BENCH", "gb35_bitonic_sort_1024_batched", ms, 268435456.0, 0.0,
           ck);

    // Bar B: CUB DeviceSegmentedRadixSort::SortKeys (32768 x 1024)
    for (int s = 0; s <= 32768; ++s) h_m0[s] = (uint32_t)(s * 1024);
    CUDA_CHECK(cudaMemcpyAsync(d_m0, h_m0, 32769 * 4, cudaMemcpyHostToDevice,
                               stream));
    size_t tmp_bytes = 0;
    cub::DeviceSegmentedRadixSort::SortKeys(
        nullptr, tmp_bytes, (const uint32_t *)d_big0, (uint32_t *)d_big1,
        (int)n, 32768, (const int *)d_m0, ((const int *)d_m0) + 1, 0, 32,
        stream);
    void *d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    double cub_ms = time_kernel_scrub(
        [&]() {
          cub::DeviceSegmentedRadixSort::SortKeys(
              d_tmp, tmp_bytes, (const uint32_t *)d_big0, (uint32_t *)d_big1,
              (int)n, 32768, (const int *)d_m0, ((const int *)d_m0) + 1, 0, 32,
              stream);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, n * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint64_t ck_cub = checksum_u32(h_big1, n);
    CUDA_CHECK(cudaFree(d_tmp));
    report("CUB_BENCH", "gb35_bitonic_sort_1024_batched", cub_ms, 268435456.0,
           (ck_cub == ck) ? 0.0 : 1.0, ck_cub);
  }

  // GB36: Stream Compact Filter (Bar A: CUDA + Bar B: CUB DeviceSelect::If)
  {
    const size_t n = 67108864;
    const uint32_t lo = 0x10000000u, hi = 0xefffffffu;
    for (size_t i = 0; i < n; ++i) {
      uint32_t iu = (uint32_t)i;
      h_big0[i] = (iu * 2654435761u + 0x7f4a7c15u) ^ (iu >> 5);
    }
    CUDA_CHECK(
        cudaMemcpyAsync(d_big0, h_big0, n * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_big1, 0, n * 4, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb36_stream_compact_filter_cu<<<65536, 256, 0, stream>>>(
              (const uint4 *)d_big0, (uint32_t *)d_big1, (uint32_t *)d_m0, lo,
              hi);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, n * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(h_m0, d_m0, 65536 * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint64_t h = 14695981039346656037ULL, tot = 0;
    for (size_t t = 0; t < 65536; ++t) {
      tot += h_m0[t];
      for (uint32_t k = 0; k < h_m0[t]; ++k)
        h = (h ^ (uint64_t)h_big1[t * 1024 + k]) * 1099511628211ULL;
    }
    double bytes = (double)n * 4.0 + (double)tot * 4.0 + 262144.0;
    report("CUDA_BENCH", "gb36_stream_compact_filter", ms, bytes, 0.0, h);

    // Bar B: CUB DeviceSelect::If
    CompactPred pred{lo, hi};
    size_t tmp_bytes = 0;
    cub::DeviceSelect::If(nullptr, tmp_bytes, (const uint32_t *)d_big0,
                          (uint32_t *)d_big1, (int *)d_m0, (int)n, pred,
                          stream);
    void *d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    double cub_ms = time_kernel_scrub(
        [&]() {
          cub::DeviceSelect::If(d_tmp, tmp_bytes, (const uint32_t *)d_big0,
                                (uint32_t *)d_big1, (int *)d_m0, (int)n, pred,
                                stream);
        },
        d_l2, stream, ev0, ev1);
    int cub_cnt = 0;
    CUDA_CHECK(cudaMemcpy(&cub_cnt, d_m0, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_big1, d_big1, (size_t)cub_cnt * 4,
                          cudaMemcpyDeviceToHost));
    uint64_t h_cub = checksum_u32(h_big1, (size_t)cub_cnt);
    CUDA_CHECK(cudaFree(d_tmp));
    report("CUB_BENCH", "gb36_stream_compact_filter", cub_ms, bytes,
           (h_cub == h) ? 0.0 : 1.0, h_cub);
  }

  // GB37: Hash Join Linear Probe
  {
    const size_t cap = 1048576, n_build = 524288, n_probe = 33554432;
    memset(h_m0, 0, cap * 4);
    memset(h_m1, 0, cap * 4);
    for (size_t i = 0; i < n_build; ++i) {
      uint32_t key = (uint32_t)(i + 1) * 2654435761u;
      uint32_t val = (uint32_t)(i + 1) ^ 0xa5a55a5au;
      uint32_t slot = murmur_h(key) & 1048575u;
      for (int s = 0; s < 64; ++s) {
        if (h_m0[slot] == 0u) {
          h_m0[slot] = key;
          h_m1[slot] = val;
          break;
        }
        slot = (slot + 1u) & 1048575u;
      }
    }
    for (size_t j = 0; j < n_probe; ++j) {
      uint32_t ju = (uint32_t)j;
      h_big0[j] = ((ju & 1u) == 0u) ? ((ju % 524288u) + 1u) * 2654435761u
                                    : (ju + 600000u) * 2654435761u;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_big0, h_big0, n_probe * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_m0, h_m0, cap * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_m1, h_m1, cap * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb37_hash_join_linear_probe_cu<<<32768, 256, 0, stream>>>(
              (const uint4 *)d_big0, (const uint32_t *)d_m0,
              (const uint32_t *)d_m1, (uint4 *)d_big1);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, n_probe * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    report("CUDA_BENCH", "gb37_hash_join_linear_probe", ms, 276824064.0, 0.0,
           checksum_u32(h_big1, n_probe));
  }

  // GB38: ClickBench Filter + GroupBy
  {
    const size_t n = 33554432;
    float *h_val = (float *)h_m0;
    for (size_t i = 0; i < n; ++i) {
      uint32_t iu = (uint32_t)i;
      h_big0[i] = ((iu * 2654435761u) >> 24) & 255u;
      h_big1[i] = ((iu * 1103515245u + 12345u) >> 8) & 65535u;
      h_val[i] = (float)((iu * 17u + 3u) % 100u) * 0.0078125f;
    }
    CUDA_CHECK(
        cudaMemcpyAsync(d_big0, h_big0, n * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_big1, h_big1, n * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_m0, h_m0, n * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb38_clickbench_filter_groupby_cu<<<2048, 256, 0, stream>>>(
              (const uint4 *)d_big0, (const uint4 *)d_big1,
              (const float4 *)d_m0, (uint32_t *)d_m1, (float *)d_m2);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_m1, d_m1, 2048 * 256 * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    uint64_t ck = 14695981039346656037ULL;
    for (int g = 0; g < 256; ++g) {
      uint64_t tot = 0;
      for (int blk = 0; blk < 2048; ++blk) tot += h_m1[blk * 256 + g];
      ck = (ck ^ tot) * 1099511628211ULL;
    }
    report("CUDA_BENCH", "gb38_clickbench_filter_groupby", ms, 406847488.0, 0.0,
           ck);
  }

  // GB39: ChaCha20 CTR 1 GiB
  {
    const size_t n = 268435456;
    for (int k = 0; k < 11; ++k) h_m0[k] = 0x03020100u + (uint32_t)k * 0x04040404u;
    for (size_t i = 0; i < n; ++i)
      h_big0[i] = ((uint32_t)i * 2654435761u) ^ 0x55aa33ccu;
    CUDA_CHECK(
        cudaMemcpyAsync(d_big0, h_big0, n * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_m0, h_m0, 16 * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb39_chacha20_ctr_1gib_cu<<<65536, 256, 0, stream>>>(
              (const uint4 *)d_big0, (uint4 *)d_big1, (const uint32_t *)d_m0,
              1u);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, n * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    report("CUDA_BENCH", "gb39_chacha20_ctr_1gib", ms, 2147483692.0, 0.0,
           checksum_u32(h_big1, n));
  }

  // GB40: BLAKE3 Chunk Compress 1 GiB
  {
    const size_t nw = 268435456, ncvs = 8388608;
    for (size_t i = 0; i < nw; ++i) {
      uint32_t iu = (uint32_t)i;
      h_big0[i] = (iu * 2246822519u + 0x13579bdfu) ^ (iu >> 9);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_big0, h_big0, nw * 4, cudaMemcpyHostToDevice,
                               stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb40_blake3_chunk_compress_cu<<<4096, 256, 0, stream>>>(
              (const uint4 *)d_big0, (uint4 *)d_big1);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, ncvs * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    report("CUDA_BENCH", "gb40_blake3_chunk_compress", ms, 1107296256.0, 0.0,
           checksum_u32(h_big1, ncvs));
  }

  // GB41: FOR Delta + 8-Bit Bitpack Decompress
  {
    const size_t nf = 1048576, nw = 33554432, nout = 134217728;
    for (size_t f = 0; f < nf; ++f) h_m0[f] = (uint32_t)f * 100000u + 42u;
    for (size_t w = 0; w < nw; ++w)
      h_big0[w] = (uint32_t)w * 2654435761u + 0x01020304u;
    CUDA_CHECK(cudaMemcpyAsync(d_big0, h_big0, nw * 4, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_m0, h_m0, nf * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb41_delta_bitpack8_decompress_cu<<<dim3(2048, 32, 1), 256, 0,
                                              stream>>>(
              (const uint32_t *)d_big0, (const uint32_t *)d_m0,
              (uint4 *)d_big1);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(cudaMemcpyAsync(h_big1, d_big1, nout * 4, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    report("CUDA_BENCH", "gb41_delta_bitpack8_decompress", ms, 675282944.0, 0.0,
           checksum_u32(h_big1, nout));
  }

  // GB42: 3D 7-pt Jacobi Stencil
  {
    const size_t n = 67108864;
    float *hf = (float *)h_big0;
    for (size_t i = 0; i < n; ++i)
      hf[i] = (float)(((uint32_t)i * 17u + 5u) % 61u) * 0.02f - 0.6f;
    CUDA_CHECK(
        cudaMemcpyAsync(d_big0, h_big0, n * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb42_jacobi_3d_7pt_stencil_cu<<<dim3(16, 256, 1), 256, 0, stream>>>(
              (const float *)d_big0, (float *)d_big1, 0.5f, 0.083333336f);
        },
        d_l2, stream, ev0, ev1);
    report("CUDA_BENCH", "gb42_jacobi_3d_7pt_stencil", ms, 536870912.0, 0.0, 0);
  }

  // GB43: Stockham FFT 1024 Batched
  {
    const size_t nc = 33554432;
    float *hf = (float *)h_big0;
    for (size_t i = 0; i < nc; ++i) {
      uint32_t iu = (uint32_t)i;
      hf[i * 2] = (float)((iu * 13u + 3u) % 37u) * 0.02f - 0.36f;
      hf[i * 2 + 1] = (float)((iu * 19u + 7u) % 31u) * 0.02f - 0.30f;
    }
    CUDA_CHECK(
        cudaMemcpyAsync(d_big0, h_big0, nc * 8, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb43_stockham_fft_1024_batched_cu<<<32768, 256, 0, stream>>>(
              (const float *)d_big0, (float *)d_big1);
        },
        d_l2, stream, ev0, ev1);
    report("CUDA_BENCH", "gb43_stockham_fft_1024_batched", ms, 536870912.0, 0.0,
           0);
  }

  // GB44: BVH Ray-Triangle SoA
  {
    const size_t nr = 4194304;
    float *sc = (float *)h_m0;
    for (int leaf = 0; leaf < 8; ++leaf) {
      float cx = (float)(leaf & 3) * 0.9f - 1.35f;
      float cy = (float)(leaf >> 2) * 0.9f - 0.45f;
      float cz = 4.0f + (float)(leaf & 1) * 0.4f;
      float bmin[3] = {1e6f, 1e6f, 1e6f}, bmax[3] = {-1e6f, -1e6f, -1e6f};
      for (int lt = 0; lt < 8; ++lt) {
        int tid = leaf * 8 + lt;
        float v0[3] = {cx + (float)(lt & 3) * 0.16f - 0.24f,
                       cy + (float)(lt >> 2) * 0.24f - 0.12f,
                       cz + (float)lt * 0.05f};
        float e1[3] = {0.22f, 0.03f, 0.04f}, e2[3] = {0.02f, 0.22f, -0.03f};
        int tb = 48 + tid * 9;
        for (int a = 0; a < 3; ++a) {
          sc[tb + a] = v0[a];
          sc[tb + 3 + a] = e1[a];
          sc[tb + 6 + a] = e2[a];
          float p0 = v0[a], p1 = v0[a] + e1[a], p2 = v0[a] + e2[a];
          bmin[a] = fminf(bmin[a], fminf(p0, fminf(p1, p2)));
          bmax[a] = fmaxf(bmax[a], fmaxf(p0, fmaxf(p1, p2)));
        }
      }
      for (int a = 0; a < 3; ++a) {
        sc[leaf * 6 + a] = bmin[a] - 0.001f;
        sc[leaf * 6 + 3 + a] = bmax[a] + 0.001f;
      }
    }
    float *hr = (float *)h_big0;
    for (size_t bx = 0; bx < 16384; ++bx) {
      size_t txb = bx & 127, tyb = bx >> 7;
      for (size_t tid = 0; tid < 256; ++tid) {
        size_t rid = bx * 256 + tid;
        size_t px = txb * 16 + (tid & 15), py = tyb * 16 + (tid >> 4);
        hr[rid] = 0.0f;
        hr[nr + rid] = 0.0f;
        hr[nr * 2 + rid] = 0.0f;
        hr[nr * 3 + rid] = ((float)px * 0.00048828125f - 0.5f) * 4.0f + 0.000123f;
        hr[nr * 4 + rid] = ((float)py * 0.00048828125f - 0.5f) * 2.0f + 0.000137f;
        hr[nr * 5 + rid] = 1.0f;
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_big0, h_big0, nr * 6 * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_m0, h_m0, 624 * 4, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb44_bvh_ray_triangle_soa_cu<<<16384, 256, 0, stream>>>(
              (const float *)d_big0, (const float *)d_m0, (float *)d_m1,
              (uint32_t *)d_m2);
        },
        d_l2, stream, ev0, ev1);
    CUDA_CHECK(
        cudaMemcpyAsync(h_m2, d_m2, nr * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    report("CUDA_BENCH", "gb44_bvh_ray_triangle_soa", ms, 134220224.0, 0.0,
           checksum_u32(h_m2, nr));
  }

  // GB45: N-Body Tiled
  {
    const size_t n = 32768;
    float *hp = (float *)h_m0, *hv = (float *)h_m1;
    for (size_t i = 0; i < n; ++i) {
      uint32_t iu = (uint32_t)i;
      hp[i * 4 + 0] = (float)((iu * 13u) % 97u) * 0.02f - 0.96f;
      hp[i * 4 + 1] = (float)((iu * 17u) % 89u) * 0.02f - 0.88f;
      hp[i * 4 + 2] = (float)((iu * 23u) % 83u) * 0.02f - 0.82f;
      hp[i * 4 + 3] = (float)(((iu * 7u) % 11u) + 1u) * 0.0001f;
      hv[i * 4 + 0] = (float)((iu * 11u) % 41u) * 0.01f - 0.2f;
      hv[i * 4 + 1] = (float)((iu * 19u) % 37u) * 0.01f - 0.18f;
      hv[i * 4 + 2] = (float)((iu * 29u) % 31u) * 0.01f - 0.15f;
      hv[i * 4 + 3] = 0.0f;
    }
    CUDA_CHECK(
        cudaMemcpyAsync(d_m0, h_m0, n * 16, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_m1, h_m1, n * 16, cudaMemcpyHostToDevice, stream));
    double ms = time_kernel_scrub(
        [&]() {
          gb45_nbody_grav_tiled_cu<<<512, 64, 0, stream>>>(
              (const float4 *)d_m0, (const float4 *)d_m1, (float4 *)d_m2,
              (float4 *)d_m3, 0.01f, 0.01f);
        },
        d_l2, stream, ev0, ev1);
    report("CUDA_BENCH", "gb45_nbody_grav_tiled", ms, 2097152.0, 0.0, 0);
  }

  free(h_big0);
  free(h_big1);
  free(h_m0);
  free(h_m1);
  free(h_m2);
  free(h_m3);
  CUDA_CHECK(cudaFree(d_big0));
  CUDA_CHECK(cudaFree(d_big1));
  CUDA_CHECK(cudaFree(d_l2));
  CUDA_CHECK(cudaFree(d_m0));
  CUDA_CHECK(cudaFree(d_m1));
  CUDA_CHECK(cudaFree(d_m2));
  CUDA_CHECK(cudaFree(d_m3));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaStreamDestroy(stream));
  return 0;
}
