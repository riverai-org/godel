#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_VEC 8192
#define N_QUERY 256
#define DIM 32
#define N_TABLES 10
#define N_BITS 10
#define N_BUCKETS 1024
#define TOP_K 8

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u_sym(uint64_t r) {
  int64_t s = (int64_t)((r >> 16) & 0x7fffffffULL) - 1073741824LL;
  return (double)s * (1.0 / 1073741824.0);
}

static inline uint64_t quantize_1e4(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 10000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline double dot_dim(const double *restrict a, const double *restrict b) {
  double s = 0.0;
  for (size_t d = 0; d < DIM; d++) s += a[d] * b[d];
  return s;
}

static inline size_t hash_vec(const double *restrict planes, size_t table,
                              const double *restrict v) {
  size_t code = 0;
  const double *restrict pt = planes + table * N_BITS * DIM;
  for (size_t b = 0; b < N_BITS; b++) {
    if (dot_dim(pt + b * DIM, v) >= 0.0) code |= (1UL << b);
  }
  return code;
}

static void normalize_rows(double *restrict v, size_t n) {
  for (size_t i = 0; i < n; i++) {
    double *restrict row = v + i * DIM;
    double s = 0.0;
    for (size_t d = 0; d < DIM; d++) s += row[d] * row[d];
    double inv = 1.0 / (sqrt(s) + 1e-12);
    for (size_t d = 0; d < DIM; d++) row[d] *= inv;
  }
}

int main(void) {
  double *vecs = (double *)malloc(N_VEC * DIM * sizeof(double));
  double *planes = (double *)malloc(N_TABLES * N_BITS * DIM * sizeof(double));
  double *queries = (double *)malloc(N_QUERY * DIM * sizeof(double));
  uint64_t rng = 0x0613154000112233ULL;
  for (size_t i = 0; i < N_VEC * DIM; i++) { rng = splitmix64(rng); vecs[i] = u_sym(rng); }
  for (size_t i = 0; i < N_TABLES * N_BITS * DIM; i++) { rng = splitmix64(rng); planes[i] = u_sym(rng); }
  for (size_t i = 0; i < N_QUERY * DIM; i++) { rng = splitmix64(rng); queries[i] = u_sym(rng); }
  normalize_rows(vecs, N_VEC);
  normalize_rows(queries, N_QUERY);

  const size_t total_b = N_TABLES * N_BUCKETS;
  uint32_t *cnt = (uint32_t *)calloc(total_b, sizeof(uint32_t));
  uint16_t *codes = (uint16_t *)malloc(N_TABLES * N_VEC * sizeof(uint16_t));
  uint32_t *ptr = (uint32_t *)calloc(total_b + 1, sizeof(uint32_t));
  uint32_t *cur = (uint32_t *)malloc(total_b * sizeof(uint32_t));
  uint32_t *entries = (uint32_t *)malloc(N_TABLES * N_VEC * sizeof(uint32_t));
  uint32_t *seen = (uint32_t *)calloc(N_VEC, sizeof(uint32_t));
  uint32_t top_id[TOP_K];
  double top_sim[TOP_K];

  uint64_t t0 = clock_ns();
  for (size_t t = 0; t < N_TABLES; t++) {
    size_t tb = t * N_BUCKETS, cb = t * N_VEC;
    for (size_t i = 0; i < N_VEC; i++) {
      size_t code = hash_vec(planes, t, vecs + i * DIM);
      codes[cb + i] = (uint16_t)code;
      cnt[tb + code]++;
    }
  }
  for (size_t b = 0; b < total_b; b++) ptr[b + 1] = ptr[b] + cnt[b];
  memcpy(cur, ptr, total_b * sizeof(uint32_t));
  for (size_t t = 0; t < N_TABLES; t++) {
    size_t tb = t * N_BUCKETS, cb = t * N_VEC;
    for (size_t i = 0; i < N_VEC; i++) {
      size_t bid = tb + codes[cb + i];
      entries[cur[bid]++] = (uint32_t)i;
    }
  }
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t total_eval = 0;
  double sim_sum = 0.0;
  for (size_t q = 0; q < N_QUERY; q++) {
    const double *restrict qv = queries + q * DIM;
    uint32_t tag = (uint32_t)(q + 1);
    for (size_t k = 0; k < TOP_K; k++) { top_id[k] = 0; top_sim[k] = -1e30; }
    for (size_t t = 0; t < N_TABLES; t++) {
      size_t code = hash_vec(planes, t, qv);
      size_t tb = t * N_BUCKETS;
      for (size_t probe = 0; probe < 3; probe++) {
        size_t pcode = probe == 0 ? code : (code ^ (1UL << (probe - 1)));
        size_t bid = tb + pcode;
        for (size_t e = ptr[bid]; e < ptr[bid + 1]; e++) {
          size_t id = entries[e];
          if (seen[id] == tag) continue;
          seen[id] = tag;
          total_eval++;
          double sim = dot_dim(qv, vecs + id * DIM);
          if (sim > top_sim[TOP_K - 1] + 1e-12) {
            size_t pos = TOP_K - 1;
            while (pos > 0 && top_sim[pos - 1] < sim - 1e-12) {
              top_sim[pos] = top_sim[pos - 1];
              top_id[pos] = top_id[pos - 1];
              pos--;
            }
            top_sim[pos] = sim;
            top_id[pos] = (uint32_t)id;
          }
        }
      }
    }
    for (size_t k = 0; k < TOP_K; k++) {
      checksum = fnv_mix(checksum, (uint64_t)top_id[k]);
      sim_sum += top_sim[k];
    }
  }
  uint64_t t1 = clock_ns();
  checksum = fnv_mix(checksum, total_eval);
  checksum = fnv_mix(checksum, quantize_1e4(sim_sum));
  printf("RESULT b0303_lsh_hyperplane_ann checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(vecs); free(planes); free(queries); free(cnt); free(codes);
  free(ptr); free(cur); free(entries); free(seen);
  return 0;
}
