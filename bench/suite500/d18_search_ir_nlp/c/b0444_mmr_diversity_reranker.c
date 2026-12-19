#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_CAND = 256, DIM = 32, SELECT_K = 24, N_QUERIES = 160 };
static const double LAMBDA = 0.65;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline uint64_t quantize_1e4(double x) {
  return (uint64_t)(int64_t)llrint(x * 10000.0);
}

typedef struct {
  double embs[N_CAND * DIM];
  double rel[N_CAND];
  double max_sim[N_CAND];
  uint8_t picked[N_CAND];
} MmrState;

static void load_query(MmrState *restrict st, uint64_t seed) {
  uint64_t rng = seed;
  double centers[8 * DIM];
  for (size_t i = 0; i < 8 * DIM; i++) {
    rng = splitmix64(rng);
    centers[i] = (double)((int64_t)(rng & 255ULL) - 128) * 0.01;
  }
  for (size_t i = 0; i < N_CAND; i++) {
    size_t cl = i & 7;
    double *dst = st->embs + i * DIM;
    const double *ctr = centers + cl * DIM;
    double sq = 0.0;
    for (size_t d = 0; d < DIM; d++) {
      rng = splitmix64(rng);
      double v = ctr[d] + (double)((int64_t)(rng & 63ULL) - 32) * 0.005;
      dst[d] = v;
      sq += v * v;
    }
    double inv = 1.0 / sqrt(sq);
    for (size_t d = 0; d < DIM; d++) dst[d] *= inv;
    rng = splitmix64(rng);
    st->rel[i] = 0.4 + (double)(rng & 1023ULL) * 0.00058;
    st->max_sim[i] = -2.0;
    st->picked[i] = 0;
  }
}

static inline double dot32(const double *restrict a, const double *restrict b) {
  double s = 0.0;
  for (size_t d = 0; d < DIM; d++) s += a[d] * b[d];
  return s;
}

static uint64_t rerank_mmr(MmrState *restrict st) {
  size_t best0 = 0;
  for (size_t i = 1; i < N_CAND; i++) if (st->rel[i] > st->rel[best0]) best0 = i;
  st->picked[best0] = 1;
  uint64_t h = fnv_mix(0xcbf29ce484222325ULL, best0);
  double mmr_sum = st->rel[best0];
  size_t last = best0;

  for (size_t step = 1; step < SELECT_K; step++) {
    size_t best_i = 0;
    double best_sc = -1000000.0;
    const double *restrict lv = st->embs + last * DIM;
    for (size_t i = 0; i < N_CAND; i++) {
      if (st->picked[i]) continue;
      double s = dot32(st->embs + i * DIM, lv);
      if (s > st->max_sim[i]) st->max_sim[i] = s;
      double sc = LAMBDA * st->rel[i] - (1.0 - LAMBDA) * st->max_sim[i];
      if (sc > best_sc) { best_sc = sc; best_i = i; }
    }
    st->picked[best_i] = 1;
    h = fnv_mix(h, best_i);
    mmr_sum += best_sc;
    last = best_i;
  }
  return fnv_mix(h, quantize_1e4(mmr_sum));
}

int main(void) {
  MmrState *st = (MmrState *)calloc(1, sizeof(MmrState));
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    load_query(st, 0x8820123456789abcULL ^ ((uint64_t)q * 0xbf58476d1ce4e5b9ULL));
    checksum = fnv_mix(checksum, rerank_mmr(st));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0444_mmr_diversity_reranker checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(st);
  return 0;
}
