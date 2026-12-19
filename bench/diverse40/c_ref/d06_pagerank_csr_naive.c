#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline uint64_t quantize_e7(double v) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  const double MAGIC_F64 = f64_of_bits(MAGIC_BITS);
  double shifted = v * 10000000.0 + MAGIC_F64;
  return f64_to_bits(shifted) - MAGIC_BITS;
}

static void pagerank_pull_step(const size_t *restrict in_row,
                               const size_t *restrict in_col,
                               const double *restrict out_deg,
                               const double *restrict rank,
                               double *restrict next_rank, size_t n) {
  const double damp = 0.85;
  const double base = 0.15 / 100000.0;
  for (size_t v = 0; v < n; v++) {
    size_t lo = in_row[v];
    size_t hi = in_row[v + 1];
    double sum = 0.0;
    for (size_t e = lo; e < hi; e++) {
      size_t src = in_col[e];
      sum += rank[src] / out_deg[src];
    }
    next_rank[v] = base + damp * sum;
  }
}

int main(void) {
  const size_t n = 100000;
  const size_t iters = 12;
  size_t *in_row = (size_t *)calloc(n + 1, sizeof(size_t));
  uint32_t *out_cnt = (uint32_t *)calloc(n, sizeof(uint32_t));
  uint64_t rng = 0x06123456789abcdeULL;
  size_t total_edges = 0;
  for (size_t v = 0; v < n; v++) {
    in_row[v] = total_edges;
    rng = splitmix64(rng);
    size_t deg = (v % 500 == 0) ? 32 : ((v % 50 == 0) ? 14 : (size_t)(rng % 7ULL) + 4);
    total_edges += deg;
  }
  in_row[n] = total_edges;
  size_t *in_col = (size_t *)calloc(total_edges, sizeof(size_t));
  for (size_t e = 0; e < total_edges; e++) {
    rng = splitmix64(rng);
    size_t src = ((rng & 3ULL) == 0ULL) ? (size_t)((rng >> 2) % 2048ULL)
                                        : (size_t)((rng >> 2) % (uint64_t)n);
    in_col[e] = src;
    out_cnt[src] += 1;
  }
  double *out_deg = (double *)calloc(n, sizeof(double));
  for (size_t u = 0; u < n; u++) {
    out_deg[u] = out_cnt[u] > 0 ? (double)out_cnt[u] : 1.0;
  }
  double *rank = (double *)calloc(n, sizeof(double));
  double *next_rank = (double *)calloc(n, sizeof(double));
  for (size_t i = 0; i < n; i++) rank[i] = 0.00001;

  uint64_t t0 = clock_ns();
  for (size_t it = 0; it < iters; it++) {
    if ((it & 1U) == 0U) {
      pagerank_pull_step(in_row, in_col, out_deg, rank, next_rank, n);
    } else {
      pagerank_pull_step(in_row, in_col, out_deg, next_rank, rank, n);
    }
  }
  uint64_t t1 = clock_ns();
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i += 13) {
    h = (h ^ quantize_e7(rank[i])) * 0x100000001b3ULL;
  }
  printf("RESULT d06_pagerank_csr_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(in_row);
  free(out_cnt);
  free(in_col);
  free(out_deg);
  free(rank);
  free(next_rank);
  return 0;
}
