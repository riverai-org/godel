#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0193_maxcut_bm_kl_swap`): Weighted Max-Cut solver combining rank-4
   Burer-Monteiro Riemannian relaxation, Goemans-Williamson rounding, and Kernighan-Lin swaps. */

enum {
  N = 128,
  RANK = 4,
  BM_ITERS = 45,
  GW_PLANES = 16,
  INSTANCES = 12
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static void gen_maxcut_graph(uint64_t seed, int32_t *restrict wmat) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N; i++) {
    wmat[i * N + i] = 0;
    for (size_t j = i + 1; j < N; j++) {
      rng = splitmix64(rng);
      int32_t w = ((rng % 100ULL) < 30ULL) ? (1 + (int32_t)((rng >> 8) % 15ULL)) : 0;
      wmat[i * N + j] = w;
      wmat[j * N + i] = w;
    }
  }
}

static int64_t eval_cut(const int32_t *restrict wmat, const int8_t *restrict spin) {
  int64_t cut = 0;
  for (size_t i = 0; i < N; i++) {
    int8_t si = spin[i];
    const int32_t *restrict row = wmat + i * N;
    for (size_t j = i + 1; j < N; j++) {
      if (si != spin[j]) cut += row[j];
    }
  }
  return cut;
}

static void burer_monteiro_relax(uint64_t seed, const int32_t *restrict wmat,
                                 double *restrict v_emb) {
  uint64_t rng = seed;
  for (size_t i = 0; i < N; i++) {
    double norm2 = 0.0;
    for (size_t r = 0; r < RANK; r++) {
      rng = splitmix64(rng);
      double x = (double)((int64_t)(rng % 2001ULL) - 1000) * 0.001;
      v_emb[i * RANK + r] = x;
      norm2 += x * x;
    }
    double inv = 1.0 / sqrt(norm2 + 1.0e-12);
    for (size_t r = 0; r < RANK; r++) v_emb[i * RANK + r] *= inv;
  }

  for (size_t it = 0; it < BM_ITERS; it++) {
    for (size_t i = 0; i < N; i++) {
      const int32_t *restrict wrow = wmat + i * N;
      double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
      for (size_t j = 0; j < N; j++) {
        int32_t w = wrow[j];
        if (w != 0) {
          double wf = (double)w;
          const double *restrict vj = v_emb + j * RANK;
          g0 += wf * vj[0];
          g1 += wf * vj[1];
          g2 += wf * vj[2];
          g3 += wf * vj[3];
        }
      }
      double n2 = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3;
      if (n2 > 1.0e-12) {
        double inv = -1.0 / sqrt(n2);
        double *restrict vi = v_emb + i * RANK;
        vi[0] = g0 * inv;
        vi[1] = g1 * inv;
        vi[2] = g2 * inv;
        vi[3] = g3 * inv;
      }
    }
  }
}

static int64_t gw_round(uint64_t seed, const int32_t *restrict wmat, const double *restrict v_emb,
                        int8_t *restrict cur_spin, int8_t *restrict best_spin) {
  uint64_t rng = seed;
  int64_t best_cut = -1;
  for (size_t p = 0; p < GW_PLANES; p++) {
    rng = splitmix64(rng);
    double h0 = (double)((int64_t)(rng % 2001ULL) - 1000);
    rng = splitmix64(rng);
    double h1 = (double)((int64_t)(rng % 2001ULL) - 1000);
    rng = splitmix64(rng);
    double h2 = (double)((int64_t)(rng % 2001ULL) - 1000);
    rng = splitmix64(rng);
    double h3 = (double)((int64_t)(rng % 2001ULL) - 1000);
    for (size_t i = 0; i < N; i++) {
      const double *restrict vi = v_emb + i * RANK;
      double dot = vi[0] * h0 + vi[1] * h1 + vi[2] * h2 + vi[3] * h3;
      cur_spin[i] = dot >= 0.0 ? 1 : -1;
    }
    int64_t c = eval_cut(wmat, cur_spin);
    if (c > best_cut) {
      best_cut = c;
      memcpy(best_spin, cur_spin, N);
    }
  }
  return best_cut;
}

static int64_t kl_refine(const int32_t *restrict wmat, int8_t *restrict spin, int64_t *restrict gain,
                         uint8_t *restrict locked, size_t *restrict move_seq, int64_t cur_cut) {
  for (size_t pass = 0; pass < 10; pass++) {
    for (size_t i = 0; i < N; i++) {
      locked[i] = 0;
      int64_t g = 0;
      int8_t si = spin[i];
      const int32_t *restrict row = wmat + i * N;
      for (size_t j = 0; j < N; j++) {
        int64_t w = row[j];
        if (w != 0) g += (si == spin[j]) ? w : -w;
      }
      gain[i] = g;
    }
    int64_t acc_gain = 0, best_acc = 0;
    size_t best_k = 0;
    for (size_t step = 0; step < N; step++) {
      size_t pick = N;
      int64_t best_g = -1000000000LL;
      for (size_t i = 0; i < N; i++) {
        if (!locked[i] && gain[i] > best_g) {
          best_g = gain[i];
          pick = i;
        }
      }
      if (pick == N) break;
      locked[pick] = 1;
      move_seq[step] = pick;
      acc_gain += best_g;
      if (acc_gain > best_acc) {
        best_acc = acc_gain;
        best_k = step + 1;
      }
      int8_t old_s = spin[pick];
      spin[pick] = (int8_t)-old_s;
      const int32_t *restrict prow = wmat + pick * N;
      for (size_t j = 0; j < N; j++) {
        if (!locked[j] && prow[j] != 0) {
          int64_t w = prow[j];
          gain[j] += (spin[j] == old_s) ? (-2 * w) : (2 * w);
        }
      }
    }
    for (size_t k = N; k > best_k; k--) {
      size_t v = move_seq[k - 1];
      spin[v] = (int8_t)-spin[v];
    }
    cur_cut += best_acc;
    if (best_acc <= 0) break;
  }
  return cur_cut;
}

int main(void) {
  int32_t *wmat = (int32_t *)calloc(N * N, sizeof(int32_t));
  double *v_emb = (double *)calloc(N * RANK, sizeof(double));
  int8_t *cur_spin = (int8_t *)calloc(N, sizeof(int8_t));
  int8_t *best_spin = (int8_t *)calloc(N, sizeof(int8_t));
  int64_t *gain = (int64_t *)calloc(N, sizeof(int64_t));
  uint8_t *locked = (uint8_t *)calloc(N, sizeof(uint8_t));
  size_t *move_seq = (size_t *)calloc(N, sizeof(size_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3880998877661122ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    gen_maxcut_graph(seed, wmat);
    burer_monteiro_relax(seed ^ 0x12345678ULL, wmat, v_emb);
    int64_t gw_cut = gw_round(seed ^ 0x87654321ULL, wmat, v_emb, cur_spin, best_spin);
    int64_t kl_cut = kl_refine(wmat, best_spin, gain, locked, move_seq, gw_cut);
    uint64_t ok = (eval_cut(wmat, best_spin) == kl_cut) ? 1ULL : 0ULL;
    uint64_t sh = FNV_OFFSET;
    for (size_t i = 0; i < N; i++) sh = fnv_mix(sh, (uint64_t)(best_spin[i] + 2));
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, (uint64_t)kl_cut), ok), sh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0193_maxcut_bm_kl_swap checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(wmat);
  free(v_emb);
  free(cur_spin);
  free(best_spin);
  free(gain);
  free(locked);
  free(move_seq);
  return 0;
}
