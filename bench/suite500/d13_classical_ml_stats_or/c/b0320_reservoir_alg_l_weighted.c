#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_UNIF 20000000ULL
#define K_UNIF 512
#define N_WTD 1048576
#define K_WTD 256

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

static inline double u01_pos(uint64_t r) {
  return ((double)((r >> 16) & 0x7fffffffULL) + 0.5) * (1.0 / 2147483648.0);
}

static inline uint64_t floor_u64(double x) {
  if (x < 0.0) return 0ULL;
  return (uint64_t)floor(x);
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

static inline void sift_down(double *restrict keys, uint32_t *restrict ids, size_t root, size_t len) {
  for (;;) {
    size_t l = (root << 1) + 1;
    if (l >= len) break;
    size_t r = l + 1;
    size_t best = (r < len && keys[r] < keys[l]) ? r : l;
    if (keys[root] <= keys[best]) break;
    double tk = keys[root]; keys[root] = keys[best]; keys[best] = tk;
    uint32_t ti = ids[root]; ids[root] = ids[best]; ids[best] = ti;
    root = best;
  }
}

static uint64_t run_algorithm_l(uint64_t seed, uint64_t *out_jumps) {
  uint64_t res[K_UNIF];
  for (size_t i = 0; i < K_UNIF; i++) res[i] = (uint64_t)i;
  uint64_t rng = splitmix64(seed);
  double w = exp(log(u01_pos(rng)) / (double)K_UNIF);
  uint64_t idx = K_UNIF, jumps = 0;
  for (;;) {
    rng = splitmix64(rng);
    uint64_t skip = floor_u64(log(u01_pos(rng)) / log(1.0 - w));
    idx += skip + 1ULL;
    if (idx >= N_UNIF) break;
    rng = splitmix64(rng);
    res[rng % K_UNIF] = idx;
    rng = splitmix64(rng);
    w *= exp(log(u01_pos(rng)) / (double)K_UNIF);
    jumps++;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < K_UNIF; i++) h = fnv_mix(h, res[i]);
  *out_jumps = jumps;
  return h;
}

static uint64_t run_weighted_aexpj(uint64_t seed, double *out_mean_w) {
  double keys[K_WTD];
  uint32_t ids[K_WTD];
  uint64_t rng = seed;
  for (size_t i = 0; i < K_WTD; i++) {
    rng = splitmix64(rng);
    double wt = 0.5 + (double)((i & 15) + 1) * 0.4;
    keys[i] = log(u01_pos(rng)) / wt;
    ids[i] = (uint32_t)i;
  }
  for (size_t rev = 0; rev < (K_WTD >> 1); rev++) sift_down(keys, ids, (K_WTD >> 1) - 1 - rev, K_WTD);
  rng = splitmix64(rng);
  double x_jump = log(u01_pos(rng)) / keys[0], acc_w = 0.0;
  uint64_t replacements = 0;
  for (size_t i = K_WTD; i < N_WTD; i++) {
    double wt = 0.5 + (double)((i & 15) + 1) * 0.4;
    acc_w += wt;
    if (acc_w >= x_jump) {
      double t_w = exp(keys[0] * wt);
      rng = splitmix64(rng);
      double r = t_w + u01_pos(rng) * (1.0 - t_w);
      keys[0] = log(r) / wt;
      ids[0] = (uint32_t)i;
      sift_down(keys, ids, 0, K_WTD);
      rng = splitmix64(rng);
      x_jump = log(u01_pos(rng)) / keys[0];
      acc_w = 0.0;
      replacements++;
    }
  }
  uint64_t h = replacements;
  double mw = 0.0;
  for (size_t i = 0; i < K_WTD; i++) {
    h = fnv_mix(h, (uint64_t)ids[i]);
    mw += 0.5 + (double)((ids[i] & 15U) + 1U) * 0.4;
  }
  *out_mean_w = mw / (double)K_WTD;
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t l_hash = 0xcbf29ce484222325ULL, tot_jumps = 0;
  for (size_t r = 0; r < 24; r++) {
    uint64_t j = 0;
    l_hash = fnv_mix(l_hash, run_algorithm_l(0x0642aa0000000000ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL, &j));
    tot_jumps += j;
  }
  double mean_w = 0.0;
  uint64_t w_hash = run_weighted_aexpj(0x0642bb1122334455ULL, &mean_w);
  uint64_t t1 = clock_ns();

  uint64_t checksum = fnv_mix(l_hash, tot_jumps);
  checksum = fnv_mix(checksum, w_hash);
  checksum = fnv_mix(checksum, quantize_1e4(mean_w));
  printf("RESULT b0320_reservoir_alg_l_weighted checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
