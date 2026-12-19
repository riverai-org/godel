#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N1 1024
#define N2 1024
#define N_TOT 2048
#define N_PERMS 2400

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

static inline double u01(uint64_t r) {
  return (double)((r >> 16) & 0x7fffffffULL) * (1.0 / 2147483648.0);
}

static inline uint64_t quantize_1e5(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 100000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static void heap_sort_tagged(double *restrict vals, uint8_t *restrict grp, size_t n) {
  for (size_t rev = 0; rev < (n >> 1); rev++) {
    size_t root = (n >> 1) - 1 - rev;
    for (;;) {
      size_t l = (root << 1) + 1;
      if (l >= n) break;
      size_t r = l + 1;
      size_t best = (r < n && vals[r] > vals[l]) ? r : l;
      if (vals[root] >= vals[best]) break;
      double tv = vals[root]; vals[root] = vals[best]; vals[best] = tv;
      uint8_t tg = grp[root]; grp[root] = grp[best]; grp[best] = tg;
      root = best;
    }
  }
  for (size_t rev = 0; rev + 1 < n; rev++) {
    size_t end = n - 1 - rev;
    double tv = vals[0]; vals[0] = vals[end]; vals[end] = tv;
    uint8_t tg = grp[0]; grp[0] = grp[end]; grp[end] = tg;
    size_t root = 0;
    for (;;) {
      size_t l = (root << 1) + 1;
      if (l >= end) break;
      size_t r = l + 1;
      size_t best = (r < end && vals[r] > vals[l]) ? r : l;
      if (vals[root] >= vals[best]) break;
      double v0 = vals[root]; vals[root] = vals[best]; vals[best] = v0;
      uint8_t g0 = grp[root]; grp[root] = grp[best]; grp[best] = g0;
      root = best;
    }
  }
}

int main(void) {
  double vals[N_TOT], pooled[N_TOT];
  uint8_t grp[N_TOT];
  uint64_t rng = 0x064457a700112233ULL;
  double sum1 = 0.0, sum2 = 0.0;
  for (size_t i = 0; i < N1; i++) {
    rng = splitmix64(rng);
    double v = u01(rng) + u01(splitmix64(rng));
    vals[i] = v; pooled[i] = v; grp[i] = 0; sum1 += v;
  }
  for (size_t i = 0; i < N2; i++) {
    rng = splitmix64(rng);
    double v = u01(rng) + u01(splitmix64(rng)) + 0.06;
    vals[N1 + i] = v; pooled[N1 + i] = v; grp[N1 + i] = 1; sum2 += v;
  }
  double obs_diff = fabs(sum1 / (double)N1 - sum2 / (double)N2);

  uint64_t t0 = clock_ns();
  heap_sort_tagged(vals, grp, N_TOT);
  double inv1 = 1.0 / (double)N1, inv2 = 1.0 / (double)N2;
  size_t c1 = 0, c2 = 0;
  double ks_max = 0.0, r1_sum = 0.0;
  for (size_t i = 0; i < N_TOT; ) {
    double v = vals[i];
    size_t j = i + 1;
    while (j < N_TOT && vals[j] == v) j++;
    double avg_rank = 0.5 * (double)((i + 1) + j);
    for (size_t k = i; k < j; k++) {
      if (grp[k] == 0) { c1++; r1_sum += avg_rank; } else c2++;
    }
    double diff = fabs((double)c1 * inv1 - (double)c2 * inv2);
    if (diff > ks_max) ks_max = diff;
    i = j;
  }
  double n1f = (double)N1, n2f = (double)N2;
  double z_mwu = (r1_sum - 0.5 * n1f * (n1f + 1.0) - 0.5 * n1f * n2f) /
                 sqrt(n1f * n2f * (n1f + n2f + 1.0) / 12.0);

  double total_sum = 0.0;
  for (size_t i = 0; i < N_TOT; i++) total_sum += pooled[i];
  rng = 0x0644998877665544ULL;
  uint64_t extreme = 0;
  for (size_t p = 0; p < N_PERMS; p++) {
    double s1 = 0.0;
    for (size_t i = 0; i < N1; i++) {
      rng = splitmix64(rng);
      size_t j = i + (size_t)(rng % (N_TOT - i));
      double tmp = pooled[i]; pooled[i] = pooled[j]; pooled[j] = tmp;
      s1 += pooled[i];
    }
    double diff = fabs(s1 * inv1 - (total_sum - s1) * inv2);
    if (diff >= obs_diff) extreme++;
  }
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, extreme);
  checksum = fnv_mix(checksum, quantize_1e5(ks_max));
  checksum = fnv_mix(checksum, quantize_1e5(z_mwu));
  printf("RESULT b0321_stat_tests_ks_mwu_perm checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
