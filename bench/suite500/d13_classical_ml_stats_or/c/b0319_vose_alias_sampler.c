#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define K 4096
#define N_DRAWS 4000000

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

int main(void) {
  double weights[K], norm_p[K], scaled[K], prob[K];
  uint32_t alias[K] = {0}, small[K], large[K], counts[K] = {0};
  for (size_t i = 0; i < K; i++) weights[i] = exp(-1.15 * log((double)(i + 1)));

  uint64_t t0 = clock_ns();
  double w_sum = 0.0;
  for (size_t i = 0; i < K; i++) w_sum += weights[i];
  double inv_sum = 1.0 / w_sum;
  size_t s_len = 0, l_len = 0;
  for (size_t i = 0; i < K; i++) {
    norm_p[i] = weights[i] * inv_sum;
    scaled[i] = norm_p[i] * (double)K;
    if (scaled[i] < 1.0) small[s_len++] = (uint32_t)i;
    else large[l_len++] = (uint32_t)i;
  }
  while (s_len > 0 && l_len > 0) {
    size_t lo = small[--s_len], hi = large[--l_len];
    prob[lo] = scaled[lo];
    alias[lo] = (uint32_t)hi;
    double rem = (scaled[hi] + scaled[lo]) - 1.0;
    scaled[hi] = rem;
    if (rem < 1.0) small[s_len++] = (uint32_t)hi;
    else large[l_len++] = (uint32_t)hi;
  }
  while (l_len > 0) prob[large[--l_len]] = 1.0;
  while (s_len > 0) prob[small[--s_len]] = 1.0;

  uint64_t rng = 0x0641a11a00112233ULL, draw_sig = 0xcbf29ce484222325ULL;
  const size_t mask = K - 1;
  for (size_t d = 0; d < N_DRAWS; d++) {
    rng = splitmix64(rng);
    size_t col = (size_t)rng & mask;
    size_t pick = u01(rng) < prob[col] ? col : (size_t)alias[col];
    counts[pick]++;
    if ((d & 1023) == 0) draw_sig = fnv_mix(draw_sig, (uint64_t)pick);
  }
  double chi2 = 0.0;
  for (size_t i = 0; i < K; i++) {
    double exp_c = (double)N_DRAWS * norm_p[i];
    double diff = (double)counts[i] - exp_c;
    chi2 += (diff * diff) / exp_c;
  }
  uint64_t t1 = clock_ns();

  uint64_t checksum = fnv_mix(draw_sig, (uint64_t)counts[0]);
  checksum = fnv_mix(checksum, (uint64_t)counts[1]);
  checksum = fnv_mix(checksum, quantize_1e4(chi2));
  printf("RESULT b0319_vose_alias_sampler checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
