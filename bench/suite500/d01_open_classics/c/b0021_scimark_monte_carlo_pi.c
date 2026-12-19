#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 01 (`b0021_scimark_monte_carlo_pi`): SciMark 2.0 Monte Carlo Pi Estimation. */

enum {
  STREAMS = 4,
  BLOCKS = 1024,
  BLOCK_SZ = 1024
};

static const int64_t M1 = 2147483647LL;
static const int64_t M2 = 65536LL;
static const double DM1 = 1.0 / 2147483647.0;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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

static inline uint64_t quantize_e6(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic_f64 = f64_of_bits(magic_bits);
  double shifted = v * 1000000.0 + magic_f64;
  return f64_to_bits(shifted) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
  return (h ^ v) * FNV_PRIME;
}

typedef struct {
  int32_t m[17];
  size_t i;
  size_t j;
} SciRng;

static void init_sci_rng(SciRng *restrict r, int64_t seed0) {
  int64_t s = seed0 < 0 ? -seed0 : seed0;
  s %= M1;
  if ((s & 1LL) == 0) {
    s += 1;
  }
  int64_t jseed = s > M1 ? M1 : s;
  const int64_t k0 = 9069 % M2;
  const int64_t k1 = 9069 / M2;
  int64_t j0 = jseed % M2;
  int64_t j1 = jseed / M2;
  for (size_t iloop = 0; iloop < 17; iloop++) {
    int64_t new_jseed = j0 * k0;
    j1 = (new_jseed / M2 + j0 * k1 + j1 * k0) % (M2 / 2);
    j0 = new_jseed % M2;
    r->m[iloop] = (int32_t)(j0 + M2 * j1);
  }
  r->i = 4;
  r->j = 16;
}

static inline double sci_next_f64(SciRng *restrict r) {
  int64_t k = (int64_t)r->m[r->i] - (int64_t)r->m[r->j];
  if (k < 0) {
    k += M1;
  }
  r->m[r->j] = (int32_t)k;
  r->i = (r->i == 0) ? 16 : (r->i - 1);
  r->j = (r->j == 0) ? 16 : (r->j - 1);
  return (double)k * DM1;
}

typedef struct {
  uint64_t hits;
  uint64_t quad_hash;
  double sum_pi;
  double sum_pi_sq;
} StreamResult;

static StreamResult run_stream(int64_t seed) {
  SciRng rng;
  init_sci_rng(&rng, seed);
  uint64_t total_hits = 0;
  uint64_t quad_hash = FNV_OFFSET;
  double sum_pi = 0.0;
  double sum_pi_sq = 0.0;
  const double scale_block = 4.0 / (double)BLOCK_SZ;
  for (size_t b = 0; b < BLOCKS; b++) {
    uint64_t block_hits = 0;
    uint64_t q0 = 0;
    uint64_t q1 = 0;
    uint64_t q2 = 0;
    uint64_t q3 = 0;
    for (size_t k = 0; k < BLOCK_SZ; k++) {
      double x = sci_next_f64(&rng);
      double y = sci_next_f64(&rng);
      if (x * x + y * y <= 1.0) {
        block_hits++;
        if (x < 0.5) {
          if (y < 0.5) {
            q0++;
          } else {
            q1++;
          }
        } else if (y < 0.5) {
          q2++;
        } else {
          q3++;
        }
      }
    }
    total_hits += block_hits;
    double b_pi = (double)block_hits * scale_block;
    sum_pi += b_pi;
    sum_pi_sq += b_pi * b_pi;
    uint64_t qpack = (q0 << 48) ^ (q1 << 32) ^ (q2 << 16) ^ q3;
    quad_hash = fnv_u64(quad_hash, qpack);
  }
  StreamResult res = {total_hits, quad_hash, sum_pi, sum_pi_sq};
  return res;
}

static uint64_t run_monte_carlo(void) {
  static const int64_t seeds[STREAMS] = {113, 314159, 2718281, 16180339};
  uint64_t h = FNV_OFFSET;
  uint64_t grand_hits = 0;
  double mean_acc = 0.0;
  double var_acc = 0.0;
  const double inv_blocks = 1.0 / (double)BLOCKS;
  for (size_t s = 0; s < STREAMS; s++) {
    StreamResult sr = run_stream(seeds[s]);
    grand_hits += sr.hits;
    double mean_pi = sr.sum_pi * inv_blocks;
    double var_pi = sr.sum_pi_sq * inv_blocks - mean_pi * mean_pi;
    mean_acc += mean_pi;
    var_acc += var_pi;
    h = fnv_u64(h, sr.hits);
    h = fnv_u64(h, sr.quad_hash);
    h = fnv_u64(h, quantize_e6(mean_pi));
    h = fnv_u64(h, quantize_e6(var_pi));
  }
  const double total_samples = (double)((uint64_t)STREAMS * BLOCKS * BLOCK_SZ);
  const double global_pi = 4.0 * (double)grand_hits / total_samples;
  h = fnv_u64(h, grand_hits);
  h = fnv_u64(h, quantize_e6(global_pi));
  h = fnv_u64(h, quantize_e6(mean_acc * 0.25));
  h = fnv_u64(h, quantize_e6(var_acc));
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_monte_carlo();
  uint64_t t1 = clock_ns();
  printf("RESULT b0021_scimark_monte_carlo_pi checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
