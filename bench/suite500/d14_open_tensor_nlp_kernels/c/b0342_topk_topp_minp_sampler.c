#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { VOCAB = 4096, TOPK = 64, STEPS = 192 };
static const double INV_TEMP = 1.0 / 0.85;
static const double MIN_P = 0.05;
static const double TOP_P = 0.90;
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

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  double prob;
  size_t id;
} Cand;

static inline void insert_topk(Cand *restrict topk, Cand c) {
  if (c.prob <= topk[TOPK - 1].prob) return;
  size_t pos = TOPK - 1;
  while (pos > 0 && c.prob > topk[pos - 1].prob) {
    topk[pos] = topk[pos - 1];
    pos--;
  }
  topk[pos] = c;
}

static void fill_logits(double *restrict logits, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t v = 0; v < VOCAB; v++) {
    rng = splitmix64(rng);
    double base = ((double)(int64_t)(rng & 2047ULL) - 1024.0) * 0.0025;
    double peak = ((v & 63) == (seed & 63)) ? 4.2 : (((v & 15) == 0) ? 2.0 : 0.0);
    logits[v] = base + peak;
  }
}

static void sample_step(double *restrict logits, double *restrict probs, Cand *restrict topk,
                        double u01, size_t *out_tok, size_t *out_kept, double *out_prob) {
  double max_l = -1.0e30;
  for (size_t v = 0; v < VOCAB; v++) {
    double s = logits[v] * INV_TEMP;
    logits[v] = s;
    if (s > max_l) max_l = s;
  }
  double sum_e = 0.0;
  for (size_t v = 0; v < VOCAB; v++) {
    double e = exp(logits[v] - max_l);
    probs[v] = e;
    sum_e += e;
  }
  double inv_sum = 1.0 / sum_e;
  for (size_t k = 0; k < TOPK; k++) topk[k] = (Cand){-1.0, 0};
  for (size_t v = 0; v < VOCAB; v++) insert_topk(topk, (Cand){probs[v] * inv_sum, v});

  double floor_p = MIN_P * topk[0].prob;
  size_t kept = 0;
  double cum_p = 0.0;
  for (size_t k = 0; k < TOPK; k++) {
    double p = topk[k].prob;
    if (k > 0 && p < floor_p) break;
    cum_p += p;
    kept = k + 1;
    if (cum_p >= TOP_P) break;
  }
  double target = u01 * cum_p, run = 0.0;
  size_t chosen = topk[kept - 1].id;
  double chosen_p = topk[kept - 1].prob / cum_p;
  for (size_t k = 0; k < kept; k++) {
    run += topk[k].prob;
    if (run >= target) {
      chosen = topk[k].id;
      chosen_p = topk[k].prob / cum_p;
      break;
    }
  }
  *out_tok = chosen;
  *out_kept = kept;
  *out_prob = chosen_p;
}

int main(void) {
  double *logits = (double *)calloc(VOCAB, sizeof(double));
  double *probs = (double *)calloc(VOCAB, sizeof(double));
  Cand topk[TOPK];
  if (!logits || !probs) return 1;

  uint64_t rng = 0x68705a0900001234ULL;
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t step = 0; step < STEPS; step++) {
    rng = splitmix64(rng);
    fill_logits(logits, rng ^ (uint64_t)step);
    rng = splitmix64(rng);
    double u01 = (double)(int64_t)(rng & 0xffffffULL) * (1.0 / 16777216.0);
    size_t tok = 0, kept = 0;
    double prob = 0.0;
    sample_step(logits, probs, topk, u01, &tok, &kept, &prob);
    checksum = fnv_u64(checksum, (uint64_t)tok);
    checksum = fnv_u64(checksum, (uint64_t)kept);
    checksum = fnv_u64(checksum, quantize_e4(prob));
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0342_topk_topp_minp_sampler checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(logits); free(probs);
  return 0;
}
