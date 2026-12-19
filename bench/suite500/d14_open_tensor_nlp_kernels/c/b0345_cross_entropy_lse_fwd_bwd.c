#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BATCH = 512, VOCAB = 1024, IGNORE_IDX = 999999, ROUNDS = 3 };
static const double SMOOTH = 0.1;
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

static double forward_backward(const double *restrict logits, const size_t *restrict targets,
                               double *restrict d_logits, size_t *out_valid) {
  size_t valid_cnt = 0;
  for (size_t b = 0; b < BATCH; b++) if (targets[b] != IGNORE_IDX) valid_cnt++;
  *out_valid = valid_cnt;
  if (valid_cnt == 0) return 0.0;
  const double inv_n = 1.0 / (double)valid_cnt;
  const double smooth_each = SMOOTH / (double)VOCAB;
  const double main_w = 1.0 - SMOOTH;
  double total_loss = 0.0;
  for (size_t b = 0; b < BATCH; b++) {
    const double *lr = logits + b * VOCAB;
    double *dr = d_logits + b * VOCAB;
    size_t tgt = targets[b];
    if (tgt == IGNORE_IDX) {
      for (size_t v = 0; v < VOCAB; v++) dr[v] = 0.0;
      continue;
    }
    double max_l = -1.0e30;
    for (size_t v = 0; v < VOCAB; v++) if (lr[v] > max_l) max_l = lr[v];
    double sum_e = 0.0, sum_l = 0.0;
    for (size_t v = 0; v < VOCAB; v++) {
      double e = exp(lr[v] - max_l);
      dr[v] = e;
      sum_e += e;
      sum_l += lr[v];
    }
    double lse = max_l + log(sum_e);
    double nll = lse - lr[tgt];
    double smooth_loss = lse - sum_l / (double)VOCAB;
    total_loss += main_w * nll + SMOOTH * smooth_loss;
    double inv_sum = 1.0 / sum_e;
    for (size_t v = 0; v < VOCAB; v++) {
      double prob = dr[v] * inv_sum;
      double q = (v == tgt) ? (main_w + smooth_each) : smooth_each;
      dr[v] = (prob - q) * inv_n;
    }
  }
  return total_loss * inv_n;
}

int main(void) {
  double *logits = (double *)calloc(BATCH * VOCAB, sizeof(double));
  size_t *targets = (size_t *)calloc(BATCH, sizeof(size_t));
  double *d_logits = (double *)calloc(BATCH * VOCAB, sizeof(double));
  if (!logits || !targets || !d_logits) return 1;

  uint64_t rng = 0x6910ce1000001234ULL;
  for (size_t b = 0; b < BATCH; b++) {
    rng = splitmix64(rng);
    size_t tgt = ((b % 32) == 31) ? IGNORE_IDX : ((size_t)rng % VOCAB);
    targets[b] = tgt;
    double *row = logits + b * VOCAB;
    for (size_t v = 0; v < VOCAB; v++) {
      rng = splitmix64(rng);
      double l = ((double)(int64_t)(rng & 2047ULL) - 1024.0) * 0.0025;
      if (v == tgt) l += 1.8;
      row[v] = l;
    }
  }
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t valid = 0;
    double loss = forward_backward(logits, targets, d_logits, &valid);
    checksum = fnv_u64(checksum, quantize_e4(loss));
    checksum = fnv_u64(checksum, (uint64_t)valid);
    double g_norm2 = 0.0;
    for (size_t i = 0; i < BATCH * VOCAB; i++) g_norm2 += d_logits[i] * d_logits[i];
    for (size_t i = 0; i < (BATCH * VOCAB) / 257; i++) {
      checksum = fnv_u64(checksum, quantize_e4(d_logits[i * 257] * 100.0));
    }
    checksum = fnv_u64(checksum, quantize_e4(g_norm2 * 1000.0));
    for (size_t i = 0; i < BATCH * VOCAB; i++) logits[i] -= 0.5 * d_logits[i];
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0345_cross_entropy_lse_fwd_bwd checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(logits); free(targets); free(d_logits);
  return 0;
}
