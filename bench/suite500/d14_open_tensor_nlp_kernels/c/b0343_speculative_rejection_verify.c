#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { VOCAB = 1024, K_DRAFT = 6, STEPS = 192 };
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

static void softmax_slice(double *restrict buf) {
  double max_v = -1.0e30;
  for (size_t i = 0; i < VOCAB; i++) if (buf[i] > max_v) max_v = buf[i];
  double sum_e = 0.0;
  for (size_t i = 0; i < VOCAB; i++) {
    double e = exp(buf[i] - max_v);
    buf[i] = e;
    sum_e += e;
  }
  double inv_s = 1.0 / sum_e;
  for (size_t i = 0; i < VOCAB; i++) buf[i] *= inv_s;
}

static void populate_step(double *restrict p_draft, double *restrict p_target,
                          size_t *restrict draft_toks, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t k = 0; k < K_DRAFT; k++) {
    double *pt = p_target + k * VOCAB;
    double *pd = p_draft + k * VOCAB;
    size_t anchor = (size_t)(rng >> 5) % VOCAB;
    for (size_t v = 0; v < VOCAB; v++) {
      rng = splitmix64(rng);
      double shared = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.004;
      double bump = (v == anchor) ? 5.0 : (((v & 31) == (anchor & 31)) ? 2.1 : 0.0);
      double drift = ((double)(int64_t)((rng >> 12) & 255ULL) - 128.0) * 0.005;
      pt[v] = shared + bump;
      pd[v] = shared + bump + drift;
    }
    softmax_slice(pt);
    softmax_slice(pd);
    rng = splitmix64(rng);
    double u = (double)(int64_t)(rng & 0xffffffULL) * (1.0 / 16777216.0);
    double cdf = 0.0;
    size_t picked = VOCAB - 1;
    for (size_t v = 0; v < VOCAB; v++) {
      cdf += pd[v];
      if (cdf >= u) { picked = v; break; }
    }
    draft_toks[k] = picked;
  }
}

static void verify_step(const double *restrict p_draft, const double *restrict p_target,
                        const size_t *restrict draft_toks, double *restrict residual,
                        uint64_t seed, size_t *out_acc, size_t *out_tok, double *out_mass) {
  uint64_t rng = seed;
  size_t accepted = 0;
  for (size_t k = 0; k < K_DRAFT; k++) {
    const double *pt = p_target + k * VOCAB;
    const double *pd = p_draft + k * VOCAB;
    size_t x = draft_toks[k];
    rng = splitmix64(rng);
    double u = (double)(int64_t)(rng & 0xffffffULL) * (1.0 / 16777216.0);
    double accept_prob = (pd[x] > 0.0) ? ((pt[x] / pd[x] < 1.0) ? (pt[x] / pd[x]) : 1.0) : 1.0;
    if (u < accept_prob) {
      accepted++;
    } else {
      double mass = 0.0;
      for (size_t v = 0; v < VOCAB; v++) {
        double diff = pt[v] - pd[v];
        double pos = (diff > 0.0) ? diff : 0.0;
        residual[v] = pos;
        mass += pos;
      }
      rng = splitmix64(rng);
      double u2 = (double)(int64_t)(rng & 0xffffffULL) * (1.0 / 16777216.0) * mass;
      double cdf = 0.0;
      size_t corr = VOCAB - 1;
      for (size_t v = 0; v < VOCAB; v++) {
        cdf += residual[v];
        if (cdf >= u2) { corr = v; break; }
      }
      *out_acc = accepted; *out_tok = corr; *out_mass = mass;
      return;
    }
  }
  const double *last_pt = p_target + (K_DRAFT - 1) * VOCAB;
  rng = splitmix64(rng);
  double ub = (double)(int64_t)(rng & 0xffffffULL) * (1.0 / 16777216.0);
  double cdf = 0.0;
  size_t bonus = VOCAB - 1;
  for (size_t v = 0; v < VOCAB; v++) {
    cdf += last_pt[v];
    if (cdf >= ub) { bonus = v; break; }
  }
  *out_acc = accepted; *out_tok = bonus; *out_mass = 0.0;
}

int main(void) {
  double *p_draft = (double *)calloc(K_DRAFT * VOCAB, sizeof(double));
  double *p_target = (double *)calloc(K_DRAFT * VOCAB, sizeof(double));
  size_t draft_toks[K_DRAFT];
  double *residual = (double *)calloc(VOCAB, sizeof(double));
  if (!p_draft || !p_target || !residual) return 1;

  uint64_t checksum = FNV_OFFSET, total_accepted = 0;
  uint64_t t0 = clock_ns();
  for (size_t step = 0; step < STEPS; step++) {
    uint64_t s_seed = 0x688059ec00000001ULL + (uint64_t)step * 0x9e3779b97f4a7c15ULL;
    populate_step(p_draft, p_target, draft_toks, s_seed);
    size_t acc = 0, tok = 0;
    double mass = 0.0;
    verify_step(p_draft, p_target, draft_toks, residual, s_seed ^ 0xabcdef0123456789ULL,
                &acc, &tok, &mass);
    total_accepted += acc;
    checksum = fnv_u64(checksum, (uint64_t)acc);
    checksum = fnv_u64(checksum, (uint64_t)tok);
    checksum = fnv_u64(checksum, quantize_e4(mass));
  }
  checksum = fnv_u64(checksum, total_accepted);
  uint64_t t1 = clock_ns();

  printf("RESULT b0343_speculative_rejection_verify checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(p_draft); free(p_target); free(residual);
  return 0;
}
