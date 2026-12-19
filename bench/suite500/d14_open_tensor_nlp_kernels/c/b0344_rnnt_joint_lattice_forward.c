#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FRAMES = 64, U_LEN = 32, U1 = 33, DHID = 64, VOCAB = 32, BLANK = 0, ROUNDS = 3 };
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

static inline double logaddexp(double a, double b) {
  if (a <= -1.0e29) return b;
  if (b <= -1.0e29) return a;
  return (a >= b) ? (a + log(1.0 + exp(b - a))) : (b + log(1.0 + exp(a - b)));
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void compute_joint_logprobs(const double *restrict enc, const double *restrict pred,
                                   const double *restrict wo, const double *restrict bo,
                                   const size_t *restrict labels, double *restrict blank_lp,
                                   double *restrict emit_lp) {
  double act[DHID], logits[VOCAB];
  for (size_t t = 0; t < FRAMES; t++) {
    const double *er = enc + t * DHID;
    for (size_t u = 0; u < U1; u++) {
      const double *pr = pred + u * DHID;
      for (size_t d = 0; d < DHID; d++) act[d] = tanh(er[d] + pr[d]);
      double max_l = -1.0e30;
      for (size_t v = 0; v < VOCAB; v++) {
        const double *wr = wo + v * DHID;
        double acc = bo[v];
        for (size_t d = 0; d < DHID; d++) acc += act[d] * wr[d];
        logits[v] = acc;
        if (acc > max_l) max_l = acc;
      }
      double sum_e = 0.0;
      for (size_t v = 0; v < VOCAB; v++) sum_e += exp(logits[v] - max_l);
      double lse = max_l + log(sum_e);
      blank_lp[t * U1 + u] = logits[BLANK] - lse;
      if (u < U_LEN) emit_lp[t * U_LEN + u] = logits[labels[u]] - lse;
    }
  }
}

static double forward_lattice(const double *restrict blank_lp, const double *restrict emit_lp,
                              double *restrict alpha) {
  alpha[0] = 0.0;
  for (size_t u = 1; u < U1; u++) alpha[u] = alpha[u - 1] + emit_lp[u - 1];
  for (size_t t = 1; t < FRAMES; t++) {
    const size_t row = t * U1, prev = (t - 1) * U1;
    alpha[row] = alpha[prev] + blank_lp[prev];
    for (size_t u = 1; u < U1; u++) {
      double ft = alpha[prev + u] + blank_lp[prev + u];
      double fu = alpha[row + u - 1] + emit_lp[t * U_LEN + u - 1];
      alpha[row + u] = logaddexp(ft, fu);
    }
  }
  const size_t last = (FRAMES - 1) * U1 + U_LEN;
  return alpha[last] + blank_lp[last];
}

int main(void) {
  double *enc = (double *)calloc(FRAMES * DHID, sizeof(double));
  double *pred = (double *)calloc(U1 * DHID, sizeof(double));
  double *wo = (double *)calloc(VOCAB * DHID, sizeof(double));
  double *bo = (double *)calloc(VOCAB, sizeof(double));
  size_t labels[U_LEN];
  double *blank_lp = (double *)calloc(FRAMES * U1, sizeof(double));
  double *emit_lp = (double *)calloc(FRAMES * U_LEN, sizeof(double));
  double *alpha = (double *)calloc(FRAMES * U1, sizeof(double));
  if (!enc || !pred || !wo || !bo || !blank_lp || !emit_lp || !alpha) return 1;

  uint64_t rng = 0x69002aa700001234ULL;
  for (size_t i = 0; i < FRAMES * DHID; i++) {
    rng = splitmix64(rng); enc[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < U1 * DHID; i++) {
    rng = splitmix64(rng); pred[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < VOCAB * DHID; i++) {
    rng = splitmix64(rng); wo[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0022;
  }
  for (size_t v = 0; v < VOCAB; v++) {
    rng = splitmix64(rng); bo[v] = ((double)(int64_t)(rng & 255ULL) - 128.0) * 0.002;
  }
  bo[BLANK] += 0.6;
  for (size_t u = 0; u < U_LEN; u++) {
    rng = splitmix64(rng); labels[u] = 1 + ((size_t)rng % (VOCAB - 1));
  }

  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    compute_joint_logprobs(enc, pred, wo, bo, labels, blank_lp, emit_lp);
    double ll = forward_lattice(blank_lp, emit_lp, alpha);
    checksum = fnv_u64(checksum, quantize_e4(ll));
    for (size_t t = 0; t < FRAMES; t++) {
      checksum = fnv_u64(checksum, quantize_e4(alpha[t * U1 + U_LEN]));
    }
    enc[r * DHID] += 0.05;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0344_rnnt_joint_lattice_forward checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(enc); free(pred); free(wo); free(bo); free(blank_lp); free(emit_lp); free(alpha);
  return 0;
}
