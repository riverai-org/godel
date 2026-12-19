#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TOKENS = 256, DMODEL = 128, DHID = 256, EXPERTS = 8, ROUNDS = 3 };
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

static inline double silu(double x) { return x / (1.0 + exp(-x)); }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_moe(double *restrict x, double *restrict w_router,
                     double *restrict w1, double *restrict w2, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < TOKENS * DMODEL; i++) {
    rng = splitmix64(rng);
    x[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < EXPERTS * DMODEL; i++) {
    rng = splitmix64(rng);
    w_router[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.003;
  }
  for (size_t i = 0; i < EXPERTS * DHID * DMODEL; i++) {
    rng = splitmix64(rng);
    w1[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0008;
  }
  for (size_t i = 0; i < EXPERTS * DMODEL * DHID; i++) {
    rng = splitmix64(rng);
    w2[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0008;
  }
}

static double route_top2(const double *restrict x, const double *restrict w_router,
                         size_t *restrict top_idx, double *restrict top_wt,
                         size_t *restrict exp_counts) {
  double logits[EXPERTS];
  double prob_sum[EXPERTS] = {0.0};
  for (size_t e = 0; e < EXPERTS; e++) exp_counts[e] = 0;
  for (size_t t = 0; t < TOKENS; t++) {
    const double *xr = x + t * DMODEL;
    double max_l = -1.0e30;
    for (size_t e = 0; e < EXPERTS; e++) {
      const double *wr = w_router + e * DMODEL;
      double dot = 0.0;
      for (size_t d = 0; d < DMODEL; d++) dot += xr[d] * wr[d];
      logits[e] = dot;
      if (dot > max_l) max_l = dot;
    }
    double z = 0.0;
    for (size_t e = 0; e < EXPERTS; e++) {
      double p = exp(logits[e] - max_l);
      logits[e] = p;
      z += p;
    }
    double inv_z = 1.0 / z;
    size_t b0 = 0, b1 = 1;
    double v0 = -1.0, v1 = -1.0;
    for (size_t e = 0; e < EXPERTS; e++) {
      double p = logits[e] * inv_z;
      prob_sum[e] += p;
      if (p > v0) {
        v1 = v0; b1 = b0; v0 = p; b0 = e;
      } else if (p > v1) {
        v1 = p; b1 = e;
      }
    }
    double norm = v0 + v1;
    top_idx[t * 2] = b0;
    top_idx[t * 2 + 1] = b1;
    top_wt[t * 2] = v0 / norm;
    top_wt[t * 2 + 1] = v1 / norm;
    exp_counts[b0]++;
    exp_counts[b1]++;
  }
  const double inv_t = 1.0 / (double)TOKENS;
  double aux_loss = 0.0;
  for (size_t e = 0; e < EXPERTS; e++) {
    double frac = (double)exp_counts[e] * (0.5 * inv_t);
    double mean_p = prob_sum[e] * inv_t;
    aux_loss += frac * mean_p;
  }
  return aux_loss * (double)EXPERTS;
}

static void moe_dispatch_combine(const double *restrict x, const double *restrict w1,
                                 const double *restrict w2, const size_t *restrict top_idx,
                                 const double *restrict top_wt, const size_t *restrict exp_counts,
                                 size_t *restrict bucket_tok, double *restrict bucket_wt,
                                 double *restrict hidden, double *restrict out) {
  size_t offsets[EXPERTS + 1];
  size_t cursor[EXPERTS];
  size_t acc_off = 0;
  for (size_t e = 0; e < EXPERTS; e++) {
    offsets[e] = acc_off;
    cursor[e] = acc_off;
    acc_off += exp_counts[e];
  }
  offsets[EXPERTS] = acc_off;
  for (size_t t = 0; t < TOKENS; t++) {
    for (size_t k = 0; k < 2; k++) {
      size_t e = top_idx[t * 2 + k];
      size_t pos = cursor[e]++;
      bucket_tok[pos] = t;
      bucket_wt[pos] = top_wt[t * 2 + k];
    }
  }
  for (size_t i = 0; i < TOKENS * DMODEL; i++) out[i] = 0.0;
  for (size_t e = 0; e < EXPERTS; e++) {
    const double *w1e = w1 + e * DHID * DMODEL;
    const double *w2e = w2 + e * DMODEL * DHID;
    for (size_t idx = offsets[e]; idx < offsets[e + 1]; idx++) {
      size_t t = bucket_tok[idx];
      double wt = bucket_wt[idx];
      const double *xr = x + t * DMODEL;
      for (size_t h = 0; h < DHID; h++) {
        const double *r1 = w1e + h * DMODEL;
        double s = 0.0;
        for (size_t d = 0; d < DMODEL; d += 4) {
          s += xr[d] * r1[d] + xr[d + 1] * r1[d + 1] +
               xr[d + 2] * r1[d + 2] + xr[d + 3] * r1[d + 3];
        }
        hidden[h] = silu(s);
      }
      double *orow = out + t * DMODEL;
      for (size_t d = 0; d < DMODEL; d++) {
        const double *r2 = w2e + d * DHID;
        double s = 0.0;
        for (size_t h = 0; h < DHID; h += 4) {
          s += hidden[h] * r2[h] + hidden[h + 1] * r2[h + 1] +
               hidden[h + 2] * r2[h + 2] + hidden[h + 3] * r2[h + 3];
        }
        orow[d] += wt * s;
      }
    }
  }
}

int main(void) {
  double *x = (double *)calloc(TOKENS * DMODEL, sizeof(double));
  double *w_router = (double *)calloc(EXPERTS * DMODEL, sizeof(double));
  double *w1 = (double *)calloc(EXPERTS * DHID * DMODEL, sizeof(double));
  double *w2 = (double *)calloc(EXPERTS * DMODEL * DHID, sizeof(double));
  size_t *top_idx = (size_t *)calloc(TOKENS * 2, sizeof(size_t));
  double *top_wt = (double *)calloc(TOKENS * 2, sizeof(double));
  size_t *exp_counts = (size_t *)calloc(EXPERTS, sizeof(size_t));
  size_t *bucket_tok = (size_t *)calloc(TOKENS * 2, sizeof(size_t));
  double *bucket_wt = (double *)calloc(TOKENS * 2, sizeof(double));
  double *hidden = (double *)calloc(DHID, sizeof(double));
  double *out = (double *)calloc(TOKENS * DMODEL, sizeof(double));
  if (!x || !w_router || !w1 || !w2 || !top_idx || !top_wt || !exp_counts ||
      !bucket_tok || !bucket_wt || !hidden || !out) return 1;

  init_moe(x, w_router, w1, w2, 0x6630a0e012345678ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    double aux = route_top2(x, w_router, top_idx, top_wt, exp_counts);
    moe_dispatch_combine(x, w1, w2, top_idx, top_wt, exp_counts, bucket_tok, bucket_wt, hidden, out);
    checksum = fnv_u64(checksum, quantize_e4(aux));
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < TOKENS * DMODEL; i++) {
      double v = out[i];
      sum += v;
      sq += v * v;
      if (i % 29 == 0) checksum = fnv_u64(checksum, quantize_e4(v));
      x[i] += 0.1 * v;
    }
    checksum = fnv_u64(checksum, quantize_e4(sum));
    checksum = fnv_u64(checksum, quantize_e4(sq));
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0326_moe_top2_router_dispatch checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(w_router); free(w1); free(w2); free(top_idx); free(top_wt);
  free(exp_counts); free(bucket_tok); free(bucket_wt); free(hidden); free(out);
  return 0;
}
