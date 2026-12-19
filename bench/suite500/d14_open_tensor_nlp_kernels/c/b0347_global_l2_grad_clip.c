#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NTENSORS = 64, TOTAL_ELEMS = 1048576, ROUNDS = 12 };
static const double MAX_NORM = 1.0, EPS = 1.0e-6;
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

typedef struct { size_t start, len; } TensorSpan;

static double safe_l2_norm(const double *restrict xs, size_t n) {
  double amax = 0.0;
  for (size_t i = 0; i < n; i++) {
    double ax = fabs(xs[i]);
    if (ax > amax) amax = ax;
  }
  if (amax <= 0.0) return 0.0;
  double inv_m = 1.0 / amax, ssq = 0.0;
  for (size_t i = 0; i < n; i++) {
    double s = xs[i] * inv_m;
    ssq += s * s;
  }
  return amax * sqrt(ssq);
}

static void clip_global(double *restrict grads, const TensorSpan *restrict spans,
                        double *restrict bucket_norms, double *out_norm, double *out_coef) {
  double sq_total = 0.0;
  for (size_t t = 0; t < NTENSORS; t++) {
    double bn = safe_l2_norm(grads + spans[t].start, spans[t].len);
    bucket_norms[t] = bn;
    sq_total += bn * bn;
  }
  double total_norm = sqrt(sq_total);
  double raw_coef = MAX_NORM / (total_norm + EPS);
  double coef = (raw_coef < 1.0) ? raw_coef : 1.0;
  if (coef < 1.0) {
    for (size_t t = 0; t < NTENSORS; t++) {
      double *gp = grads + spans[t].start;
      for (size_t i = 0; i < spans[t].len; i++) gp[i] *= coef;
    }
  }
  *out_norm = total_norm;
  *out_coef = coef;
}

int main(void) {
  double *grads = (double *)calloc(TOTAL_ELEMS, sizeof(double));
  TensorSpan spans[NTENSORS];
  double bucket_norms[NTENSORS];
  if (!grads) return 1;

  uint64_t rng = 0x6950c11900001234ULL;
  for (size_t i = 0; i < TOTAL_ELEMS; i++) {
    rng = splitmix64(rng);
    grads[i] = ((double)(int64_t)(rng & 2047ULL) - 1024.0) * 0.004;
  }
  size_t cursor = 0;
  for (size_t t = 0; t < NTENSORS; t++) {
    size_t rem = TOTAL_ELEMS - cursor;
    size_t len = (t + 1 == NTENSORS) ? rem : ((8192 + (t % 8) * 2048 < rem) ? (8192 + (t % 8) * 2048) : rem);
    spans[t] = (TensorSpan){cursor, len};
    cursor += len;
  }

  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    double norm = 0.0, coef = 0.0;
    clip_global(grads, spans, bucket_norms, &norm, &coef);
    checksum = fnv_u64(checksum, quantize_e4(norm));
    checksum = fnv_u64(checksum, quantize_e4(coef));
    for (size_t t = 0; t < NTENSORS; t++) checksum = fnv_u64(checksum, quantize_e4(bucket_norms[t]));
    for (size_t i = 0; i < TOTAL_ELEMS / 4093; i++) {
      checksum = fnv_u64(checksum, quantize_e4(grads[i * 4093] * 1000.0));
    }
    double gain = 1.85 + (double)(r % 3) * 0.2;
    for (size_t i = 0; i < TOTAL_ELEMS; i++) grads[i] *= gain;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0347_global_l2_grad_clip checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(grads);
  return 0;
}
