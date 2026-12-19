#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LAYERS = 5, CHANS = 48, TIMESTEPS = 512, KSIZE = 3, ROUNDS = 2 };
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

static inline double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_wavenet(double *restrict x, double *restrict wf, double *restrict wg,
                         double *restrict wr, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < CHANS * TIMESTEPS; i++) {
    rng = splitmix64(rng);
    x[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < LAYERS * CHANS * CHANS * KSIZE; i++) {
    rng = splitmix64(rng);
    wf[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.001;
    rng = splitmix64(rng);
    wg[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.001;
  }
  for (size_t i = 0; i < LAYERS * CHANS * CHANS; i++) {
    rng = splitmix64(rng);
    wr[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0012;
  }
}

static void wavenet_layer(double *restrict x, const double *restrict wf,
                          const double *restrict wg, const double *restrict wr,
                          double *restrict gated, double *restrict skip,
                          size_t layer, size_t dil) {
  const double *wfl = wf + layer * CHANS * CHANS * KSIZE;
  const double *wgl = wg + layer * CHANS * CHANS * KSIZE;
  const double *wrl = wr + layer * CHANS * CHANS;
  for (size_t oc = 0; oc < CHANS; oc++) {
    double *grow = gated + oc * TIMESTEPS;
    for (size_t t = 0; t < TIMESTEPS; t++) {
      double f_acc = 0.0, g_acc = 0.0;
      for (size_t k = 0; k < KSIZE; k++) {
        size_t lag = k * dil;
        if (t >= lag) {
          size_t src_t = t - lag;
          const double *wfp = wfl + oc * CHANS * KSIZE + k * CHANS;
          const double *wgp = wgl + oc * CHANS * KSIZE + k * CHANS;
          for (size_t ic = 0; ic < CHANS; ic++) {
            double xv = x[ic * TIMESTEPS + src_t];
            f_acc += xv * wfp[ic];
            g_acc += xv * wgp[ic];
          }
        }
      }
      grow[t] = tanh(f_acc) * sigmoid(g_acc);
    }
  }
  for (size_t oc = 0; oc < CHANS; oc++) {
    const double *wrow = wrl + oc * CHANS;
    double *xrow = x + oc * TIMESTEPS;
    double *srow = skip + oc * TIMESTEPS;
    const double *grow = gated + oc * TIMESTEPS;
    for (size_t t = 0; t < TIMESTEPS; t++) {
      double proj = 0.0;
      for (size_t ic = 0; ic < CHANS; ic++) proj += wrow[ic] * gated[ic * TIMESTEPS + t];
      xrow[t] += proj;
      srow[t] += grow[t];
    }
  }
}

int main(void) {
  double *x = (double *)calloc(CHANS * TIMESTEPS, sizeof(double));
  double *skip = (double *)calloc(CHANS * TIMESTEPS, sizeof(double));
  double *gated = (double *)calloc(CHANS * TIMESTEPS, sizeof(double));
  double *wf = (double *)calloc(LAYERS * CHANS * CHANS * KSIZE, sizeof(double));
  double *wg = (double *)calloc(LAYERS * CHANS * CHANS * KSIZE, sizeof(double));
  double *wr = (double *)calloc(LAYERS * CHANS * CHANS, sizeof(double));
  if (!x || !skip || !gated || !wf || !wg || !wr) return 1;

  init_wavenet(x, wf, wg, wr, 0x6670a0e100003333ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    for (size_t i = 0; i < CHANS * TIMESTEPS; i++) skip[i] = 0.0;
    size_t dil = 1;
    for (size_t l = 0; l < LAYERS; l++) {
      wavenet_layer(x, wf, wg, wr, gated, skip, l, dil);
      dil *= 2;
    }
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < CHANS * TIMESTEPS; i++) {
      double v = skip[i] + x[i];
      sum += v;
      sq += v * v;
      if (i % 29 == 0) checksum = fnv_u64(checksum, quantize_e4(v));
    }
    checksum = fnv_u64(checksum, quantize_e4(sum));
    checksum = fnv_u64(checksum, quantize_e4(sq));
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0329_dilated_1d_wavenet_conv checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(skip); free(gated); free(wf); free(wg); free(wr);
  return 0;
}
