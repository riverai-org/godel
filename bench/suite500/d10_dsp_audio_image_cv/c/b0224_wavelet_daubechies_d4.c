#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 16384, LEVELS = 6, FRAMES = 48 };
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static const double H0 = 0.48296291314453416;
static const double H1 = 0.8365163037378079;
static const double H2 = 0.2241438680420134;
static const double H3 = -0.12940952255126037;
static const double G0 = -0.12940952255126037;
static const double G1 = -0.2241438680420134;
static const double G2 = 0.8365163037378079;
static const double G3 = -0.48296291314453416;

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

static inline uint64_t q_i64(double v, double scale) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * scale + f64_of_bits(mb);
  return (uint64_t)(int64_t)(f64_to_bits(sh) - mb);
}

static void d4_fwd_step(double *restrict a, double *restrict tmp, size_t n) {
  size_t half = n >> 1;
  size_t mask = n - 1U;
  for (size_t i = 0; i < half; i++) {
    size_t i0 = i << 1;
    double x0 = a[i0], x1 = a[(i0 + 1U) & mask];
    double x2 = a[(i0 + 2U) & mask], x3 = a[(i0 + 3U) & mask];
    tmp[i] = H0 * x0 + H1 * x1 + H2 * x2 + H3 * x3;
    tmp[half + i] = G0 * x0 + G1 * x1 + G2 * x2 + G3 * x3;
  }
  memcpy(a, tmp, n * sizeof(double));
}

static void d4_inv_step(double *restrict a, double *restrict tmp, size_t n) {
  size_t half = n >> 1;
  size_t hmask = half - 1U;
  for (size_t i = 0; i < half; i++) {
    size_t im1 = (i + half - 1U) & hmask;
    double s0 = a[im1], s1 = a[i];
    double d0 = a[half + im1], d1 = a[half + i];
    tmp[i << 1] = H2 * s0 + G2 * d0 + H0 * s1 + G0 * d1;
    tmp[(i << 1) + 1U] = H3 * s0 + G3 * d0 + H1 * s1 + G1 * d1;
  }
  memcpy(a, tmp, n * sizeof(double));
}

static void fill_chirp(size_t frame, size_t n, double *restrict sig) {
  double ph = (double)(frame * 11U + 3U) * 0.09;
  for (size_t i = 0; i < n; i++) {
    double t = (double)i * 0.00390625;
    double burst = ((i & 255U) < 16U) ? 0.8 : 0.0;
    sig[i] = sin(t * 5.0 + ph) + 0.5 * cos(t * 17.0 - ph) + burst;
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  double *src = (double *)malloc(N * sizeof(double));
  double *work = (double *)malloc(N * sizeof(double));
  double *den = (double *)malloc(N * sizeof(double));
  double *tmp = (double *)malloc(N * sizeof(double));
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    fill_chirp(f, N, src);
    memcpy(work, src, N * sizeof(double));
    double e_in = 0.0;
    for (size_t i = 0; i < N; i++) e_in += src[i] * src[i];
    for (size_t lv = 0; lv < LEVELS; lv++) d4_fwd_step(work, tmp, N >> lv);
    double e_wav = 0.0;
    for (size_t i = 0; i < N; i++) e_wav += work[i] * work[i];
    size_t keep_lo = N >> 3;
    for (size_t i = 0; i < N; i++) {
      double v = work[i];
      den[i] = (i >= keep_lo && fabs(v) < 0.15) ? 0.0 : v;
    }
    for (size_t s = 0; s < LEVELS; s++) {
      size_t lv = LEVELS - 1U - s;
      d4_inv_step(work, tmp, N >> lv);
      d4_inv_step(den, tmp, N >> lv);
    }
    double max_rt = 0.0, e_den = 0.0;
    for (size_t i = 0; i < N; i++) {
      double e = fabs(work[i] - src[i]);
      if (e > max_rt) max_rt = e;
      e_den += den[i] * den[i];
    }
    uint64_t ok = (max_rt < 1e-10 && fabs(e_in - e_wav) < 1e-7) ? 1ULL : 0ULL;
    h = (h ^ q_i64(e_wav, 100.0) ^ q_i64(e_den, 100.0) ^ ok) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0224_wavelet_daubechies_d4 checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(src);
  free(work);
  free(den);
  free(tmp);
  return 0;
}
