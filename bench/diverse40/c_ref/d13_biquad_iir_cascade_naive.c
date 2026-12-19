#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 1000000 };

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

static inline uint64_t quantize_e5(double v) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  const double MAGIC_F64 = f64_of_bits(MAGIC_BITS);
  double shifted = v * 100000.0 + MAGIC_F64;
  return f64_to_bits(shifted) - MAGIC_BITS;
}

static void biquad_stage(const double *restrict inp, double *restrict out,
                         size_t n, double b0, double b1, double b2,
                         double a1, double a2) {
  double z1 = 0.0, z2 = 0.0;
  for (size_t i = 0; i < n; i++) {
    double x = inp[i];
    double y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    out[i] = y;
  }
}

int main(void) {
  double *buf_a = (double *)calloc(N, sizeof(double));
  double *buf_b = (double *)calloc(N, sizeof(double));
  for (size_t i = 0; i < N; i++) {
    int64_t phase = (int64_t)((i * 7 + 3) % 1024) - 512;
    buf_a[i] = (double)phase * 0.001953125;
  }
  uint64_t t0 = clock_ns();
  biquad_stage(buf_a, buf_b, N, 0.06745527, 0.13491055, 0.06745527, -1.1429805, 0.4128016);
  biquad_stage(buf_b, buf_a, N, 0.09763107, 0.19526215, 0.09763107, -0.9428090, 0.3333333);
  biquad_stage(buf_a, buf_b, N, 0.13110644, 0.26221288, 0.13110644, -0.7477892, 0.2722149);
  biquad_stage(buf_b, buf_a, N, 0.20657208, 0.41314417, 0.20657208, -0.3695274, 0.1958157);
  uint64_t t1 = clock_ns();
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N; i += 257) {
    h = (h ^ quantize_e5(buf_a[i])) * 0x100000001b3ULL;
  }
  printf("RESULT d13_biquad_iir_cascade_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(buf_a);
  free(buf_b);
  return 0;
}
