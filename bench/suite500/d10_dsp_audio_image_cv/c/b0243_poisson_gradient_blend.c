#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 160, H = 160, ITERS = 240, CHANNELS = 3 };
static const double OMEGA = 1.65;
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint8_t clamp_u8(double v) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v + f64_of_bits(mb);
  int64_t k = (int64_t)(f64_to_bits(sh) - mb);
  if (k < 0) return 0;
  if (k > 255) return 255;
  return (uint8_t)k;
}

static inline uint64_t q_i64(double v, double scale) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * scale + f64_of_bits(mb);
  return (uint64_t)(int64_t)(f64_to_bits(sh) - mb);
}

static double solve_channel(size_t w, size_t h, const double *restrict src,
                            const double *restrict dst, const uint8_t *restrict mask,
                            double *restrict rhs, double *restrict u, size_t iters) {
  size_t n = w * h;
  memcpy(u, dst, n * sizeof(double));
  memset(rhs, 0, n * sizeof(double));
  for (size_t y = 1; y + 1U < h; y++) {
    size_t r = y * w;
    for (size_t x = 1; x + 1U < w; x++) {
      size_t idx = r + x;
      if (!mask[idx]) continue;
      double sp = src[idx], dp = dst[idx];
      double dsl = sp - src[idx - 1U], dtl = dp - dst[idx - 1U];
      double gl = fabs(dsl) >= fabs(dtl) ? dsl : dtl;
      double dsr = sp - src[idx + 1U], dtr = dp - dst[idx + 1U];
      double gr = fabs(dsr) >= fabs(dtr) ? dsr : dtr;
      double dsu = sp - src[idx - w], dtu = dp - dst[idx - w];
      double gu = fabs(dsu) >= fabs(dtu) ? dsu : dtu;
      double dsd = sp - src[idx + w], dtd = dp - dst[idx + w];
      double gd = fabs(dsd) >= fabs(dtd) ? dsd : dtd;
      rhs[idx] = gl + gr + gu + gd;
    }
  }
  const double one_m_w = 1.0 - OMEGA, q_w = 0.25 * OMEGA;
  for (size_t it = 0; it < iters; it++) {
    for (size_t color = 0; color < 2; color++) {
      for (size_t y = 1; y + 1U < h; y++) {
        size_t r = y * w, start_x = 1U + ((y + color) & 1U);
        for (size_t x = start_x; x + 1U < w; x += 2) {
          size_t idx = r + x;
          if (mask[idx]) {
            double nb = u[idx - 1U] + u[idx + 1U] + u[idx - w] + u[idx + w];
            u[idx] = one_m_w * u[idx] + q_w * (nb + rhs[idx]);
          }
        }
      }
    }
  }
  double res2 = 0.0;
  for (size_t y = 1; y + 1U < h; y++) {
    size_t r = y * w;
    for (size_t x = 1; x + 1U < w; x++) {
      size_t idx = r + x;
      if (mask[idx]) {
        double lap = 4.0 * u[idx] - (u[idx - 1U] + u[idx + 1U] + u[idx - w] + u[idx + w]);
        double diff = lap - rhs[idx];
        res2 += diff * diff;
      }
    }
  }
  return sqrt(res2);
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n = W * H;
  double *src = (double *)malloc(n * sizeof(double));
  double *dst = (double *)malloc(n * sizeof(double));
  double *rhs = (double *)malloc(n * sizeof(double));
  double *u = (double *)malloc(n * sizeof(double));
  uint8_t *mask = (uint8_t *)malloc(n);
  for (size_t y = 0; y < H; y++) {
    for (size_t x = 0; x < W; x++) {
      int64_t dx = (int64_t)x - 80, dy = (int64_t)y - 80;
      mask[y * W + x] = (dx * dx + dy * dy <= 2500) ? 1 : 0;
    }
  }
  uint64_t h = FNV_OFFSET;
  for (size_t ch = 0; ch < CHANNELS; ch++) {
    double chf = (double)ch * 35.0;
    for (size_t y = 0; y < H; y++) {
      for (size_t x = 0; x < W; x++) {
        size_t idx = y * W + x;
        double xf = (double)x, yf = (double)y;
        dst[idx] = 60.13 + chf + 0.37 * xf + 0.29 * yf;
        double bump = (x >= 60 && x < 100 && y >= 60 && y < 100) ? 70.0 : 0.0;
        src[idx] = 140.23 - chf * 0.5 + bump + 0.17 * xf;
      }
    }
    double res = solve_channel(W, H, src, dst, mask, rhs, u, ITERS);
    double sum_u = 0.0;
    for (size_t i = 0; i < n; i++) sum_u += u[i];
    uint64_t ph = FNV_OFFSET;
    for (size_t k = 0; k < 64; k++) {
      ph = (ph ^ (uint64_t)clamp_u8(u[(k * 397U + ch * 19U) % n])) * FNV_PRIME;
    }
    h = (h ^ q_i64(res, 10.0) ^ q_i64(sum_u, 0.1) ^ ph) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0243_poisson_gradient_blend checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(src);
  free(dst);
  free(rhs);
  free(u);
  free(mask);
  return 0;
}
