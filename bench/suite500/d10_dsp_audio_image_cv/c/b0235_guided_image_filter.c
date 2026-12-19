#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 384, H = 384, RAD = 8, FRAMES = 8 };
static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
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

static void box_mean(size_t w, size_t h, size_t rad, const double *restrict src,
                     double *restrict sat, double *restrict dst) {
  size_t sw = w + 1U;
  memset(sat, 0, sw * sizeof(double));
  for (size_t y = 0; y < h; y++) {
    const double *restrict sr = &src[y * w];
    const double *restrict prev = &sat[y * sw];
    double *restrict cur = &sat[(y + 1U) * sw];
    cur[0] = 0.0;
    double row_acc = 0.0;
    for (size_t x = 0; x < w; x++) {
      row_acc += sr[x];
      cur[x + 1U] = prev[x + 1U] + row_acc;
    }
  }
  for (size_t y = 0; y < h; y++) {
    size_t y0 = (y > rad) ? (y - rad) : 0U;
    size_t y1 = (y + rad + 1U < h) ? (y + rad + 1U) : h;
    const double *restrict r0 = &sat[y0 * sw];
    const double *restrict r1 = &sat[y1 * sw];
    double dy = (double)(y1 - y0);
    double *restrict dr = &dst[y * w];
    for (size_t x = 0; x < w; x++) {
      size_t x0 = (x > rad) ? (x - rad) : 0U;
      size_t x1 = (x + rad + 1U < w) ? (x + rad + 1U) : w;
      double area = dy * (double)(x1 - x0);
      dr[x] = (r1[x1] - r0[x1] - r1[x0] + r0[x0]) / area;
    }
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n = W * H;
  double *sat = (double *)malloc((W + 1U) * (H + 1U) * sizeof(double));
  double *guide = (double *)malloc(n * sizeof(double));
  double *src = (double *)malloc(n * sizeof(double));
  double *dst = (double *)malloc(n * sizeof(double));
  double *mean_i = (double *)malloc(n * sizeof(double));
  double *mean_p = (double *)malloc(n * sizeof(double));
  double *corr_ii = (double *)malloc(n * sizeof(double));
  double *corr_ip = (double *)malloc(n * sizeof(double));
  double *a_buf = (double *)malloc(n * sizeof(double));
  double *b_buf = (double *)malloc(n * sizeof(double));
  double *mean_a = (double *)malloc(n * sizeof(double));
  double *mean_b = (double *)malloc(n * sizeof(double));
  double *tmp = (double *)malloc(n * sizeof(double));
  uint64_t rng = 0xfeedfacecafebeefULL, h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    for (size_t y = 0; y < H; y++) {
      for (size_t x = 0; x < W; x++) {
        rng = splitmix64(rng);
        double edge = ((((x + f * 7U) >> 5) % 2U) == ((y >> 5) % 2U)) ? 0.8 : 0.2;
        double g = edge + 0.05 * (double)((x + y) & 15U) / 16.0;
        double noise = (double)((int64_t)(rng & 255ULL) - 128) * 0.0015;
        size_t idx = y * W + x;
        guide[idx] = g;
        src[idx] = g + noise;
      }
    }
    box_mean(W, H, RAD, guide, sat, mean_i);
    box_mean(W, H, RAD, src, sat, mean_p);
    for (size_t i = 0; i < n; i++) tmp[i] = guide[i] * guide[i];
    box_mean(W, H, RAD, tmp, sat, corr_ii);
    for (size_t i = 0; i < n; i++) tmp[i] = guide[i] * src[i];
    box_mean(W, H, RAD, tmp, sat, corr_ip);
    for (size_t i = 0; i < n; i++) {
      double mi = mean_i[i], mp = mean_p[i];
      double a = (corr_ip[i] - mi * mp) / (corr_ii[i] - mi * mi + 0.01);
      a_buf[i] = a;
      b_buf[i] = mp - a * mi;
    }
    box_mean(W, H, RAD, a_buf, sat, mean_a);
    box_mean(W, H, RAD, b_buf, sat, mean_b);
    double energy = 0.0, sum = 0.0;
    for (size_t i = 0; i < n; i++) {
      double v = mean_a[i] * guide[i] + mean_b[i];
      dst[i] = v;
      energy += v * v;
      sum += v;
    }
    h = (h ^ q_i64(energy, 100.0) ^ q_i64(sum, 100.0)) * FNV_PRIME;
    for (size_t k = 0; k < 32; k++) {
      size_t idx = (k * 4517U + f * 97U) % n;
      h = (h ^ q_i64(dst[idx], 10000.0)) * FNV_PRIME;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0235_guided_image_filter checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(sat);
  free(guide);
  free(src);
  free(dst);
  free(mean_i);
  free(mean_p);
  free(corr_ii);
  free(corr_ip);
  free(a_buf);
  free(b_buf);
  free(mean_a);
  free(mean_b);
  free(tmp);
  return 0;
}
