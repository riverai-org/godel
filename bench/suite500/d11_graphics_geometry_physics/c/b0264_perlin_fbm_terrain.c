#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }
static inline double fade(double t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
static inline double lerp_d(double a, double b, double t) { return a + t * (b - a); }
static inline int64_t floor_i64(double x) {
  int64_t r = round_nearest_i64(x);
  return (double)r > x ? r - 1 : r;
}

static inline double grad3(uint8_t h, double x, double y, double z) {
  uint8_t hh = h & 15U;
  double u = hh < 8 ? x : y;
  double v = hh < 4 ? y : ((hh == 12 || hh == 14) ? x : z);
  return ((hh & 1U) == 0 ? u : -u) + ((hh & 2U) == 0 ? v : -v);
}

static inline double perlin_noise(const uint8_t *restrict perm, double x, double y, double z) {
  int64_t xi = floor_i64(x), yi = floor_i64(y), zi = floor_i64(z);
  double xf = x - (double)xi, yf = y - (double)yi, zf = z - (double)zi;
  double u = fade(xf), v = fade(yf), w = fade(zf);
  size_t ix = (size_t)(xi & 255), iy = (size_t)(yi & 255), iz = (size_t)(zi & 255);
  size_t a = (size_t)perm[ix] + iy, aa = (size_t)perm[a] + iz, ab = (size_t)perm[a + 1] + iz;
  size_t b = (size_t)perm[ix + 1] + iy, ba = (size_t)perm[b] + iz, bb = (size_t)perm[b + 1] + iz;
  double x1 = lerp_d(grad3(perm[aa], xf, yf, zf), grad3(perm[ba], xf - 1.0, yf, zf), u);
  double x2 = lerp_d(grad3(perm[ab], xf, yf - 1.0, zf), grad3(perm[bb], xf - 1.0, yf - 1.0, zf), u);
  double y1 = lerp_d(x1, x2, v);
  double x3 = lerp_d(grad3(perm[aa + 1], xf, yf, zf - 1.0), grad3(perm[ba + 1], xf - 1.0, yf, zf - 1.0), u);
  double x4 = lerp_d(grad3(perm[ab + 1], xf, yf - 1.0, zf - 1.0), grad3(perm[bb + 1], xf - 1.0, yf - 1.0, zf - 1.0), u);
  return lerp_d(y1, lerp_d(x3, x4, v), w);
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint8_t p[256], perm[512];
  for (size_t i = 0; i < 256; i++) p[i] = (uint8_t)i;
  uint64_t rng = 0xb0535f8bULL;
  for (size_t rev = 0; rev < 255; rev++) {
    size_t i = 255 - rev;
    rng = splitmix64(rng);
    size_t j = (size_t)(rng % (uint64_t)(i + 1));
    uint8_t tmp = p[i]; p[i] = p[j]; p[j] = tmp;
  }
  for (size_t i = 0; i < 512; i++) perm[i] = p[i & 255U];
  const size_t w = 224, h = 224;
  double *height = (double *)malloc(w * h * sizeof(double));
  double h_sum = 0.0;
  for (size_t j = 0; j < h; j++) {
    double y = (double)j * 0.03125;
    for (size_t i = 0; i < w; i++) {
      double x = (double)i * 0.03125;
      double sum = 0.0, amp = 0.5, freq = 1.0;
      for (int o = 0; o < 6; o++) {
        double n = perlin_noise(perm, x * freq, y * freq, 0.37 * freq);
        double ridge = 1.0 - fabs_d(n);
        sum += (0.65 * n + 0.35 * ridge * ridge) * amp;
        freq *= 2.03; amp *= 0.5;
      }
      height[j * w + i] = sum;
      h_sum += sum;
    }
  }
  double slope_sum = 0.0;
  for (size_t j = 1; j < h - 1; j++) {
    size_t row = j * w;
    for (size_t i = 1; i < w - 1; i++) {
      double dx = height[row + i + 1] - height[row + i - 1];
      double dy = height[row + w + i] - height[row - w + i];
      slope_sum += sqrt(dx * dx + dy * dy);
    }
  }
  uint64_t qh = (uint64_t)round_nearest_i64(h_sum * 100.0);
  uint64_t qs = (uint64_t)round_nearest_i64(slope_sum * 100.0);
  uint64_t checksum = (qh * 0x9e3779b97f4a7c15ULL) ^ qs;
  uint64_t t1 = clock_ns();
  printf("RESULT b0264_perlin_fbm_terrain checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(height);
  return 0;
}
