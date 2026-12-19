#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 512, H = 512, BN_N = 32, BN_SZ = 1024, FRAMES = 12 };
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

static void add_dot(double *restrict energy, const double *restrict lut, size_t n, size_t cx,
                    size_t cy, double sign) {
  size_t mask = n - 1U;
  for (size_t y = 0; y < n; y++) {
    const double *restrict lr = &lut[((y + n - cy) & mask) * n];
    double *restrict er = &energy[y * n];
    for (size_t x = 0; x < n; x++) er[x] += sign * lr[(x + n - cx) & mask];
  }
}

static size_t find_cluster(const uint8_t *restrict pat, const double *restrict e, size_t sz) {
  size_t bi = 0;
  double be = -1e30;
  for (size_t i = 0; i < sz; i++) {
    if (pat[i] && e[i] > be) {
      be = e[i];
      bi = i;
    }
  }
  return bi;
}

static size_t find_void(const uint8_t *restrict pat, const double *restrict e, size_t sz) {
  size_t bi = 0;
  double be = 1e30;
  for (size_t i = 0; i < sz; i++) {
    if (!pat[i] && e[i] < be) {
      be = e[i];
      bi = i;
    }
  }
  return bi;
}

static void halftone_tiled(const uint8_t *restrict src, size_t w, size_t h,
                           const uint8_t *restrict tile, size_t tn, uint8_t *restrict dst) {
  size_t tm = tn - 1U;
  for (size_t y = 0; y < h; y++) {
    const uint8_t *restrict sr = &src[y * w];
    const uint8_t *restrict tr = &tile[(y & tm) * tn];
    uint8_t *restrict dr = &dst[y * w];
    for (size_t x = 0; x < w; x++) dr[x] = (sr[x] > tr[x & tm]) ? 255 : 0;
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint8_t bayer[64];
  for (size_t y = 0; y < 8; y++) {
    for (size_t x = 0; x < 8; x++) {
      size_t xc = x ^ y, v = 0;
      for (size_t bit = 0; bit < 3; bit++) {
        size_t sh = 2U - bit;
        v = (v << 1) | ((xc >> sh) & 1U);
        v = (v << 1) | ((y >> sh) & 1U);
      }
      bayer[y * 8U + x] = (uint8_t)((v * 4U + 2U) & 255U);
    }
  }
  double lut[BN_SZ], energy[BN_SZ] = {0}, saved_e[BN_SZ];
  uint8_t pat[BN_SZ] = {0}, saved_pat[BN_SZ], bn_mask[BN_SZ];
  uint16_t rank[BN_SZ] = {0};
  double inv2 = 1.0 / (2.0 * 1.5 * 1.5);
  for (size_t dy = 0; dy < BN_N; dy++) {
    size_t wy = (dy <= (BN_N >> 1)) ? dy : (BN_N - dy);
    for (size_t dx = 0; dx < BN_N; dx++) {
      size_t wx = (dx <= (BN_N >> 1)) ? dx : (BN_N - dx);
      lut[dy * BN_N + dx] = exp(-(double)(wx * wx + wy * wy) * inv2);
    }
  }
  uint64_t rng = 0x8877665544332211ULL;
  size_t init_ones = BN_SZ >> 3, placed = 0;
  for (size_t it = 0; it < BN_SZ * 4U && placed < init_ones; it++) {
    rng = splitmix64(rng);
    size_t idx = (size_t)(rng % BN_SZ);
    if (!pat[idx]) {
      pat[idx] = 1;
      add_dot(energy, lut, BN_N, idx % BN_N, idx / BN_N, 1.0);
      placed++;
    }
  }
  for (size_t it = 0; it < 64; it++) {
    size_t c = find_cluster(pat, energy, BN_SZ);
    pat[c] = 0;
    add_dot(energy, lut, BN_N, c % BN_N, c / BN_N, -1.0);
    size_t v = find_void(pat, energy, BN_SZ);
    pat[v] = 1;
    add_dot(energy, lut, BN_N, v % BN_N, v / BN_N, 1.0);
    if (c == v) break;
  }
  memcpy(saved_pat, pat, BN_SZ);
  memcpy(saved_e, energy, BN_SZ * sizeof(double));
  for (size_t s = 0; s < init_ones; s++) {
    size_t r = init_ones - 1U - s;
    size_t c = find_cluster(pat, energy, BN_SZ);
    pat[c] = 0;
    add_dot(energy, lut, BN_N, c % BN_N, c / BN_N, -1.0);
    rank[c] = (uint16_t)r;
  }
  memcpy(pat, saved_pat, BN_SZ);
  memcpy(energy, saved_e, BN_SZ * sizeof(double));
  for (size_t r = init_ones; r < BN_SZ; r++) {
    size_t v = find_void(pat, energy, BN_SZ);
    pat[v] = 1;
    add_dot(energy, lut, BN_N, v % BN_N, v / BN_N, 1.0);
    rank[v] = (uint16_t)r;
  }
  uint64_t h = FNV_OFFSET;
  for (size_t i = 0; i < BN_SZ; i++) {
    bn_mask[i] = (uint8_t)(((size_t)rank[i] * 255U) / BN_SZ);
    h = (h ^ (uint64_t)bn_mask[i]) * FNV_PRIME;
  }
  uint8_t *src = (uint8_t *)malloc(W * H);
  uint8_t *out_b = (uint8_t *)malloc(W * H);
  uint8_t *out_bn = (uint8_t *)malloc(W * H);
  for (size_t f = 0; f < FRAMES; f++) {
    for (size_t y = 0; y < H; y++)
      for (size_t x = 0; x < W; x++)
        src[y * W + x] = (uint8_t)(((x * 255U) / W + (y * 128U) / H + f * 19U) & 255U);
    halftone_tiled(src, W, H, bayer, 8, out_b);
    halftone_tiled(src, W, H, bn_mask, BN_N, out_bn);
    uint64_t wb = 0, wbn = 0, hb = FNV_OFFSET, hbn = FNV_OFFSET;
    for (size_t i = 0; i < W * H; i++) {
      if (out_b[i]) wb++;
      if (out_bn[i]) wbn++;
      hb = (hb ^ (uint64_t)out_b[i]) * FNV_PRIME;
      hbn = (hbn ^ (uint64_t)out_bn[i]) * FNV_PRIME;
    }
    h = (h ^ wb ^ wbn ^ hb ^ hbn) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0241_bayer_bluenoise_halftone checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(src);
  free(out_b);
  free(out_bn);
  return 0;
}
