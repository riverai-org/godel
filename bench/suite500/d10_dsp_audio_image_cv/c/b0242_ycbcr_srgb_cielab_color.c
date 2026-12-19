#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { W = 192, H = 192, FRAMES = 3 };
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

static inline double cbrt_pos(double x) {
  if (x <= 0.0) return 0.0;
  double y = exp(log(x) * 0.3333333333333333);
  for (int i = 0; i < 3; i++) y = (2.0 * y + x / (y * y)) * 0.3333333333333333;
  return y;
}

static inline uint8_t lin_to_srgb(double c) {
  if (c < 0.0) c = 0.0;
  if (c > 1.0) c = 1.0;
  double s = (c <= 0.0031308) ? (12.92 * c) : (1.055 * exp(log(c) / 2.4) - 0.055);
  return clamp_u8(s * 255.0);
}

static inline double lab_f(double t) {
  return (t > 0.008856451679035631) ? cbrt_pos(t)
                                    : (7.787037037037037 * t + 0.13793103448275862);
}

static inline double lab_finv(double t) {
  return (t > 0.20689655172413793) ? (t * t * t)
                                   : ((t - 0.13793103448275862) / 7.787037037037037);
}

static inline uint8_t clamp_i32_u8(int32_t v) {
  return (v < 0) ? 0 : ((v > 255) ? 255 : (uint8_t)v);
}

int main(void) {
  uint64_t t0 = clock_ns();
  double srgb_to_lin[256];
  for (size_t i = 0; i < 256; i++) {
    double c = (double)i / 255.0;
    srgb_to_lin[i] = (c <= 0.04045) ? (c / 12.92) : exp(2.4 * log((c + 0.055) / 1.055));
  }
  uint64_t h = FNV_OFFSET;
  for (size_t f = 0; f < FRAMES; f++) {
    double de_sum = 0.0, lab_sum = 0.0;
    uint64_t ycc_err = 0;
    for (size_t y = 0; y < H; y++) {
      for (size_t x = 0; x < W; x++) {
        uint8_t pr = (uint8_t)((x + f * 17U) & 255U);
        uint8_t pg = (uint8_t)((y + f * 29U) & 255U);
        uint8_t pb = (uint8_t)(((x ^ y) + f * 43U) & 255U);
        int32_t ri = pr, gi = pg, bi = pb;
        uint8_t yy = clamp_i32_u8((218 * ri + 732 * gi + 74 * bi + 512) >> 10);
        uint8_t cb = clamp_i32_u8(128 + ((-117 * ri - 395 * gi + 512 * bi + 512) >> 10));
        uint8_t cr = clamp_i32_u8(128 + ((512 * ri - 465 * gi - 47 * bi + 512) >> 10));
        int32_t yi = yy, cbi = (int32_t)cb - 128, cri = (int32_t)cr - 128;
        uint8_t rr = clamp_i32_u8(yi + ((1613 * cri + 512) >> 10));
        uint8_t rg = clamp_i32_u8(yi + ((-192 * cbi - 479 * cri + 512) >> 10));
        uint8_t rb = clamp_i32_u8(yi + ((1900 * cbi + 512) >> 10));
        int32_t dr1 = ri - rr, dg1 = gi - rg, db1 = bi - rb;
        ycc_err += (uint64_t)((dr1 < 0 ? -dr1 : dr1) + (dg1 < 0 ? -dg1 : dg1) +
                              (db1 < 0 ? -db1 : db1));
        double rl = srgb_to_lin[pr], gl = srgb_to_lin[pg], bl = srgb_to_lin[pb];
        double fx = lab_f((0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047);
        double fy = lab_f(0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl);
        double fz = lab_f((0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883);
        double l1 = 116.0 * fy - 16.0, a1 = 500.0 * (fx - fy), b1 = 200.0 * (fy - fz);
        double fy2 = (l1 + 16.0) / 116.0;
        double x2 = 0.95047 * lab_finv(fy2 + (a1 * 1.05) * 0.002);
        double y2 = lab_finv(fy2);
        double z2 = 1.08883 * lab_finv(fy2 - (b1 * 0.95) * 0.005);
        uint8_t lr = lin_to_srgb(3.2404542 * x2 - 1.5371385 * y2 - 0.4985314 * z2);
        uint8_t lg = lin_to_srgb(-0.9692660 * x2 + 1.8760108 * y2 + 0.0415560 * z2);
        uint8_t lb = lin_to_srgb(0.0556434 * x2 - 0.2040259 * y2 + 1.0572252 * z2);
        double rl3 = srgb_to_lin[lr], gl3 = srgb_to_lin[lg], bl3 = srgb_to_lin[lb];
        double fx3 = lab_f((0.4124564 * rl3 + 0.3575761 * gl3 + 0.1804375 * bl3) / 0.95047);
        double fy3 = lab_f(0.2126729 * rl3 + 0.7151522 * gl3 + 0.0721750 * bl3);
        double fz3 = lab_f((0.0193339 * rl3 + 0.1191920 * gl3 + 0.9503041 * bl3) / 1.08883);
        double dl = (116.0 * fy3 - 16.0) - l1, da = 500.0 * (fx3 - fy3) - a1,
               db = 200.0 * (fy3 - fz3) - b1;
        de_sum += sqrt(dl * dl + da * da + db * db);
        lab_sum += l1 + fabs(a1) + fabs(b1);
      }
    }
    h = (h ^ ycc_err ^ q_i64(lab_sum, 0.1) ^ q_i64(de_sum, 0.1)) * FNV_PRIME;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0242_ycbcr_srgb_cielab_color checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
