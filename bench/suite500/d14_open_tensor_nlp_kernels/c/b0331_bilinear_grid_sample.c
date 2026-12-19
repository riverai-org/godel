#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { CHANS = 32, IH = 64, IW = 64, IHW = 4096, OH = 64, OW = 64, OHW = 4096, ROUNDS = 10 };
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

static void build_warp_grid(double *restrict gx, double *restrict gy, double angle, double scale) {
  const double ca = cos(angle) * scale;
  const double sa = sin(angle) * scale;
  const double inv_h = 2.0 / (double)(OH - 1);
  const double inv_w = 2.0 / (double)(OW - 1);
  for (size_t y = 0; y < OH; y++) {
    double ny = (double)y * inv_h - 1.0;
    for (size_t x = 0; x < OW; x++) {
      double nx = (double)x * inv_w - 1.0;
      size_t idx = y * OW + x;
      gx[idx] = ca * nx - sa * ny + 0.04 * sin(ny * 3.0);
      gy[idx] = sa * nx + ca * ny + 0.04 * cos(nx * 3.0);
    }
  }
}

static void init_stn(double *restrict inp, double *restrict dy, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < CHANS * IHW; i++) {
    rng = splitmix64(rng);
    inp[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < CHANS * OHW; i++) {
    rng = splitmix64(rng);
    dy[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.001;
  }
}

static void bilinear_grid_sample_fwd_bwd(const double *restrict inp, const double *restrict gx,
                                         const double *restrict gy, const double *restrict dy,
                                         double *restrict out, double *restrict d_inp,
                                         double *restrict dgx, double *restrict dgy) {
  for (size_t i = 0; i < CHANS * IHW; i++) d_inp[i] = 0.0;
  const double half_w = 0.5 * (double)(IW - 1);
  const double half_h = 0.5 * (double)(IH - 1);
  for (size_t s = 0; s < OHW; s++) {
    double ix = (gx[s] + 1.0) * half_w;
    double iy = (gy[s] + 1.0) * half_h;
    int64_t x0 = (int64_t)floor(ix);
    int64_t y0 = (int64_t)floor(iy);
    int64_t x1 = x0 + 1, y1 = y0 + 1;
    double fx = ix - (double)x0, fy = iy - (double)y0;
    double w00 = (1.0 - fx) * (1.0 - fy);
    double w01 = fx * (1.0 - fy);
    double w10 = (1.0 - fx) * fy;
    double w11 = fx * fy;
    int in_y0 = (y0 >= 0 && y0 < (int64_t)IH);
    int in_y1 = (y1 >= 0 && y1 < (int64_t)IH);
    int in_x0 = (x0 >= 0 && x0 < (int64_t)IW);
    int in_x1 = (x1 >= 0 && x1 < (int64_t)IW);
    double gx_acc = 0.0, gy_acc = 0.0;
    for (size_t c = 0; c < CHANS; c++) {
      const size_t cb = c * IHW;
      double v00 = (in_y0 && in_x0) ? inp[cb + (size_t)y0 * IW + (size_t)x0] : 0.0;
      double v01 = (in_y0 && in_x1) ? inp[cb + (size_t)y0 * IW + (size_t)x1] : 0.0;
      double v10 = (in_y1 && in_x0) ? inp[cb + (size_t)y1 * IW + (size_t)x0] : 0.0;
      double v11 = (in_y1 && in_x1) ? inp[cb + (size_t)y1 * IW + (size_t)x1] : 0.0;
      const size_t oi = c * OHW + s;
      out[oi] = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
      double g = dy[oi];
      if (in_y0 && in_x0) d_inp[cb + (size_t)y0 * IW + (size_t)x0] += g * w00;
      if (in_y0 && in_x1) d_inp[cb + (size_t)y0 * IW + (size_t)x1] += g * w01;
      if (in_y1 && in_x0) d_inp[cb + (size_t)y1 * IW + (size_t)x0] += g * w10;
      if (in_y1 && in_x1) d_inp[cb + (size_t)y1 * IW + (size_t)x1] += g * w11;
      gx_acc += g * ((v01 - v00) * (1.0 - fy) + (v11 - v10) * fy);
      gy_acc += g * ((v10 - v00) * (1.0 - fx) + (v11 - v01) * fx);
    }
    dgx[s] = gx_acc * half_w;
    dgy[s] = gy_acc * half_h;
  }
}

int main(void) {
  double *inp = (double *)calloc(CHANS * IHW, sizeof(double));
  double *d_inp = (double *)calloc(CHANS * IHW, sizeof(double));
  double *dy = (double *)calloc(CHANS * OHW, sizeof(double));
  double *out = (double *)calloc(CHANS * OHW, sizeof(double));
  double *gx = (double *)calloc(OHW, sizeof(double));
  double *gy = (double *)calloc(OHW, sizeof(double));
  double *dgx = (double *)calloc(OHW, sizeof(double));
  double *dgy = (double *)calloc(OHW, sizeof(double));
  if (!inp || !d_inp || !dy || !out || !gx || !gy || !dgx || !dgy) return 1;

  init_stn(inp, dy, 0x6700621d00001234ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    double ang = 0.12 * (double)(r + 1);
    build_warp_grid(gx, gy, ang, 0.92);
    bilinear_grid_sample_fwd_bwd(inp, gx, gy, dy, out, d_inp, dgx, dgy);
    double s_out = 0.0, s_g = 0.0;
    for (size_t i = 0; i < CHANS * OHW; i++) {
      s_out += out[i];
      if (i % 83 == 0) checksum = fnv_u64(checksum, quantize_e4(out[i] + d_inp[i]));
    }
    for (size_t s = 0; s < OHW; s++) s_g += dgx[s] * dgx[s] + dgy[s] * dgy[s];
    checksum = fnv_u64(checksum, quantize_e4(s_out));
    checksum = fnv_u64(checksum, quantize_e4(s_g));
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0331_bilinear_grid_sample checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(inp); free(d_inp); free(dy); free(out); free(gx); free(gy); free(dgx); free(dgy);
  return 0;
}
