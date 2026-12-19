#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  IMG_H = 224,
  IMG_W = 224,
  PATCH = 16,
  GH = 14,
  GW = 14,
  NPATCH = 196,
  NTOKS = 197,
  PDIM = 768,
  DMODEL = 384,
  ROUNDS = 2
};
static const double EPS = 1.0e-5;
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

static void build_2d_sinusoidal(double *restrict pos_sin2d) {
  const size_t half = DMODEL / 2;
  const size_t qtr = half / 2;
  const double ln10k = log(10000.0);
  const double inv_q = 1.0 / (double)qtr;
  for (size_t gy = 0; gy < GH; gy++) {
    for (size_t gx = 0; gx < GW; gx++) {
      double *row = pos_sin2d + (1 + gy * GW + gx) * DMODEL;
      for (size_t k = 0; k < qtr; k++) {
        double freq = exp((-(double)k * inv_q) * ln10k);
        double ay = (double)gy * freq, ax = (double)gx * freq;
        row[k * 2] = sin(ay);
        row[k * 2 + 1] = cos(ay);
        row[half + k * 2] = sin(ax);
        row[half + k * 2 + 1] = cos(ax);
      }
    }
  }
}

static void patchify(const double *restrict img, double *restrict patches) {
  const size_t plane = IMG_H * IMG_W;
  for (size_t gy = 0; gy < GH; gy++) {
    size_t y0 = gy * PATCH;
    for (size_t gx = 0; gx < GW; gx++) {
      size_t x0 = gx * PATCH;
      double *dst_p = patches + (gy * GW + gx) * PDIM;
      for (size_t c = 0; c < 3; c++) {
        const double *cp = img + c * plane;
        double *dp = dst_p + c * PATCH * PATCH;
        for (size_t dy = 0; dy < PATCH; dy++) {
          memcpy(dp + dy * PATCH, cp + (y0 + dy) * IMG_W + x0, PATCH * sizeof(double));
        }
      }
    }
  }
}

static void embed_and_norm(const double *restrict patches, const double *restrict proj_w,
                           const double *restrict proj_b, const double *restrict cls_tok,
                           const double *restrict pos_learn, const double *restrict pos_sin2d,
                           const double *restrict ln_g, const double *restrict ln_b,
                           double *restrict tokens) {
  for (size_t d = 0; d < DMODEL; d++) tokens[d] = cls_tok[d] + pos_learn[d];
  for (size_t p = 0; p < NPATCH; p++) {
    const double *ps = patches + p * PDIM;
    const size_t t_off = (p + 1) * DMODEL;
    double *tr = tokens + t_off;
    for (size_t d = 0; d < DMODEL; d++) {
      const double *wr = proj_w + d * PDIM;
      double acc = proj_b[d];
      for (size_t k = 0; k < PDIM; k++) acc += ps[k] * wr[k];
      tr[d] = acc + 0.5 * pos_sin2d[t_off + d] + pos_learn[t_off + d];
    }
  }
  const double inv_d = 1.0 / (double)DMODEL;
  for (size_t t = 0; t < NTOKS; t++) {
    double *tr = tokens + t * DMODEL;
    double sum = 0.0;
    for (size_t d = 0; d < DMODEL; d++) sum += tr[d];
    double mean = sum * inv_d;
    double vsum = 0.0;
    for (size_t d = 0; d < DMODEL; d++) {
      double diff = tr[d] - mean;
      vsum += diff * diff;
    }
    double rstd = 1.0 / sqrt(vsum * inv_d + EPS);
    for (size_t d = 0; d < DMODEL; d++) tr[d] = (tr[d] - mean) * rstd * ln_g[d] + ln_b[d];
  }
}

int main(void) {
  double *img = (double *)calloc(3 * IMG_H * IMG_W, sizeof(double));
  double *proj_w = (double *)calloc(DMODEL * PDIM, sizeof(double));
  double *proj_b = (double *)calloc(DMODEL, sizeof(double));
  double *cls_tok = (double *)calloc(DMODEL, sizeof(double));
  double *pos_learn = (double *)calloc(NTOKS * DMODEL, sizeof(double));
  double *pos_sin2d = (double *)calloc(NTOKS * DMODEL, sizeof(double));
  double *ln_g = (double *)calloc(DMODEL, sizeof(double));
  double *ln_b = (double *)calloc(DMODEL, sizeof(double));
  double *patches = (double *)calloc(NPATCH * PDIM, sizeof(double));
  double *tokens = (double *)calloc(NTOKS * DMODEL, sizeof(double));
  if (!img || !proj_w || !proj_b || !cls_tok || !pos_learn ||
      !pos_sin2d || !ln_g || !ln_b || !patches || !tokens) return 1;

  uint64_t rng = 0x6850017000001234ULL;
  for (size_t i = 0; i < 3 * IMG_H * IMG_W; i++) {
    rng = splitmix64(rng);
    img[i] = ((double)(int64_t)(rng & 255ULL) - 128.0) * (1.0 / 128.0);
  }
  for (size_t i = 0; i < DMODEL * PDIM; i++) {
    rng = splitmix64(rng);
    proj_w[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0004;
  }
  for (size_t d = 0; d < DMODEL; d++) {
    rng = splitmix64(rng); proj_b[d] = ((double)(int64_t)(rng & 255ULL) - 128.0) * 0.001;
    rng = splitmix64(rng); cls_tok[d] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.002;
    ln_g[d] = 0.9 + (double)(d % 16) * 0.01;
  }
  for (size_t i = 0; i < NTOKS * DMODEL; i++) {
    rng = splitmix64(rng);
    pos_learn[i] = ((double)(int64_t)(rng & 255ULL) - 128.0) * 0.0005;
  }
  build_2d_sinusoidal(pos_sin2d);

  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    patchify(img, patches);
    embed_and_norm(patches, proj_w, proj_b, cls_tok, pos_learn, pos_sin2d, ln_g, ln_b, tokens);
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < NTOKS * DMODEL; i++) { sum += tokens[i]; sq += tokens[i] * tokens[i]; }
    for (size_t i = 0; i < (NTOKS * DMODEL) / 79; i++) {
      checksum = fnv_u64(checksum, quantize_e4(tokens[i * 79]));
    }
    checksum = fnv_u64(checksum, quantize_e4(sum));
    checksum = fnv_u64(checksum, quantize_e4(sq));
    img[r * IMG_W + r] += 0.05;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0340_vit_patchify_pos_embed checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(img); free(proj_w); free(proj_b); free(cls_tok); free(pos_learn);
  free(pos_sin2d); free(ln_g); free(ln_b); free(patches); free(tokens);
  return 0;
}
