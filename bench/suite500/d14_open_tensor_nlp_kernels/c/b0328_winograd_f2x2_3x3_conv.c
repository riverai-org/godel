#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  CIN = 32,
  COUT = 64,
  H_OUT = 32,
  W_OUT = 32,
  H_IN = 34,
  W_IN = 34,
  TH = 16,
  TW = 16,
  NTILES = 256,
  ROUNDS = 4
};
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

static inline uint64_t quantize_e3(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 1000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void init_wino(double *restrict x, double *restrict g, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < CIN * H_IN * W_IN; i++) {
    rng = splitmix64(rng);
    x[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0022;
  }
  for (size_t i = 0; i < COUT * CIN * 9; i++) {
    rng = splitmix64(rng);
    g[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0014;
  }
}

static void transform_filters(const double *restrict g, double *restrict u_buf) {
  double tmp[12];
  for (size_t k = 0; k < COUT; k++) {
    for (size_t c = 0; c < CIN; c++) {
      const double *gp = g + (k * CIN + c) * 9;
      for (size_t j = 0; j < 3; j++) {
        double g0 = gp[j], g1 = gp[3 + j], g2 = gp[6 + j];
        tmp[j] = g0;
        tmp[3 + j] = 0.5 * (g0 + g1 + g2);
        tmp[6 + j] = 0.5 * (g0 - g1 + g2);
        tmp[9 + j] = g2;
      }
      size_t kc = k * CIN + c;
      for (size_t i = 0; i < 4; i++) {
        double t0 = tmp[i * 3], t1 = tmp[i * 3 + 1], t2 = tmp[i * 3 + 2];
        u_buf[(i * 4) * COUT * CIN + kc] = t0;
        u_buf[(i * 4 + 1) * COUT * CIN + kc] = 0.5 * (t0 + t1 + t2);
        u_buf[(i * 4 + 2) * COUT * CIN + kc] = 0.5 * (t0 - t1 + t2);
        u_buf[(i * 4 + 3) * COUT * CIN + kc] = t2;
      }
    }
  }
}

static void transform_input(const double *restrict x, double *restrict v_buf) {
  double t[16];
  for (size_t c = 0; c < CIN; c++) {
    const double *xc = x + c * H_IN * W_IN;
    for (size_t ty = 0; ty < TH; ty++) {
      size_t y0 = ty * 2;
      for (size_t tx = 0; tx < TW; tx++) {
        size_t x0 = tx * 2;
        size_t tile = ty * TW + tx;
        for (size_t j = 0; j < 4; j++) {
          double d0 = xc[y0 * W_IN + x0 + j];
          double d1 = xc[(y0 + 1) * W_IN + x0 + j];
          double d2 = xc[(y0 + 2) * W_IN + x0 + j];
          double d3 = xc[(y0 + 3) * W_IN + x0 + j];
          t[j] = d0 - d2;
          t[4 + j] = d1 + d2;
          t[8 + j] = d2 - d1;
          t[12 + j] = d1 - d3;
        }
        size_t ct = c * NTILES + tile;
        for (size_t i = 0; i < 4; i++) {
          double r0 = t[i * 4], r1 = t[i * 4 + 1], r2 = t[i * 4 + 2], r3 = t[i * 4 + 3];
          v_buf[(i * 4) * CIN * NTILES + ct] = r0 - r2;
          v_buf[(i * 4 + 1) * CIN * NTILES + ct] = r1 + r2;
          v_buf[(i * 4 + 2) * CIN * NTILES + ct] = r2 - r1;
          v_buf[(i * 4 + 3) * CIN * NTILES + ct] = r1 - r3;
        }
      }
    }
  }
}

static void winograd_gemm_inverse(const double *restrict u_buf, const double *restrict v_buf,
                                  double *restrict m_buf, double *restrict out) {
  for (size_t p = 0; p < 16; p++) {
    const double *up = u_buf + p * COUT * CIN;
    const double *vp = v_buf + p * CIN * NTILES;
    double *mp = m_buf + p * COUT * NTILES;
    for (size_t k = 0; k < COUT; k++) {
      const double *uk = up + k * CIN;
      double *mk = mp + k * NTILES;
      for (size_t ti = 0; ti < NTILES; ti++) mk[ti] = 0.0;
      for (size_t c = 0; c < CIN; c++) {
        double uval = uk[c];
        const double *vc = vp + c * NTILES;
        for (size_t ti = 0; ti < NTILES; ti += 4) {
          mk[ti] += uval * vc[ti];
          mk[ti + 1] += uval * vc[ti + 1];
          mk[ti + 2] += uval * vc[ti + 2];
          mk[ti + 3] += uval * vc[ti + 3];
        }
      }
    }
  }
  double mloc[16], tmp[8];
  for (size_t k = 0; k < COUT; k++) {
    double *ok = out + k * H_OUT * W_OUT;
    for (size_t ty = 0; ty < TH; ty++) {
      for (size_t tx = 0; tx < TW; tx++) {
        size_t ti = ty * TW + tx;
        size_t kt = k * NTILES + ti;
        for (size_t p = 0; p < 16; p++) mloc[p] = m_buf[p * COUT * NTILES + kt];
        for (size_t j = 0; j < 4; j++) {
          tmp[j] = mloc[j] + mloc[4 + j] + mloc[8 + j];
          tmp[4 + j] = mloc[4 + j] - mloc[8 + j] - mloc[12 + j];
        }
        size_t oy = ty * 2, ox = tx * 2;
        ok[oy * W_OUT + ox] = tmp[0] + tmp[1] + tmp[2];
        ok[oy * W_OUT + ox + 1] = tmp[1] - tmp[2] - tmp[3];
        ok[(oy + 1) * W_OUT + ox] = tmp[4] + tmp[5] + tmp[6];
        ok[(oy + 1) * W_OUT + ox + 1] = tmp[5] - tmp[6] - tmp[7];
      }
    }
  }
}

int main(void) {
  double *x = (double *)calloc(CIN * H_IN * W_IN, sizeof(double));
  double *g = (double *)calloc(COUT * CIN * 9, sizeof(double));
  double *u_buf = (double *)calloc(16 * COUT * CIN, sizeof(double));
  double *v_buf = (double *)calloc(16 * CIN * NTILES, sizeof(double));
  double *m_buf = (double *)calloc(16 * COUT * NTILES, sizeof(double));
  double *out = (double *)calloc(COUT * H_OUT * W_OUT, sizeof(double));
  if (!x || !g || !u_buf || !v_buf || !m_buf || !out) return 1;

  init_wino(x, g, 0x6650a1a000002468ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    transform_filters(g, u_buf);
    transform_input(x, v_buf);
    winograd_gemm_inverse(u_buf, v_buf, m_buf, out);
    double sum = 0.0, sq = 0.0;
    const size_t hw = H_OUT * W_OUT;
    for (size_t i = 0; i < COUT * hw; i++) {
      double v = out[i];
      sum += v;
      sq += v * v;
    }
    for (size_t k = 0; k < COUT; k++) {
      double ksum = 0.0;
      const double *row = out + k * hw;
      for (size_t i = 0; i < hw; i++) ksum += row[i];
      checksum = fnv_u64(checksum, quantize_e3(ksum));
    }
    checksum = fnv_u64(checksum, quantize_e3(sum));
    checksum = fnv_u64(checksum, quantize_e3(sq));
    double delta = (double)(r + 1) * 0.002;
    for (size_t c = 0; c < CIN; c++) x[c * H_IN * W_IN + W_IN + 1] += delta;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0328_winograd_f2x2_3x3_conv checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(g); free(u_buf); free(v_buf); free(m_buf); free(out);
  return 0;
}
