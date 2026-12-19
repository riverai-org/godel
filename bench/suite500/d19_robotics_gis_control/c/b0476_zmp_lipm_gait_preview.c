#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { PREVIEW_N = 160, SIM_STEPS = 1200 };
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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(mb);
  return (int64_t)(f64_to_bits(sh) - mb);
}

static inline uint64_t quantize(double v, double scale) {
  return (uint64_t)round_nearest_i64(v * scale);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static double compute_preview_gains(double dt, double zc, double q_e, double r_u,
                                    double *restrict gx, double *restrict gp) {
  double hdt2 = 0.5 * dt * dt, t3 = dt * dt * dt * 0.16666666666666666;
  double c2 = -zc / 9.81;
  double aa[16] = {1.0, 1.0, dt, hdt2 + c2,
                   0.0, 1.0, dt, hdt2,
                   0.0, 0.0, 1.0, dt,
                   0.0, 0.0, 0.0, 1.0};
  double ba[4] = {t3 + c2 * dt, t3, hdt2, dt};
  double p[16] = {0};
  p[0] = q_e;
  double pa[16], pb[4], k_vec[4], p_next[16];
  for (size_t it = 0; it < 320; it++) {
    for (size_t i = 0; i < 4; i++) {
      double sb = 0.0;
      for (size_t m = 0; m < 4; m++) sb += p[i * 4 + m] * ba[m];
      pb[i] = sb;
      for (size_t j = 0; j < 4; j++) {
        double sa = 0.0;
        for (size_t m = 0; m < 4; m++) sa += p[i * 4 + m] * aa[m * 4 + j];
        pa[i * 4 + j] = sa;
      }
    }
    double denom = r_u;
    for (size_t i = 0; i < 4; i++) denom += ba[i] * pb[i];
    double inv_d = 1.0 / denom;
    for (size_t j = 0; j < 4; j++) {
      double btpa = 0.0;
      for (size_t i = 0; i < 4; i++) btpa += ba[i] * pa[i * 4 + j];
      k_vec[j] = btpa * inv_d;
    }
    for (size_t i = 0; i < 4; i++)
      for (size_t j = 0; j < 4; j++) {
        double s = (i == 0 && j == 0) ? q_e : 0.0;
        for (size_t m = 0; m < 4; m++) s += aa[m * 4 + i] * (pa[m * 4 + j] - pb[m] * k_vec[j]);
        p_next[i * 4 + j] = s;
      }
    double max_d = 0.0;
    for (size_t i = 0; i < 4; i++)
      for (size_t j = 0; j < 4; j++) {
        double sym = 0.5 * (p_next[i * 4 + j] + p_next[j * 4 + i]);
        double df = fabs(sym - p[i * 4 + j]);
        if (df > max_d) max_d = df;
        p[i * 4 + j] = sym;
      }
    if (max_d < 1.0e-11) break;
  }
  double gi = k_vec[0];
  gx[0] = k_vec[1]; gx[1] = k_vec[2]; gx[2] = k_vec[3];
  double ac[16];
  for (size_t i = 0; i < 4; i++)
    for (size_t j = 0; j < 4; j++) ac[i * 4 + j] = aa[i * 4 + j] - ba[i] * k_vec[j];
  double denom = r_u;
  for (size_t i = 0; i < 4; i++) {
    double sb = 0.0;
    for (size_t m = 0; m < 4; m++) sb += p[i * 4 + m] * ba[m];
    denom += ba[i] * sb;
  }
  double inv_d = 1.0 / denom;
  double x_vec[4], x_next[4];
  for (size_t i = 0; i < 4; i++) {
    double s = 0.0;
    for (size_t m = 0; m < 4; m++) s -= ac[m * 4 + i] * p[m * 4 + 0];
    x_vec[i] = s;
  }
  gp[0] = -gi;
  for (size_t j = 1; j < PREVIEW_N; j++) {
    double btx = 0.0;
    for (size_t i = 0; i < 4; i++) btx += ba[i] * x_vec[i];
    gp[j] = inv_d * btx;
    for (size_t i = 0; i < 4; i++) {
      double s = 0.0;
      for (size_t m = 0; m < 4; m++) s += ac[m * 4 + i] * x_vec[m];
      x_next[i] = s;
    }
    memcpy(x_vec, x_next, sizeof(x_vec));
  }
  return gi;
}

static void simulate_gait(double dt, double zc, double gi, const double *restrict gx,
                          const double *restrict gp, const double *restrict ref_x,
                          const double *restrict ref_y, double *restrict cx_out,
                          double *restrict cy_out, double *restrict rms_out) {
  double c2 = -zc / 9.81, hdt2 = 0.5 * dt * dt, t3 = dt * dt * dt * 0.16666666666666666;
  double cx = 0, vx = 0, ax = 0, cy = 0, vy = 0, ay = 0, sum_ex = 0, sum_ey = 0, rms_acc = 0;
  for (size_t k = 0; k < SIM_STEPS; k++) {
    double ex = (cx + c2 * ax) - ref_x[k], ey = (cy + c2 * ay) - ref_y[k];
    sum_ex += ex; sum_ey += ey;
    rms_acc += ex * ex + ey * ey;
    double pvx = 0.0, pvy = 0.0;
    for (size_t j = 0; j < PREVIEW_N; j++) {
      pvx += gp[j] * ref_x[k + j];
      pvy += gp[j] * ref_y[k + j];
    }
    double ux = -gi * sum_ex - (gx[0] * cx + gx[1] * vx + gx[2] * ax) - pvx;
    double uy = -gi * sum_ey - (gx[0] * cy + gx[1] * vy + gx[2] * ay) - pvy;
    cx += vx * dt + ax * hdt2 + ux * t3; vx += ax * dt + ux * hdt2; ax += ux * dt;
    cy += vy * dt + ay * hdt2 + uy * t3; vy += ay * dt + uy * hdt2; ay += uy * dt;
  }
  *cx_out = cx; *cy_out = cy; *rms_out = sqrt(rms_acc / (double)SIM_STEPS);
}

static uint64_t run_zmp_bench(size_t gaits) {
  double gx[3], gp[PREVIEW_N], ref_x[SIM_STEPS + PREVIEW_N], ref_y[SIM_STEPS + PREVIEW_N];
  uint64_t h = FNV_OFFSET;
  for (size_t g_i = 0; g_i < gaits; g_i++) {
    double zc = 0.72 + 0.02 * (double)(int64_t)(g_i % 6);
    double stride = 0.24 + 0.02 * (double)(int64_t)(g_i % 5);
    double gi = compute_preview_gains(0.01, zc, 1.0, 1.0e-6, gx, gp);
    for (size_t k = 0; k < SIM_STEPS + PREVIEW_N; k++) {
      size_t s = k / 80;
      ref_x[k] = s == 0 ? 0.0 : (double)(int64_t)(s - 1) * stride;
      ref_y[k] = s == 0 ? 0.0 : ((s % 2 == 1) ? 0.09 : -0.09);
    }
    double cx = 0, cy = 0, rms = 0;
    simulate_gait(0.01, zc, gi, gx, gp, ref_x, ref_y, &cx, &cy, &rms);
    h = fnv_u64(h, quantize(cx, 1000.0) ^ quantize(cy, 1000.0));
    h = fnv_u64(h, quantize(rms, 100000.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_zmp_bench(48);
  uint64_t t1 = clock_ns();
  printf("RESULT b0476_zmp_lipm_gait_preview checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
