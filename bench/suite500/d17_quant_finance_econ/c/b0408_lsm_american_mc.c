#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PATHS = 8192, STEPS = 24, CASES = 8 };
static const double TWO_PI = 6.283185307179586;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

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
  const uint64_t mb = 0x4338000000000000ULL;
  double sh = v * 10000.0 + f64_of_bits(mb);
  return f64_to_bits(sh) - mb;
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double u01(uint64_t r) {
  return ((double)(int64_t)((r >> 16) & 0x3fffffffULL) + 0.5) * 9.313225746154785e-10;
}

static inline void solve_3x3(double a00, double a01, double a02, double a11, double a12, double a22,
                             double y0, double y1, double y2, double *b0, double *b1, double *b2) {
  double d00 = a00 + 1e-9, d11 = a11 + 1e-9, d22 = a22 + 1e-9;
  double c00 = d11 * d22 - a12 * a12;
  double c01 = a02 * a12 - a01 * d22;
  double c02 = a01 * a12 - a02 * d11;
  double det = d00 * c00 + a01 * c01 + a02 * c02;
  if (fabs(det) < 1e-18) {
    *b0 = y0 / d00;
    *b1 = 0.0;
    *b2 = 0.0;
    return;
  }
  *b0 = (y0 * c00 + y1 * c01 + y2 * c02) / det;
  double c11 = d00 * d22 - a02 * a02;
  double c12 = a01 * a02 - d00 * a12;
  *b1 = (y0 * c01 + y1 * c11 + y2 * c12) / det;
  double c22 = d00 * d11 - a01 * a01;
  *b2 = (y0 * c02 + y1 * c12 + y2 * c22) / det;
}

static void lsm_american_put(double spot, double strike, double r, double vol, double t,
                             size_t n_paths, size_t n_steps, uint64_t seed, double *restrict grid,
                             double *restrict cf, double *mean_out, double *se_out,
                             uint64_t *ex_out) {
  double dt = t / (double)n_steps;
  double drift = (r - 0.5 * vol * vol) * dt;
  double sig_dt = vol * sqrt(dt);
  double disc = exp(-r * dt);
  size_t half = n_paths / 2;
  uint64_t rng = seed;
  for (size_t p = 0; p < half; p++) {
    double s_pos = spot, s_neg = spot;
    size_t p0 = 2 * p, p1 = p0 + 1;
    size_t k = 0;
    while (k < n_steps) {
      rng = splitmix64(rng);
      double u1 = u01(rng);
      rng = splitmix64(rng);
      double u2 = u01(rng);
      double rad = sqrt(-2.0 * log(u1));
      double ang = TWO_PI * u2;
      double z0 = rad * cos(ang);
      double z1 = rad * sin(ang);
      s_pos *= exp(drift + sig_dt * z0);
      s_neg *= exp(drift - sig_dt * z0);
      grid[k * n_paths + p0] = s_pos;
      grid[k * n_paths + p1] = s_neg;
      k++;
      if (k < n_steps) {
        s_pos *= exp(drift + sig_dt * z1);
        s_neg *= exp(drift - sig_dt * z1);
        grid[k * n_paths + p0] = s_pos;
        grid[k * n_paths + p1] = s_neg;
        k++;
      }
    }
  }
  size_t last_row = (n_steps - 1) * n_paths;
  for (size_t p = 0; p < n_paths; p++) cf[p] = fmax(strike - grid[last_row + p], 0.0);

  double inv_k = 1.0 / strike;
  uint64_t ex_count = 0;
  for (size_t rev = 1; rev < n_steps; rev++) {
    size_t step = n_steps - 1 - rev;
    const double *row = grid + step * n_paths;
    double a00 = 0.0, a01 = 0.0, a02 = 0.0, a11 = 0.0, a12 = 0.0, a22 = 0.0;
    double y0 = 0.0, y1 = 0.0, y2 = 0.0;
    for (size_t p = 0; p < n_paths; p++) {
      double disc_cf = cf[p] * disc;
      cf[p] = disc_cf;
      double s = row[p];
      if (s < strike) {
        double x = s * inv_k;
        double x2 = x * x;
        a00 += 1.0;
        a01 += x;
        a02 += x2;
        a11 += x2;
        a12 += x2 * x;
        a22 += x2 * x2;
        y0 += disc_cf;
        y1 += x * disc_cf;
        y2 += x2 * disc_cf;
      }
    }
    if (a00 >= 4.0) {
      double b0, b1, b2;
      solve_3x3(a00, a01, a02, a11, a12, a22, y0, y1, y2, &b0, &b1, &b2);
      for (size_t p = 0; p < n_paths; p++) {
        double s = row[p];
        if (s < strike) {
          double x = s * inv_k;
          double cont = b0 + x * (b1 + x * b2);
          double imm = strike - s;
          if (imm > cont) {
            cf[p] = imm;
            ex_count++;
          }
        }
      }
    }
  }
  double sum = 0.0, sum_sq = 0.0;
  for (size_t p = 0; p < n_paths; p++) {
    double v = cf[p] * disc;
    sum += v;
    sum_sq += v * v;
  }
  double nf = (double)n_paths;
  double mean = sum / nf;
  double var_est = fmax(sum_sq / nf - mean * mean, 0.0);
  *mean_out = mean;
  *se_out = sqrt(var_est / nf);
  *ex_out = ex_count;
}

int main(void) {
  double *grid = (double *)malloc(sizeof(double) * PATHS * STEPS);
  double *cf = (double *)malloc(sizeof(double) * PATHS);

  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t c = 0; c < CASES; c++) {
    double cf_i = (double)c;
    double mean, se;
    uint64_t ex;
    lsm_american_put(36.0 + cf_i * 2.0, 40.0, 0.04 + cf_i * 0.005, 0.20 + cf_i * 0.03,
                     1.0 + cf_i * 0.25, PATHS, STEPS,
                     0x81215a0000000001ULL + (uint64_t)c * 0x9e3779b97f4a7c15ULL, grid, cf, &mean,
                     &se, &ex);
    h = fnv_u64(h, quantize_e4(mean));
    h = fnv_u64(h, quantize_e4(se * 100.0));
    h = fnv_u64(h, ex);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0408_lsm_american_mc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(grid);
  free(cf);
  return 0;
}
