#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0190_dual_simplex_gomory`): Dual Simplex and Gomory fractional
   cutting-plane Integer Linear Programming (ILP) solver. */

enum {
  INIT_M = 10,
  MAX_CUTS = 16,
  MAX_M = 26,
  N_ORIG = 14,
  MAX_COLS = 41,
  INSTANCES = 540
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t splitmix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline double frac_part(double x) { return x - floor(x); }

static inline uint64_t quantize_e3(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double magic_f64;
  memcpy(&magic_f64, &magic_bits, sizeof(double));
  double shifted = v * 1000.0 + magic_f64;
  uint64_t bits;
  memcpy(&bits, &shifted, sizeof(uint64_t));
  return bits - magic_bits;
}

static void pivot_tab(double *restrict tab, size_t *restrict basis, size_t nrows, size_t ncols,
                      size_t leave, size_t enter) {
  double *restrict lrow = tab + leave * MAX_COLS;
  double inv_p = 1.0 / lrow[enter];
  for (size_t j = 0; j < ncols; j++) lrow[j] *= inv_p;
  lrow[enter] = 1.0;
  for (size_t i = 0; i <= nrows; i++) {
    if (i == leave) continue;
    double *restrict rrow = tab + i * MAX_COLS;
    double f = rrow[enter];
    if (f > 1.0e-12 || f < -1.0e-12) {
      for (size_t j = 0; j < ncols; j++) rrow[j] -= f * lrow[j];
      rrow[enter] = 0.0;
    }
  }
  basis[leave] = enter;
}

static void primal_simplex(double *restrict tab, size_t *restrict basis, size_t nrows,
                           size_t ncols) {
  size_t obj_base = nrows * MAX_COLS, rhs_col = ncols - 1;
  for (size_t it = 0; it < 200; it++) {
    size_t enter = rhs_col;
    double best_rc = -1.0e-9;
    for (size_t j = 0; j < rhs_col; j++) {
      if (tab[obj_base + j] < best_rc) {
        best_rc = tab[obj_base + j];
        enter = j;
      }
    }
    if (enter == rhs_col) break;
    size_t leave = nrows;
    double best_r = 1.0e30;
    for (size_t i = 0; i < nrows; i++) {
      double a = tab[i * MAX_COLS + enter];
      if (a > 1.0e-9) {
        double r = tab[i * MAX_COLS + rhs_col] / a;
        if (r < best_r - 1.0e-12) {
          best_r = r;
          leave = i;
        }
      }
    }
    if (leave == nrows) break;
    pivot_tab(tab, basis, nrows, ncols, leave, enter);
  }
}

static bool dual_simplex(double *restrict tab, size_t *restrict basis, size_t nrows, size_t ncols) {
  size_t obj_base = nrows * MAX_COLS, rhs_col = ncols - 1;
  for (size_t it = 0; it < 200; it++) {
    size_t leave = nrows;
    double min_b = -1.0e-8;
    for (size_t i = 0; i < nrows; i++) {
      double b = tab[i * MAX_COLS + rhs_col];
      if (b < min_b) {
        min_b = b;
        leave = i;
      }
    }
    if (leave == nrows) return true;
    const double *restrict lrow = tab + leave * MAX_COLS;
    size_t enter = rhs_col;
    double best_ratio = 1.0e30;
    for (size_t j = 0; j < rhs_col; j++) {
      double a = lrow[j];
      if (a < -1.0e-9) {
        double ratio = tab[obj_base + j] / (-a);
        if (ratio < best_ratio - 1.0e-12) {
          best_ratio = ratio;
          enter = j;
        }
      }
    }
    if (enter == rhs_col) return false;
    pivot_tab(tab, basis, nrows, ncols, leave, enter);
  }
  return true;
}

static void solve_gomory_ilp(uint64_t seed, double *restrict tab, size_t *restrict basis,
                             uint64_t *restrict out_ok, uint64_t *restrict out_cuts,
                             uint64_t *restrict out_objq) {
  uint64_t rng = seed;
  memset(tab, 0, (MAX_M + 1) * MAX_COLS * sizeof(double));
  size_t nrows = INIT_M, ncols = N_ORIG + INIT_M + 1, rhs0 = ncols - 1;

  for (size_t i = 0; i < INIT_M; i++) {
    size_t rbase = i * MAX_COLS;
    int64_t rsum = 0;
    for (size_t j = 0; j < N_ORIG; j++) {
      rng = splitmix64(rng);
      int64_t a = (int64_t)(rng % 6ULL);
      tab[rbase + j] = (double)a;
      rsum += a;
    }
    tab[rbase + N_ORIG + i] = 1.0;
    rng = splitmix64(rng);
    tab[rbase + rhs0] = (double)((rsum / 3) + 3 + (int64_t)(rng % 7ULL));
    basis[i] = N_ORIG + i;
  }
  for (size_t j = 0; j < N_ORIG; j++) {
    rng = splitmix64(rng);
    tab[INIT_M * MAX_COLS + j] = -(double)(2 + (int64_t)(rng % 15ULL));
  }

  primal_simplex(tab, basis, nrows, ncols);

  uint64_t cuts = 0;
  bool feas = true;
  for (size_t cut = 0; cut < MAX_CUTS; cut++) {
    size_t cur_rhs = ncols - 1;
    size_t best_row = nrows;
    double best_dist = 1.0e-5;
    for (size_t i = 0; i < nrows; i++) {
      if (basis[i] < N_ORIG) {
        double f = frac_part(tab[i * MAX_COLS + cur_rhs]);
        double d = f < 1.0 - f ? f : 1.0 - f;
        if (d > best_dist) {
          best_dist = d;
          best_row = i;
        }
      }
    }
    if (best_row == nrows) break;
    size_t new_row = nrows, new_slack = cur_rhs, new_rhs = cur_rhs + 1;
    for (size_t j = 0; j < cur_rhs; j++) {
      tab[(new_row + 1) * MAX_COLS + j] = tab[new_row * MAX_COLS + j];
    }
    tab[(new_row + 1) * MAX_COLS + new_slack] = 0.0;
    tab[(new_row + 1) * MAX_COLS + new_rhs] = tab[new_row * MAX_COLS + cur_rhs];
    for (size_t i = 0; i < new_row; i++) {
      tab[i * MAX_COLS + new_rhs] = tab[i * MAX_COLS + cur_rhs];
      tab[i * MAX_COLS + new_slack] = 0.0;
    }
    const double *restrict src = tab + best_row * MAX_COLS;
    double *restrict dst = tab + new_row * MAX_COLS;
    for (size_t j = 0; j < cur_rhs; j++) {
      double fj = frac_part(src[j]);
      dst[j] = (fj > 1.0e-9 && fj < 1.0 - 1.0e-9) ? -fj : 0.0;
    }
    dst[new_slack] = 1.0;
    dst[new_rhs] = -frac_part(src[new_rhs]);
    basis[new_row] = new_slack;
    nrows++;
    ncols++;
    cuts++;
    if (!dual_simplex(tab, basis, nrows, ncols)) {
      feas = false;
      break;
    }
  }
  *out_ok = feas ? 1ULL : 0ULL;
  *out_cuts = cuts;
  *out_objq = quantize_e3(tab[nrows * MAX_COLS + (ncols - 1)]);
}

int main(void) {
  double *tab = (double *)calloc((MAX_M + 1) * MAX_COLS, sizeof(double));
  size_t *basis = (size_t *)calloc(MAX_M, sizeof(size_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x376055aa1122ccddULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    uint64_t ok = 0, cuts = 0, objq = 0;
    solve_gomory_ilp(seed, tab, basis, &ok, &cuts, &objq);
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, ok), cuts), objq);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0190_dual_simplex_gomory checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(tab);
  free(basis);
  return 0;
}
