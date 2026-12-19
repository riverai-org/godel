#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 512, NC = 4, NCELLS = 64, STEPS = 45, EMPTY = 1000000 };
static const double BOX_L = 10.4, RCUT2 = 6.25;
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
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double sh = x + f64_of_bits(magic_bits);
  return (int64_t)(f64_to_bits(sh) - magic_bits);
}

static inline uint64_t quantize_e4(double v) { return (uint64_t)round_nearest_i64(v * 10000.0); }
static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline double wrap_box(double x, double l) {
  if (x < 0.0) x += l;
  if (x >= l) x -= l;
  if (x < 0.0) return 0.0;
  if (x >= l) return l - 1.0e-12;
  return x;
}

static inline double min_image(double d, double l, double hl) {
  if (d > hl) return d - l;
  if (d < -hl) return d + l;
  return d;
}

static inline size_t cell_idx_1d(double x, size_t nc, double inv_cell) {
  int64_t k = round_nearest_i64(x * inv_cell - 0.5);
  if (k < 0) return 0;
  if ((size_t)k >= nc) return nc - 1;
  return (size_t)k;
}

static void init_lj_atoms(double *restrict x, double *restrict y, double *restrict z,
                          double *restrict vx, double *restrict vy, double *restrict vz,
                          size_t m, double box_l) {
  double sp = box_l / (double)m;
  size_t n = m * m * m, idx = 0;
  double svx = 0.0, svy = 0.0, svz = 0.0;
  for (size_t iz = 0; iz < m; iz++) {
    for (size_t iy = 0; iy < m; iy++) {
      for (size_t ix = 0; ix < m; ix++) {
        double jx = (double)((int64_t)((idx * 13 + 5) % 19) - 9) * 0.008;
        double jy = (double)((int64_t)((idx * 29 + 7) % 19) - 9) * 0.008;
        double jz = (double)((int64_t)((idx * 41 + 11) % 19) - 9) * 0.008;
        x[idx] = wrap_box(((double)ix + 0.5) * sp + jx, box_l);
        y[idx] = wrap_box(((double)iy + 0.5) * sp + jy, box_l);
        z[idx] = wrap_box(((double)iz + 0.5) * sp + jz, box_l);
        double v0 = (double)((int64_t)((idx * 37 + 3) % 41) - 20) * 0.025;
        double v1 = (double)((int64_t)((idx * 53 + 17) % 41) - 20) * 0.025;
        double v2 = (double)((int64_t)((idx * 71 + 23) % 41) - 20) * 0.025;
        vx[idx] = v0; vy[idx] = v1; vz[idx] = v2;
        svx += v0; svy += v1; svz += v2;
        idx++;
      }
    }
  }
  double inv_n = 1.0 / (double)n;
  for (size_t i = 0; i < n; i++) {
    vx[i] -= svx * inv_n; vy[i] -= svy * inv_n; vz[i] -= svz * inv_n;
  }
}

static double compute_lj_forces(const double *restrict x, const double *restrict y,
                                const double *restrict z, double *restrict fx,
                                double *restrict fy, double *restrict fz,
                                size_t *restrict head, size_t *restrict next,
                                size_t n, size_t nc, double box_l) {
  size_t ncells = nc * nc * nc;
  for (size_t c = 0; c < ncells; c++) head[c] = EMPTY;
  double inv_cell = (double)nc / box_l, hl = 0.5 * box_l;
  for (size_t i = 0; i < n; i++) {
    fx[i] = 0.0; fy[i] = 0.0; fz[i] = 0.0;
    size_t cx = cell_idx_1d(x[i], nc, inv_cell);
    size_t cy = cell_idx_1d(y[i], nc, inv_cell);
    size_t cz = cell_idx_1d(z[i], nc, inv_cell);
    size_t cell = (cz * nc + cy) * nc + cx;
    next[i] = head[cell];
    head[cell] = i;
  }
  double ir2_cut = 1.0 / RCUT2, ir6_cut = ir2_cut * ir2_cut * ir2_cut;
  double e_shift = 4.0 * ir6_cut * (ir6_cut - 1.0);
  double pe = 0.0;
  for (size_t i = 0; i < n; i++) {
    double xi = x[i], yi = y[i], zi = z[i];
    size_t cx = cell_idx_1d(xi, nc, inv_cell);
    size_t cy = cell_idx_1d(yi, nc, inv_cell);
    size_t cz = cell_idx_1d(zi, nc, inv_cell);
    double fxi = 0.0, fyi = 0.0, fzi = 0.0;
    for (size_t dz = 0; dz < 3; dz++) {
      size_t nz = (cz + nc + dz - 1) % nc;
      for (size_t dy = 0; dy < 3; dy++) {
        size_t ny = (cy + nc + dy - 1) % nc;
        for (size_t dx = 0; dx < 3; dx++) {
          size_t nx = (cx + nc + dx - 1) % nc;
          for (size_t j = head[(nz * nc + ny) * nc + nx]; j < n; j = next[j]) {
            if (j != i) {
              double rdx = min_image(xi - x[j], box_l, hl);
              double rdy = min_image(yi - y[j], box_l, hl);
              double rdz = min_image(zi - z[j], box_l, hl);
              double r2 = rdx * rdx + rdy * rdy + rdz * rdz;
              if (r2 < RCUT2 && r2 > 1.0e-6) {
                double ir2 = 1.0 / r2, ir6 = ir2 * ir2 * ir2;
                double fmag = 24.0 * ir2 * ir6 * (2.0 * ir6 - 1.0);
                fxi += fmag * rdx; fyi += fmag * rdy; fzi += fmag * rdz;
                if (j > i) pe += 4.0 * ir6 * (ir6 - 1.0) - e_shift;
              }
            }
          }
        }
      }
    }
    fx[i] = fxi; fy[i] = fyi; fz[i] = fzi;
  }
  return pe;
}

int main(void) {
  double *x = (double *)calloc(N, sizeof(double));
  double *y = (double *)calloc(N, sizeof(double));
  double *z = (double *)calloc(N, sizeof(double));
  double *vx = (double *)calloc(N, sizeof(double));
  double *vy = (double *)calloc(N, sizeof(double));
  double *vz = (double *)calloc(N, sizeof(double));
  double *fx = (double *)calloc(N, sizeof(double));
  double *fy = (double *)calloc(N, sizeof(double));
  double *fz = (double *)calloc(N, sizeof(double));
  size_t *head = (size_t *)calloc(NCELLS, sizeof(size_t));
  size_t *next = (size_t *)calloc(N, sizeof(size_t));
  const double dt = 0.004, hdt = 0.5 * dt;
  uint64_t t0 = clock_ns();
  init_lj_atoms(x, y, z, vx, vy, vz, 8, BOX_L);
  double pe = compute_lj_forces(x, y, z, fx, fy, fz, head, next, N, NC, BOX_L);
  for (size_t s = 0; s < STEPS; s++) {
    for (size_t i = 0; i < N; i++) {
      vx[i] += hdt * fx[i]; vy[i] += hdt * fy[i]; vz[i] += hdt * fz[i];
      x[i] = wrap_box(x[i] + dt * vx[i], BOX_L);
      y[i] = wrap_box(y[i] + dt * vy[i], BOX_L);
      z[i] = wrap_box(z[i] + dt * vz[i], BOX_L);
    }
    pe = compute_lj_forces(x, y, z, fx, fy, fz, head, next, N, NC, BOX_L);
    for (size_t i = 0; i < N; i++) {
      vx[i] += hdt * fx[i]; vy[i] += hdt * fy[i]; vz[i] += hdt * fz[i];
    }
  }
  double ke = 0.0;
  for (size_t i = 0; i < N; i++) ke += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
  uint64_t h = fnv_u64(FNV_OFFSET, quantize_e4(ke));
  h = fnv_u64(h, quantize_e4(pe));
  for (size_t i = 0; i < N; i += 13) {
    h = fnv_u64(h, quantize_e4(x[i]));
    h = fnv_u64(h, quantize_e4(y[i]));
    h = fnv_u64(h, quantize_e4(z[i]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0209_lj_md_verlet_cell checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(x); free(y); free(z); free(vx); free(vy); free(vz);
  free(fx); free(fy); free(fz); free(head); free(next);
  return 0;
}
