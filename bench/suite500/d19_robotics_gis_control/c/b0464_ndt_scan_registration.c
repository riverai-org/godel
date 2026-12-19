#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { GRID_N = 32, CELLS = 1024 };
static const double CELL_SIZE = 1.0;
static const double ORIGIN = -16.0;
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

typedef struct {
  double x, y;
} Pt2;

typedef struct {
  double mx, my, ic00, ic01, ic11;
  uint32_t count;
} NdtCell;

static inline int64_t cell_coord(double v) {
  double u = (v - ORIGIN) / CELL_SIZE;
  int64_t k = round_nearest_i64(u);
  return (double)k > u ? k - 1 : k;
}

static void build_ndt_grid(const Pt2 *restrict pts, size_t n, NdtCell *restrict cells,
                           double *restrict sxx, double *restrict sxy, double *restrict syy) {
  memset(cells, 0, CELLS * sizeof(NdtCell));
  memset(sxx, 0, CELLS * sizeof(double));
  memset(sxy, 0, CELLS * sizeof(double));
  memset(syy, 0, CELLS * sizeof(double));
  for (size_t i = 0; i < n; i++) {
    Pt2 p = pts[i];
    int64_t cx = cell_coord(p.x), cy = cell_coord(p.y);
    if (cx >= 0 && cx < GRID_N && cy >= 0 && cy < GRID_N) {
      size_t idx = (size_t)cy * GRID_N + (size_t)cx;
      cells[idx].mx += p.x;
      cells[idx].my += p.y;
      sxx[idx] += p.x * p.x;
      sxy[idx] += p.x * p.y;
      syy[idx] += p.y * p.y;
      cells[idx].count++;
    }
  }
  for (size_t i = 0; i < CELLS; i++) {
    uint32_t cnt = cells[i].count;
    if (cnt >= 3U) {
      double inv = 1.0 / (double)(int64_t)cnt;
      double mx = cells[i].mx * inv, my = cells[i].my * inv;
      double c00 = sxx[i] * inv - mx * mx + 0.04;
      double c01 = sxy[i] * inv - mx * my;
      double c11 = syy[i] * inv - my * my + 0.04;
      double det = c00 * c11 - c01 * c01;
      if (det > 1.0e-9) {
        double idet = 1.0 / det;
        cells[i] = (NdtCell){mx, my, c11 * idet, -c01 * idet, c00 * idet, cnt};
      } else {
        cells[i].count = 0U;
      }
    }
  }
}

static inline void solve_3x3(double a00, double a01, double a02, double a11, double a12, double a22,
                             double b0, double b1, double b2, double *restrict x0,
                             double *restrict x1, double *restrict x2) {
  double d00 = a00 + 1.0e-3, d11 = a11 + 1.0e-3, d22 = a22 + 1.0e-3;
  double c00 = d11 * d22 - a12 * a12;
  double c01 = a02 * a12 - a01 * d22;
  double c02 = a01 * a12 - a02 * d11;
  double c11 = d00 * d22 - a02 * a02;
  double c12 = a01 * a02 - d00 * a12;
  double c22 = d00 * d11 - a01 * a01;
  double det = d00 * c00 + a01 * c01 + a02 * c02;
  if (fabs(det) < 1.0e-12) { *x0 = 0.0; *x1 = 0.0; *x2 = 0.0; return; }
  double inv = 1.0 / det;
  *x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
  *x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
  *x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
}

static void ndt_register(const Pt2 *restrict src, size_t n, const NdtCell *restrict cells,
                         size_t iters, double *restrict tx_out, double *restrict ty_out,
                         double *restrict th_out, double *restrict sc_out) {
  double tx = 0.0, ty = 0.0, th = 0.0, last_score = 0.0;
  for (size_t it = 0; it < iters; it++) {
    double ct = cos(th), st = sin(th);
    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    double h00 = 0.0, h01 = 0.0, h02 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
    double score = 0.0;
    for (size_t i = 0; i < n; i++) {
      Pt2 p = src[i];
      double rx = ct * p.x - st * p.y + tx;
      double ry = st * p.x + ct * p.y + ty;
      int64_t cx = cell_coord(rx), cy = cell_coord(ry);
      if (cx >= 0 && cx < GRID_N && cy >= 0 && cy < GRID_N) {
        NdtCell cell = cells[(size_t)cy * GRID_N + (size_t)cx];
        if (cell.count >= 3U) {
          double qx = rx - cell.mx, qy = ry - cell.my;
          double iq0 = cell.ic00 * qx + cell.ic01 * qy;
          double iq1 = cell.ic01 * qx + cell.ic11 * qy;
          double mahal = qx * iq0 + qy * iq1;
          if (mahal < 18.0) {
            double e = exp(-0.5 * mahal);
            score += e;
            double jx2 = -st * p.x - ct * p.y;
            double jy2 = ct * p.x - st * p.y;
            g0 -= e * iq0;
            g1 -= e * iq1;
            g2 -= e * (jx2 * iq0 + jy2 * iq1);
            double t02 = cell.ic00 * jx2 + cell.ic01 * jy2;
            double t12 = cell.ic01 * jx2 + cell.ic11 * jy2;
            h00 += e * cell.ic00;
            h01 += e * cell.ic01;
            h02 += e * t02;
            h11 += e * cell.ic11;
            h12 += e * t12;
            h22 += e * (jx2 * t02 + jy2 * t12);
          }
        }
      }
    }
    last_score = score;
    double dtx = 0.0, dty = 0.0, dth = 0.0;
    solve_3x3(h00, h01, h02, h11, h12, h22, g0, g1, g2, &dtx, &dty, &dth);
    tx += 0.8 * dtx; ty += 0.8 * dty; th += 0.8 * dth;
    if (fabs(dtx) + fabs(dty) + fabs(dth) < 1.0e-6) break;
  }
  *tx_out = tx; *ty_out = ty; *th_out = th; *sc_out = last_score;
}

static void fill_scan(Pt2 *restrict pts, size_t n, double tx, double ty, double th) {
  double c = cos(th), s = sin(th);
  double d_ang = 6.283185307179586 / (double)(int64_t)n;
  for (size_t i = 0; i < n; i++) {
    double a = (double)(int64_t)i * d_ang;
    double r = 8.5 + 2.2 * cos(4.0 * a) + 1.1 * sin(3.0 * a) + 0.15 * sin(19.0 * a);
    double wx = r * cos(a), wy = r * sin(a);
    pts[i] = (Pt2){c * wx - s * wy + tx, s * wx + c * wy + ty};
  }
}

static uint64_t run_ndt_bench(size_t trials) {
  Pt2 dst[1024], src[512];
  NdtCell cells[CELLS];
  double sxx[CELLS], sxy[CELLS], syy[CELLS];
  fill_scan(src, 512, 0.0, 0.0, 0.0);
  uint64_t h = FNV_OFFSET;
  for (size_t k = 0; k < trials; k++) {
    double fk = (double)(int64_t)k;
    fill_scan(dst, 1024, 0.28 * sin(fk * 0.6), 0.24 * cos(fk * 0.4), 0.08 * sin(fk * 0.5));
    build_ndt_grid(dst, 1024, cells, sxx, sxy, syy);
    double ex = 0.0, ey = 0.0, eth = 0.0, sc = 0.0;
    ndt_register(src, 512, cells, 18, &ex, &ey, &eth, &sc);
    h = fnv_u64(h, quantize(ex, 1000.0) ^ quantize(ey, 1000.0));
    h = fnv_u64(h, quantize(eth, 1000.0) ^ quantize(sc, 10.0));
  }
  return h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t checksum = run_ndt_bench(110);
  uint64_t t1 = clock_ns();
  printf("RESULT b0464_ndt_scan_registration checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
