#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DOMAIN 100.0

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

static inline int64_t round_nearest_i64(double x) {
  const uint64_t mb = 0x4338000000000000ULL;
  double mf;
  memcpy(&mf, &mb, sizeof(mf));
  double sh = x + mf;
  uint64_t sb;
  memcpy(&sb, &sh, sizeof(sb));
  return (int64_t)(sb - mb);
}

static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y; } Pt2;

static size_t clip_halfplane(const Pt2 *restrict src, size_t n, double mx, double my,
                             double nx, double ny, Pt2 *restrict dst) {
  if (n == 0) return 0;
  size_t out_n = 0;
  Pt2 prev = src[n - 1];
  double dp = (prev.x - mx) * nx + (prev.y - my) * ny;
  for (size_t i = 0; i < n; i++) {
    Pt2 cur = src[i];
    double dc = (cur.x - mx) * nx + (cur.y - my) * ny;
    if (dc <= 0.0) {
      if (dp > 0.0) {
        double t = fdiv_d(dp, dp - dc);
        if (out_n < 128) dst[out_n++] = (Pt2){prev.x + (cur.x - prev.x) * t, prev.y + (cur.y - prev.y) * t};
      }
      if (out_n < 128) dst[out_n++] = cur;
    } else if (dp <= 0.0) {
      double t = fdiv_d(dp, dp - dc);
      if (out_n < 128) dst[out_n++] = (Pt2){prev.x + (cur.x - prev.x) * t, prev.y + (cur.y - prev.y) * t};
    }
    prev = cur; dp = dc;
  }
  return out_n;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n_sites = 256, steps = 8;
  Pt2 *sites = (Pt2 *)malloc(n_sites * sizeof(Pt2));
  Pt2 *next_sites = (Pt2 *)malloc(n_sites * sizeof(Pt2));
  uint64_t rng = 0xb0518f040ULL;
  for (size_t i = 0; i < n_sites; i++) {
    rng = splitmix64(rng); double x = (double)((rng >> 11) & 65535ULL) * 0.0000152587890625 * 96.0 + 2.0;
    rng = splitmix64(rng); double y = (double)((rng >> 11) & 65535ULL) * 0.0000152587890625 * 96.0 + 2.0;
    sites[i] = (Pt2){x, y};
  }
  Pt2 poly_a[128], poly_b[128];
  double last_total_area = 0.0, energy = 0.0;
  uint64_t total_verts = 0;
  for (size_t st = 0; st < steps; st++) {
    last_total_area = 0.0; energy = 0.0;
    for (size_t i = 0; i < n_sites; i++) {
      Pt2 si = sites[i];
      poly_a[0]=(Pt2){0,0}; poly_a[1]=(Pt2){DOMAIN,0};
      poly_a[2]=(Pt2){DOMAIN,DOMAIN}; poly_a[3]=(Pt2){0,DOMAIN};
      size_t pn = 4;
      double max_r2 = DOMAIN * DOMAIN * 2.0;
      for (size_t j = 0; j < n_sites; j++) {
        if (i == j) continue;
        Pt2 sj = sites[j];
        double dx = sj.x - si.x, dy = sj.y - si.y;
        double d2 = dx * dx + dy * dy;
        if (d2 > 4.0 * max_r2) continue;
        pn = clip_halfplane(poly_a, pn, 0.5 * (si.x + sj.x), 0.5 * (si.y + sj.y), dx, dy, poly_b);
        max_r2 = 0.0;
        for (size_t k = 0; k < pn; k++) {
          poly_a[k] = poly_b[k];
          double rx = poly_a[k].x - si.x, ry = poly_a[k].y - si.y;
          double r2 = rx * rx + ry * ry;
          if (r2 > max_r2) max_r2 = r2;
        }
      }
      total_verts += (uint64_t)pn;
      double a2 = 0.0, cx = 0.0, cy = 0.0;
      for (size_t k = 0; k < pn; k++) {
        Pt2 p0 = poly_a[k], p1 = poly_a[(k + 1 < pn) ? k + 1 : 0];
        double cr = p0.x * p1.y - p1.x * p0.y;
        a2 += cr; cx += (p0.x + p1.x) * cr; cy += (p0.y + p1.y) * cr;
      }
      double area = fabs_d(a2) * 0.5;
      last_total_area += area;
      if (fabs_d(a2) > 1.0e-9) {
        double inv = fdiv_d(1.0, 3.0 * a2);
        double nx = cx * inv, ny = cy * inv;
        double ddx = nx - si.x, ddy = ny - si.y;
        energy += area * (ddx * ddx + ddy * ddy);
        next_sites[i] = (Pt2){nx, ny};
      } else {
        next_sites[i] = si;
      }
    }
    memcpy(sites, next_sites, n_sites * sizeof(Pt2));
  }
  uint64_t qa = (uint64_t)round_nearest_i64(last_total_area * 100.0);
  uint64_t qe = (uint64_t)round_nearest_i64(energy * 10.0);
  uint64_t checksum = (total_verts * 0x9e3779b97f4a7c15ULL) ^ qa ^ (qe << 12);
  uint64_t t1 = clock_ns();
  printf("RESULT b0254_voronoi_dual_area checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(sites); free(next_sites);
  return 0;
}
