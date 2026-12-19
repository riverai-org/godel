#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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

typedef struct { double x, y; } Pt2;
static inline double cross2(Pt2 a, Pt2 b, Pt2 c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}
static inline int pt_in_tri(Pt2 p, Pt2 a, Pt2 b, Pt2 c) {
  return cross2(a, b, p) >= -1.0e-9 && cross2(b, c, p) >= -1.0e-9 && cross2(c, a, p) >= -1.0e-9;
}

static double shoelace_area(const Pt2 *restrict pts, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; i++) {
    size_t j = (i + 1 < n) ? i + 1 : 0;
    s += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
  }
  return fabs_d(s) * 0.5;
}

static void ear_clip(const Pt2 *restrict pts, size_t n, uint64_t *restrict out_t, double *restrict out_a) {
  size_t ring[128];
  for (size_t i = 0; i < n; i++) ring[i] = i;
  uint64_t tris = 0;
  double area = 0.0;
  size_t rem = n, guard = 0;
  while (rem > 3 && guard < n * n) {
    guard++;
    int clipped = 0;
    for (size_t i = 0; i < rem; i++) {
      size_t prev_i = (i == 0) ? rem - 1 : i - 1;
      size_t next_i = (i + 1 < rem) ? i + 1 : 0;
      Pt2 a = pts[ring[prev_i]], b = pts[ring[i]], c = pts[ring[next_i]];
      double cr = cross2(a, b, c);
      if (cr > 1.0e-9) {
        int empty = 1;
        for (size_t k = 0; k < rem; k++) {
          if (k != prev_i && k != i && k != next_i && pt_in_tri(pts[ring[k]], a, b, c)) {
            empty = 0; break;
          }
        }
        if (empty) {
          area += cr * 0.5;
          tris++;
          for (size_t k = i; k + 1 < rem; k++) ring[k] = ring[k + 1];
          rem--;
          clipped = 1;
          break;
        }
      }
    }
    if (!clipped) break;
  }
  if (rem == 3) {
    area += fabs_d(cross2(pts[ring[0]], pts[ring[1]], pts[ring[2]])) * 0.5;
    tris++;
  }
  *out_t = tris; *out_a = area;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n = 96;
  Pt2 poly[128];
  uint64_t tot_tris = 0, mismatches = 0;
  double tot_area = 0.0;
  double step = 6.283185307179586 / (double)n;
  for (size_t k = 0; k < 220; k++) {
    double phase = (double)k * 0.13;
    for (size_t i = 0; i < n; i++) {
      double ang = (double)i * step;
      double r = 10.0 + 4.2 * sin(ang * 5.0 + phase) + 2.4 * cos(ang * 11.0 - phase * 1.7);
      poly[i] = (Pt2){r * cos(ang), r * sin(ang)};
    }
    double ref_a = shoelace_area(poly, n);
    uint64_t nt; double tri_a;
    ear_clip(poly, n, &nt, &tri_a);
    if (nt != 94 || fabs_d(tri_a - ref_a) > 1.0e-4) mismatches++;
    tot_tris += nt; tot_area += tri_a;
  }
  uint64_t qa = (uint64_t)round_nearest_i64(tot_area * 100.0);
  uint64_t checksum = (tot_tris * 0x9e3779b97f4a7c15ULL) ^ qa ^ (mismatches * 0xdeadbeefULL);
  uint64_t t1 = clock_ns();
  printf("RESULT b0255_ear_clipping_triangulate checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
