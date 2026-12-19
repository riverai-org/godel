#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define INF 1.0e30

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

static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y; } Pt2;
static inline double cross2(Pt2 o, Pt2 a, Pt2 b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); }
static inline double dist2(Pt2 a, Pt2 b) { return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y); }
static inline int pt_lt(Pt2 a, Pt2 b) { return a.x < b.x || (a.x == b.x && a.y < b.y); }

static void sort_pts(Pt2 *restrict pts, Pt2 *restrict tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t i = 0; i < n; i += width * 2) {
      size_t mid = i + width < n ? i + width : n;
      size_t right = i + width * 2 < n ? i + width * 2 : n;
      size_t l = i, r = mid;
      for (size_t k = i; k < right; k++) {
        if (l < mid && (r >= right || pt_lt(pts[l], pts[r]))) tmp[k] = pts[l++];
        else tmp[k] = pts[r++];
      }
      memcpy(pts + i, tmp + i, (right - i) * sizeof(Pt2));
    }
  }
}

static size_t build_hull(const Pt2 *restrict pts, size_t n, Pt2 *restrict out) {
  size_t k = 0;
  for (size_t i = 0; i < n; i++) {
    while (k >= 2 && cross2(out[k - 2], out[k - 1], pts[i]) <= 0.0) k--;
    out[k++] = pts[i];
  }
  size_t t = k + 1;
  for (size_t rev = 0; rev + 1 < n; rev++) {
    size_t i = n - 2 - rev;
    while (k >= t && cross2(out[k - 2], out[k - 1], pts[i]) <= 0.0) k--;
    out[k++] = pts[i];
  }
  return k - 1;
}

static void calipers(const Pt2 *restrict h, size_t m, double *restrict out_a, double *restrict out_d) {
  if (m < 3) { *out_a = 0.0; *out_d = 0.0; return; }
  double max_d2 = 0.0;
  size_t j = 1;
  for (size_t i = 0; i < m; i++) {
    size_t ni = (i + 1 < m) ? i + 1 : 0;
    for (size_t s = 0; s < m; s++) {
      size_t nj = (j + 1 < m) ? j + 1 : 0;
      if (cross2(h[i], h[ni], h[nj]) > cross2(h[i], h[ni], h[j])) j = nj;
      else break;
    }
    double d0 = dist2(h[i], h[j]), d1 = dist2(h[ni], h[j]);
    if (d0 > max_d2) max_d2 = d0;
    if (d1 > max_d2) max_d2 = d1;
  }
  double best_area = INF;
  size_t top = 1, right = 1, left = 1;
  for (size_t i = 0; i < m; i++) {
    size_t ni = (i + 1 < m) ? i + 1 : 0;
    double ex = h[ni].x - h[i].x, ey = h[ni].y - h[i].y;
    double inv = fdiv_d(1.0, sqrt(ex * ex + ey * ey));
    double ux = ex * inv, uy = ey * inv, nx = -uy, ny = ux;
    for (size_t s = 0; s < m; s++) {
      size_t nt = (top + 1 < m) ? top + 1 : 0;
      if ((h[nt].x - h[top].x) * nx + (h[nt].y - h[top].y) * ny > 0.0) top = nt; else break;
    }
    for (size_t s = 0; s < m; s++) {
      size_t nr = (right + 1 < m) ? right + 1 : 0;
      if ((h[nr].x - h[right].x) * ux + (h[nr].y - h[right].y) * uy > 0.0) right = nr; else break;
    }
    if (i == 0) left = top;
    for (size_t s = 0; s < m; s++) {
      size_t nl = (left + 1 < m) ? left + 1 : 0;
      if ((h[nl].x - h[left].x) * ux + (h[nl].y - h[left].y) * uy < 0.0) left = nl; else break;
    }
    double w = (h[right].x - h[left].x) * ux + (h[right].y - h[left].y) * uy;
    double ht = (h[top].x - h[i].x) * nx + (h[top].y - h[i].y) * ny;
    if (w * ht < best_area) best_area = w * ht;
  }
  *out_a = best_area; *out_d = sqrt(max_d2);
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n_clouds = 320, n_pts = 512;
  Pt2 *pts = (Pt2 *)malloc(n_pts * sizeof(Pt2));
  Pt2 *tmp = (Pt2 *)malloc(n_pts * sizeof(Pt2));
  Pt2 *hull = (Pt2 *)malloc(n_pts * 2 * sizeof(Pt2));
  uint64_t rng = 0xb0521ca1ULL;
  double area_sum = 0.0, diam_sum = 0.0;
  for (size_t c = 0; c < n_clouds; c++) {
    for (size_t i = 0; i < n_pts; i++) {
      rng = splitmix64(rng); double u = (double)((rng >> 11) & 65535ULL) * 0.001 - 32.0;
      rng = splitmix64(rng); double v = (double)((rng >> 11) & 65535ULL) * 0.0004 - 13.0;
      pts[i] = (Pt2){u * 0.8 - v * 0.6, u * 0.6 + v * 0.8};
    }
    sort_pts(pts, tmp, n_pts);
    size_t m = build_hull(pts, n_pts, hull);
    double a, d;
    calipers(hull, m, &a, &d);
    area_sum += a; diam_sum += d;
  }
  uint64_t qa = (uint64_t)round_nearest_i64(area_sum * 10.0);
  uint64_t qd = (uint64_t)round_nearest_i64(diam_sum * 100.0);
  uint64_t checksum = (qa * 0x9e3779b97f4a7c15ULL) ^ qd;
  uint64_t t1 = clock_ns();
  printf("RESULT b0256_rotating_calipers_obb checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(pts); free(tmp); free(hull);
  return 0;
}
