#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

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

static inline double rand_sym(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.000030517578125 - 1.0;
}
static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }

typedef struct { double x, y; } Pt2;
static inline double cross2(Pt2 a, Pt2 b, Pt2 p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }

static double poly_area(const Pt2 *restrict pts, size_t n) {
  if (n < 3) return 0.0;
  double s = 0.0;
  for (size_t i = 0; i < n; i++) {
    size_t j = (i + 1 < n) ? i + 1 : 0;
    s += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
  }
  return fabs_d(s) * 0.5;
}

static size_t clip_edge(const Pt2 *restrict src, size_t n, Pt2 ea, Pt2 eb, Pt2 *restrict dst) {
  if (n == 0) return 0;
  size_t out_n = 0;
  Pt2 prev = src[n - 1];
  double dp = cross2(ea, eb, prev);
  for (size_t i = 0; i < n; i++) {
    Pt2 cur = src[i];
    double dc = cross2(ea, eb, cur);
    if (dc >= 0.0) {
      if (dp < 0.0) {
        double t = fdiv_d(dp, dp - dc);
        if (out_n < 64) dst[out_n++] = (Pt2){prev.x + (cur.x - prev.x) * t, prev.y + (cur.y - prev.y) * t};
      }
      if (out_n < 64) dst[out_n++] = cur;
    } else if (dp >= 0.0) {
      double t = fdiv_d(dp, dp - dc);
      if (out_n < 64) dst[out_n++] = (Pt2){prev.x + (cur.x - prev.x) * t, prev.y + (cur.y - prev.y) * t};
    }
    prev = cur; dp = dc;
  }
  return out_n;
}

static size_t poly_intersect(const Pt2 *restrict subj, size_t ns, const Pt2 *restrict clip, size_t nc,
                             Pt2 *restrict ba, Pt2 *restrict bb) {
  memcpy(ba, subj, ns * sizeof(Pt2));
  size_t n = ns;
  for (size_t i = 0; i < nc && n > 0; i++) {
    size_t nn = clip_edge(ba, n, clip[i], clip[(i + 1 < nc) ? i + 1 : 0], bb);
    memcpy(ba, bb, nn * sizeof(Pt2));
    n = nn;
  }
  return n;
}

static void make_ngon(double cx, double cy, double r, double rot, size_t n, Pt2 *restrict out) {
  double step = 6.283185307179586 / (double)n;
  for (size_t i = 0; i < n; i++) {
    double a = rot + (double)i * step;
    double rad = r * (0.9 + 0.1 * cos((double)i * 2.0));
    out[i] = (Pt2){cx + rad * cos(a), cy + rad * sin(a)};
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  Pt2 pa[16], pb[16], ba[64], bb[64];
  uint64_t rng = 0xb0545b001ULL, vert_tot = 0;
  double inter_sum = 0.0, union_sum = 0.0;
  for (size_t k = 0; k < 32000; k++) {
    rng = splitmix64(rng); double x1 = rand_sym(rng) * 1.4;
    rng = splitmix64(rng); double y1 = rand_sym(rng) * 1.4;
    rng = splitmix64(rng); double rot1 = rand_sym(rng) * 3.14;
    rng = splitmix64(rng); double rot2 = rand_sym(rng) * 3.14;
    size_t n1 = 5 + (k % 5), n2 = 5 + ((k * 3 + 1) % 5);
    make_ngon(0.0, 0.0, 1.5, rot1, n1, pa);
    make_ngon(x1, y1, 1.4, rot2, n2, pb);
    double aa = poly_area(pa, n1), ab = poly_area(pb, n2);
    size_t ni = poly_intersect(pa, n1, pb, n2, ba, bb);
    double ai = poly_area(ba, ni);
    inter_sum += ai; union_sum += aa + ab - ai; vert_tot += (uint64_t)ni;
  }
  uint64_t qi = (uint64_t)round_nearest_i64(inter_sum * 100.0);
  uint64_t qu = (uint64_t)round_nearest_i64(union_sum * 100.0);
  uint64_t checksum = (vert_tot * 0x9e3779b97f4a7c15ULL) ^ qi ^ (qu << 12);
  uint64_t t1 = clock_ns();
  printf("RESULT b0272_polygon_boolean_clip checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
