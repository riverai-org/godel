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

static inline double rand_u01(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.0000152587890625;
}
static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }

typedef struct { double x, y; } Pt2;

static size_t find_lowest(const Pt2 *restrict pts, size_t n) {
  size_t best = 0;
  for (size_t i = 1; i < n; i++)
    if (pts[i].y < pts[best].y || (pts[i].y == pts[best].y && pts[i].x < pts[best].x)) best = i;
  return best;
}

static size_t minkowski_sum(const Pt2 *restrict p, size_t np, const Pt2 *restrict q, size_t nq, Pt2 *restrict out) {
  size_t sp = find_lowest(p, np), sq = find_lowest(q, nq);
  size_t i = 0, j = 0, k = 0;
  while (i < np || j < nq) {
    size_t pi = (sp + i) % np, qi = (sq + j) % nq;
    size_t pi1 = (sp + i + 1) % np, qi1 = (sq + j + 1) % nq;
    if (k < 64) out[k++] = (Pt2){p[pi].x + q[qi].x, p[pi].y + q[qi].y};
    double epx = p[pi1].x - p[pi].x, epy = p[pi1].y - p[pi].y;
    double eqx = q[qi1].x - q[qi].x, eqy = q[qi1].y - q[qi].y;
    double cr = epx * eqy - epy * eqx;
    if (i < np && (j >= nq || cr > 1.0e-11)) i++;
    else if (j < nq && (i >= np || cr < -1.0e-11)) j++;
    else { i++; j++; }
  }
  return k;
}

static void make_convex(double r, double rot, size_t n, Pt2 *restrict out) {
  double step = 6.283185307179586 / (double)n;
  for (size_t i = 0; i < n; i++) {
    double a = rot + (double)i * step;
    out[i] = (Pt2){r * cos(a), r * sin(a)};
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  Pt2 p[32], q[32], res[64];
  uint64_t rng = 0xb0546910ULL, verts = 0;
  double area_sum = 0.0, per_sum = 0.0;
  for (size_t k = 0; k < 60000; k++) {
    rng = splitmix64(rng); double r1 = 1.0 + rand_u01(rng) * 3.0;
    rng = splitmix64(rng); double r2 = 1.0 + rand_u01(rng) * 3.0;
    rng = splitmix64(rng); double rot1 = rand_u01(rng) * 6.28;
    rng = splitmix64(rng); double rot2 = rand_u01(rng) * 6.28;
    size_t np = 5 + (k % 12), nq = 5 + ((k * 7 + 3) % 12);
    make_convex(r1, rot1, np, p);
    make_convex(r2, rot2, nq, q);
    size_t nr = minkowski_sum(p, np, q, nq, res);
    double a2 = 0.0, per = 0.0;
    for (size_t i = 0; i < nr; i++) {
      size_t j = (i + 1 < nr) ? i + 1 : 0;
      a2 += res[i].x * res[j].y - res[i].y * res[j].x;
      double dx = res[j].x - res[i].x, dy = res[j].y - res[i].y;
      per += sqrt(dx * dx + dy * dy);
    }
    area_sum += fabs_d(a2) * 0.5; per_sum += per; verts += (uint64_t)nr;
  }
  uint64_t qa = (uint64_t)round_nearest_i64(area_sum * 10.0);
  uint64_t qp = (uint64_t)round_nearest_i64(per_sum * 10.0);
  uint64_t checksum = (verts * 0x9e3779b97f4a7c15ULL) ^ qa ^ (qp << 12);
  uint64_t t1 = clock_ns();
  printf("RESULT b0273_minkowski_sum_2d checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
