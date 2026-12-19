#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define XMIN (-100.0)
#define XMAX (100.0)
#define YMIN (-80.0)
#define YMAX (80.0)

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

static inline double rand_coord(uint64_t rng) {
  return (double)((rng >> 11) & 65535ULL) * 0.00762939453125 - 250.0;
}
static inline double fdiv_d(double a, double b) { return b != 0.0 ? a / b : 0.0; }
static inline double fabs_d(double a) { return a < 0.0 ? -a : a; }

typedef struct { double x0, y0, x1, y1; } Seg;

static inline uint32_t outcode(double x, double y) {
  uint32_t c = 0;
  if (x < XMIN) c |= 1U; else if (x > XMAX) c |= 2U;
  if (y < YMIN) c |= 4U; else if (y > YMAX) c |= 8U;
  return c;
}

static int cohen_sutherland(Seg s, double *restrict out_len) {
  double x0 = s.x0, y0 = s.y0, x1 = s.x1, y1 = s.y1;
  uint32_t c0 = outcode(x0, y0), c1 = outcode(x1, y1);
  for (int it = 0; it < 8; it++) {
    if ((c0 | c1) == 0) {
      double dx = x1 - x0, dy = y1 - y0;
      *out_len = sqrt(dx * dx + dy * dy);
      return 1;
    }
    if ((c0 & c1) != 0) { *out_len = 0.0; return 0; }
    uint32_t co = c0 ? c0 : c1;
    double x = 0.0, y = 0.0;
    if (co & 8U) { x = x0 + fdiv_d((x1 - x0) * (YMAX - y0), y1 - y0); y = YMAX; }
    else if (co & 4U) { x = x0 + fdiv_d((x1 - x0) * (YMIN - y0), y1 - y0); y = YMIN; }
    else if (co & 2U) { y = y0 + fdiv_d((y1 - y0) * (XMAX - x0), x1 - x0); x = XMAX; }
    else { y = y0 + fdiv_d((y1 - y0) * (XMIN - x0), x1 - x0); x = XMIN; }
    if (co == c0) { x0 = x; y0 = y; c0 = outcode(x0, y0); }
    else { x1 = x; y1 = y; c1 = outcode(x1, y1); }
  }
  *out_len = 0.0;
  return 0;
}

static inline int lb_step(double p, double q, double *restrict t0, double *restrict t1) {
  if (p == 0.0) return q >= 0.0;
  double r = q / p;
  if (p < 0.0) {
    if (r > *t1) return 0;
    if (r > *t0) *t0 = r;
  } else {
    if (r < *t0) return 0;
    if (r < *t1) *t1 = r;
  }
  return 1;
}

static int liang_barsky(Seg s, double *restrict out_len) {
  double dx = s.x1 - s.x0, dy = s.y1 - s.y0;
  double t0 = 0.0, t1 = 1.0;
  if (!lb_step(-dx, s.x0 - XMIN, &t0, &t1) || !lb_step(dx, XMAX - s.x0, &t0, &t1) ||
      !lb_step(-dy, s.y0 - YMIN, &t0, &t1) || !lb_step(dy, YMAX - s.y0, &t0, &t1)) {
    *out_len = 0.0;
    return 0;
  }
  *out_len = (t1 - t0) * sqrt(dx * dx + dy * dy);
  return 1;
}

int main(void) {
  uint64_t t0 = clock_ns();
  const size_t n = 500000;
  Seg *segs = (Seg *)malloc(n * sizeof(Seg));
  uint64_t rng = 0xb0508c119ULL;
  for (size_t i = 0; i < n; i++) {
    rng = splitmix64(rng); double x0 = rand_coord(rng);
    rng = splitmix64(rng); double y0 = rand_coord(rng);
    rng = splitmix64(rng); double x1 = rand_coord(rng);
    rng = splitmix64(rng); double y1 = rand_coord(rng);
    segs[i] = (Seg){x0, y0, x1, y1};
  }
  uint64_t acc_cs = 0, acc_lb = 0, mismatches = 0;
  double sum_len = 0.0;
  for (size_t i = 0; i < n; i++) {
    double l1, l2;
    int h1 = cohen_sutherland(segs[i], &l1);
    int h2 = liang_barsky(segs[i], &l2);
    acc_cs += (uint64_t)h1;
    acc_lb += (uint64_t)h2;
    if (h1 != h2 || fabs_d(l1 - l2) > 1.0e-5) mismatches++;
    sum_len += l1 + l2;
  }
  uint64_t ql = (uint64_t)round_nearest_i64(sum_len * 10.0);
  uint64_t checksum = ((acc_cs + acc_lb) * 0x9e3779b97f4a7c15ULL) ^ ql ^ (mismatches * 0xdeadbeefULL);
  uint64_t t1 = clock_ns();
  printf("RESULT b0249_line_clipping_batch checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(segs);
  return 0;
}
