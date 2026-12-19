#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 100000, ROUNDS = 2 };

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

static inline int64_t cross2d(int64_t ox, int64_t oy, int64_t ax, int64_t ay,
                              int64_t bx, int64_t by) {
  return (int64_t)((uint64_t)(ax - ox) * (uint64_t)(by - oy) -
                   (uint64_t)(ay - oy) * (uint64_t)(bx - ox));
}

static void merge_pts(const int64_t *restrict xi, const int64_t *restrict yi,
                      int64_t *restrict xo, int64_t *restrict yo,
                      size_t lo, size_t mid, size_t hi) {
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) {
    int64_t ai = xi[i], aj = xi[j];
    if (ai < aj || (ai == aj && yi[i] <= yi[j])) {
      xo[k] = ai; yo[k] = yi[i]; i++;
    } else {
      xo[k] = aj; yo[k] = yi[j]; j++;
    }
    k++;
  }
  while (i < mid) { xo[k] = xi[i]; yo[k] = yi[i]; i++; k++; }
  while (j < hi) { xo[k] = xi[j]; yo[k] = yi[j]; j++; k++; }
}

static void merge_pts_pass(const int64_t *restrict xi, const int64_t *restrict yi,
                           int64_t *restrict xo, int64_t *restrict yo,
                           size_t n, size_t w) {
  for (size_t lo = 0; lo < n; ) {
    size_t mid = lo + w < n ? lo + w : n;
    size_t hi = mid + w < n ? mid + w : n;
    merge_pts(xi, yi, xo, yo, lo, mid, hi);
    lo = hi;
  }
}

static uint64_t convex_hull(int64_t *restrict xa, int64_t *restrict ya,
                            int64_t *restrict xb, int64_t *restrict yb,
                            int64_t *restrict hx, int64_t *restrict hy,
                            size_t n) {
  size_t w = 1;
  bool use_b = false;
  for (size_t pass = 0; w < n && pass < 24; pass++) {
    if (!use_b) merge_pts_pass(xa, ya, xb, yb, n, w);
    else merge_pts_pass(xb, yb, xa, ya, n, w);
    use_b = !use_b;
    w = (w * 2 < n) ? w * 2 : n;
  }
  const int64_t *xs = use_b ? xb : xa;
  const int64_t *ys = use_b ? yb : ya;
  size_t k = 0;
  for (size_t i = 0; i < n; i++) {
    while (k >= 2 && cross2d(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], xs[i], ys[i]) <= 0) k--;
    hx[k] = xs[i]; hy[k] = ys[i]; k++;
  }
  size_t t = k > 0 ? k - 1 : 0;
  for (size_t j = n; j > 0; ) {
    j--;
    while (k >= t + 2 && cross2d(hx[k - 2], hy[k - 2], hx[k - 1], hy[k - 1], xs[j], ys[j]) <= 0) k--;
    hx[k] = xs[j]; hy[k] = ys[j]; k++;
  }
  size_t m = k > 1 ? k - 1 : k;
  uint64_t area2 = 0, perim2 = 0;
  for (size_t idx = 0; idx < m; idx++) {
    size_t nxt = (idx + 1 < m) ? idx + 1 : 0;
    area2 += (uint64_t)hx[idx] * (uint64_t)hy[nxt] - (uint64_t)hx[nxt] * (uint64_t)hy[idx];
    uint64_t dx = (uint64_t)hx[nxt] - (uint64_t)hx[idx];
    uint64_t dy = (uint64_t)hy[nxt] - (uint64_t)hy[idx];
    perim2 += dx * dx + dy * dy;
  }
  return ((uint64_t)m << 48) ^ area2 ^ perim2;
}

int main(void) {
  int64_t *xa = (int64_t *)calloc(N, sizeof(int64_t));
  int64_t *ya = (int64_t *)calloc(N, sizeof(int64_t));
  int64_t *xb = (int64_t *)calloc(N, sizeof(int64_t));
  int64_t *yb = (int64_t *)calloc(N, sizeof(int64_t));
  int64_t *hx = (int64_t *)calloc(N * 2, sizeof(int64_t));
  int64_t *hy = (int64_t *)calloc(N * 2, sizeof(int64_t));
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t rng = 0x31beef0012345678ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < N; i++) {
      rng = splitmix64(rng);
      xa[i] = (int64_t)(rng & 0xfffffULL) - 524288;
      ya[i] = (int64_t)((rng >> 20) & 0xfffffULL) - 524288;
    }
    uint64_t res = convex_hull(xa, ya, xb, yb, hx, hy, N);
    h = (h ^ res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0017_monotone_convex_hull checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(xa); free(ya); free(xb); free(yb); free(hx); free(hy);
  return 0;
}
