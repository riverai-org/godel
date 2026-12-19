#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_HUNG 256
#define N_TRIALS 4
#define N_1D 65536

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

static inline double u01(uint64_t r) {
  return (double)((r >> 16) & 0x7fffffffULL) * (1.0 / 2147483648.0);
}

static inline uint64_t quantize_1e4(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 10000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static void heap_sort_f64(double *restrict a, size_t n) {
  for (size_t rev = 0; rev < (n >> 1); rev++) {
    size_t root = (n >> 1) - 1 - rev;
    for (;;) {
      size_t l = (root << 1) + 1;
      if (l >= n) break;
      size_t r = l + 1;
      size_t best = (r < n && a[r] > a[l]) ? r : l;
      if (a[root] >= a[best]) break;
      double t = a[root]; a[root] = a[best]; a[best] = t;
      root = best;
    }
  }
  for (size_t rev = 0; rev + 1 < n; rev++) {
    size_t end = n - 1 - rev;
    double t = a[0]; a[0] = a[end]; a[end] = t;
    size_t root = 0;
    for (;;) {
      size_t l = (root << 1) + 1;
      if (l >= end) break;
      size_t r = l + 1;
      size_t best = (r < end && a[r] > a[l]) ? r : l;
      if (a[root] >= a[best]) break;
      double v = a[root]; a[root] = a[best]; a[best] = v;
      root = best;
    }
  }
}

static double solve_hungarian(const double *restrict cost, size_t n, uint64_t *restrict out_sig) {
  double u[N_HUNG + 1] = {0}, v[N_HUNG + 1] = {0}, minv[N_HUNG + 1];
  size_t p[N_HUNG + 1] = {0}, way[N_HUNG + 1] = {0};
  uint8_t used[N_HUNG + 1];
  for (size_t i = 1; i <= n; i++) {
    p[0] = i;
    size_t j0 = 0;
    for (size_t k = 0; k <= n; k++) { minv[k] = 1e30; used[k] = 0; }
    do {
      used[j0] = 1;
      size_t i0 = p[j0], j1 = 0;
      double delta = 1e30;
      const double *restrict cr = cost + (i0 - 1) * n;
      for (size_t j = 1; j <= n; j++) {
        if (!used[j]) {
          double cur = cr[j - 1] - u[i0] - v[j];
          if (cur + 1e-12 < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] + 1e-12 < delta) { delta = minv[j]; j1 = j; }
        }
      }
      for (size_t j = 0; j <= n; j++) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      size_t j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }
  double tot_cost = 0.0;
  uint64_t sig = 0xcbf29ce484222325ULL;
  for (size_t j = 1; j <= n; j++) {
    size_t row = p[j] - 1;
    tot_cost += cost[row * n + (j - 1)];
    sig = fnv_mix(sig, (uint64_t)row);
  }
  *out_sig = sig;
  return tot_cost / (double)n;
}

int main(void) {
  double *cost = (double *)malloc(N_HUNG * N_HUNG * sizeof(double));
  double sx[N_HUNG], sy[N_HUNG], tx[N_HUNG], ty[N_HUNG];
  double *a1d = (double *)malloc(N_1D * sizeof(double));
  double *b1d = (double *)malloc(N_1D * sizeof(double));
  uint64_t rng = 0x0647e0d000112233ULL;
  for (size_t i = 0; i < N_1D; i++) {
    rng = splitmix64(rng); a1d[i] = u01(rng) * 10.0;
    rng = splitmix64(rng); b1d[i] = u01(rng) * 10.0 + 0.75;
  }

  uint64_t t0 = clock_ns();
  double emd_sum = 0.0;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t tr = 0; tr < N_TRIALS; tr++) {
    for (size_t i = 0; i < N_HUNG; i++) {
      rng = splitmix64(rng); sx[i] = u01(rng) * 10.0;
      rng = splitmix64(rng); sy[i] = u01(rng) * 10.0;
      rng = splitmix64(rng); tx[i] = u01(rng) * 10.0 + 0.5;
      rng = splitmix64(rng); ty[i] = u01(rng) * 10.0 - 0.3;
    }
    for (size_t i = 0; i < N_HUNG; i++) {
      for (size_t j = 0; j < N_HUNG; j++) {
        double dx = sx[i] - tx[j], dy = sy[i] - ty[j];
        cost[i * N_HUNG + j] = sqrt(dx * dx + dy * dy);
      }
    }
    uint64_t sig = 0;
    emd_sum += solve_hungarian(cost, N_HUNG, &sig);
    checksum = fnv_mix(checksum, sig);
  }
  heap_sort_f64(a1d, N_1D);
  heap_sort_f64(b1d, N_1D);
  double w1 = 0.0;
  for (size_t i = 0; i < N_1D; i++) w1 += fabs(a1d[i] - b1d[i]);
  w1 /= (double)N_1D;
  uint64_t t1 = clock_ns();

  checksum = fnv_mix(checksum, quantize_1e4(emd_sum));
  checksum = fnv_mix(checksum, quantize_1e4(w1));
  printf("RESULT b0323_hungarian_wasserstein1 checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cost); free(a1d); free(b1d);
  return 0;
}
