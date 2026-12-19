#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 131072, NEDGES = 524288, ROUNDS = 4 };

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

static bool sv_hook_pass(const uint32_t *restrict eu, const uint32_t *restrict ev,
                         uint32_t *restrict comp, size_t m) {
  bool changed = false;
  for (size_t e = 0; e < m; e++) {
    size_t u = (size_t)eu[e] & 131071U;
    size_t v = (size_t)ev[e] & 131071U;
    size_t pu = (size_t)comp[u], pv = (size_t)comp[v];
    size_t hi = pu > pv ? pu : pv;
    size_t lo = pu < pv ? pu : pv;
    if (hi != lo && (size_t)comp[hi] == hi) {
      comp[hi] = (uint32_t)lo;
      changed = true;
    }
  }
  return changed;
}

static void sv_compress_pass(uint32_t *restrict comp, size_t n) {
  for (size_t i = 0; i < n; i++) comp[i] = comp[comp[i]];
}

static uint64_t shiloach_vishkin(const uint32_t *restrict eu,
                                 const uint32_t *restrict ev,
                                 uint32_t *restrict comp, size_t n, size_t m) {
  for (size_t i = 0; i < n; i++) comp[i] = (uint32_t)i;
  for (size_t iter = 0; iter < 16; iter++) {
    bool changed = sv_hook_pass(eu, ev, comp, m);
    sv_compress_pass(comp, n);
    if (!changed) break;
  }
  for (int k = 0; k < 4; k++) sv_compress_pass(comp, n);
  uint64_t n_cc = 0, csum = 0;
  for (size_t i = 0; i < n; i++) {
    if ((size_t)comp[i] == i) n_cc++;
    csum += (uint64_t)comp[i] * ((uint64_t)i + 1ULL);
  }
  return (n_cc << 40) ^ csum;
}

int main(void) {
  uint32_t *eu = (uint32_t *)calloc(NEDGES, sizeof(uint32_t));
  uint32_t *ev = (uint32_t *)calloc(NEDGES, sizeof(uint32_t));
  uint32_t *comp = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint64_t rng = 0x33cc001122334455ULL;
  for (size_t e = 0; e < NEDGES; e++) {
    rng = splitmix64(rng);
    size_t cluster = (size_t)((rng >> 40) & 255ULL);
    size_t base = cluster * 512;
    size_t u = (base + (size_t)(rng & 511ULL)) & 131071U;
    size_t v = (((rng >> 9) & 127ULL) == 0ULL)
                 ? ((size_t)(rng >> 16) & 131071U)
                 : ((base + (size_t)((rng >> 16) & 511ULL)) & 131071U);
    eu[e] = (uint32_t)u;
    ev[e] = (uint32_t)v;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    ev[(r * 1009) % NEDGES] = (uint32_t)((r * 7919) & 131071U);
    uint64_t res = shiloach_vishkin(eu, ev, comp, N, NEDGES);
    h = (h ^ res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d33_shiloach_vishkin_cc checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(eu); free(ev); free(comp);
  return 0;
}
