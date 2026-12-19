#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NV = 128, MAX_EDGES = 4096, MAX_COMPLEX = 256 };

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

typedef struct { uint16_t dst, src; } ComplexCons;

typedef struct {
  uint64_t pts_lo[NV], pts_hi[NV];
  uint64_t edge_lo[NV], edge_hi[NV];
  ComplexCons loads[MAX_COMPLEX], stores[MAX_COMPLEX];
  size_t n_loads, n_stores;
  uint16_t wl[MAX_EDGES];
  uint64_t in_wl_lo, in_wl_hi;
} AndersenSolver;

static inline size_t and_enq(AndersenSolver *restrict s, size_t v, size_t tail) {
  if (v < 64) {
    uint64_t bit = 1ULL << v;
    if (s->in_wl_lo & bit) return tail;
    s->in_wl_lo |= bit;
  } else {
    uint64_t bit = 1ULL << (v - 64);
    if (s->in_wl_hi & bit) return tail;
    s->in_wl_hi |= bit;
  }
  s->wl[tail & (MAX_EDGES - 1)] = (uint16_t)v;
  return tail + 1;
}

static inline bool and_add_copy(AndersenSolver *restrict s, size_t src, size_t dst) {
  if (src == dst) return false;
  if (dst < 64) {
    uint64_t bit = 1ULL << dst;
    if (s->edge_lo[src] & bit) return false;
    s->edge_lo[src] |= bit;
    return true;
  }
  uint64_t bit = 1ULL << (dst - 64);
  if (s->edge_hi[src] & bit) return false;
  s->edge_hi[src] |= bit;
  return true;
}

static uint64_t and_solve(AndersenSolver *restrict s, uint64_t seed0) {
  uint64_t rng = seed0;
  memset(s->pts_lo, 0, sizeof(s->pts_lo));
  memset(s->pts_hi, 0, sizeof(s->pts_hi));
  memset(s->edge_lo, 0, sizeof(s->edge_lo));
  memset(s->edge_hi, 0, sizeof(s->edge_hi));
  s->in_wl_lo = 0; s->in_wl_hi = 0;
  size_t head = 0, tail = 0;

  for (size_t k = 0; k < 96; k++) {
    rng = splitmix64(rng);
    size_t p = (size_t)(rng & 127ULL), o = (size_t)((rng >> 8) & 127ULL);
    if (o < 64) s->pts_lo[p] |= (1ULL << o);
    else s->pts_hi[p] |= (1ULL << (o - 64));
    tail = and_enq(s, p, tail);
  }
  for (size_t k = 0; k < 220; k++) {
    rng = splitmix64(rng);
    and_add_copy(s, (size_t)(rng & 127ULL), (size_t)((rng >> 8) & 127ULL));
  }
  s->n_loads = 48; s->n_stores = 48;
  for (size_t k = 0; k < 48; k++) {
    rng = splitmix64(rng);
    s->loads[k] = (ComplexCons){(uint16_t)(rng & 127ULL), (uint16_t)((rng >> 8) & 127ULL)};
    rng = splitmix64(rng);
    s->stores[k] = (ComplexCons){(uint16_t)(rng & 127ULL), (uint16_t)((rng >> 8) & 127ULL)};
  }

  for (size_t step = 0; step < 8192 && head != tail; step++) {
    size_t v = s->wl[head++ & (MAX_EDGES - 1)];
    if (v < 64) s->in_wl_lo &= ~(1ULL << v);
    else s->in_wl_hi &= ~(1ULL << (v - 64));
    uint64_t plo = s->pts_lo[v], phi = s->pts_hi[v];

    for (size_t k = 0; k < s->n_loads; k++) {
      if (s->loads[k].src == v) {
        size_t dst = s->loads[k].dst;
        uint64_t w0 = plo;
        for (size_t bit = 0; bit < 64 && w0; bit++, w0 >>= 1) {
          if ((w0 & 1ULL) && and_add_copy(s, bit, dst)) tail = and_enq(s, bit, tail);
        }
        uint64_t w1 = phi;
        for (size_t bit = 0; bit < 64 && w1; bit++, w1 >>= 1) {
          if ((w1 & 1ULL) && and_add_copy(s, bit + 64, dst)) tail = and_enq(s, bit + 64, tail);
        }
      }
    }
    for (size_t k = 0; k < s->n_stores; k++) {
      if (s->stores[k].dst == v) {
        size_t src = s->stores[k].src;
        uint64_t w0 = plo;
        for (size_t bit = 0; bit < 64 && w0; bit++, w0 >>= 1) {
          if ((w0 & 1ULL) && and_add_copy(s, src, bit)) tail = and_enq(s, src, tail);
        }
        uint64_t w1 = phi;
        for (size_t bit = 0; bit < 64 && w1; bit++, w1 >>= 1) {
          if ((w1 & 1ULL) && and_add_copy(s, src, bit + 64)) tail = and_enq(s, src, tail);
        }
      }
    }
    uint64_t e0 = s->edge_lo[v];
    for (size_t u = 0; u < 64 && e0; u++, e0 >>= 1) {
      if (e0 & 1ULL) {
        uint64_t nlo = s->pts_lo[u] | plo, nhi = s->pts_hi[u] | phi;
        if (nlo != s->pts_lo[u] || nhi != s->pts_hi[u]) {
          s->pts_lo[u] = nlo; s->pts_hi[u] = nhi;
          tail = and_enq(s, u, tail);
        }
      }
    }
    uint64_t e1 = s->edge_hi[v];
    for (size_t u0 = 0; u0 < 64 && e1; u0++, e1 >>= 1) {
      if (e1 & 1ULL) {
        size_t u = u0 + 64;
        uint64_t nlo = s->pts_lo[u] | plo, nhi = s->pts_hi[u] | phi;
        if (nlo != s->pts_lo[u] || nhi != s->pts_hi[u]) {
          s->pts_lo[u] = nlo; s->pts_hi[u] = nhi;
          tail = and_enq(s, u, tail);
        }
      }
    }
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < NV; i++) h = (h ^ s->pts_lo[i] ^ (s->pts_hi[i] * 31ULL)) * 0x100000001b3ULL;
  return h;
}

int main(void) {
  AndersenSolver *s = (AndersenSolver *)calloc(1, sizeof(AndersenSolver));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 120; round++) {
    uint64_t h = and_solve(s, 0x266a0de000000266ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0126_andersen_points_to checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(s);
  return 0;
}
