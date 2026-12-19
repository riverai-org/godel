#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_VARS = 64, MAX_CONS = 256, N_QUERIES = 128, INF = 100000000 };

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

typedef struct { uint8_t u, v; int32_t w; } DiffEdge;
typedef struct { uint8_t idx, arr_len; } CheckQuery;

typedef struct {
  DiffEdge edges[MAX_CONS];
  size_t n_edges;
  CheckQuery queries[N_QUERIES];
  int32_t dist[N_VARS * N_VARS];
} DiffSolver;

static void ds_build(DiffSolver *restrict d, uint64_t seed0) {
  uint64_t rng = seed0;
  size_t ec = 0;
  for (size_t lv = 1; lv < 17; lv++) d->edges[ec++] = (DiffEdge){(uint8_t)lv, 0, -1};
  for (size_t iv = 17; iv < N_VARS; iv++) {
    rng = splitmix64(rng);
    size_t arr = 1 + ((size_t)rng & 15U);
    if ((rng & 7ULL) != 0ULL && ec < MAX_CONS) d->edges[ec++] = (DiffEdge){(uint8_t)iv, 0, 0};
    if ((rng & 3ULL) == 0ULL && ec < MAX_CONS) {
      d->edges[ec++] = (DiffEdge){(uint8_t)arr, (uint8_t)iv, -1 - (int32_t)((rng >> 8) & 3ULL)};
    } else if (iv > 18 && ec < MAX_CONS) {
      size_t prev = 17 + ((size_t)(rng >> 8) % (iv - 17));
      int32_t delta = (int32_t)((rng >> 16) & 7ULL) - 4;
      d->edges[ec++] = (DiffEdge){(uint8_t)prev, (uint8_t)iv, delta};
    }
  }
  while (ec < MAX_CONS) {
    rng = splitmix64(rng);
    size_t u = 1 + ((size_t)rng % (N_VARS - 1));
    size_t v = 1 + ((size_t)(rng >> 12) % (N_VARS - 1));
    if (u != v) d->edges[ec++] = (DiffEdge){(uint8_t)u, (uint8_t)v, (int32_t)((rng >> 24) & 7ULL)};
  }
  d->n_edges = ec;
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    d->queries[q] = (CheckQuery){(uint8_t)(17 + ((size_t)rng % (N_VARS - 17))), (uint8_t)(1 + ((size_t)(rng >> 12) & 15U))};
  }
}

static uint64_t ds_solve(DiffSolver *restrict d) {
  int32_t *restrict dist = d->dist;
  for (size_t i = 0; i < N_VARS * N_VARS; i++) dist[i] = INF;
  for (size_t i = 0; i < N_VARS; i++) dist[i * N_VARS + i] = 0;
  for (size_t e = 0; e < d->n_edges; e++) {
    size_t c = (size_t)d->edges[e].u * N_VARS + d->edges[e].v;
    if (d->edges[e].w < dist[c]) dist[c] = d->edges[e].w;
  }
  for (size_t k = 0; k < N_VARS; k++) {
    size_t kr = k * N_VARS;
    for (size_t i = 0; i < N_VARS; i++) {
      int32_t dik = dist[i * N_VARS + k];
      if (dik >= INF / 2) continue;
      size_t ir = i * N_VARS;
      for (size_t j = 0; j < N_VARS; j++) {
        int32_t dkj = dist[kr + j];
        if (dkj < INF / 2) {
          int32_t cand = (dik <= -INF || dkj <= -INF) ? -INF : (dik + dkj);
          if (cand < dist[ir + j]) dist[ir + j] = cand;
        }
      }
    }
  }
  uint64_t neg = 0, plo = 0, phi = 0, pboth = 0;
  for (size_t i = 0; i < N_VARS; i++) if (dist[i * N_VARS + i] < 0) neg++;
  uint64_t dh = 0xcbf29ce484222325ULL;
  for (size_t q = 0; q < N_QUERIES; q++) {
    CheckQuery qu = d->queries[q];
    bool lo = dist[(size_t)qu.idx * N_VARS] <= 0;
    int32_t dv = dist[(size_t)qu.arr_len * N_VARS + qu.idx];
    bool hi = dv <= -1;
    if (lo) plo++;
    if (hi) phi++;
    if (lo && hi) pboth++;
    dh = (dh ^ (uint64_t)(int64_t)dv) * 0x100000001b3ULL;
  }
  return dh ^ (plo * 31ULL) ^ (phi << 12) ^ (pboth * 0x9e3779b97f4a7c15ULL) ^ neg;
}

int main(void) {
  DiffSolver *s = (DiffSolver *)calloc(1, sizeof(DiffSolver));
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 160; round++) {
    ds_build(s, 0x295b00d500000295ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    checksum = (checksum ^ ds_solve(s)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0144_bounds_check_diff checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(s);
  return 0;
}
