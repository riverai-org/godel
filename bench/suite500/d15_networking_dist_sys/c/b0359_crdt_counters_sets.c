#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_REP = 8, N_ELEMS = 512 };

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

typedef struct {
  uint64_t gc[N_REP * N_REP];
  uint64_t pn_p[N_REP * N_REP];
  uint64_t pn_n[N_REP * N_REP];
  uint64_t lww_add[N_REP * N_ELEMS];
  uint64_t lww_rem[N_REP * N_ELEMS];
  uint64_t or_adds[N_REP * N_ELEMS];
  uint64_t or_rems[N_REP * N_ELEMS];
  uint8_t next_tag[N_REP];
} CrdtCluster;

static inline void apply_local_op(CrdtCluster *restrict c, size_t r, size_t elem,
                                  uint64_t op, uint64_t ts, uint64_t delta) {
  size_t rbase = r * N_REP;
  size_t eidx = r * N_ELEMS + elem;
  if (op == 0ULL) {
    c->gc[rbase + r] += delta;
    c->pn_p[rbase + r] += delta;
  } else if (op == 1ULL) {
    c->pn_n[rbase + r] += delta;
  } else if (op == 2ULL) {
    if (ts > c->lww_add[eidx]) c->lww_add[eidx] = ts;
    uint8_t t = c->next_tag[r];
    c->next_tag[r] = (uint8_t)((t + 1U) & 7U);
    uint64_t bit = 1ULL << (r * 8 + t);
    c->or_adds[eidx] |= bit;
  } else {
    if (ts > c->lww_rem[eidx]) c->lww_rem[eidx] = ts;
    c->or_rems[eidx] |= c->or_adds[eidx];
  }
}

static void merge_pair(CrdtCluster *restrict c, size_t src, size_t dst) {
  size_t sbase = src * N_REP, dbase = dst * N_REP;
  for (size_t i = 0; i < N_REP; i++) {
    if (c->gc[sbase + i] > c->gc[dbase + i]) c->gc[dbase + i] = c->gc[sbase + i];
    if (c->pn_p[sbase + i] > c->pn_p[dbase + i]) c->pn_p[dbase + i] = c->pn_p[sbase + i];
    if (c->pn_n[sbase + i] > c->pn_n[dbase + i]) c->pn_n[dbase + i] = c->pn_n[sbase + i];
  }
  const uint64_t *restrict sa = c->lww_add + src * N_ELEMS;
  uint64_t *restrict da = c->lww_add + dst * N_ELEMS;
  const uint64_t *restrict sr = c->lww_rem + src * N_ELEMS;
  uint64_t *restrict dr = c->lww_rem + dst * N_ELEMS;
  const uint64_t *restrict soa = c->or_adds + src * N_ELEMS;
  uint64_t *restrict doa = c->or_adds + dst * N_ELEMS;
  const uint64_t *restrict sor = c->or_rems + src * N_ELEMS;
  uint64_t *restrict dor = c->or_rems + dst * N_ELEMS;
  for (size_t e = 0; e < N_ELEMS; e++) {
    if (sa[e] > da[e]) da[e] = sa[e];
    if (sr[e] > dr[e]) dr[e] = sr[e];
    doa[e] |= soa[e];
    dor[e] |= sor[e];
  }
}

static uint64_t digest_replica(const CrdtCluster *restrict c, size_t r) {
  size_t rbase = r * N_REP;
  uint64_t gsum = 0, psum = 0, nsum = 0;
  for (size_t i = 0; i < N_REP; i++) {
    gsum += c->gc[rbase + i];
    psum += c->pn_p[rbase + i];
    nsum += c->pn_n[rbase + i];
  }
  size_t ebase = r * N_ELEMS;
  uint64_t lww_cnt = 0, or_cnt = 0, acc = gsum ^ (psum - nsum);
  for (size_t e = 0; e < N_ELEMS; e++) {
    if (c->lww_add[ebase + e] >= c->lww_rem[ebase + e] && c->lww_add[ebase + e] > 0ULL) {
      lww_cnt++;
      acc = (acc * 31ULL) ^ ((uint64_t)e + 1ULL);
    }
    if ((c->or_adds[ebase + e] & ~c->or_rems[ebase + e]) != 0ULL) {
      or_cnt++;
      acc = (acc * 131ULL) ^ ((uint64_t)e + 1024ULL);
    }
  }
  return acc ^ (lww_cnt << 20) ^ (or_cnt << 36);
}

int main(void) {
  CrdtCluster *crdt = (CrdtCluster *)calloc(1, sizeof(CrdtCluster));
  uint64_t rng = 0x71800718c2d70718ULL;

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t ts = 1;
  for (size_t round = 0; round < 512; round++) {
    for (size_t m = 0; m < 512; m++) {
      rng = splitmix64(rng);
      ts++;
      size_t r = (size_t)rng & (N_REP - 1);
      size_t elem = (size_t)(rng >> 8) & (N_ELEMS - 1);
      uint64_t op = (rng >> 20) & 3ULL;
      uint64_t delta = 1ULL + ((rng >> 24) & 15ULL);
      apply_local_op(crdt, r, elem, op, ts, delta);
    }
    for (size_t g = 0; g < 8; g++) {
      rng = splitmix64(rng);
      size_t s = (size_t)rng & (N_REP - 1);
      size_t d = (size_t)(rng >> 8) & (N_REP - 1);
      if (s != d) merge_pair(crdt, s, d);
    }
    if ((round & 31) == 31) {
      for (size_t r = 1; r < N_REP; r++) merge_pair(crdt, r, 0);
      for (size_t r = 1; r < N_REP; r++) merge_pair(crdt, 0, r);
      uint64_t d0 = digest_replica(crdt, 0);
      uint64_t mismatches = 0;
      for (size_t r = 1; r < N_REP; r++) {
        if (digest_replica(crdt, r) != d0) mismatches++;
      }
      checksum = (checksum ^ d0 ^ (mismatches << 48)) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0359_crdt_counters_sets checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(crdt);
  return 0;
}
