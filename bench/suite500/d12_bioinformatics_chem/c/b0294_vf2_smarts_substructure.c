#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_TARGETS = 320, T_ATOMS = 24, Q_ATOMS = 6, N_QUERIES = 8 };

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
  size_t n;
  uint8_t elem[T_ATOMS];
  uint8_t adj[T_ATOMS * T_ATOMS];
  size_t deg[T_ATOMS];
} ChemGraph;

static inline void add_bond(ChemGraph *g, size_t u, size_t v, uint8_t bo) {
  g->adj[u * g->n + v] = bo;
  g->adj[v * g->n + u] = bo;
}

static void finish_deg(ChemGraph *g) {
  for (size_t u = 0; u < g->n; u++) {
    size_t d = 0;
    for (size_t v = 0; v < g->n; v++) if (g->adj[u * g->n + v]) d++;
    g->deg[u] = d;
  }
}

static void gen_target(uint64_t seed, ChemGraph *g) {
  static const uint8_t elems[8] = {6, 6, 6, 6, 7, 8, 7, 16};
  memset(g, 0, sizeof(*g));
  g->n = T_ATOMS;
  uint64_t rng = seed;
  for (size_t i = 0; i < T_ATOMS; i++) {
    rng = splitmix64(rng);
    g->elem[i] = i < 6 ? 6 : elems[rng & 7ULL];
  }
  for (size_t i = 0; i < 6; i++) add_bond(g, i, (i + 1) % 6, 4);
  add_bond(g, 2, 6, 1); add_bond(g, 6, 7, 2); add_bond(g, 7, 8, 1); add_bond(g, 8, 3, 1);
  for (size_t a = 9; a < T_ATOMS; a++) {
    rng = splitmix64(rng);
    size_t p = (size_t)(rng % (uint64_t)a);
    uint8_t bo = ((rng >> 8) & 7ULL) == 0 ? 2 : 1;
    add_bond(g, p, a, bo);
  }
  finish_deg(g);
}

static void build_query(size_t kind, ChemGraph *q) {
  memset(q, 0, sizeof(*q));
  q->n = Q_ATOMS;
  if (kind == 0) {
    for (size_t i = 0; i < 6; i++) { q->elem[i] = 6; add_bond(q, i, (i + 1) % 6, 4); }
  } else if (kind == 1) {
    uint8_t e[6] = {6, 6, 6, 7, 6, 0};
    memcpy(q->elem, e, 6);
    add_bond(q, 0, 1, 4); add_bond(q, 1, 2, 4); add_bond(q, 2, 3, 9);
    add_bond(q, 2, 4, 4); add_bond(q, 3, 5, 9);
  } else if (kind == 2) {
    uint8_t e[6] = {6, 8, 0, 6, 6, 0};
    memcpy(q->elem, e, 6);
    add_bond(q, 0, 1, 2); add_bond(q, 0, 2, 9); add_bond(q, 2, 3, 9);
    add_bond(q, 3, 4, 9); add_bond(q, 4, 5, 9);
  } else if (kind == 3) {
    uint8_t e[6] = {6, 6, 0, 0, 0, 6};
    memcpy(q->elem, e, 6);
    add_bond(q, 0, 1, 4); add_bond(q, 1, 2, 1); add_bond(q, 2, 3, 2);
    add_bond(q, 3, 4, 1); add_bond(q, 4, 0, 1); add_bond(q, 1, 5, 4);
  } else {
    uint8_t het = (kind & 1) == 0 ? 7 : 8;
    uint8_t e[6] = {6, 6, het, 6, 0, 0};
    memcpy(q->elem, e, 6);
    add_bond(q, 0, 1, 9); add_bond(q, 1, 2, 9); add_bond(q, 1, 3, 9);
    add_bond(q, 3, 4, 9); add_bond(q, 0, 5, 9);
  }
  finish_deg(q);
}

static uint64_t vf2_count_matches(const ChemGraph *restrict q, const ChemGraph *restrict t) {
  int32_t mapping[Q_ATOMS];
  uint8_t used_t[T_ATOMS] = {0};
  size_t cand_idx[Q_ATOMS] = {0};
  for (size_t i = 0; i < Q_ATOMS; i++) mapping[i] = -1;

  size_t depth = 0;
  uint64_t hits = 0;
  for (size_t steps = 0; steps < 8192; steps++) {
    if (depth == Q_ATOMS) {
      hits++;
      if (hits >= 8) break;
      depth--;
      used_t[mapping[depth]] = 0;
      mapping[depth] = -1;
      continue;
    }
    int placed = 0;
    uint8_t qe = q->elem[depth];
    size_t qd = q->deg[depth];
    for (size_t tv = cand_idx[depth]; tv < T_ATOMS; tv++) {
      if (used_t[tv]) continue;
      if (qe != 0 && t->elem[tv] != qe) continue;
      if (t->deg[tv] < qd) continue;
      int ok = 1;
      for (size_t pq = 0; pq < depth; pq++) {
        uint8_t qbo = q->adj[depth * Q_ATOMS + pq];
        if (qbo != 0) {
          uint8_t tbo = t->adj[tv * T_ATOMS + (size_t)mapping[pq]];
          if (tbo == 0 || (qbo != 9 && qbo != tbo)) { ok = 0; break; }
        }
      }
      if (ok) {
        cand_idx[depth] = tv + 1;
        mapping[depth] = (int32_t)tv;
        used_t[tv] = 1;
        depth++;
        if (depth < Q_ATOMS) cand_idx[depth] = 0;
        placed = 1;
        break;
      }
    }
    if (!placed) {
      cand_idx[depth] = 0;
      if (depth == 0) break;
      depth--;
      used_t[mapping[depth]] = 0;
      mapping[depth] = -1;
    }
  }
  return hits;
}

int main(void) {
  ChemGraph *targets = (ChemGraph *)malloc(N_TARGETS * sizeof(ChemGraph));
  for (size_t i = 0; i < N_TARGETS; i++) gen_target(0x0595a000ULL + (uint64_t)i * 0x9e3779b9ULL, &targets[i]);
  ChemGraph queries[N_QUERIES];
  for (size_t q = 0; q < N_QUERIES; q++) build_query(q, &queries[q]);

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 4; rep++) {
    for (size_t q = 0; q < N_QUERIES; q++) {
      uint64_t q_hits = 0;
      for (size_t ti = 0; ti < N_TARGETS; ti++) {
        uint64_t h = vf2_count_matches(&queries[q], &targets[ti]);
        q_hits += h;
        checksum = (checksum ^ h ^ ((uint64_t)ti << 4)) * 0x100000001b3ULL;
      }
      checksum = (checksum ^ q_hits ^ ((uint64_t)q << 16)) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0294_vf2_smarts_substructure checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(targets);
  return 0;
}
