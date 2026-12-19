#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0182_smt_diff_logic_dpllt`): DPLL(T) Difference-Logic (`x - y <= c`)
   SMT solver combining Boolean DPLL with Bellman-Ford negative-cycle theory conflict clauses. */

enum {
  NDIFF_VARS = 16,
  NATOMS = 36,
  NBOOL_CL = 42,
  MAX_CL = 512,
  MAX_CL_LITS = 4096,
  INSTANCES = 500
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

typedef struct {
  uint8_t u;
  uint8_t v;
  int32_t c;
} DiffAtom;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline int8_t lit_val(const int8_t *restrict assign, uint32_t lit) {
  int8_t a = assign[lit >> 1];
  if (a == 0) return 0;
  if (((lit & 1U) == 0U && a > 0) || ((lit & 1U) == 1U && a < 0)) return 1;
  return -1;
}

static void gen_diff_smt(uint64_t seed, DiffAtom *restrict atoms, uint32_t *restrict lit_pool,
                         uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                         size_t *restrict out_ncl, size_t *restrict out_pool) {
  uint64_t rng = seed;
  for (size_t a = 0; a < NATOMS; a++) {
    rng = splitmix64(rng);
    uint8_t u = (uint8_t)(rng % NDIFF_VARS);
    rng = splitmix64(rng);
    uint8_t v = (uint8_t)(rng % NDIFF_VARS);
    if (v == u) v = (uint8_t)((v + 1U) % NDIFF_VARS);
    rng = splitmix64(rng);
    int32_t c = (int32_t)(rng % 15ULL) - 6;
    atoms[a] = (DiffAtom){u, v, c};
  }
  size_t pos = 0;
  for (size_t cl = 0; cl < NBOOL_CL; cl++) {
    cl_off[cl] = (uint32_t)pos;
    cl_len[cl] = 3U;
    for (size_t k = 0; k < 3; k++) {
      rng = splitmix64(rng);
      uint32_t a = (uint32_t)(rng % NATOMS);
      uint32_t s = (uint32_t)((rng >> 8) & 1ULL);
      lit_pool[pos + k] = (a << 1) | s;
    }
    pos += 3;
  }
  *out_ncl = NBOOL_CL;
  *out_pool = pos;
}

static size_t check_diff_theory(const DiffAtom *restrict atoms, const int8_t *restrict assign,
                                int32_t *restrict dist, int32_t *restrict pred_v,
                                uint32_t *restrict pred_lit, uint8_t *restrict seen,
                                uint32_t *restrict lemma) {
  for (size_t i = 0; i < NDIFF_VARS; i++) {
    dist[i] = 0;
    pred_v[i] = -1;
    pred_lit[i] = 0;
  }
  int32_t last_updated = -1;
  for (size_t round = 0; round < NDIFF_VARS; round++) {
    bool changed = false;
    last_updated = -1;
    for (size_t a = 0; a < NATOMS; a++) {
      int8_t av = assign[a];
      if (av == 0) continue;
      DiffAtom at = atoms[a];
      size_t src = av > 0 ? at.v : at.u;
      size_t dst = av > 0 ? at.u : at.v;
      int32_t w = av > 0 ? at.c : (-at.c - 1);
      int32_t cand = dist[src] + w;
      if (cand < dist[dst]) {
        dist[dst] = cand;
        pred_v[dst] = (int32_t)src;
        pred_lit[dst] = ((uint32_t)a << 1) | (av > 0 ? 0U : 1U);
        changed = true;
        last_updated = (int32_t)dst;
      }
    }
    if (!changed) return 0;
    if (round + 1 == NDIFF_VARS && last_updated >= 0) {
      size_t cur = (size_t)last_updated;
      for (size_t step = 0; step < NDIFF_VARS; step++) {
        int32_t p = pred_v[cur];
        if (p < 0) break;
        cur = (size_t)p;
      }
      memset(seen, 0, NDIFF_VARS);
      size_t llen = 0;
      for (size_t walk = 0; walk < NDIFF_VARS; walk++) {
        if (seen[cur] != 0U) break;
        seen[cur] = 1U;
        lemma[llen++] = pred_lit[cur] ^ 1U;
        int32_t p = pred_v[cur];
        if (p < 0) break;
        cur = (size_t)p;
      }
      return llen;
    }
  }
  return 0;
}

static bool bool_propagate(const uint32_t *restrict lit_pool, const uint32_t *restrict cl_off,
                           const uint32_t *restrict cl_len, size_t ncl, int8_t *restrict assign,
                           uint32_t *restrict trail, size_t tbase, size_t *restrict out_tlen) {
  size_t tlen = tbase;
  for (size_t round = 0; round <= NATOMS; round++) {
    bool changed = false;
    for (size_t c = 0; c < ncl; c++) {
      size_t off = cl_off[c], len = cl_len[c];
      bool sat = false;
      uint32_t unset_cnt = 0, last_lit = 0;
      for (size_t k = 0; k < len; k++) {
        uint32_t lit = lit_pool[off + k];
        int8_t lv = lit_val(assign, lit);
        if (lv == 1) {
          sat = true;
          break;
        }
        if (lv == 0) {
          unset_cnt++;
          last_lit = lit;
        }
      }
      if (!sat) {
        if (unset_cnt == 0U) {
          *out_tlen = tlen;
          return true;
        }
        if (unset_cnt == 1U) {
          size_t v = last_lit >> 1;
          assign[v] = (last_lit & 1U) == 0U ? 1 : -1;
          trail[tlen++] = (uint32_t)v;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  *out_tlen = tlen;
  return false;
}

static bool dpllt_search(size_t depth, const DiffAtom *restrict atoms, uint32_t *restrict lit_pool,
                         uint32_t *restrict cl_off, uint32_t *restrict cl_len,
                         size_t *restrict io_ncl, size_t *restrict io_pool,
                         int8_t *restrict assign, uint32_t *restrict trail, size_t tbase,
                         int32_t *restrict dist, int32_t *restrict pred_v,
                         uint32_t *restrict pred_lit, uint8_t *restrict seen,
                         uint32_t *restrict lemma, uint64_t *restrict io_lemmas) {
  size_t tlen = tbase;
  if (bool_propagate(lit_pool, cl_off, cl_len, *io_ncl, assign, trail, tbase, &tlen)) {
    for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
    return false;
  }
  size_t llen = check_diff_theory(atoms, assign, dist, pred_v, pred_lit, seen, lemma);
  if (llen > 0) {
    (*io_lemmas)++;
    if (*io_ncl < MAX_CL && *io_pool + llen <= MAX_CL_LITS) {
      size_t cid = (*io_ncl)++;
      cl_off[cid] = (uint32_t)*io_pool;
      cl_len[cid] = (uint32_t)llen;
      for (size_t k = 0; k < llen; k++) lit_pool[*io_pool + k] = lemma[k];
      *io_pool += llen;
    }
    for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
    return false;
  }
  size_t pick = NATOMS;
  for (size_t a = 0; a < NATOMS; a++) {
    if (assign[a] == 0) {
      pick = a;
      break;
    }
  }
  if (pick == NATOMS) return true;

  if (depth < NATOMS) {
    assign[pick] = 1;
    if (dpllt_search(depth + 1, atoms, lit_pool, cl_off, cl_len, io_ncl, io_pool, assign, trail,
                     tlen, dist, pred_v, pred_lit, seen, lemma, io_lemmas)) {
      return true;
    }
    assign[pick] = -1;
    if (dpllt_search(depth + 1, atoms, lit_pool, cl_off, cl_len, io_ncl, io_pool, assign, trail,
                     tlen, dist, pred_v, pred_lit, seen, lemma, io_lemmas)) {
      return true;
    }
    assign[pick] = 0;
  }
  for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
  return false;
}

int main(void) {
  DiffAtom *atoms = (DiffAtom *)calloc(NATOMS, sizeof(DiffAtom));
  uint32_t *lit_pool = (uint32_t *)calloc(MAX_CL_LITS, sizeof(uint32_t));
  uint32_t *cl_off = (uint32_t *)calloc(MAX_CL, sizeof(uint32_t));
  uint32_t *cl_len = (uint32_t *)calloc(MAX_CL, sizeof(uint32_t));
  int8_t *assign = (int8_t *)calloc(NATOMS, sizeof(int8_t));
  uint32_t *trail = (uint32_t *)calloc(NATOMS * 2, sizeof(uint32_t));
  int32_t *dist = (int32_t *)calloc(NDIFF_VARS, sizeof(int32_t));
  int32_t *pred_v = (int32_t *)calloc(NDIFF_VARS, sizeof(int32_t));
  uint32_t *pred_lit = (uint32_t *)calloc(NDIFF_VARS, sizeof(uint32_t));
  uint8_t *seen = (uint8_t *)calloc(NDIFF_VARS, sizeof(uint8_t));
  uint32_t *lemma = (uint32_t *)calloc(NDIFF_VARS + 2, sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3570cafe12340001ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    size_t ncl = 0, pool = 0;
    gen_diff_smt(seed, atoms, lit_pool, cl_off, cl_len, &ncl, &pool);
    memset(assign, 0, NATOMS);
    uint64_t lemmas = 0;
    bool sat = dpllt_search(0, atoms, lit_pool, cl_off, cl_len, &ncl, &pool, assign, trail, 0, dist,
                            pred_v, pred_lit, seen, lemma, &lemmas);
    uint64_t dh = FNV_OFFSET;
    if (sat) {
      for (size_t i = 0; i < NDIFF_VARS; i++) dh = fnv_mix(dh, (uint64_t)(dist[i] + 100000));
    }
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, sat ? 1ULL : 0ULL), lemmas), dh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0182_smt_diff_logic_dpllt checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(atoms);
  free(lit_pool);
  free(cl_off);
  free(cl_len);
  free(assign);
  free(trail);
  free(dist);
  free(pred_v);
  free(pred_lit);
  free(seen);
  free(lemma);
  return 0;
}
