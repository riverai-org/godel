#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0180_sharp_sat_dpll_cache`): Exact #SAT DPLL model counter with
   connected-component decomposition and Zobrist component caching. */

enum {
  NVARS = 28,
  NCLAUSES = 64,
  CACHE_SIZE = 65536,
  CACHE_MASK = 65535,
  INSTANCES = 24
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static void gen_banded_3sat(uint64_t seed, uint32_t *restrict cl, uint64_t *restrict zob_var,
                            uint64_t *restrict zob_cl) {
  uint64_t rng = seed;
  for (size_t v = 0; v < NVARS; v++) {
    rng = splitmix64(rng);
    zob_var[v] = rng | 1ULL;
  }
  for (size_t c = 0; c < NCLAUSES; c++) {
    rng = splitmix64(rng);
    zob_cl[c] = rng | 1ULL;
  }
  for (size_t c = 0; c < NCLAUSES; c++) {
    rng = splitmix64(rng);
    size_t center = (c * NVARS) / NCLAUSES;
    size_t lo = center >= 4 ? center - 4 : 0;
    size_t hi = center + 5 < NVARS ? center + 5 : NVARS;
    uint64_t span = (uint64_t)(hi - lo);
    uint32_t v0 = (uint32_t)lo + (uint32_t)(rng % span);
    rng = splitmix64(rng);
    uint32_t v1 = (uint32_t)lo + (uint32_t)(rng % span);
    if (v1 == v0) v1 = (uint32_t)lo + ((v1 - (uint32_t)lo + 1U) % (uint32_t)span);
    rng = splitmix64(rng);
    uint32_t v2 = (uint32_t)lo + (uint32_t)(rng % span);
    if (v2 == v0 || v2 == v1) {
      v2 = (uint32_t)lo + ((v1 - (uint32_t)lo + 1U) % (uint32_t)span);
      if (v2 == v0) v2 = (uint32_t)lo + ((v2 - (uint32_t)lo + 1U) % (uint32_t)span);
    }
    rng = splitmix64(rng);
    cl[c * 3] = (v0 << 1) | (uint32_t)(rng & 1ULL);
    cl[c * 3 + 1] = (v1 << 1) | (uint32_t)((rng >> 1) & 1ULL);
    cl[c * 3 + 2] = (v2 << 1) | (uint32_t)((rng >> 2) & 1ULL);
  }
}

static bool propagate_comp(const uint32_t *restrict cl, int8_t *restrict assign,
                           uint32_t *restrict trail, size_t tbase, uint32_t vmask0, uint64_t cmask0,
                           size_t *restrict out_tlen, uint32_t *restrict out_vm,
                           uint64_t *restrict out_cm) {
  size_t tlen = tbase;
  uint32_t vmask = vmask0;
  uint64_t cmask = cmask0;
  for (size_t round = 0; round <= NVARS; round++) {
    bool changed = false;
    uint64_t next_cmask = 0;
    for (size_t c = 0; c < NCLAUSES; c++) {
      uint64_t cbit = 1ULL << c;
      if ((cmask & cbit) == 0ULL) continue;
      bool sat = false;
      uint32_t unset_cnt = 0;
      uint32_t last_unset = 0;
      for (size_t k = 0; k < 3; k++) {
        uint32_t lit = cl[c * 3 + k];
        int8_t lv = lit_val(assign, lit);
        if (lv == 1) {
          sat = true;
          break;
        }
        if (lv == 0) {
          unset_cnt++;
          last_unset = lit;
        }
      }
      if (sat) continue;
      if (unset_cnt == 0U) {
        *out_tlen = tlen;
        *out_vm = vmask;
        *out_cm = cmask;
        return true;
      }
      if (unset_cnt == 1U) {
        size_t v = last_unset >> 1;
        assign[v] = (last_unset & 1U) == 0U ? 1 : -1;
        vmask &= ~(1U << v);
        trail[tlen++] = (uint32_t)v;
        changed = true;
      } else {
        next_cmask |= cbit;
      }
    }
    cmask = next_cmask;
    if (!changed) break;
  }
  *out_tlen = tlen;
  *out_vm = vmask;
  *out_cm = cmask;
  return false;
}

static uint64_t count_component(size_t depth, uint32_t vmask0, uint64_t cmask0,
                                const uint32_t *restrict cl, const uint64_t *restrict zob_var,
                                const uint64_t *restrict zob_cl, int8_t *restrict assign,
                                uint32_t *restrict trail, size_t tbase,
                                uint64_t *restrict cache_key, uint64_t *restrict cache_val) {
  size_t tlen = tbase;
  uint32_t vmask = vmask0;
  uint64_t cmask = cmask0;
  bool confl = propagate_comp(cl, assign, trail, tbase, vmask0, cmask0, &tlen, &vmask, &cmask);
  if (confl) {
    for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
    return 0ULL;
  }
  if (cmask == 0ULL) {
    uint32_t free_vars = (uint32_t)__builtin_popcount(vmask);
    for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
    return 1ULL << free_vars;
  }

  uint64_t total = 1ULL;
  uint32_t rem_v = vmask;
  uint64_t rem_c = cmask;
  while (rem_c != 0ULL && total != 0ULL) {
    uint32_t comp_v = 0;
    uint64_t comp_c = 0;
    for (size_t c = 0; c < NCLAUSES; c++) {
      uint64_t cbit = 1ULL << c;
      if ((rem_c & cbit) != 0ULL) {
        comp_c = cbit;
        rem_c &= ~cbit;
        for (size_t k = 0; k < 3; k++) {
          size_t v = cl[c * 3 + k] >> 1;
          uint32_t vbit = 1U << v;
          if ((rem_v & vbit) != 0U) {
            comp_v |= vbit;
            rem_v &= ~vbit;
          }
        }
        break;
      }
    }
    for (;;) {
      bool expanded = false;
      for (size_t c = 0; c < NCLAUSES; c++) {
        uint64_t cbit = 1ULL << c;
        if ((rem_c & cbit) == 0ULL) continue;
        bool touches = false;
        for (size_t k = 0; k < 3; k++) {
          size_t v = cl[c * 3 + k] >> 1;
          if ((comp_v & (1U << v)) != 0U) {
            touches = true;
            break;
          }
        }
        if (touches) {
          comp_c |= cbit;
          rem_c &= ~cbit;
          for (size_t k = 0; k < 3; k++) {
            size_t v = cl[c * 3 + k] >> 1;
            uint32_t vbit = 1U << v;
            if ((rem_v & vbit) != 0U) {
              comp_v |= vbit;
              rem_v &= ~vbit;
            }
          }
          expanded = true;
        }
      }
      if (!expanded) break;
    }

    uint64_t key = 0x517cc1b727220a95ULL;
    for (size_t v = 0; v < NVARS; v++) {
      if ((comp_v & (1U << v)) != 0U) key ^= zob_var[v];
    }
    for (size_t c = 0; c < NCLAUSES; c++) {
      if ((comp_c & (1ULL << c)) != 0ULL) key ^= zob_cl[c];
    }
    if (key == 0ULL) key = 1ULL;
    size_t slot = (size_t)(key ^ (key >> 16)) & CACHE_MASK;
    if (cache_key[slot] == key) {
      total *= cache_val[slot];
    } else if (depth < NVARS) {
      size_t best_v = NVARS;
      uint32_t best_deg = 0;
      for (size_t v = 0; v < NVARS; v++) {
        if ((comp_v & (1U << v)) == 0U) continue;
        uint32_t d = 0;
        for (size_t c = 0; c < NCLAUSES; c++) {
          if ((comp_c & (1ULL << c)) != 0ULL) {
            if ((cl[c * 3] >> 1) == v || (cl[c * 3 + 1] >> 1) == v ||
                (cl[c * 3 + 2] >> 1) == v) {
              d++;
            }
          }
        }
        if (best_v == NVARS || d > best_deg) {
          best_v = v;
          best_deg = d;
        }
      }
      uint32_t next_v = comp_v & ~(1U << best_v);
      assign[best_v] = 1;
      uint64_t cnt_t = count_component(depth + 1, next_v, comp_c, cl, zob_var, zob_cl, assign,
                                       trail, tlen, cache_key, cache_val);
      assign[best_v] = -1;
      uint64_t cnt_f = count_component(depth + 1, next_v, comp_c, cl, zob_var, zob_cl, assign,
                                       trail, tlen, cache_key, cache_val);
      assign[best_v] = 0;
      uint64_t sub = cnt_t + cnt_f;
      cache_key[slot] = key;
      cache_val[slot] = sub;
      total *= sub;
    }
  }

  if (total != 0ULL && rem_v != 0U) {
    total <<= (uint32_t)__builtin_popcount(rem_v);
  }
  for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
  return total;
}

int main(void) {
  uint32_t *cl = (uint32_t *)calloc(NCLAUSES * 3, sizeof(uint32_t));
  uint64_t *zob_var = (uint64_t *)calloc(NVARS, sizeof(uint64_t));
  uint64_t *zob_cl = (uint64_t *)calloc(NCLAUSES, sizeof(uint64_t));
  int8_t *assign = (int8_t *)calloc(NVARS, sizeof(int8_t));
  uint32_t *trail = (uint32_t *)calloc(NVARS * 2, sizeof(uint32_t));
  uint64_t *cache_key = (uint64_t *)calloc(CACHE_SIZE, sizeof(uint64_t));
  uint64_t *cache_val = (uint64_t *)calloc(CACHE_SIZE, sizeof(uint64_t));

  uint32_t all_vars = (1U << NVARS) - 1U;
  uint64_t all_clauses = 0xffffffffffffffffULL;

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3550deadbeef0001ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    gen_banded_3sat(seed, cl, zob_var, zob_cl);
    memset(cache_key, 0, CACHE_SIZE * sizeof(uint64_t));
    memset(assign, 0, NVARS * sizeof(int8_t));
    uint64_t models = count_component(0, all_vars, all_clauses, cl, zob_var, zob_cl, assign, trail,
                                      0, cache_key, cache_val);
    checksum = fnv_mix(checksum, models);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0180_sharp_sat_dpll_cache checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(cl);
  free(zob_var);
  free(zob_cl);
  free(assign);
  free(trail);
  free(cache_key);
  free(cache_val);
  return 0;
}
