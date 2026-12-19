#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { NVARS = 40, NCLAUSES = 172, INSTANCES = 24, MAX_NODES = 65536 };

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

static void gen_3sat(int32_t *restrict clauses, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t c = 0; c < NCLAUSES; c++) {
    rng = splitmix64(rng);
    int32_t v0 = (int32_t)(rng % NVARS) + 1;
    rng = splitmix64(rng);
    int32_t v1 = (int32_t)(rng % NVARS) + 1;
    if (v1 == v0) v1 = (v1 % NVARS) + 1;
    rng = splitmix64(rng);
    int32_t v2 = (int32_t)(rng % NVARS) + 1;
    if (v2 == v0 || v2 == v1) v2 = ((v1 + 1) % NVARS) + 1;
    rng = splitmix64(rng);
    clauses[c * 3 + 0] = ((rng & 1ULL) == 0ULL) ? v0 : -v0;
    clauses[c * 3 + 1] = ((rng & 2ULL) == 0ULL) ? v1 : -v1;
    clauses[c * 3 + 2] = ((rng & 4ULL) == 0ULL) ? v2 : -v2;
  }
}

static inline int8_t lit_val(const int8_t *restrict assign, int32_t lit) {
  size_t v = (size_t)(lit > 0 ? lit : -lit);
  if (v == 0 || v > NVARS) return 0;
  int8_t a = assign[v];
  if (a == 0) return 0;
  return ((lit > 0 && a > 0) || (lit < 0 && a < 0)) ? 1 : -1;
}

static uint32_t propagate_naive(const int32_t *restrict clauses,
                                int8_t *restrict assign,
                                size_t *restrict trail, size_t *restrict trail_len_p) {
  size_t trail_len = *trail_len_p;
  for (size_t rounds = 0; rounds <= NVARS; rounds++) {
    bool changed = false;
    bool all_sat = true;
    for (size_t c = 0; c < NCLAUSES; c++) {
      int32_t l0 = clauses[c * 3 + 0];
      int32_t l1 = clauses[c * 3 + 1];
      int32_t l2 = clauses[c * 3 + 2];
      int8_t v0 = lit_val(assign, l0);
      int8_t v1 = lit_val(assign, l1);
      int8_t v2 = lit_val(assign, l2);
      if (v0 == 1 || v1 == 1 || v2 == 1) continue;
      all_sat = false;
      uint32_t unassigned = 0;
      int32_t ulit = 0;
      if (v0 == 0) { unassigned++; ulit = l0; }
      if (v1 == 0) { unassigned++; ulit = l1; }
      if (v2 == 0) { unassigned++; ulit = l2; }
      if (unassigned == 0) {
        *trail_len_p = trail_len;
        return 0;
      }
      if (unassigned == 1) {
        size_t uv = (size_t)(ulit > 0 ? ulit : -ulit);
        if (uv >= 1 && uv <= NVARS && assign[uv] == 0 && trail_len < NVARS) {
          assign[uv] = ulit > 0 ? 1 : -1;
          trail[trail_len++] = uv;
          changed = true;
        }
      }
    }
    if (all_sat) {
      *trail_len_p = trail_len;
      return 1;
    }
    if (!changed) {
      *trail_len_p = trail_len;
      return 2;
    }
  }
  *trail_len_p = trail_len;
  return 2;
}

static uint64_t solve_dpll_naive(const int32_t *restrict clauses,
                                 int8_t *restrict assign,
                                 size_t *restrict trail,
                                 size_t *restrict dec_var,
                                 int8_t *restrict dec_phase,
                                 size_t *restrict dec_mark) {
  for (size_t i = 0; i <= NVARS; i++) assign[i] = 0;
  size_t trail_len = 0, level = 0;
  uint64_t nodes = 0, sat = 0;
  for (size_t step = 0; step < MAX_NODES; step++) {
    nodes++;
    uint32_t status = propagate_naive(clauses, assign, trail, &trail_len);
    if (status == 1) { sat = 1; break; }
    if (status == 0) {
      bool backtracked = false;
      while (level > 0) {
        level--;
        size_t mark = dec_mark[level];
        while (trail_len > mark) {
          trail_len--;
          size_t v = trail[trail_len];
          if (v <= NVARS) assign[v] = 0;
        }
        if (dec_phase[level] == 1) {
          size_t dv = dec_var[level];
          dec_phase[level] = -1;
          dec_mark[level] = trail_len;
          if (dv >= 1 && dv <= NVARS && trail_len < NVARS) {
            assign[dv] = -1;
            trail[trail_len++] = dv;
            level++;
            backtracked = true;
          }
          break;
        }
      }
      if (!backtracked) break;
    } else {
      size_t pick = 0;
      for (size_t v = 1; v <= NVARS; v++) {
        if (assign[v] == 0) { pick = v; break; }
      }
      if (pick == 0) { sat = 1; break; }
      if (level < NVARS && trail_len < NVARS) {
        dec_var[level] = pick;
        dec_phase[level] = 1;
        dec_mark[level] = trail_len;
        assign[pick] = 1;
        trail[trail_len++] = pick;
        level++;
      } else {
        break;
      }
    }
  }
  return (sat << 40) ^ nodes;
}

int main(void) {
  int32_t clauses[NCLAUSES * 3];
  int8_t assign[NVARS + 1];
  size_t trail[NVARS + 1], dec_var[NVARS + 1], dec_mark[NVARS + 1];
  int8_t dec_phase[NVARS + 1];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    gen_3sat(clauses, 0x10aabbccdd000001ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    uint64_t r = solve_dpll_naive(clauses, assign, trail, dec_var, dec_phase, dec_mark);
    h = (h ^ r) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d10_dpll_sat_naive checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
