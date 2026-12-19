#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  NVARS = 44, NLITS = 88, NCLAUSES = 190,
  INSTANCES = 180, MAX_NODES = 65536, WATCH_CAP = 512
};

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

static inline int8_t lit_val(const int8_t *restrict assign, uint32_t lit) {
  int8_t a = assign[lit >> 1];
  if (a == 0) return 0;
  return (((lit & 1U) == 0U && a > 0) || ((lit & 1U) == 1U && a < 0)) ? 1 : -1;
}

static void gen_3sat_lits(uint32_t *restrict clauses, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t c = 0; c < NCLAUSES; c++) {
    rng = splitmix64(rng);
    uint32_t v0 = (uint32_t)(rng % NVARS);
    rng = splitmix64(rng);
    uint32_t v1 = (uint32_t)(rng % NVARS);
    if (v1 == v0) v1 = (v1 + 1U) % NVARS;
    rng = splitmix64(rng);
    uint32_t v2 = (uint32_t)(rng % NVARS);
    if (v2 == v0 || v2 == v1) v2 = (v1 + 1U) % NVARS;
    rng = splitmix64(rng);
    clauses[c * 3 + 0] = (v0 << 1) | (uint32_t)(rng & 1ULL);
    clauses[c * 3 + 1] = (v1 << 1) | (uint32_t)((rng >> 1) & 1ULL);
    clauses[c * 3 + 2] = (v2 << 1) | (uint32_t)((rng >> 2) & 1ULL);
  }
}

static void init_watches(const uint32_t *restrict clauses,
                         int32_t *restrict w_head, int32_t *restrict w_next,
                         uint32_t *restrict w_cl) {
  for (size_t l = 0; l < NLITS; l++) w_head[l] = -1;
  for (size_t c = 0; c < NCLAUSES; c++) {
    uint32_t l0 = clauses[c * 3 + 0], l1 = clauses[c * 3 + 1];
    size_t s0 = c * 2, s1 = c * 2 + 1;
    w_cl[s0] = (uint32_t)c;
    w_next[s0] = w_head[l0];
    w_head[l0] = (int32_t)s0;
    w_cl[s1] = (uint32_t)c;
    w_next[s1] = w_head[l1];
    w_head[l1] = (int32_t)s1;
  }
}

static bool propagate_one_lit(uint32_t false_lit, uint32_t *restrict clauses,
                              int32_t *restrict w_head, int32_t *restrict w_next,
                              const uint32_t *restrict w_cl,
                              int8_t *restrict assign, uint32_t *restrict trail,
                              size_t *restrict trail_len_p) {
  size_t trail_len = *trail_len_p;
  int32_t prev_slot = -1;
  int32_t cur = w_head[false_lit];
  for (size_t steps = 0; cur >= 0 && (size_t)cur < WATCH_CAP && steps < WATCH_CAP; steps++) {
    size_t slot = (size_t)cur;
    int32_t nxt = w_next[slot];
    size_t c = (size_t)w_cl[slot];
    size_t base = c * 3;
    uint32_t l0 = clauses[base], l1 = clauses[base + 1], l2 = clauses[base + 2];
    if (l0 == false_lit) {
      clauses[base] = l1;
      clauses[base + 1] = l0;
      uint32_t tmp = l0; l0 = l1; l1 = tmp;
    }
    if (lit_val(assign, l0) == 1) {
      prev_slot = cur;
      cur = nxt;
    } else if (lit_val(assign, l2) != -1) {
      clauses[base + 1] = l2;
      clauses[base + 2] = l1;
      if (prev_slot < 0) w_head[false_lit] = nxt;
      else w_next[prev_slot] = nxt;
      w_next[slot] = w_head[l2];
      w_head[l2] = cur;
      cur = nxt;
    } else if (lit_val(assign, l0) == -1) {
      *trail_len_p = trail_len;
      return true;
    } else {
      size_t v = l0 >> 1;
      if (assign[v] == 0 && trail_len < NVARS) {
        assign[v] = ((l0 & 1U) == 0U) ? 1 : -1;
        trail[trail_len++] = l0;
      }
      prev_slot = cur;
      cur = nxt;
    }
  }
  *trail_len_p = trail_len;
  return false;
}

static uint64_t solve_2wl(uint32_t *restrict clauses, int32_t *restrict w_head,
                          int32_t *restrict w_next, uint32_t *restrict w_cl,
                          int8_t *restrict assign, uint32_t *restrict trail,
                          size_t *restrict dec_var, int8_t *restrict dec_phase,
                          size_t *restrict dec_mark) {
  init_watches(clauses, w_head, w_next, w_cl);
  for (size_t i = 0; i < NVARS; i++) assign[i] = 0;
  size_t level = 0, qhead = 0, trail_len = 0;
  uint64_t nodes = 0, sat = 0;
  for (size_t step = 0; step < MAX_NODES; step++) {
    nodes++;
    bool conflict = false;
    while (qhead < trail_len && qhead < NVARS) {
      uint32_t lit = trail[qhead++];
      if (propagate_one_lit(lit ^ 1U, clauses, w_head, w_next, w_cl, assign, trail, &trail_len)) {
        conflict = true;
        break;
      }
    }
    if (conflict) {
      bool ok = false;
      while (level > 0) {
        level--;
        size_t mark = dec_mark[level];
        while (trail_len > mark) {
          uint32_t lt = trail[--trail_len];
          assign[lt >> 1] = 0;
        }
        if (dec_phase[level] == 1) {
          size_t dv = dec_var[level];
          dec_phase[level] = -1;
          dec_mark[level] = trail_len;
          assign[dv] = -1;
          trail[trail_len++] = ((uint32_t)dv << 1) | 1U;
          level++;
          qhead = trail_len - 1;
          ok = true;
          break;
        }
      }
      if (!ok) break;
    } else {
      size_t pick = NVARS;
      for (size_t v = 0; v < NVARS; v++) {
        if (assign[v] == 0) { pick = v; break; }
      }
      if (pick == NVARS) { sat = 1; break; }
      dec_var[level] = pick;
      dec_phase[level] = 1;
      dec_mark[level] = trail_len;
      assign[pick] = 1;
      trail[trail_len++] = (uint32_t)pick << 1;
      qhead = trail_len - 1;
      level++;
    }
  }
  return (sat << 40) ^ nodes;
}

int main(void) {
  uint32_t clauses[NCLAUSES * 3], w_cl[WATCH_CAP], trail[NVARS];
  int32_t w_head[NLITS], w_next[WATCH_CAP];
  int8_t assign[NVARS], dec_phase[NVARS];
  size_t dec_var[NVARS], dec_mark[NVARS];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    gen_3sat_lits(clauses, 0x29aabbccdd000001ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    uint64_t r = solve_2wl(clauses, w_head, w_next, w_cl, assign, trail, dec_var, dec_phase, dec_mark);
    h = (h ^ r) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d29_sat_2watched_literals checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
