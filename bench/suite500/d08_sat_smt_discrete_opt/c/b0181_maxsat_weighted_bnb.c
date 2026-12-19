#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 08 (`b0181_maxsat_weighted_bnb`): Weighted Partial Max-SAT branch-and-bound
   solver with hard-clause propagation and disjoint unit-contradiction lower bounding. */

enum {
  NVARS = 26,
  NHARD = 28,
  NSOFT = 120,
  NCLAUSES = 148,
  INSTANCES = 16
};

static const uint64_t INF_COST = 1000000000ULL;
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

static void gen_maxsat(uint64_t seed, uint32_t *restrict cl, uint8_t *restrict cl_len,
                       uint32_t *restrict cl_w, uint8_t *restrict planted) {
  uint64_t rng = seed;
  for (size_t v = 0; v < NVARS; v++) {
    rng = splitmix64(rng);
    planted[v] = (uint8_t)(rng & 1ULL);
  }
  for (size_t c = 0; c < NCLAUSES; c++) {
    rng = splitmix64(rng);
    bool is_hard = c < NHARD;
    size_t k = is_hard ? 3 : ((rng & 3ULL) == 0ULL ? 1 : 2);
    cl_len[c] = (uint8_t)k;
    cl_w[c] = is_hard ? 0U : (1U + (uint32_t)((rng >> 8) % 25ULL));
    uint32_t v0 = (uint32_t)(rng % NVARS);
    rng = splitmix64(rng);
    uint32_t v1 = (uint32_t)(rng % NVARS);
    if (v1 == v0) v1 = (v1 + 1U) % NVARS;
    rng = splitmix64(rng);
    uint32_t v2 = (uint32_t)(rng % NVARS);
    if (v2 == v0 || v2 == v1) {
      v2 = (v1 + 1U) % NVARS;
      if (v2 == v0) v2 = (v2 + 1U) % NVARS;
    }
    rng = splitmix64(rng);
    uint32_t s0 = (uint32_t)(rng & 1ULL);
    uint32_t s1 = (uint32_t)((rng >> 1) & 1ULL);
    uint32_t s2 = (uint32_t)((rng >> 2) & 1ULL);
    if (is_hard) {
      bool ok0 = (uint32_t)planted[v0] != s0;
      bool ok1 = (uint32_t)planted[v1] != s1;
      bool ok2 = (uint32_t)planted[v2] != s2;
      if (!ok0 && !ok1 && !ok2) s0 ^= 1U;
    }
    cl[c * 3] = (v0 << 1) | s0;
    cl[c * 3 + 1] = (v1 << 1) | s1;
    cl[c * 3 + 2] = (v2 << 1) | s2;
  }
}

static bool eval_and_propagate(const uint32_t *restrict cl, const uint8_t *restrict cl_len,
                               const uint32_t *restrict cl_w, int8_t *restrict assign,
                               uint32_t *restrict trail, size_t tbase, uint64_t *restrict pos_w,
                               uint64_t *restrict neg_w, uint64_t *restrict score,
                               size_t *restrict out_tlen, uint64_t *restrict out_cost,
                               uint64_t *restrict out_lb, size_t *restrict out_bv) {
  size_t tlen = tbase;
  for (size_t round = 0; round <= NVARS; round++) {
    bool changed = false;
    for (size_t c = 0; c < NHARD; c++) {
      size_t k = cl_len[c];
      bool sat = false;
      uint32_t unset_cnt = 0;
      uint32_t last_lit = 0;
      for (size_t j = 0; j < k; j++) {
        uint32_t lit = cl[c * 3 + j];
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
          *out_cost = INF_COST;
          *out_lb = 0;
          *out_bv = NVARS;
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

  for (size_t v = 0; v < NVARS; v++) {
    pos_w[v] = 0;
    neg_w[v] = 0;
    score[v] = 0;
  }

  uint64_t cur_cost = 0;
  for (size_t c = NHARD; c < NCLAUSES; c++) {
    size_t k = cl_len[c];
    uint64_t w = cl_w[c];
    bool sat = false;
    uint32_t unset_cnt = 0;
    uint32_t last_lit = 0;
    for (size_t j = 0; j < k; j++) {
      uint32_t lit = cl[c * 3 + j];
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
        cur_cost += w;
      } else if (unset_cnt == 1U) {
        size_t v = last_lit >> 1;
        if ((last_lit & 1U) == 0U) pos_w[v] += w;
        else neg_w[v] += w;
        score[v] += w * 4ULL;
      } else {
        for (size_t j = 0; j < k; j++) {
          uint32_t lit = cl[c * 3 + j];
          if (lit_val(assign, lit) == 0) {
            score[lit >> 1] += w;
          }
        }
      }
    }
  }

  uint64_t extra_lb = 0;
  size_t best_v = NVARS;
  uint64_t best_sc = 0;
  for (size_t v = 0; v < NVARS; v++) {
    if (assign[v] == 0) {
      uint64_t pw = pos_w[v], nw = neg_w[v];
      extra_lb += pw < nw ? pw : nw;
      if (best_v == NVARS || score[v] > best_sc) {
        best_v = v;
        best_sc = score[v];
      }
    }
  }
  *out_tlen = tlen;
  *out_cost = cur_cost;
  *out_lb = extra_lb;
  *out_bv = best_v;
  return false;
}

static uint64_t bnb_search(size_t depth, uint64_t best_cost, const uint32_t *restrict cl,
                           const uint8_t *restrict cl_len, const uint32_t *restrict cl_w,
                           int8_t *restrict assign, int8_t *restrict best_assign,
                           uint32_t *restrict trail, size_t tbase, uint64_t *restrict pos_w,
                           uint64_t *restrict neg_w, uint64_t *restrict score) {
  size_t tlen = tbase, best_v = NVARS;
  uint64_t cur_cost = 0, extra_lb = 0;
  bool confl = eval_and_propagate(cl, cl_len, cl_w, assign, trail, tbase, pos_w, neg_w, score,
                                  &tlen, &cur_cost, &extra_lb, &best_v);
  if (confl || cur_cost + extra_lb >= best_cost) {
    for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
    return best_cost;
  }
  if (best_v == NVARS) {
    best_cost = cur_cost;
    memcpy(best_assign, assign, NVARS);
    for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
    return best_cost;
  }
  if (depth < NVARS) {
    int8_t first_pol = pos_w[best_v] >= neg_w[best_v] ? 1 : -1;
    assign[best_v] = first_pol;
    best_cost = bnb_search(depth + 1, best_cost, cl, cl_len, cl_w, assign, best_assign, trail, tlen,
                           pos_w, neg_w, score);
    assign[best_v] = (int8_t)-first_pol;
    best_cost = bnb_search(depth + 1, best_cost, cl, cl_len, cl_w, assign, best_assign, trail, tlen,
                           pos_w, neg_w, score);
    assign[best_v] = 0;
  }
  for (size_t p = tbase; p < tlen; p++) assign[trail[p]] = 0;
  return best_cost;
}

int main(void) {
  uint32_t *cl = (uint32_t *)calloc(NCLAUSES * 3, sizeof(uint32_t));
  uint8_t *cl_len = (uint8_t *)calloc(NCLAUSES, sizeof(uint8_t));
  uint32_t *cl_w = (uint32_t *)calloc(NCLAUSES, sizeof(uint32_t));
  uint8_t *planted = (uint8_t *)calloc(NVARS, sizeof(uint8_t));
  int8_t *assign = (int8_t *)calloc(NVARS, sizeof(int8_t));
  int8_t *best_assign = (int8_t *)calloc(NVARS, sizeof(int8_t));
  uint32_t *trail = (uint32_t *)calloc(NVARS * 2, sizeof(uint32_t));
  uint64_t *pos_w = (uint64_t *)calloc(NVARS, sizeof(uint64_t));
  uint64_t *neg_w = (uint64_t *)calloc(NVARS, sizeof(uint64_t));
  uint64_t *score = (uint64_t *)calloc(NVARS, sizeof(uint64_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x356013572468acefULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    gen_maxsat(seed, cl, cl_len, cl_w, planted);
    memset(assign, 0, NVARS);
    memset(best_assign, 0, NVARS);
    uint64_t opt = bnb_search(0, INF_COST, cl, cl_len, cl_w, assign, best_assign, trail, 0, pos_w,
                              neg_w, score);
    uint64_t mh = FNV_OFFSET;
    for (size_t v = 0; v < NVARS; v++) mh = fnv_mix(mh, (uint64_t)(best_assign[v] + 2));
    checksum = fnv_mix(fnv_mix(checksum, opt), mh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0181_maxsat_weighted_bnb checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(cl);
  free(cl_len);
  free(cl_w);
  free(planted);
  free(assign);
  free(best_assign);
  free(trail);
  free(pos_w);
  free(neg_w);
  free(score);
  return 0;
}
