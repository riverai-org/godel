#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0177_walksat_probsat_3sat`): WalkSAT / ProbSAT stochastic local
   search 3-SAT solver with CSR occurrence lists, O(1) unsat tracking, and break-count weights. */

enum {
  NVARS = 160,
  NLITS = 320,
  NCLAUSES = 672,
  MAX_FLIPS = 12000,
  INSTANCES = 48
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

static inline uint32_t probsat_weight(uint32_t brk) {
  static const uint32_t tbl[8] = {65536U, 12288U, 3072U, 1024U, 448U, 224U, 128U, 80U};
  return brk < 8U ? tbl[brk] : 32U;
}

static void gen_planted_3sat(uint64_t seed, uint32_t *restrict cl_lits, size_t *restrict occ_off,
                             size_t *restrict occ_cnt, uint32_t *restrict occ_cl) {
  uint64_t rng = seed;
  uint8_t planted[NVARS];
  for (size_t v = 0; v < NVARS; v++) {
    rng = splitmix64(rng);
    planted[v] = (uint8_t)(rng & 1ULL);
  }
  for (size_t l = 0; l < NLITS; l++) occ_cnt[l] = 0;
  for (size_t c = 0; c < NCLAUSES; c++) {
    rng = splitmix64(rng);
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
    bool ok0 = (uint32_t)planted[v0] != s0;
    bool ok1 = (uint32_t)planted[v1] != s1;
    bool ok2 = (uint32_t)planted[v2] != s2;
    if (!ok0 && !ok1 && !ok2) {
      uint32_t pick = (uint32_t)((rng >> 4) % 3ULL);
      if (pick == 0U) s0 ^= 1U;
      else if (pick == 1U) s1 ^= 1U;
      else s2 ^= 1U;
    }
    uint32_t l0 = (v0 << 1) | s0;
    uint32_t l1 = (v1 << 1) | s1;
    uint32_t l2 = (v2 << 1) | s2;
    cl_lits[c * 3] = l0;
    cl_lits[c * 3 + 1] = l1;
    cl_lits[c * 3 + 2] = l2;
    occ_cnt[l0]++;
    occ_cnt[l1]++;
    occ_cnt[l2]++;
  }
  size_t sum = 0;
  for (size_t l = 0; l < NLITS; l++) {
    occ_off[l] = sum;
    sum += occ_cnt[l];
    occ_cnt[l] = 0;
  }
  occ_off[NLITS] = sum;
  for (size_t c = 0; c < NCLAUSES; c++) {
    for (size_t k = 0; k < 3; k++) {
      size_t l = cl_lits[c * 3 + k];
      size_t dst = occ_off[l] + occ_cnt[l]++;
      occ_cl[dst] = (uint32_t)c;
    }
  }
}

static inline uint32_t compute_break(size_t v, const uint8_t *restrict val,
                                     const uint8_t *restrict sat_cnt,
                                     const size_t *restrict occ_off,
                                     const uint32_t *restrict occ_cl) {
  size_t true_lit = (v << 1) | (val[v] == 1U ? 0U : 1U);
  size_t lo = occ_off[true_lit], hi = occ_off[true_lit + 1];
  uint32_t brk = 0;
  for (size_t p = lo; p < hi; p++) {
    if (sat_cnt[occ_cl[p]] == 1U) brk++;
  }
  return brk;
}

static size_t flip_var(size_t v, uint8_t *restrict val, uint8_t *restrict sat_cnt,
                       uint32_t *restrict unsat_list, int32_t *restrict unsat_pos, size_t num_unsat,
                       const size_t *restrict occ_off, const uint32_t *restrict occ_cl) {
  size_t old_true = (v << 1) | (val[v] == 1U ? 0U : 1U);
  size_t new_true = old_true ^ 1U;
  val[v] ^= 1U;

  size_t lo_f = occ_off[old_true], hi_f = occ_off[old_true + 1];
  for (size_t p = lo_f; p < hi_f; p++) {
    size_t c = occ_cl[p];
    uint8_t sc = (uint8_t)(sat_cnt[c] - 1U);
    sat_cnt[c] = sc;
    if (sc == 0U) {
      unsat_pos[c] = (int32_t)num_unsat;
      unsat_list[num_unsat++] = (uint32_t)c;
    }
  }
  size_t lo_t = occ_off[new_true], hi_t = occ_off[new_true + 1];
  for (size_t p = lo_t; p < hi_t; p++) {
    size_t c = occ_cl[p];
    uint8_t sc = sat_cnt[c];
    sat_cnt[c] = (uint8_t)(sc + 1U);
    if (sc == 0U) {
      size_t up = (size_t)unsat_pos[c];
      uint32_t last_c = unsat_list[--num_unsat];
      unsat_list[up] = last_c;
      unsat_pos[last_c] = (int32_t)up;
      unsat_pos[c] = -1;
    }
  }
  return num_unsat;
}

static void run_probsat_instance(uint64_t seed, uint32_t *restrict cl_lits,
                                 size_t *restrict occ_off, size_t *restrict occ_cnt,
                                 uint32_t *restrict occ_cl, uint8_t *restrict val,
                                 uint8_t *restrict sat_cnt, uint32_t *restrict unsat_list,
                                 int32_t *restrict unsat_pos, uint64_t *restrict out_rem,
                                 uint64_t *restrict out_flips, uint64_t *restrict out_vh) {
  gen_planted_3sat(seed, cl_lits, occ_off, occ_cnt, occ_cl);
  uint64_t rng = splitmix64(seed ^ 0x55aa55aa12345678ULL);

  for (size_t v = 0; v < NVARS; v++) {
    rng = splitmix64(rng);
    val[v] = (uint8_t)(rng & 1ULL);
  }
  size_t num_unsat = 0;
  for (size_t c = 0; c < NCLAUSES; c++) {
    uint8_t sc = 0;
    for (size_t k = 0; k < 3; k++) {
      uint32_t l = cl_lits[c * 3 + k];
      size_t v = l >> 1;
      uint8_t sign = (uint8_t)(l & 1U);
      if (val[v] != sign) sc++;
    }
    sat_cnt[c] = sc;
    if (sc == 0U) {
      unsat_pos[c] = (int32_t)num_unsat;
      unsat_list[num_unsat++] = (uint32_t)c;
    } else {
      unsat_pos[c] = -1;
    }
  }

  uint64_t flips = 0;
  for (size_t step = 0; step < MAX_FLIPS && num_unsat > 0; step++) {
    rng = splitmix64(rng);
    size_t uc = unsat_list[rng % num_unsat];
    size_t v0 = cl_lits[uc * 3] >> 1;
    size_t v1 = cl_lits[uc * 3 + 1] >> 1;
    size_t v2 = cl_lits[uc * 3 + 2] >> 1;

    uint32_t b0 = compute_break(v0, val, sat_cnt, occ_off, occ_cl);
    uint32_t b1 = compute_break(v1, val, sat_cnt, occ_off, occ_cl);
    uint32_t b2 = compute_break(v2, val, sat_cnt, occ_off, occ_cl);

    size_t chosen = v0;
    if (b0 == 0U) chosen = v0;
    else if (b1 == 0U) chosen = v1;
    else if (b2 == 0U) chosen = v2;
    else {
      uint32_t w0 = probsat_weight(b0);
      uint32_t w1 = probsat_weight(b1);
      uint32_t w2 = probsat_weight(b2);
      uint64_t wsum = (uint64_t)(w0 + w1 + w2);
      rng = splitmix64(rng);
      uint32_t pick = (uint32_t)(rng % wsum);
      if (pick < w0) chosen = v0;
      else if (pick < w0 + w1) chosen = v1;
      else chosen = v2;
    }
    num_unsat = flip_var(chosen, val, sat_cnt, unsat_list, unsat_pos, num_unsat, occ_off, occ_cl);
    flips++;
  }

  uint64_t vh = FNV_OFFSET;
  for (size_t v = 0; v < NVARS; v++) vh = fnv_mix(vh, val[v]);
  *out_rem = num_unsat;
  *out_flips = flips;
  *out_vh = vh;
}

int main(void) {
  uint32_t *cl_lits = (uint32_t *)calloc(NCLAUSES * 3, sizeof(uint32_t));
  size_t *occ_off = (size_t *)calloc(NLITS + 1, sizeof(size_t));
  size_t *occ_cnt = (size_t *)calloc(NLITS, sizeof(size_t));
  uint32_t *occ_cl = (uint32_t *)calloc(NCLAUSES * 3, sizeof(uint32_t));
  uint8_t *val = (uint8_t *)calloc(NVARS, sizeof(uint8_t));
  uint8_t *sat_cnt = (uint8_t *)calloc(NCLAUSES, sizeof(uint8_t));
  uint32_t *unsat_list = (uint32_t *)calloc(NCLAUSES, sizeof(uint32_t));
  int32_t *unsat_pos = (int32_t *)calloc(NCLAUSES, sizeof(int32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3520112233445566ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    uint64_t rem = 0, flips = 0, vh = 0;
    run_probsat_instance(seed, cl_lits, occ_off, occ_cnt, occ_cl, val, sat_cnt, unsat_list,
                         unsat_pos, &rem, &flips, &vh);
    checksum = fnv_mix(fnv_mix(fnv_mix(checksum, rem), flips), vh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0177_walksat_probsat_3sat checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(cl_lits);
  free(occ_off);
  free(occ_cnt);
  free(occ_cl);
  free(val);
  free(sat_cnt);
  free(unsat_list);
  free(unsat_pos);
  return 0;
}
