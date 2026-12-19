#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Suite500 Domain 08 (`b0178_horn_sat_linear`): Linear-time Dowling-Gallier Horn-SAT
   unit-propagation solver with CSR body-occurrence lists and least-Herbrand verification. */

enum {
  NVARS = 8192,
  NCLAUSES = 32768,
  MAX_BODY_LITS = 131072,
  INSTANCES = 18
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

static size_t build_horn_formula(uint64_t seed, bool make_unsat, int32_t *restrict head,
                                 size_t *restrict body_off, uint32_t *restrict body_lits,
                                 size_t *restrict deg, size_t *restrict occ_off,
                                 uint32_t *restrict occ_cl) {
  uint64_t rng = seed;
  for (size_t v = 0; v < NVARS; v++) deg[v] = 0;
  size_t bpos = 0;
  for (size_t c = 0; c < NCLAUSES; c++) {
    body_off[c] = bpos;
    rng = splitmix64(rng);
    if (c < 96) {
      head[c] = (int32_t)(rng % NVARS);
    } else if (c + 256 >= NCLAUSES) {
      head[c] = -1;
      size_t k = 2 + (size_t)(rng & 3ULL);
      for (size_t j = 0; j < k; j++) {
        rng = splitmix64(rng);
        uint32_t v = (make_unsat && c + 1 == NCLAUSES && j < 2) ? (uint32_t)j
                                                                 : (uint32_t)(rng % NVARS);
        body_lits[bpos++] = v;
        deg[v]++;
      }
    } else {
      int32_t h_var = (make_unsat && c < 98) ? (int32_t)(c - 96) : (int32_t)(rng % NVARS);
      head[c] = h_var;
      size_t k = (make_unsat && c < 98) ? 1 : 1 + (size_t)((rng >> 8) % 4ULL);
      for (size_t j = 0; j < k; j++) {
        rng = splitmix64(rng);
        uint32_t v = (make_unsat && c < 98) ? (uint32_t)head[0] : (uint32_t)(rng % NVARS);
        body_lits[bpos++] = v;
        deg[v]++;
      }
    }
  }
  body_off[NCLAUSES] = bpos;

  size_t sum = 0;
  for (size_t v = 0; v < NVARS; v++) {
    occ_off[v] = sum;
    sum += deg[v];
    deg[v] = 0;
  }
  occ_off[NVARS] = sum;

  for (size_t c = 0; c < NCLAUSES; c++) {
    size_t lo = body_off[c], hi = body_off[c + 1];
    for (size_t p = lo; p < hi; p++) {
      size_t v = body_lits[p];
      size_t dst = occ_off[v] + deg[v]++;
      occ_cl[dst] = (uint32_t)c;
    }
  }
  return bpos;
}

static void solve_horn(const int32_t *restrict head, const size_t *restrict body_off,
                       const uint32_t *restrict body_lits, const size_t *restrict occ_off,
                       const uint32_t *restrict occ_cl, uint32_t *restrict rem,
                       uint8_t *restrict val, uint32_t *restrict queue,
                       uint64_t *restrict out_status, uint64_t *restrict out_tcnt,
                       uint64_t *restrict out_mh) {
  for (size_t v = 0; v < NVARS; v++) val[v] = 0;
  size_t qh = 0, qt = 0;
  uint64_t sat = 1ULL;

  for (size_t c = 0; c < NCLAUSES; c++) {
    uint32_t cnt = (uint32_t)(body_off[c + 1] - body_off[c]);
    rem[c] = cnt;
    if (cnt == 0U) {
      int32_t h = head[c];
      if (h < 0) {
        sat = 0ULL;
      } else {
        size_t hv = (size_t)h;
        if (val[hv] == 0U) {
          val[hv] = 1U;
          queue[qt++] = (uint32_t)hv;
        }
      }
    }
  }

  while (qh < qt && sat != 0ULL) {
    size_t v = queue[qh++];
    size_t lo = occ_off[v], hi = occ_off[v + 1];
    for (size_t p = lo; p < hi; p++) {
      size_t c = occ_cl[p];
      if (rem[c] > 0U) {
        uint32_t nr = --rem[c];
        if (nr == 0U) {
          int32_t h = head[c];
          if (h < 0) {
            sat = 0ULL;
            break;
          }
          size_t hv = (size_t)h;
          if (val[hv] == 0U) {
            val[hv] = 1U;
            queue[qt++] = (uint32_t)hv;
          }
        }
      }
    }
  }

  uint64_t verified = 1ULL;
  if (sat == 1ULL) {
    for (size_t c = 0; c < NCLAUSES; c++) {
      size_t lo = body_off[c], hi = body_off[c + 1];
      bool all_true = true;
      for (size_t p = lo; p < hi; p++) {
        if (val[body_lits[p]] == 0U) {
          all_true = false;
          break;
        }
      }
      if (all_true) {
        int32_t h = head[c];
        if (h < 0 || val[h] == 0U) verified = 0ULL;
      }
    }
  }

  uint64_t true_cnt = 0;
  for (size_t v = 0; v < NVARS; v++) true_cnt += val[v];
  uint64_t mh = FNV_OFFSET;
  for (size_t i = 0; i < NVARS; i += 64) {
    uint64_t word = 0;
    for (size_t bit = 0; bit < 64; bit++) {
      if (val[i + bit] != 0U) word |= (1ULL << bit);
    }
    mh = fnv_mix(mh, word);
  }
  *out_status = (sat << 1) | verified;
  *out_tcnt = true_cnt;
  *out_mh = mh;
}

int main(void) {
  int32_t *head = (int32_t *)calloc(NCLAUSES, sizeof(int32_t));
  size_t *body_off = (size_t *)calloc(NCLAUSES + 1, sizeof(size_t));
  uint32_t *body_lits = (uint32_t *)calloc(MAX_BODY_LITS, sizeof(uint32_t));
  size_t *deg = (size_t *)calloc(NVARS, sizeof(size_t));
  size_t *occ_off = (size_t *)calloc(NVARS + 1, sizeof(size_t));
  uint32_t *occ_cl = (uint32_t *)calloc(MAX_BODY_LITS, sizeof(uint32_t));
  uint32_t *rem = (uint32_t *)calloc(NCLAUSES, sizeof(uint32_t));
  uint8_t *val = (uint8_t *)calloc(NVARS, sizeof(uint8_t));
  uint32_t *queue = (uint32_t *)calloc(NVARS, sizeof(uint32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = FNV_OFFSET;
  for (size_t inst = 0; inst < INSTANCES; inst++) {
    uint64_t seed = splitmix64(0x3530998877665544ULL + (uint64_t)inst * 0x9e3779b97f4a7c15ULL);
    bool make_unsat = (inst % 3) == 2;
    size_t bpos = build_horn_formula(seed, make_unsat, head, body_off, body_lits, deg, occ_off,
                                     occ_cl);
    uint64_t status = 0, tcnt = 0, mh = 0;
    solve_horn(head, body_off, body_lits, occ_off, occ_cl, rem, val, queue, &status, &tcnt, &mh);
    checksum = fnv_mix(fnv_mix(fnv_mix(fnv_mix(checksum, (uint64_t)bpos), status), tcnt), mh);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0178_horn_sat_linear checksum=%llu ns=%llu\n", (unsigned long long)checksum,
         (unsigned long long)(t1 - t0));

  free(head);
  free(body_off);
  free(body_lits);
  free(deg);
  free(occ_off);
  free(occ_cl);
  free(rem);
  free(val);
  free(queue);
  return 0;
}
