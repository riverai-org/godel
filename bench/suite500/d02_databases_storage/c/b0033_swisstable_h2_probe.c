#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { NUM_GROUPS = 8192, GROUP_MASK = 8191, GROUP_W = 8, CAP = 65536, N_INS = 45000, N_DEL = 15000, N_GET = 131072 };
static const uint64_t CTRL_EMPTY_WORD = 0x8080808080808080ULL;
static const uint8_t CTRL_EMPTY = 0x80U;
static const uint8_t CTRL_DEL = 0xfeU;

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

static inline uint64_t swar_match(uint64_t word, uint8_t tag) {
  uint64_t rep = (uint64_t)tag * 0x0101010101010101ULL;
  uint64_t x = word ^ rep;
  return (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
}

static inline uint64_t set_ctrl_byte(uint64_t word, size_t lane, uint8_t val) {
  unsigned sh = (unsigned)(lane * 8);
  return (word & ~(0xffULL << sh)) | ((uint64_t)val << sh);
}

typedef struct {
  uint64_t *ctrl;
  uint64_t *keys;
  uint64_t *vals;
} SwissTable;

static void st_insert(SwissTable *restrict st, uint64_t k, uint64_t v) {
  uint64_t h = splitmix64(k);
  uint8_t h2 = (uint8_t)(h & 0x7fULL);
  size_t grp = (size_t)(h >> 7) & GROUP_MASK;
  size_t stride = 0;
  size_t first_del_grp = NUM_GROUPS, first_del_lane = 0;
  for (;;) {
    uint64_t w = st->ctrl[grp];
    uint64_t m = swar_match(w, h2);
    while (m) {
      size_t lane = (size_t)__builtin_ctzll(m) >> 3;
      size_t slot = grp * GROUP_W + lane;
      if (st->keys[slot] == k) { st->vals[slot] = v; return; }
      m &= m - 1;
    }
    if (first_del_grp == NUM_GROUPS) {
      uint64_t dm = swar_match(w, CTRL_DEL);
      if (dm) { first_del_grp = grp; first_del_lane = (size_t)__builtin_ctzll(dm) >> 3; }
    }
    uint64_t em = swar_match(w, CTRL_EMPTY);
    if (em) {
      size_t dg = (first_del_grp < NUM_GROUPS) ? first_del_grp : grp;
      size_t dl = (first_del_grp < NUM_GROUPS) ? first_del_lane : ((size_t)__builtin_ctzll(em) >> 3);
      size_t slot = dg * GROUP_W + dl;
      st->ctrl[dg] = set_ctrl_byte(st->ctrl[dg], dl, h2);
      st->keys[slot] = k;
      st->vals[slot] = v;
      return;
    }
    stride++;
    grp = (grp + stride) & GROUP_MASK;
  }
}

static inline uint64_t st_get(const SwissTable *restrict st, uint64_t k) {
  uint64_t h = splitmix64(k);
  uint8_t h2 = (uint8_t)(h & 0x7fULL);
  size_t grp = (size_t)(h >> 7) & GROUP_MASK;
  size_t stride = 0;
  for (;;) {
    uint64_t w = st->ctrl[grp];
    uint64_t m = swar_match(w, h2);
    while (m) {
      size_t lane = (size_t)__builtin_ctzll(m) >> 3;
      size_t slot = grp * GROUP_W + lane;
      if (st->keys[slot] == k) return st->vals[slot];
      m &= m - 1;
    }
    if (swar_match(w, CTRL_EMPTY)) return 0ULL;
    stride++;
    grp = (grp + stride) & GROUP_MASK;
  }
}

static bool st_erase(SwissTable *restrict st, uint64_t k) {
  uint64_t h = splitmix64(k);
  uint8_t h2 = (uint8_t)(h & 0x7fULL);
  size_t grp = (size_t)(h >> 7) & GROUP_MASK;
  size_t stride = 0;
  for (;;) {
    uint64_t w = st->ctrl[grp];
    uint64_t m = swar_match(w, h2);
    while (m) {
      size_t lane = (size_t)__builtin_ctzll(m) >> 3;
      size_t slot = grp * GROUP_W + lane;
      if (st->keys[slot] == k) {
        uint8_t rep = swar_match(w, CTRL_EMPTY) ? CTRL_EMPTY : CTRL_DEL;
        st->ctrl[grp] = set_ctrl_byte(w, lane, rep);
        return true;
      }
      m &= m - 1;
    }
    if (swar_match(w, CTRL_EMPTY)) return false;
    stride++;
    grp = (grp + stride) & GROUP_MASK;
  }
}

int main(void) {
  uint64_t *ins_k = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *ins_v = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *reins_k = (uint64_t *)malloc(N_DEL * sizeof(uint64_t));
  uint64_t *reins_v = (uint64_t *)malloc(N_DEL * sizeof(uint64_t));
  uint64_t *get_k = (uint64_t *)malloc(N_GET * sizeof(uint64_t));

  uint64_t rng = 0x6655115566551101ULL;
  for (size_t i = 0; i < N_INS; i++) {
    rng = splitmix64(rng); ins_k[i] = rng;
    rng = splitmix64(rng); ins_v[i] = rng;
  }
  for (size_t i = 0; i < N_DEL; i++) {
    rng = splitmix64(rng); reins_k[i] = rng;
    rng = splitmix64(rng); reins_v[i] = rng;
  }
  for (size_t i = 0; i < N_GET; i++) {
    rng = splitmix64(rng);
    if ((i & 3) == 0) get_k[i] = ins_k[(size_t)rng % N_INS];
    else if ((i & 3) == 1) get_k[i] = reins_k[(size_t)rng % N_DEL];
    else get_k[i] = rng;
  }

  SwissTable st = {
    .ctrl = (uint64_t *)malloc(NUM_GROUPS * sizeof(uint64_t)),
    .keys = (uint64_t *)malloc(CAP * sizeof(uint64_t)),
    .vals = (uint64_t *)malloc(CAP * sizeof(uint64_t)),
  };

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 4; round++) {
    for (size_t g = 0; g < NUM_GROUPS; g++) st.ctrl[g] = CTRL_EMPTY_WORD;
    uint64_t delta = (uint64_t)round * 0x33445566ULL;
    for (size_t i = 0; i < N_INS; i++) st_insert(&st, ins_k[i] ^ delta, ins_v[i] + delta);
    uint64_t del_cnt = 0;
    for (size_t i = 0; i < N_DEL; i++) if (st_erase(&st, ins_k[i * 3] ^ delta)) del_cnt++;
    for (size_t i = 0; i < N_DEL; i++) st_insert(&st, reins_k[i] ^ delta, reins_v[i] + delta);
    uint64_t acc = 0;
    for (size_t i = 0; i < N_GET; i++) acc = (acc * 31ULL) ^ st_get(&st, get_k[i] ^ delta);
    checksum = (checksum ^ del_cnt ^ acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0033_swisstable_h2_probe checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(st.ctrl); free(st.keys); free(st.vals);
  free(ins_k); free(ins_v); free(reins_k); free(reins_v); free(get_k);
  return 0;
}
