#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MAX_LVL = 16, MAX_NODES = 40960, N_INS = 32768, N_GET = 32768, N_RNG = 1024 };
static const uint32_t NONE_N = 0xffffffffU;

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

static inline size_t pick_height(uint64_t r) {
  size_t h = 1;
  while (h < MAX_LVL && (r & 3ULL) == 0ULL) { h++; r >>= 2; }
  return h;
}

typedef struct {
  uint64_t *keys;
  uint64_t *vals;
  uint32_t *nexts;
  size_t count;
  size_t cur_height;
} SkipList;

static void sl_reset(SkipList *restrict sl) {
  sl->count = 1;
  sl->cur_height = 1;
  for (size_t l = 0; l < MAX_LVL; l++) sl->nexts[l] = NONE_N;
}

static void sl_insert(SkipList *restrict sl, uint64_t key, uint64_t val, uint64_t rbits) {
  uint32_t preds[MAX_LVL];
  size_t x = 0;
  for (size_t lvl = sl->cur_height; lvl > 0; lvl--) {
    size_t l = lvl - 1;
    for (;;) {
      uint32_t nxt = sl->nexts[x * MAX_LVL + l];
      if (nxt == NONE_N || sl->keys[nxt] >= key) break;
      x = nxt;
    }
    preds[l] = (uint32_t)x;
  }
  uint32_t cand = sl->nexts[x * MAX_LVL];
  if (cand != NONE_N && sl->keys[cand] == key) { sl->vals[cand] = val; return; }
  size_t h = pick_height(rbits);
  if (h > sl->cur_height) {
    for (size_t l = sl->cur_height; l < h; l++) preds[l] = 0;
    sl->cur_height = h;
  }
  size_t nid = sl->count++;
  sl->keys[nid] = key;
  sl->vals[nid] = val;
  size_t nbase = nid * MAX_LVL;
  for (size_t l = 0; l < h; l++) {
    size_t pidx = (size_t)preds[l] * MAX_LVL + l;
    sl->nexts[nbase + l] = sl->nexts[pidx];
    sl->nexts[pidx] = (uint32_t)nid;
  }
}

static uint64_t sl_get(const SkipList *restrict sl, uint64_t key) {
  size_t x = 0;
  for (size_t lvl = sl->cur_height; lvl > 0; lvl--) {
    size_t l = lvl - 1;
    for (;;) {
      uint32_t nxt = sl->nexts[x * MAX_LVL + l];
      if (nxt == NONE_N || sl->keys[nxt] >= key) break;
      x = nxt;
    }
  }
  uint32_t cand = sl->nexts[x * MAX_LVL];
  return (cand != NONE_N && sl->keys[cand] == key) ? sl->vals[cand] : 0ULL;
}

static uint64_t sl_range_scan(const SkipList *restrict sl, uint64_t lo, uint64_t hi) {
  size_t x = 0;
  for (size_t lvl = sl->cur_height; lvl > 0; lvl--) {
    size_t l = lvl - 1;
    for (;;) {
      uint32_t nxt = sl->nexts[x * MAX_LVL + l];
      if (nxt == NONE_N || sl->keys[nxt] >= lo) break;
      x = nxt;
    }
  }
  uint32_t cur = sl->nexts[x * MAX_LVL];
  uint64_t acc = 0, cnt = 0;
  while (cur != NONE_N) {
    uint64_t k = sl->keys[cur];
    if (k > hi) break;
    acc += k ^ sl->vals[cur];
    cnt++;
    cur = sl->nexts[(size_t)cur * MAX_LVL];
  }
  return acc ^ (cnt * 0x9e3779b97f4a7c15ULL);
}

int main(void) {
  uint64_t *ins_k = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *ins_v = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *ins_r = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *get_k = (uint64_t *)malloc(N_GET * sizeof(uint64_t));
  uint64_t *rng_lo = (uint64_t *)malloc(N_RNG * sizeof(uint64_t));

  uint64_t rng = 0x6951115769511101ULL;
  for (size_t i = 0; i < N_INS; i++) {
    rng = splitmix64(rng); ins_k[i] = rng & 0x0007ffffULL;
    rng = splitmix64(rng); ins_v[i] = rng;
    rng = splitmix64(rng); ins_r[i] = rng;
  }
  for (size_t i = 0; i < N_GET; i++) {
    rng = splitmix64(rng);
    get_k[i] = ((i & 1) == 0) ? ins_k[(size_t)rng & (N_INS - 1)] : (rng & 0x0007ffffULL);
  }
  for (size_t i = 0; i < N_RNG; i++) {
    rng = splitmix64(rng); rng_lo[i] = rng & 0x0007c000ULL;
  }

  SkipList sl = {
    .keys = (uint64_t *)malloc(MAX_NODES * sizeof(uint64_t)),
    .vals = (uint64_t *)malloc(MAX_NODES * sizeof(uint64_t)),
    .nexts = (uint32_t *)malloc(MAX_NODES * MAX_LVL * sizeof(uint32_t)),
  };

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 2; round++) {
    sl_reset(&sl);
    uint64_t delta = (uint64_t)round * 37ULL;
    for (size_t i = 0; i < N_INS; i++) sl_insert(&sl, ins_k[i] ^ delta, ins_v[i] + delta, ins_r[i]);
    uint64_t gacc = 0;
    for (size_t i = 0; i < N_GET; i++) gacc = (gacc * 31ULL) ^ sl_get(&sl, get_k[i] ^ delta);
    uint64_t racc = 0;
    for (size_t i = 0; i < N_RNG; i++) racc += sl_range_scan(&sl, rng_lo[i], rng_lo[i] + 2048ULL);
    checksum = (checksum ^ gacc ^ racc ^ (uint64_t)sl.count) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0036_skiplist_tower checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(sl.keys); free(sl.vals); free(sl.nexts);
  free(ins_k); free(ins_v); free(ins_r); free(get_k); free(rng_lo);
  return 0;
}
