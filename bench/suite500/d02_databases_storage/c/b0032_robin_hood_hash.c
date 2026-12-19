#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { CAP = 65536, CAP_MASK = 65535, N_INS = 45000, N_DEL = 15000, N_GET = 131072 };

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

static inline size_t rh_hash(uint64_t k) {
  return (size_t)((k * 0x9e3779b97f4a7c15ULL) >> 48) & CAP_MASK;
}

typedef struct {
  uint64_t *keys;
  uint64_t *vals;
  uint16_t *psl;
  uint64_t swaps;
} RobinHood;

static void rh_insert(RobinHood *restrict rh, uint64_t k, uint64_t v) {
  uint64_t *restrict keys = rh->keys;
  uint64_t *restrict vals = rh->vals;
  uint16_t *restrict psl = rh->psl;
  uint16_t dist = 1;
  size_t idx = rh_hash(k);
  for (;;) {
    uint16_t cur = psl[idx];
    if (cur == 0) { keys[idx] = k; vals[idx] = v; psl[idx] = dist; return; }
    if (keys[idx] == k) { vals[idx] = v; return; }
    if (cur < dist) {
      uint64_t tk = keys[idx], tv = vals[idx];
      keys[idx] = k; vals[idx] = v; psl[idx] = dist;
      k = tk; v = tv; dist = cur;
      rh->swaps++;
    }
    idx = (idx + 1) & CAP_MASK;
    dist++;
  }
}

static inline uint64_t rh_get(const RobinHood *restrict rh, uint64_t k) {
  const uint64_t *restrict keys = rh->keys;
  const uint64_t *restrict vals = rh->vals;
  const uint16_t *restrict psl = rh->psl;
  uint16_t dist = 1;
  size_t idx = rh_hash(k);
  for (;;) {
    uint16_t cur = psl[idx];
    if (cur == 0 || cur < dist) return 0ULL;
    if (keys[idx] == k) return vals[idx];
    idx = (idx + 1) & CAP_MASK;
    dist++;
  }
}

static bool rh_erase(RobinHood *restrict rh, uint64_t k) {
  uint64_t *restrict keys = rh->keys;
  uint64_t *restrict vals = rh->vals;
  uint16_t *restrict psl = rh->psl;
  uint16_t dist = 1;
  size_t idx = rh_hash(k);
  for (;;) {
    uint16_t cur = psl[idx];
    if (cur == 0 || cur < dist) return false;
    if (keys[idx] == k) break;
    idx = (idx + 1) & CAP_MASK;
    dist++;
  }
  size_t cur = idx;
  for (;;) {
    size_t nxt = (cur + 1) & CAP_MASK;
    uint16_t npsl = psl[nxt];
    if (npsl <= 1) { psl[cur] = 0; return true; }
    keys[cur] = keys[nxt];
    vals[cur] = vals[nxt];
    psl[cur] = (uint16_t)(npsl - 1);
    cur = nxt;
  }
}

int main(void) {
  uint64_t *ins_k = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *ins_v = (uint64_t *)malloc(N_INS * sizeof(uint64_t));
  uint64_t *reins_k = (uint64_t *)malloc(N_DEL * sizeof(uint64_t));
  uint64_t *reins_v = (uint64_t *)malloc(N_DEL * sizeof(uint64_t));
  uint64_t *get_k = (uint64_t *)malloc(N_GET * sizeof(uint64_t));

  uint64_t rng = 0x65a0b1c2d3e4f505ULL;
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

  RobinHood rh = {
    .keys = (uint64_t *)malloc(CAP * sizeof(uint64_t)),
    .vals = (uint64_t *)malloc(CAP * sizeof(uint64_t)),
    .psl = (uint16_t *)calloc(CAP, sizeof(uint16_t)),
    .swaps = 0,
  };

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 4; round++) {
    memset(rh.psl, 0, CAP * sizeof(uint16_t));
    rh.swaps = 0;
    uint64_t delta = (uint64_t)round * 0x55aa1122ULL;
    for (size_t i = 0; i < N_INS; i++) rh_insert(&rh, ins_k[i] ^ delta, ins_v[i] + delta);
    uint64_t del_cnt = 0;
    for (size_t i = 0; i < N_DEL; i++) if (rh_erase(&rh, ins_k[i * 3] ^ delta)) del_cnt++;
    for (size_t i = 0; i < N_DEL; i++) rh_insert(&rh, reins_k[i] ^ delta, reins_v[i] + delta);
    uint64_t acc = 0;
    for (size_t i = 0; i < N_GET; i++) acc = (acc * 31ULL) ^ rh_get(&rh, get_k[i] ^ delta);
    checksum = (checksum ^ del_cnt ^ rh.swaps ^ acc) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0032_robin_hood_hash checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(rh.keys); free(rh.vals); free(rh.psl);
  free(ins_k); free(ins_v); free(reins_k); free(reins_v); free(get_k);
  return 0;
}
