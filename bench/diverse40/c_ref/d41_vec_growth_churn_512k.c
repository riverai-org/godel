#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  ROUNDS = 200,
  BASE_ELEMS = 49152,
  SPAN_ELEMS = 16384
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

typedef struct {
  uint64_t *data;
  size_t len;
  size_t cap;
} VecU64;

static inline void vec_push(VecU64 *v, uint64_t x) {
  if (v->len == v->cap) {
    size_t ncap = v->cap == 0 ? 8 : v->cap * 2;
    uint64_t *nd = (uint64_t *)realloc(v->data, ncap * sizeof(uint64_t));
    if (!nd) abort();
    v->data = nd;
    v->cap = ncap;
  }
  v->data[v->len++] = x;
}

static VecU64 grow_churn_vec(size_t target_len, uint64_t seed,
                             const uint64_t *restrict prev, size_t plen) {
  VecU64 v = {NULL, 0, 0};
  for (size_t i = 0; i < target_len; i++) {
    size_t p_idx = i < plen ? i : i - plen;
    uint64_t w = (seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL) ^ (prev[p_idx] >> 7)) *
                     0xbf58476d1ce4e5b9ULL +
                 1ULL;
    vec_push(&v, w);
  }
  return v;
}

int main(void) {
  VecU64 prev = {(uint64_t *)malloc(BASE_ELEMS * sizeof(uint64_t)), 0, BASE_ELEMS};
  if (!prev.data) abort();
  uint64_t rng = 0x41a110c001234567ULL;
  for (size_t i = 0; i < BASE_ELEMS; i++) {
    rng = splitmix64(rng + (uint64_t)i);
    prev.data[prev.len++] = rng;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t target = BASE_ELEMS + (r * 137U) % SPAN_ELEMS;
    uint64_t seed = splitmix64(h ^ (uint64_t)r);
    VecU64 cur = grow_churn_vec(target, seed, prev.data, prev.len);
    uint64_t sum_v = 0, xor_v = 0;
    const uint64_t *restrict p = cur.data;
    for (size_t i = 0; i < cur.len; i++) {
      uint64_t x = p[i];
      sum_v += x;
      xor_v ^= (x >> 13) ^ (x << 7);
    }
    h = (h ^ sum_v ^ (xor_v * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)cur.len) * 0x100000001b3ULL;
    free(prev.data);
    prev = cur;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d41_vec_growth_churn_512k checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(prev.data);
  return 0;
}
