#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 32768, HCAP = 65536, HMASK = 65535, ROUNDS = 10 };
static const uint32_t EMPTY = 0xffffffffU;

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

static inline size_t uf_find(uint32_t *restrict parent, size_t x, size_t n) {
  for (size_t steps = 0; steps < 64; steps++) {
    size_t p = (size_t)parent[x];
    if (p >= n || p == x) return x;
    size_t gp = (size_t)parent[p];
    if (gp < n) {
      parent[x] = (uint32_t)gp;
      x = gp;
    } else {
      return p;
    }
  }
  return x;
}

static inline bool uf_union(uint32_t *restrict parent, size_t a, size_t b, size_t n) {
  size_t ra = uf_find(parent, a, n);
  size_t rb = uf_find(parent, b, n);
  if (ra == rb) return false;
  if (ra < rb) parent[rb] = (uint32_t)ra;
  else parent[ra] = (uint32_t)rb;
  return true;
}

static inline uint32_t hashcons_insert(uint64_t *restrict h_key,
                                       uint32_t *restrict h_cls, size_t cap,
                                       uint64_t key, uint32_t cls) {
  size_t mask = cap - 1;
  size_t idx = (size_t)((key * 0x9e3779b97f4a7c15ULL) >> 48) & mask;
  for (size_t probes = 0; probes < 64; probes++) {
    uint32_t cur = h_cls[idx];
    if (cur == EMPTY) {
      h_key[idx] = key;
      h_cls[idx] = cls;
      return EMPTY;
    }
    if (h_key[idx] == key) return cur;
    idx = (idx + 1) & mask;
  }
  return EMPTY;
}

static uint64_t egraph_congruence_round(const uint32_t *restrict ops,
                                        const uint32_t *restrict ch0,
                                        const uint32_t *restrict ch1,
                                        uint32_t *restrict parent,
                                        uint64_t *restrict h_key,
                                        uint32_t *restrict h_cls,
                                        size_t n, size_t cap) {
  for (size_t i = 0; i < n; i++) parent[i] = (uint32_t)i;
  for (size_t s = 0; s + 7 < n; s += 13) uf_union(parent, s, s + 7, n);
  uint64_t merges = 0;
  for (size_t it = 0; it < 4; it++) {
    for (size_t ci = 0; ci < cap; ci++) h_cls[ci] = EMPTY;
    for (size_t i = 0; i < n; i++) {
      size_t c0 = uf_find(parent, (size_t)ch0[i] & 32767U, n);
      size_t c1 = uf_find(parent, (size_t)ch1[i] & 32767U, n);
      uint64_t key = ((uint64_t)ops[i] << 40) | ((uint64_t)c0 << 20) | (uint64_t)c1;
      size_t cls = uf_find(parent, i, n);
      uint32_t prev = hashcons_insert(h_key, h_cls, cap, key, (uint32_t)cls);
      if (prev != EMPTY && (size_t)prev < n) {
        if (uf_union(parent, cls, (size_t)prev, n)) merges++;
      }
    }
  }
  uint64_t roots = 0, rsum = 0;
  for (size_t i = 0; i < n; i++) {
    if ((size_t)parent[i] == i) roots++;
    rsum += (uint64_t)parent[i] * ((uint64_t)i + 1ULL);
  }
  return (roots << 40) ^ (merges << 20) ^ rsum;
}

int main(void) {
  uint32_t *ops = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *ch0 = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *ch1 = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *parent = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint64_t *h_key = (uint64_t *)calloc(HCAP, sizeof(uint64_t));
  uint32_t *h_cls = (uint32_t *)calloc(HCAP, sizeof(uint32_t));
  uint64_t rng = 0x27e6a90012345678ULL;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    ops[i] = (uint32_t)(rng & 7ULL);
    ch0[i] = (i == 0) ? 0U : (uint32_t)((rng >> 8) % (uint64_t)i);
    ch1[i] = (i == 0) ? 0U : (uint32_t)((rng >> 24) % (uint64_t)i);
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    ops[(r * 199) % N] = (uint32_t)(r & 7U);
    uint64_t res = egraph_congruence_round(ops, ch0, ch1, parent, h_key, h_cls, N, HCAP);
    h = (h ^ res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d27_egraph_union_find checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(ops);
  free(ch0);
  free(ch1);
  free(parent);
  free(h_key);
  free(h_cls);
  return 0;
}
