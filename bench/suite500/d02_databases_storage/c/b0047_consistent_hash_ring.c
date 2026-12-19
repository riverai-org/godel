#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_PHYS = 48, VNODES_PER_NODE = 64, MAX_RING = 3072, N_KEYS = 131072 };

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

typedef struct { uint64_t token; uint16_t node_id; } VNode;
typedef struct { VNode ring[MAX_RING]; size_t len; } HashRing;

static void ring_build(HashRing *restrict hr, const uint8_t *restrict active, uint64_t seed) {
  size_t n = 0;
  for (size_t nid = 0; nid < MAX_PHYS; nid++) {
    if (!active[nid]) continue;
    for (size_t v = 0; v < VNODES_PER_NODE; v++) {
      uint64_t tok = splitmix64((((uint64_t)nid << 32) | (uint64_t)v) ^ seed);
      hr->ring[n++] = (VNode){tok, (uint16_t)nid};
    }
  }
  hr->len = n;
  for (size_t gap = n >> 1; gap > 0; gap >>= 1) {
    for (size_t i = gap; i < n; i++) {
      VNode cur = hr->ring[i];
      size_t j = i;
      while (j >= gap && hr->ring[j - gap].token > cur.token) {
        hr->ring[j] = hr->ring[j - gap];
        j -= gap;
      }
      hr->ring[j] = cur;
    }
  }
}

static inline uint16_t ring_route(const HashRing *restrict hr, uint64_t kh) {
  size_t lo = 0, hi = hr->len;
  while (lo < hi) {
    size_t mid = lo + ((hi - lo) >> 1);
    if (hr->ring[mid].token < kh) lo = mid + 1; else hi = mid;
  }
  return hr->ring[lo < hr->len ? lo : 0].node_id;
}

int main(void) {
  uint64_t *key_hashes = (uint64_t *)malloc(N_KEYS * sizeof(uint64_t));
  uint64_t rng = 0x8901234589012301ULL;
  for (size_t i = 0; i < N_KEYS; i++) { rng = splitmix64(rng); key_hashes[i] = rng; }

  uint8_t active[MAX_PHYS];
  uint16_t *prev_owner = (uint16_t *)malloc(N_KEYS * sizeof(uint16_t));
  uint32_t load_cnt[MAX_PHYS];
  HashRing ring;

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 1; round++) {
    uint64_t seed = ((uint64_t)round + 1ULL) * 0x517cc1b727220a95ULL;
    for (size_t n = 0; n < MAX_PHYS; n++) active[n] = (n < 32) ? 1U : 0U;
    ring_build(&ring, active, seed);
    for (size_t i = 0; i < N_KEYS; i++) prev_owner[i] = ring_route(&ring, key_hashes[i]);
    for (size_t epoch = 0; epoch < 4; epoch++) {
      active[32 + epoch * 2] = 1;
      active[33 + epoch * 2] = 1;
      active[(epoch * 5) & 31] = 0;
      ring_build(&ring, active, seed);
      memset(load_cnt, 0, sizeof(load_cnt));
      uint64_t moved = 0;
      for (size_t i = 0; i < N_KEYS; i++) {
        uint16_t owner = ring_route(&ring, key_hashes[i]);
        if (owner != prev_owner[i]) { moved++; prev_owner[i] = owner; }
        load_cnt[owner]++;
      }
      uint32_t mx = 0; uint64_t h_load = 0;
      for (size_t n = 0; n < MAX_PHYS; n++) {
        if (load_cnt[n] > mx) mx = load_cnt[n];
        h_load = (h_load * 31ULL) ^ load_cnt[n];
      }
      checksum = (checksum ^ moved ^ ((uint64_t)mx << 16) ^ h_load) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0047_consistent_hash_ring checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(key_hashes); free(prev_owner);
  return 0;
}
