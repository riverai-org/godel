#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  N_SHARDS = 64,
  BLOCKS_PER_SHARD = 256,
  WORDS_PER_BLOCK = 8,
  TERMS_PER_SHARD = 2048,
  N_QUERIES = 64000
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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline uint64_t probe_term(const uint64_t *restrict bits, uint64_t term) {
  uint64_t h1 = splitmix64(term ^ 0x517cc1b727220a95ULL);
  uint64_t h2 = splitmix64(h1 ^ 0x9e3779b97f4a7c15ULL);
  size_t blk_off = ((size_t)h1 & (BLOCKS_PER_SHARD - 1)) * WORDS_PER_BLOCK;
  uint64_t b0 = (h1 >> 24) & 511ULL;
  uint64_t b1 = ((h1 + h2) >> 24) & 511ULL;
  uint64_t b2 = ((h1 + h2 * 2ULL) >> 24) & 511ULL;
  uint64_t b3 = ((h1 + h2 * 3ULL) >> 24) & 511ULL;
  size_t w0 = b0 >> 6, w1 = b1 >> 6, w2 = b2 >> 6, w3 = b3 >> 6;
  uint64_t m0 = 1ULL << (b0 & 63U), m1 = 1ULL << (b1 & 63U);
  uint64_t m2 = 1ULL << (b2 & 63U), m3 = 1ULL << (b3 & 63U);
  const size_t stride = BLOCKS_PER_SHARD * WORDS_PER_BLOCK;
  uint64_t mask = 0;
  for (size_t s = 0; s < N_SHARDS; s++) {
    const uint64_t *restrict base = bits + s * stride + blk_off;
    if ((base[w0] & m0) && (base[w1] & m1) && (base[w2] & m2) && (base[w3] & m3)) {
      mask |= (1ULL << s);
    }
  }
  return mask;
}

int main(void) {
  uint64_t *bits = (uint64_t *)calloc(N_SHARDS * BLOCKS_PER_SHARD * WORDS_PER_BLOCK, sizeof(uint64_t));
  uint64_t rng = 0x8980123456789abcULL;
  for (size_t s = 0; s < N_SHARDS; s++) {
    size_t s_base = s * BLOCKS_PER_SHARD * WORDS_PER_BLOCK;
    for (size_t t = 0; t < TERMS_PER_SHARD; t++) {
      rng = splitmix64(rng);
      uint64_t term = ((rng & 3ULL) == 0) ? ((rng >> 8) & 8191ULL)
                                          : ((uint64_t)s * 4096ULL + ((rng >> 8) & 4095ULL));
      uint64_t h1 = splitmix64(term ^ 0x517cc1b727220a95ULL);
      uint64_t h2 = splitmix64(h1 ^ 0x9e3779b97f4a7c15ULL);
      size_t b_base = s_base + ((size_t)h1 & (BLOCKS_PER_SHARD - 1)) * WORDS_PER_BLOCK;
      for (uint64_t k = 0; k < 4; k++) {
        uint64_t bit = ((h1 + k * h2) >> 24) & 511ULL;
        bits[b_base + (bit >> 6)] |= (1ULL << (bit & 63U));
      }
    }
  }
  rng = 0x898feedbeef0011ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL, total_routed = 0;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    uint64_t m0 = probe_term(bits, rng & 262143ULL);
    uint64_t m1 = probe_term(bits, (rng >> 18) & 8191ULL);
    uint64_t routed = ((q & 3) == 0) ? ((m0 & m1) | probe_term(bits, (rng >> 36) & 262143ULL)) : (m0 & m1);
    total_routed += (uint64_t)__builtin_popcountll(routed);
    checksum = fnv_mix(checksum, routed);
  }
  checksum = fnv_mix(checksum, total_routed);
  uint64_t t1 = clock_ns();
  printf("RESULT b0450_bloom_shard_router checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(bits);
  return 0;
}
