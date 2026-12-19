#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_LEN = 2097165, ROUNDS = 64 };
static const uint64_t C1 = 0x87c37b91114253d5ULL;
static const uint64_t C2 = 0x4cf5ad432745937fULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t rol64(uint64_t x, unsigned k) { return (x << k) | (x >> (64U - k)); }

static inline uint64_t load_le64(const uint8_t *restrict buf, size_t off) {
  return (uint64_t)buf[off] | ((uint64_t)buf[off + 1] << 8) |
         ((uint64_t)buf[off + 2] << 16) | ((uint64_t)buf[off + 3] << 24) |
         ((uint64_t)buf[off + 4] << 32) | ((uint64_t)buf[off + 5] << 40) |
         ((uint64_t)buf[off + 6] << 48) | ((uint64_t)buf[off + 7] << 56);
}

static inline uint64_t fmix64(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
  return k ^ (k >> 33);
}

static void murmur3_x64_128(const uint8_t *restrict buf, size_t n, uint64_t seed,
                            uint64_t *restrict out1, uint64_t *restrict out2) {
  size_t nblocks = n / 16;
  uint64_t h1 = seed, h2 = seed;
  for (size_t i = 0; i < nblocks; i++) {
    uint64_t k1 = load_le64(buf, i * 16);
    uint64_t k2 = load_le64(buf, i * 16 + 8);
    k1 = rol64(k1 * C1, 31) * C2;
    h1 = (rol64(h1 ^ k1, 27) + h2) * 5 + 0x52dce729ULL;
    k2 = rol64(k2 * C2, 33) * C1;
    h2 = (rol64(h2 ^ k2, 31) + h1) * 5 + 0x38495ab5ULL;
  }
  size_t tail_off = nblocks * 16;
  size_t rem = n & 15U;
  uint64_t k1 = 0, k2 = 0;
  for (size_t i = 0; i < rem; i++) {
    if (i < 8) k1 |= ((uint64_t)buf[tail_off + i]) << (i * 8);
    else k2 |= ((uint64_t)buf[tail_off + i]) << ((i - 8) * 8);
  }
  if (rem > 8) h2 ^= rol64(k2 * C2, 33) * C1;
  if (rem > 0) h1 ^= rol64(k1 * C1, 31) * C2;
  h1 ^= (uint64_t)n; h2 ^= (uint64_t)n;
  h1 += h2; h2 += h1;
  h1 = fmix64(h1); h2 = fmix64(h2);
  h1 += h2; h2 += h1;
  *out1 = h1; *out2 = h2;
}

int main(void) {
  uint8_t *buf = (uint8_t *)malloc(BUF_LEN);
  uint64_t rng = 0x1853030128000001ULL;
  for (size_t i = 0; i < BUF_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    buf[i] = (uint8_t)(rng >> 56);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    buf[(r * 3571) % BUF_LEN] ^= (uint8_t)(r + 1);
    uint64_t h1 = 0, h2 = 0;
    murmur3_x64_128(buf, BUF_LEN, acc ^ (uint64_t)r, &h1, &h2);
    acc = (acc ^ h1 ^ h2) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0086_murmurhash3_x64_128 checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
