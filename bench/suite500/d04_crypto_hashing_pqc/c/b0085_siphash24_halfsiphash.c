#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_LEN = 65536, KEYS = 262144 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t rol64(uint64_t x, unsigned k) { return (x << k) | (x >> (64U - k)); }
static inline uint32_t rol32(uint32_t x, unsigned k) { return (x << k) | (x >> (32U - k)); }

static inline uint64_t load_le64(const uint8_t *restrict buf, size_t off) {
  return (uint64_t)buf[off] | ((uint64_t)buf[off + 1] << 8) |
         ((uint64_t)buf[off + 2] << 16) | ((uint64_t)buf[off + 3] << 24) |
         ((uint64_t)buf[off + 4] << 32) | ((uint64_t)buf[off + 5] << 40) |
         ((uint64_t)buf[off + 6] << 48) | ((uint64_t)buf[off + 7] << 56);
}

static inline uint32_t load_le32(const uint8_t *restrict buf, size_t off) {
  return (uint32_t)buf[off] | ((uint32_t)buf[off + 1] << 8) |
         ((uint32_t)buf[off + 2] << 16) | ((uint32_t)buf[off + 3] << 24);
}

#define SIPROUND64()                           \
  do {                                         \
    v0 += v1; v1 = rol64(v1, 13) ^ v0; v0 = rol64(v0, 32); \
    v2 += v3; v3 = rol64(v3, 16) ^ v2;         \
    v0 += v3; v3 = rol64(v3, 21) ^ v0;         \
    v2 += v1; v1 = rol64(v1, 17) ^ v2; v2 = rol64(v2, 32); \
  } while (0)

#define SIPROUND32()                           \
  do {                                         \
    v0 += v1; v1 = rol32(v1, 5) ^ v0; v0 = rol32(v0, 16);  \
    v2 += v3; v3 = rol32(v3, 8) ^ v2;          \
    v0 += v3; v3 = rol32(v3, 7) ^ v0;          \
    v2 += v1; v1 = rol32(v1, 13) ^ v2; v2 = rol32(v2, 16); \
  } while (0)

static inline uint64_t siphash24(uint64_t k0, uint64_t k1,
                                 const uint8_t *restrict buf, size_t off,
                                 size_t len) {
  uint64_t v0 = k0 ^ 0x736f6d6570736575ULL, v1 = k1 ^ 0x646f72616e646f6dULL;
  uint64_t v2 = k0 ^ 0x6c7967656e657261ULL, v3 = k1 ^ 0x7465646279746573ULL;
  size_t full_end = off + (len & ~(size_t)7);
  size_t pos = off;
  for (; pos < full_end; pos += 8) {
    uint64_t m = load_le64(buf, pos);
    v3 ^= m; SIPROUND64(); SIPROUND64(); v0 ^= m;
  }
  uint64_t b = ((uint64_t)(len & 255U)) << 56;
  for (size_t i = 0; i < (len & 7U); i++) b |= ((uint64_t)buf[pos + i]) << (i * 8);
  v3 ^= b; SIPROUND64(); SIPROUND64(); v0 ^= b;
  v2 ^= 0xffULL;
  SIPROUND64(); SIPROUND64(); SIPROUND64(); SIPROUND64();
  return v0 ^ v1 ^ v2 ^ v3;
}

static inline uint32_t halfsiphash24(uint32_t k0, uint32_t k1,
                                     const uint8_t *restrict buf, size_t off,
                                     size_t len) {
  uint32_t v0 = k0, v1 = k1, v2 = k0 ^ 0x6c796765U, v3 = k1 ^ 0x74656462U;
  size_t full_end = off + (len & ~(size_t)3);
  size_t pos = off;
  for (; pos < full_end; pos += 4) {
    uint32_t m = load_le32(buf, pos);
    v3 ^= m; SIPROUND32(); SIPROUND32(); v0 ^= m;
  }
  uint32_t b = ((uint32_t)(len & 255U)) << 24;
  for (size_t i = 0; i < (len & 3U); i++) b |= ((uint32_t)buf[pos + i]) << (i * 8);
  v3 ^= b; SIPROUND32(); SIPROUND32(); v0 ^= b;
  v2 ^= 0xffU;
  SIPROUND32(); SIPROUND32(); SIPROUND32(); SIPROUND32();
  return v1 ^ v3;
}

int main(void) {
  uint8_t *buf = (uint8_t *)malloc(BUF_LEN);
  uint64_t rng = 0x1815104a54000001ULL;
  for (size_t i = 0; i < BUF_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    buf[i] = (uint8_t)(rng >> 56);
  }
  uint64_t k0 = 0x0706050403020100ULL, k1 = 0x0f0e0d0c0b0a0908ULL;
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < KEYS; i++) {
    size_t len = 8 + ((i * 7) & 55);
    size_t off = (i * 29) & (BUF_LEN - 64);
    uint64_t h64 = siphash24(k0, k1, buf, off, len);
    uint32_t h32 = halfsiphash24((uint32_t)k0, (uint32_t)k1, buf, off, len);
    acc = (acc ^ h64 ^ ((uint64_t)h32 << 17)) * 0x100000001b3ULL;
    if ((i & 1023U) == 1023U) { k0 ^= h64; k1 += (uint64_t)h32; }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0085_siphash24_halfsiphash checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
