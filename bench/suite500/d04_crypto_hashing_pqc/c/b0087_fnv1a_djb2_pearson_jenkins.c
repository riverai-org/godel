#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_LEN = 65536, KEYS = 262144, BUCKETS = 65536 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t rol32(uint32_t x, unsigned k) { return (x << k) | (x >> (32U - k)); }
static inline uint64_t rol64(uint64_t x, unsigned k) { return (x << k) | (x >> (64U - k)); }

static void init_pearson_table(uint8_t *restrict tab) {
  for (size_t i = 0; i < 256; i++) tab[i] = (uint8_t)i;
  uint64_t rng = 0x1879ea5000000001ULL;
  for (size_t i = 255; i > 0; i--) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    size_t j = (size_t)((rng >> 32) % (i + 1));
    uint8_t tmp = tab[i]; tab[i] = tab[j]; tab[j] = tmp;
  }
}

static inline uint64_t fnv1a_64(const uint8_t *restrict buf, size_t off, size_t len) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < len; i++) h = (h ^ buf[off + i]) * 0x100000001b3ULL;
  return h;
}

static inline uint64_t djb2_hash(const uint8_t *restrict buf, size_t off, size_t len) {
  uint64_t h = 5381ULL;
  for (size_t i = 0; i < len; i++) h = ((h << 5) + h) ^ buf[off + i];
  return h;
}

static inline uint64_t pearson_64(const uint8_t *restrict buf, size_t off, size_t len,
                                  const uint8_t *restrict tab) {
  uint64_t out = 0;
  for (size_t lane = 0; lane < 4; lane++) {
    uint8_t h = tab[(buf[off] + lane * 17) & 255U];
    for (size_t i = 1; i < len; i++) h = tab[h ^ buf[off + i]];
    out = (out << 8) | h;
  }
  return out;
}

static inline uint32_t load_le32(const uint8_t *restrict buf, size_t off) {
  return (uint32_t)buf[off] | ((uint32_t)buf[off + 1] << 8) |
         ((uint32_t)buf[off + 2] << 16) | ((uint32_t)buf[off + 3] << 24);
}

static uint32_t jenkins_lookup3(const uint8_t *restrict buf, size_t off, size_t len,
                                uint32_t initval) {
  uint32_t a = 0xdeadbeefU + (uint32_t)len + initval;
  uint32_t b = a, c = a;
  size_t pos = off, rem = len;
  while (rem > 12) {
    a += load_le32(buf, pos); b += load_le32(buf, pos + 4); c += load_le32(buf, pos + 8);
    a = (a - c) ^ rol32(c, 4); c += b;
    b = (b - a) ^ rol32(a, 6); a += c;
    c = (c - b) ^ rol32(b, 8); b += a;
    a = (a - c) ^ rol32(c, 16); c += b;
    b = (b - a) ^ rol32(a, 19); a += c;
    c = (c - b) ^ rol32(b, 4); b += a;
    pos += 12; rem -= 12;
  }
  for (size_t i = 0; i < rem; i++) {
    uint32_t v = ((uint32_t)buf[pos + i]) << ((i & 3U) * 8U);
    if (i < 4) a += v; else if (i < 8) b += v; else c += v;
  }
  c = (c ^ b) - rol32(b, 14);
  a = (a ^ c) - rol32(c, 11);
  b = (b ^ a) - rol32(a, 25);
  c = (c ^ b) - rol32(b, 16);
  a = (a ^ c) - rol32(c, 4);
  b = (b ^ a) - rol32(a, 14);
  return (c ^ b) - rol32(b, 24);
}

int main(void) {
  uint8_t ptab[256];
  init_pearson_table(ptab);
  uint8_t *buf = (uint8_t *)malloc(BUF_LEN);
  uint64_t rng = 0x187f01ad0b200001ULL;
  for (size_t i = 0; i < BUF_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    buf[i] = (uint8_t)(rng >> 56);
  }
  uint16_t *seen = (uint16_t *)calloc(BUCKETS, sizeof(uint16_t));
  uint64_t collisions = 0, acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < KEYS; i++) {
    size_t len = 8 + ((i * 5) & 31);
    size_t off = (i * 19) & (BUF_LEN - 64);
    uint64_t h1 = fnv1a_64(buf, off, len);
    uint64_t h2 = djb2_hash(buf, off, len);
    uint64_t h3 = pearson_64(buf, off, len, ptab);
    uint64_t h4 = (uint64_t)jenkins_lookup3(buf, off, len, (uint32_t)i);
    size_t bkt = (size_t)((h1 ^ h2 ^ h3 ^ h4) & (BUCKETS - 1));
    if (seen[bkt]++) collisions++;
    acc = (acc ^ h1 ^ rol64(h2, 7) ^ (h3 << 16) ^ h4) * 0x100000001b3ULL;
  }
  acc ^= collisions;
  uint64_t t1 = clock_ns();
  printf("RESULT b0087_fnv1a_djb2_pearson_jenkins checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(buf); free(seen);
  return 0;
}
