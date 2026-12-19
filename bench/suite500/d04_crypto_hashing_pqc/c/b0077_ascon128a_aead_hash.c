#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MSG_LEN = 32768, ROUNDS = 240 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t ror64(uint64_t x, unsigned k) {
  return (x >> k) | (x << (64U - k));
}

static inline uint64_t load_be64(const uint8_t *restrict buf, size_t off) {
  return ((uint64_t)buf[off] << 56) | ((uint64_t)buf[off + 1] << 48) |
         ((uint64_t)buf[off + 2] << 40) | ((uint64_t)buf[off + 3] << 32) |
         ((uint64_t)buf[off + 4] << 24) | ((uint64_t)buf[off + 5] << 16) |
         ((uint64_t)buf[off + 6] << 8) | (uint64_t)buf[off + 7];
}

static inline void store_be64(uint8_t *restrict buf, size_t off, uint64_t v) {
  buf[off] = (uint8_t)(v >> 56);
  buf[off + 1] = (uint8_t)(v >> 48);
  buf[off + 2] = (uint8_t)(v >> 40);
  buf[off + 3] = (uint8_t)(v >> 32);
  buf[off + 4] = (uint8_t)(v >> 24);
  buf[off + 5] = (uint8_t)(v >> 16);
  buf[off + 6] = (uint8_t)(v >> 8);
  buf[off + 7] = (uint8_t)v;
}

static void ascon_permute(uint64_t *restrict s, size_t start_round) {
  uint64_t x0 = s[0], x1 = s[1], x2 = s[2], x3 = s[3], x4 = s[4];
  for (size_t r = start_round; r < 12; r++) {
    uint64_t rc = (uint64_t)(((15 - r) << 4) | r);
    x2 ^= rc;
    x0 ^= x4; x4 ^= x3; x2 ^= x1;
    uint64_t t0 = (~x0) & x1;
    uint64_t t1 = (~x1) & x2;
    uint64_t t2 = (~x2) & x3;
    uint64_t t3 = (~x3) & x4;
    uint64_t t4 = (~x4) & x0;
    x0 ^= t1; x1 ^= t2; x2 ^= t3; x3 ^= t4; x4 ^= t0;
    x1 ^= x0; x0 ^= x4; x3 ^= x2; x2 = ~x2;
    x0 ^= ror64(x0, 19) ^ ror64(x0, 28);
    x1 ^= ror64(x1, 61) ^ ror64(x1, 39);
    x2 ^= ror64(x2, 1) ^ ror64(x2, 6);
    x3 ^= ror64(x3, 10) ^ ror64(x3, 17);
    x4 ^= ror64(x4, 7) ^ ror64(x4, 41);
  }
  s[0] = x0; s[1] = x1; s[2] = x2; s[3] = x3; s[4] = x4;
}

static void ascon128a_encrypt(uint64_t k0, uint64_t k1, uint64_t n0,
                              uint64_t n1, uint64_t ad0, uint64_t ad1,
                              const uint8_t *restrict pt,
                              uint8_t *restrict ct, size_t len,
                              uint64_t *restrict tag0,
                              uint64_t *restrict tag1) {
  uint64_t s[5] = {0x80800c0800000000ULL, k0, k1, n0, n1};
  ascon_permute(s, 0);
  s[3] ^= k0; s[4] ^= k1;
  s[0] ^= ad0; s[1] ^= ad1;
  ascon_permute(s, 4);
  s[0] ^= 0x8000000000000000ULL;
  ascon_permute(s, 4);
  s[4] ^= 1ULL;
  for (size_t off = 0; off < len; off += 16) {
    s[0] ^= load_be64(pt, off);
    s[1] ^= load_be64(pt, off + 8);
    store_be64(ct, off, s[0]);
    store_be64(ct, off + 8, s[1]);
    ascon_permute(s, 4);
  }
  s[0] ^= 0x8000000000000000ULL;
  s[2] ^= k0; s[3] ^= k1;
  ascon_permute(s, 0);
  *tag0 = s[3] ^ k0;
  *tag1 = s[4] ^ k1;
}

static uint64_t ascon_hash(const uint8_t *restrict msg, size_t len) {
  uint64_t s[5] = {0x00400c0000000100ULL, 0, 0, 0, 0};
  ascon_permute(s, 0);
  for (size_t off = 0; off < len; off += 8) {
    s[0] ^= load_be64(msg, off);
    ascon_permute(s, 0);
  }
  s[0] ^= 0x8000000000000000ULL;
  uint64_t h = 0;
  for (int i = 0; i < 4; i++) {
    ascon_permute(s, 0);
    h = (h ^ s[0]) * 0x100000001b3ULL;
  }
  return h;
}

int main(void) {
  uint8_t *pt = (uint8_t *)malloc(MSG_LEN);
  uint8_t *ct = (uint8_t *)malloc(MSG_LEN);
  uint64_t rng = 0x156a5c0128a00001ULL;
  for (size_t i = 0; i < MSG_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    pt[i] = (uint8_t)(rng >> 56);
  }
  uint64_t k0 = 0x0123456789abcdefULL;
  uint64_t k1 = 0xfedcba9876543210ULL;
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t n0 = k0 ^ ((uint64_t)r * 0x9e3779b97f4a7c15ULL);
    uint64_t n1 = k1 + (uint64_t)r;
    uint64_t tag0 = 0, tag1 = 0;
    ascon128a_encrypt(k0, k1, n0, n1, acc, n0 ^ n1, pt, ct, MSG_LEN, &tag0, &tag1);
    uint64_t hdig = ascon_hash(ct, 1024);
    k0 ^= tag0;
    k1 += tag1;
    acc = (acc ^ tag0 ^ tag1 ^ hdig ^ load_be64(ct, (r * 64) & (MSG_LEN - 8))) *
          0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0077_ascon128a_aead_hash checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(pt);
  free(ct);
  return 0;
}
