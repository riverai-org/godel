#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { LEAVES = 4096, ROUNDS = 4 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t ror32(uint32_t x, unsigned k) {
  return (x >> k) | (x << (32U - k));
}

static int is_prime(uint64_t n) {
  if (n < 2) return 0;
  for (uint64_t d = 2; d * d <= n; d++) {
    if (n % d == 0) return 0;
  }
  return 1;
}

static void fill_primes(uint64_t *restrict out, size_t count) {
  size_t found = 0;
  for (uint64_t cand = 2; found < count; cand++) {
    if (is_prime(cand)) out[found++] = cand;
  }
}

static uint32_t frac_sqrt32(uint64_t p) {
  uint64_t ip = 1;
  while ((ip + 1) * (ip + 1) <= p) ip++;
  uint64_t lo = 0, hi = 0x100000000ULL;
  for (int i = 0; i < 32; i++) {
    uint64_t mid = (lo + hi) >> 1;
    __uint128_t full = ((__uint128_t)ip << 32) | mid;
    uint64_t int_part = (uint64_t)((full * full) >> 64);
    if (int_part < p) lo = mid;
    else hi = mid;
  }
  return (uint32_t)lo;
}

static uint32_t frac_cbrt32(uint64_t p) {
  uint64_t ip = 1;
  while ((ip + 1) * (ip + 1) * (ip + 1) <= p) ip++;
  uint64_t lo = 0, hi = 0x100000000ULL;
  for (int i = 0; i < 32; i++) {
    uint64_t mid = (lo + hi) >> 1;
    uint64_t x = (ip << 32) | mid;
    __uint128_t x2 = (__uint128_t)x * x;
    uint64_t a = (uint64_t)(x2 >> 32);
    __uint128_t c = (__uint128_t)a * x;
    uint64_t int_part = (uint64_t)(c >> 32);
    if (int_part < p) lo = mid;
    else hi = mid;
  }
  return (uint32_t)lo;
}

static inline uint32_t load_be32(const uint8_t *restrict buf, size_t off) {
  return ((uint32_t)buf[off] << 24) | ((uint32_t)buf[off + 1] << 16) |
         ((uint32_t)buf[off + 2] << 8) | (uint32_t)buf[off + 3];
}

static inline void store_be32(uint8_t *restrict buf, size_t off, uint32_t v) {
  buf[off] = (uint8_t)(v >> 24);
  buf[off + 1] = (uint8_t)(v >> 16);
  buf[off + 2] = (uint8_t)(v >> 8);
  buf[off + 3] = (uint8_t)v;
}

static void sha256_compress(uint32_t *restrict st, const uint8_t *restrict blk,
                            size_t off, const uint32_t *restrict ktab) {
  uint32_t w[64];
  for (size_t i = 0; i < 16; i++) w[i] = load_be32(blk, off + i * 4);
  for (size_t i = 16; i < 64; i++) {
    uint32_t w15 = w[i - 15], w2 = w[i - 2];
    uint32_t s0 = ror32(w15, 7) ^ ror32(w15, 18) ^ (w15 >> 3);
    uint32_t s1 = ror32(w2, 17) ^ ror32(w2, 19) ^ (w2 >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
  uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
  for (size_t i = 0; i < 64; i++) {
    uint32_t s1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + s1 + ch + ktab[i] + w[i];
    uint32_t s0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = s0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  st[0] += a; st[1] += b; st[2] += c; st[3] += d;
  st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void sha256_hash65(const uint32_t *restrict h0,
                          const uint32_t *restrict ktab, uint8_t tag,
                          const uint8_t *restrict data, size_t data_off,
                          uint8_t *restrict out, size_t out_off) {
  uint32_t st[8];
  memcpy(st, h0, sizeof(st));
  uint8_t b1[64];
  b1[0] = tag;
  memcpy(b1 + 1, data + data_off, 63);
  sha256_compress(st, b1, 0, ktab);
  uint8_t b2[64] = {0};
  b2[0] = data[data_off + 63];
  b2[1] = 0x80;
  b2[62] = 0x02;
  b2[63] = 0x08;
  sha256_compress(st, b2, 0, ktab);
  for (size_t i = 0; i < 8; i++) store_be32(out, out_off + i * 4, st[i]);
}

static uint64_t verify_path(const uint8_t *restrict tree,
                            const uint32_t *restrict h0,
                            const uint32_t *restrict ktab, size_t leaf_idx,
                            size_t leaves) {
  uint8_t cur[32];
  uint8_t pair[64];
  size_t pos = leaves + leaf_idx;
  memcpy(cur, tree + pos * 32, 32);
  while (pos > 1) {
    size_t sib = pos ^ 1;
    if ((pos & 1U) == 0U) {
      memcpy(pair, cur, 32);
      memcpy(pair + 32, tree + sib * 32, 32);
    } else {
      memcpy(pair, tree + sib * 32, 32);
      memcpy(pair + 32, cur, 32);
    }
    sha256_hash65(h0, ktab, 1, pair, 0, cur, 0);
    pos >>= 1;
  }
  return memcmp(cur, tree + 32, 32) == 0 ? 1ULL : 0ULL;
}

int main(void) {
  uint64_t primes[64];
  fill_primes(primes, 64);
  uint32_t h0[8], ktab[64];
  for (size_t i = 0; i < 8; i++) h0[i] = frac_sqrt32(primes[i]);
  for (size_t i = 0; i < 64; i++) ktab[i] = frac_cbrt32(primes[i]);
  uint8_t *leaf_data = (uint8_t *)malloc(LEAVES * 64);
  uint8_t *tree = (uint8_t *)calloc(LEAVES * 64, 1);
  uint64_t rng = 0x1510cafe5a256001ULL;
  for (size_t i = 0; i < LEAVES * 64; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    leaf_data[i] = (uint8_t)(rng >> 56);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    leaf_data[r * 17] ^= (uint8_t)(r + 1);
    for (size_t i = 0; i < LEAVES; i++) {
      sha256_hash65(h0, ktab, 0, leaf_data, i * 64, tree, (LEAVES + i) * 32);
    }
    for (size_t idx = LEAVES - 1; idx >= 1; idx--) {
      sha256_hash65(h0, ktab, 1, tree, idx * 64, tree, idx * 32);
    }
    uint64_t verified = 0;
    for (size_t q = 0; q < 64; q++) {
      size_t li = (q * 61 + r * 19) & (LEAVES - 1);
      verified += verify_path(tree, h0, ktab, li, LEAVES);
    }
    uint64_t root_w0 = (uint64_t)load_be32(tree, 32);
    uint64_t root_w1 = (uint64_t)load_be32(tree, 36);
    acc = (acc ^ (root_w0 << 32) ^ root_w1 ^ verified) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0076_sha256_merkle_tree checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(leaf_data);
  free(tree);
  return 0;
}
