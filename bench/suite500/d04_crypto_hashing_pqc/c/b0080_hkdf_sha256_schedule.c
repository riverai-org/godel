#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SESSIONS = 1024, EXPAND_BLOCKS = 8 };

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
    if ((uint64_t)((full * full) >> 64) < p) lo = mid;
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
    uint64_t a = (uint64_t)(((__uint128_t)x * x) >> 32);
    uint64_t int_part = (uint64_t)(((__uint128_t)a * x) >> 32);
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
                            const uint32_t *restrict ktab) {
  uint32_t w[64];
  for (size_t i = 0; i < 16; i++) w[i] = load_be32(blk, i * 4);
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

static void hmac_sha256_short(const uint32_t *restrict h0,
                              const uint32_t *restrict ktab,
                              const uint8_t *restrict key,
                              const uint8_t *restrict msg, size_t msg_len,
                              uint8_t *restrict out) {
  uint32_t st[8];
  uint8_t blk[64];
  uint8_t inner[32];
  memcpy(st, h0, sizeof(st));
  for (size_t i = 0; i < 32; i++) blk[i] = key[i] ^ 0x36;
  memset(blk + 32, 0x36, 32);
  sha256_compress(st, blk, ktab);
  memset(blk, 0, 64);
  memcpy(blk, msg, msg_len);
  blk[msg_len] = 0x80;
  store_be32(blk, 60, (uint32_t)(64 + msg_len) * 8U);
  sha256_compress(st, blk, ktab);
  for (size_t i = 0; i < 8; i++) store_be32(inner, i * 4, st[i]);
  memcpy(st, h0, sizeof(st));
  for (size_t i = 0; i < 32; i++) blk[i] = key[i] ^ 0x5c;
  memset(blk + 32, 0x5c, 32);
  sha256_compress(st, blk, ktab);
  memcpy(blk, inner, 32);
  memset(blk + 32, 0, 32);
  blk[32] = 0x80;
  store_be32(blk, 60, 768U);
  sha256_compress(st, blk, ktab);
  for (size_t i = 0; i < 8; i++) store_be32(out, i * 4, st[i]);
}

int main(void) {
  uint64_t primes[64];
  fill_primes(primes, 64);
  uint32_t h0[8], ktab[64];
  for (size_t i = 0; i < 8; i++) h0[i] = frac_sqrt32(primes[i]);
  for (size_t i = 0; i < 64; i++) ktab[i] = frac_cbrt32(primes[i]);
  uint8_t salt[32], ikm[32], prk[32], prev[32], info_buf[55];
  for (size_t i = 0; i < 32; i++) {
    salt[i] = (uint8_t)(i * 7 + 3);
    ikm[i] = (uint8_t)(i * 11 + 5);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t s = 0; s < SESSIONS; s++) {
    ikm[s & 31] ^= (uint8_t)(s + 1);
    hmac_sha256_short(h0, ktab, salt, ikm, 32, prk);
    for (size_t blk = 1; blk <= EXPAND_BLOCKS; blk++) {
      size_t mlen = 0;
      if (blk == 1) {
        for (size_t j = 0; j < 16; j++) info_buf[j] = (uint8_t)((s + j * 3) & 255);
        info_buf[16] = (uint8_t)blk;
        mlen = 17;
      } else {
        memcpy(info_buf, prev, 32);
        for (size_t j = 0; j < 16; j++) info_buf[32 + j] = (uint8_t)((s + j * 3) & 255);
        info_buf[48] = (uint8_t)blk;
        mlen = 49;
      }
      hmac_sha256_short(h0, ktab, prk, info_buf, mlen, prev);
      uint64_t w0 = (uint64_t)load_be32(prev, 0);
      uint64_t w7 = (uint64_t)load_be32(prev, 28);
      acc = (acc ^ (w0 << 32) ^ w7) * 0x100000001b3ULL;
    }
    memcpy(salt, prev, 32);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0080_hkdf_sha256_schedule checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  return 0;
}
