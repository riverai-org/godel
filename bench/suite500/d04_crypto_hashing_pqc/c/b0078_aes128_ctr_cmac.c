#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MSG_LEN = 32768, ROUNDS = 80 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t ror32(uint32_t x, unsigned k) {
  return (x >> k) | (x << (32U - k));
}

static inline uint32_t xtime(uint32_t b) {
  uint32_t hi = (b >> 7) & 1U;
  return ((b << 1) ^ (hi * 0x1bU)) & 0xffU;
}

static void init_aes_tables(uint8_t *restrict sbox, uint32_t *restrict te0,
                            uint32_t *restrict te1, uint32_t *restrict te2,
                            uint32_t *restrict te3) {
  uint32_t exp[256], log[256];
  uint32_t p = 1;
  for (uint32_t i = 0; i < 255; i++) {
    exp[i] = p;
    log[p] = i;
    p ^= xtime(p);
  }
  exp[255] = 1;
  sbox[0] = 0x63;
  for (size_t x = 1; x < 256; x++) {
    uint32_t inv = exp[255 - log[x]];
    uint32_t s = inv ^ ((inv << 1) | (inv >> 7)) ^ ((inv << 2) | (inv >> 6)) ^
                 ((inv << 3) | (inv >> 5)) ^ ((inv << 4) | (inv >> 4)) ^ 0x63U;
    sbox[x] = (uint8_t)(s & 0xffU);
  }
  for (size_t i = 0; i < 256; i++) {
    uint32_t s = sbox[i];
    uint32_t s2 = xtime(s);
    uint32_t s3 = s2 ^ s;
    uint32_t t = (s2 << 24) | (s << 16) | (s << 8) | s3;
    te0[i] = t;
    te1[i] = ror32(t, 8);
    te2[i] = ror32(t, 16);
    te3[i] = ror32(t, 24);
  }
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

static void aes128_expand(const uint8_t *restrict key,
                          const uint8_t *restrict sbox, uint32_t *restrict rk) {
  for (size_t i = 0; i < 4; i++) rk[i] = load_be32(key, i * 4);
  uint32_t rcon = 1;
  for (size_t r = 0; r < 10; r++) {
    uint32_t prev = rk[r * 4 + 3];
    uint32_t sub = ((uint32_t)sbox[(prev >> 16) & 0xffU] << 24) |
                   ((uint32_t)sbox[(prev >> 8) & 0xffU] << 16) |
                   ((uint32_t)sbox[prev & 0xffU] << 8) |
                   (uint32_t)sbox[(prev >> 24) & 0xffU];
    uint32_t w0 = rk[r * 4] ^ sub ^ (rcon << 24);
    uint32_t w1 = rk[r * 4 + 1] ^ w0;
    uint32_t w2 = rk[r * 4 + 2] ^ w1;
    uint32_t w3 = rk[r * 4 + 3] ^ w2;
    rk[(r + 1) * 4] = w0;
    rk[(r + 1) * 4 + 1] = w1;
    rk[(r + 1) * 4 + 2] = w2;
    rk[(r + 1) * 4 + 3] = w3;
    rcon = xtime(rcon);
  }
}

static void aes128_encrypt_block(const uint32_t *restrict rk,
                                 const uint8_t *restrict sbox,
                                 const uint32_t *restrict te0,
                                 const uint32_t *restrict te1,
                                 const uint32_t *restrict te2,
                                 const uint32_t *restrict te3,
                                 uint32_t *restrict blk) {
  uint32_t s0 = blk[0] ^ rk[0], s1 = blk[1] ^ rk[1];
  uint32_t s2 = blk[2] ^ rk[2], s3 = blk[3] ^ rk[3];
  for (size_t r = 1; r < 10; r++) {
    size_t base = r * 4;
    uint32_t t0 = te0[(s0 >> 24) & 0xffU] ^ te1[(s1 >> 16) & 0xffU] ^
                  te2[(s2 >> 8) & 0xffU] ^ te3[s3 & 0xffU] ^ rk[base];
    uint32_t t1 = te0[(s1 >> 24) & 0xffU] ^ te1[(s2 >> 16) & 0xffU] ^
                  te2[(s3 >> 8) & 0xffU] ^ te3[s0 & 0xffU] ^ rk[base + 1];
    uint32_t t2 = te0[(s2 >> 24) & 0xffU] ^ te1[(s3 >> 16) & 0xffU] ^
                  te2[(s0 >> 8) & 0xffU] ^ te3[s1 & 0xffU] ^ rk[base + 2];
    uint32_t t3 = te0[(s3 >> 24) & 0xffU] ^ te1[(s0 >> 16) & 0xffU] ^
                  te2[(s1 >> 8) & 0xffU] ^ te3[s2 & 0xffU] ^ rk[base + 3];
    s0 = t0; s1 = t1; s2 = t2; s3 = t3;
  }
  blk[0] = (((uint32_t)sbox[(s0 >> 24) & 0xffU] << 24) |
            ((uint32_t)sbox[(s1 >> 16) & 0xffU] << 16) |
            ((uint32_t)sbox[(s2 >> 8) & 0xffU] << 8) |
            (uint32_t)sbox[s3 & 0xffU]) ^ rk[40];
  blk[1] = (((uint32_t)sbox[(s1 >> 24) & 0xffU] << 24) |
            ((uint32_t)sbox[(s2 >> 16) & 0xffU] << 16) |
            ((uint32_t)sbox[(s3 >> 8) & 0xffU] << 8) |
            (uint32_t)sbox[s0 & 0xffU]) ^ rk[41];
  blk[2] = (((uint32_t)sbox[(s2 >> 24) & 0xffU] << 24) |
            ((uint32_t)sbox[(s3 >> 16) & 0xffU] << 16) |
            ((uint32_t)sbox[(s0 >> 8) & 0xffU] << 8) |
            (uint32_t)sbox[s1 & 0xffU]) ^ rk[42];
  blk[3] = (((uint32_t)sbox[(s3 >> 24) & 0xffU] << 24) |
            ((uint32_t)sbox[(s0 >> 16) & 0xffU] << 16) |
            ((uint32_t)sbox[(s1 >> 8) & 0xffU] << 8) |
            (uint32_t)sbox[s2 & 0xffU]) ^ rk[43];
}

static inline void gf128_dbl(uint32_t *restrict b) {
  uint32_t msb = b[0] >> 31;
  uint32_t c1 = b[1] >> 31, c2 = b[2] >> 31, c3 = b[3] >> 31;
  b[0] = (b[0] << 1) | c1;
  b[1] = (b[1] << 1) | c2;
  b[2] = (b[2] << 1) | c3;
  b[3] = (b[3] << 1) ^ (msb * 0x87U);
}

int main(void) {
  uint8_t sbox[256];
  uint32_t te0[256], te1[256], te2[256], te3[256];
  init_aes_tables(sbox, te0, te1, te2, te3);
  uint8_t *pt = (uint8_t *)malloc(MSG_LEN);
  uint8_t *ct = (uint8_t *)malloc(MSG_LEN);
  uint64_t rng = 0x160ae5128c000001ULL;
  for (size_t i = 0; i < MSG_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    pt[i] = (uint8_t)(rng >> 56);
  }
  uint8_t key[16];
  for (size_t i = 0; i < 16; i++) key[i] = (uint8_t)(i * 17 + 11);
  uint32_t rk[44], ctr[4], mac[4], k1[4];
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    key[r & 15] ^= (uint8_t)(r + 1);
    aes128_expand(key, sbox, rk);
    for (size_t i = 0; i < 4; i++) { k1[i] = 0; mac[i] = 0; }
    aes128_encrypt_block(rk, sbox, te0, te1, te2, te3, k1);
    gf128_dbl(k1);
    uint32_t blk_idx = 0;
    for (size_t off = 0; off < MSG_LEN; off += 16) {
      ctr[0] = 0x24052026U; ctr[1] = (uint32_t)r; ctr[2] = 0; ctr[3] = blk_idx++;
      aes128_encrypt_block(rk, sbox, te0, te1, te2, te3, ctr);
      uint32_t c0 = load_be32(pt, off) ^ ctr[0];
      uint32_t c1 = load_be32(pt, off + 4) ^ ctr[1];
      uint32_t c2 = load_be32(pt, off + 8) ^ ctr[2];
      uint32_t c3 = load_be32(pt, off + 12) ^ ctr[3];
      store_be32(ct, off, c0); store_be32(ct, off + 4, c1);
      store_be32(ct, off + 8, c2); store_be32(ct, off + 12, c3);
      if (off + 16 == MSG_LEN) {
        mac[0] ^= c0 ^ k1[0]; mac[1] ^= c1 ^ k1[1];
        mac[2] ^= c2 ^ k1[2]; mac[3] ^= c3 ^ k1[3];
      } else {
        mac[0] ^= c0; mac[1] ^= c1; mac[2] ^= c2; mac[3] ^= c3;
      }
      aes128_encrypt_block(rk, sbox, te0, te1, te2, te3, mac);
    }
    uint64_t m0 = ((uint64_t)mac[0] << 32) | (uint64_t)mac[1];
    uint64_t m1 = ((uint64_t)mac[2] << 32) | (uint64_t)mac[3];
    acc = (acc ^ m0 ^ m1) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0078_aes128_ctr_cmac checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(pt);
  free(ct);
  return 0;
}
