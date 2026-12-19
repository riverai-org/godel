#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  BLOCK_LEN = 65536,
  ROUNDS = 16,
  NSYMS = 64,
  PROB_BITS = 12,
  PROB_SCALE = 4096,
  PROB_MASK = 4095,
  RANS_L = 65536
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

static void fill_symbols(uint8_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < BLOCK_LEN; i++) {
    rng = splitmix64(rng);
    uint64_t u = rng & 1023ULL;
    uint64_t sym;
    if (u < 512) sym = u & 7ULL;
    else if (u < 832) sym = 8 + ((u - 512) & 15ULL);
    else if (u < 960) sym = 24 + ((u - 832) & 15ULL);
    else sym = 40 + ((rng >> 10) % 24ULL);
    dst[i] = (uint8_t)sym;
  }
}

static void build_rans_tables(const uint8_t *restrict src, uint32_t *restrict freq,
                              uint32_t *restrict start, uint8_t *restrict slot_sym) {
  uint32_t raw[NSYMS] = {0};
  for (size_t i = 0; i < BLOCK_LEN; i++) raw[src[i] & 63U]++;
  uint32_t total = 0;
  size_t max_s = 0;
  for (size_t s = 0; s < NSYMS; s++) {
    uint32_t scaled = (uint32_t)(((uint64_t)raw[s] * PROB_SCALE) / BLOCK_LEN);
    freq[s] = (scaled == 0) ? 1U : scaled;
    total += freq[s];
    if (raw[s] > raw[max_s]) max_s = s;
  }
  while (total > PROB_SCALE) {
    size_t best = 0;
    for (size_t s = 0; s < NSYMS; s++) {
      if (freq[s] > freq[best]) best = s;
    }
    if (freq[best] <= 1) break;
    freq[best]--;
    total--;
  }
  if (total < PROB_SCALE) freq[max_s] += (PROB_SCALE - total);
  uint32_t cum = 0;
  for (size_t s = 0; s < NSYMS; s++) {
    start[s] = cum;
    for (uint32_t k = 0; k < freq[s] && cum + k < PROB_SCALE; k++) {
      slot_sym[cum + k] = (uint8_t)s;
    }
    cum += freq[s];
  }
}

static inline uint32_t rans_enc_step(uint32_t x, uint32_t f, uint32_t st_start,
                                     uint16_t *restrict buf, size_t *restrict ptr) {
  uint32_t x_max = ((RANS_L >> PROB_BITS) << 16) * f;
  if (x >= x_max && *ptr > 0) {
    buf[--(*ptr)] = (uint16_t)(x & 0xffffU);
    x >>= 16;
  }
  uint32_t q = x / f;
  uint32_t rem = x - q * f;
  return (q << PROB_BITS) + rem + st_start;
}

static size_t rans_encode_4way(const uint8_t *restrict src, const uint32_t *restrict freq,
                               const uint32_t *restrict start, uint16_t *restrict buf,
                               uint32_t *restrict final_st) {
  uint32_t s0 = RANS_L, s1 = RANS_L, s2 = RANS_L, s3 = RANS_L;
  size_t ptr = BLOCK_LEN;
  for (size_t blk = BLOCK_LEN / 4; blk > 0; blk--) {
    size_t base = (blk - 1) * 4;
    size_t sym3 = src[base + 3] & 63U;
    s3 = rans_enc_step(s3, freq[sym3], start[sym3], buf, &ptr);
    size_t sym2 = src[base + 2] & 63U;
    s2 = rans_enc_step(s2, freq[sym2], start[sym2], buf, &ptr);
    size_t sym1 = src[base + 1] & 63U;
    s1 = rans_enc_step(s1, freq[sym1], start[sym1], buf, &ptr);
    size_t sym0 = src[base] & 63U;
    s0 = rans_enc_step(s0, freq[sym0], start[sym0], buf, &ptr);
  }
  final_st[0] = s0;
  final_st[1] = s1;
  final_st[2] = s2;
  final_st[3] = s3;
  return ptr;
}

static void rans_decode_4way(const uint16_t *restrict buf, size_t ptr,
                             const uint32_t *restrict init_st, const uint32_t *restrict freq,
                             const uint32_t *restrict start, const uint8_t *restrict slot_sym,
                             uint8_t *restrict dst) {
  uint32_t s0 = init_st[0], s1 = init_st[1], s2 = init_st[2], s3 = init_st[3];
  for (size_t q = 0; q < BLOCK_LEN / 4; q++) {
    size_t base = q * 4;
    uint32_t c0 = s0 & PROB_MASK;
    uint8_t sym0 = slot_sym[c0];
    dst[base] = sym0;
    s0 = freq[sym0] * (s0 >> PROB_BITS) + (c0 - start[sym0]);
    if (s0 < RANS_L && ptr < BLOCK_LEN) s0 = (s0 << 16) | buf[ptr++];

    uint32_t c1 = s1 & PROB_MASK;
    uint8_t sym1 = slot_sym[c1];
    dst[base + 1] = sym1;
    s1 = freq[sym1] * (s1 >> PROB_BITS) + (c1 - start[sym1]);
    if (s1 < RANS_L && ptr < BLOCK_LEN) s1 = (s1 << 16) | buf[ptr++];

    uint32_t c2 = s2 & PROB_MASK;
    uint8_t sym2 = slot_sym[c2];
    dst[base + 2] = sym2;
    s2 = freq[sym2] * (s2 >> PROB_BITS) + (c2 - start[sym2]);
    if (s2 < RANS_L && ptr < BLOCK_LEN) s2 = (s2 << 16) | buf[ptr++];

    uint32_t c3 = s3 & PROB_MASK;
    uint8_t sym3 = slot_sym[c3];
    dst[base + 3] = sym3;
    s3 = freq[sym3] * (s3 >> PROB_BITS) + (c3 - start[sym3]);
    if (s3 < RANS_L && ptr < BLOCK_LEN) s3 = (s3 << 16) | buf[ptr++];
  }
}

int main(void) {
  uint8_t *src = (uint8_t *)malloc(BLOCK_LEN);
  uint8_t *dst = (uint8_t *)malloc(BLOCK_LEN);
  uint16_t *buf = (uint16_t *)malloc(BLOCK_LEN * sizeof(uint16_t));
  uint32_t freq[NSYMS], start[NSYMS], final_st[4];
  uint8_t slot_sym[PROB_SCALE];

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_symbols(src, 0x6060708090a0b0c0ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    build_rans_tables(src, freq, start, slot_sym);
    size_t ptr = rans_encode_4way(src, freq, start, buf, final_st);
    rans_decode_4way(buf, ptr, final_st, freq, start, slot_sym, dst);
    uint64_t mismatches = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < BLOCK_LEN; i++) {
      if (dst[i] != src[i]) mismatches++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)(BLOCK_LEN - ptr) ^ bh ^ (mismatches << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0057_rans_4way_codec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(dst);
  free(buf);
  return 0;
}
