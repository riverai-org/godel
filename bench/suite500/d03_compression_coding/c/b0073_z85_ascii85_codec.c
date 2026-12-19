#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { RAW_LEN = 262144, ENC_LEN = 327680, ROUNDS = 12 };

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

static void build_z85_tables(uint8_t *restrict enc_t, uint8_t *restrict dec_t) {
  static const char ALPHA[86] =
      "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#";
  memset(dec_t, 255, 128);
  for (size_t i = 0; i < 85; i++) {
    uint8_t ch = (uint8_t)ALPHA[i];
    enc_t[i] = ch;
    dec_t[ch & 127U] = (uint8_t)i;
  }
}

static void z85_encode(const uint8_t *restrict src, const uint8_t *restrict enc_t,
                       uint8_t *restrict dst) {
  for (size_t q = 0; q < RAW_LEN / 4; q++) {
    size_t sp = q * 4, dp = q * 5;
    uint32_t v = ((uint32_t)src[sp] << 24) | ((uint32_t)src[sp + 1] << 16) |
                 ((uint32_t)src[sp + 2] << 8) | (uint32_t)src[sp + 3];
    uint32_t d4 = v % 85U; v /= 85U;
    uint32_t d3 = v % 85U; v /= 85U;
    uint32_t d2 = v % 85U; v /= 85U;
    uint32_t d1 = v % 85U;
    uint32_t d0 = v / 85U;
    dst[dp] = enc_t[d0];
    dst[dp + 1] = enc_t[d1];
    dst[dp + 2] = enc_t[d2];
    dst[dp + 3] = enc_t[d3];
    dst[dp + 4] = enc_t[d4];
  }
}

static void z85_decode(const uint8_t *restrict enc, const uint8_t *restrict dec_t,
                       uint8_t *restrict dst) {
  for (size_t q = 0; q < RAW_LEN / 4; q++) {
    size_t sp = q * 5, dp = q * 4;
    uint32_t v = (uint32_t)dec_t[enc[sp] & 127U];
    v = v * 85U + dec_t[enc[sp + 1] & 127U];
    v = v * 85U + dec_t[enc[sp + 2] & 127U];
    v = v * 85U + dec_t[enc[sp + 3] & 127U];
    v = v * 85U + dec_t[enc[sp + 4] & 127U];
    dst[dp] = (uint8_t)(v >> 24);
    dst[dp + 1] = (uint8_t)(v >> 16);
    dst[dp + 2] = (uint8_t)(v >> 8);
    dst[dp + 3] = (uint8_t)v;
  }
}

int main(void) {
  uint8_t enc_t[85], dec_t[128];
  build_z85_tables(enc_t, dec_t);
  uint8_t *src = (uint8_t *)malloc(RAW_LEN);
  uint8_t *enc = (uint8_t *)malloc(ENC_LEN);
  uint8_t *dst = (uint8_t *)malloc(RAW_LEN);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t rng = 0x4242535364647575ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < RAW_LEN; i++) {
      rng = splitmix64(rng);
      src[i] = (uint8_t)(rng & 255ULL);
    }
    z85_encode(src, enc_t, enc);
    z85_decode(enc, dec_t, dst);
    uint64_t mis = 0, eh = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < ENC_LEN; i++) eh = (eh ^ (uint64_t)enc[i]) * 0x100000001b3ULL;
    for (size_t i = 0; i < RAW_LEN; i++) {
      if (dst[i] != src[i]) mis++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ eh ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0073_z85_ascii85_codec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(enc);
  free(dst);
  return 0;
}
