#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_LEN = 4194304, ROUNDS = 8, ADLER_MOD = 65521, ADLER_NMAX = 5552 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t adler32_blocked(const uint8_t *restrict buf, size_t n, uint32_t init) {
  uint32_t s1 = init & 0xffffU, s2 = (init >> 16) & 0xffffU;
  size_t pos = 0;
  while (pos < n) {
    size_t blk = (n - pos < ADLER_NMAX) ? (n - pos) : ADLER_NMAX;
    size_t end = pos + blk;
    for (; pos + 8 <= end; pos += 8) {
      s1 += buf[pos]; s2 += s1; s1 += buf[pos + 1]; s2 += s1;
      s1 += buf[pos + 2]; s2 += s1; s1 += buf[pos + 3]; s2 += s1;
      s1 += buf[pos + 4]; s2 += s1; s1 += buf[pos + 5]; s2 += s1;
      s1 += buf[pos + 6]; s2 += s1; s1 += buf[pos + 7]; s2 += s1;
    }
    for (; pos < end; pos++) { s1 += buf[pos]; s2 += s1; }
    s1 %= ADLER_MOD;
    s2 %= ADLER_MOD;
  }
  return (s2 << 16) | s1;
}

static uint32_t fletcher32_blocked(const uint16_t *restrict words, size_t n) {
  uint32_t c0 = 0, c1 = 0;
  size_t pos = 0;
  while (pos < n) {
    size_t blk = (n - pos < 360) ? (n - pos) : 360;
    size_t end = pos + blk;
    for (; pos + 4 <= end; pos += 4) {
      c0 += words[pos]; c1 += c0; c0 += words[pos + 1]; c1 += c0;
      c0 += words[pos + 2]; c1 += c0; c0 += words[pos + 3]; c1 += c0;
    }
    for (; pos < end; pos++) { c0 += words[pos]; c1 += c0; }
    c0 = (c0 & 0xffffU) + (c0 >> 16);
    c1 = (c1 & 0xffffU) + (c1 >> 16);
  }
  c0 = (c0 & 0xffffU) + (c0 >> 16);
  c1 = (c1 & 0xffffU) + (c1 >> 16);
  return (c1 << 16) | c0;
}

int main(void) {
  uint8_t *bytes = (uint8_t *)malloc(BUF_LEN);
  uint16_t *words = (uint16_t *)malloc((BUF_LEN / 2) * sizeof(uint16_t));
  uint64_t rng = 0x193f1e7c32ad0001ULL;
  for (size_t i = 0; i < BUF_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    bytes[i] = (uint8_t)(rng >> 56);
  }
  for (size_t i = 0; i < BUF_LEN / 2; i++) {
    words[i] = (uint16_t)bytes[i * 2] | ((uint16_t)bytes[i * 2 + 1] << 8);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    size_t idx = (r * 8191) & (BUF_LEN / 2 - 1);
    bytes[idx * 2] ^= (uint8_t)(r + 1);
    words[idx] ^= (uint16_t)(r + 1);
    uint32_t a = adler32_blocked(bytes, BUF_LEN, 1);
    uint32_t f = fletcher32_blocked(words, BUF_LEN / 2);
    acc = (acc ^ ((uint64_t)a << 32) ^ (uint64_t)f) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0091_fletcher32_adler32_block checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(bytes); free(words);
  return 0;
}
