#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_LEN = 4194311, ROUNDS = 8 };
static const uint64_t POLY_ECMA = 0xc96c5795d7870f42ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void init_crc64_slice8(uint64_t *restrict tab) {
  for (uint64_t i = 0; i < 256; i++) {
    uint64_t c = i;
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (POLY_ECMA & (0ULL - (c & 1ULL)));
    tab[i] = c;
  }
  for (size_t s = 1; s < 8; s++) {
    for (size_t i = 0; i < 256; i++) {
      uint64_t c = tab[(s - 1) * 256 + i];
      tab[s * 256 + i] = (c >> 8) ^ tab[c & 0xffULL];
    }
  }
}

static inline uint64_t load_le64(const uint8_t *restrict buf, size_t off) {
  return (uint64_t)buf[off] | ((uint64_t)buf[off + 1] << 8) |
         ((uint64_t)buf[off + 2] << 16) | ((uint64_t)buf[off + 3] << 24) |
         ((uint64_t)buf[off + 4] << 32) | ((uint64_t)buf[off + 5] << 40) |
         ((uint64_t)buf[off + 6] << 48) | ((uint64_t)buf[off + 7] << 56);
}

static uint64_t crc64_slice8(const uint8_t *restrict buf, size_t n,
                             const uint64_t *restrict tab, uint64_t seed) {
  uint64_t crc = ~seed;
  size_t pos = 0;
  for (; pos + 8 <= n; pos += 8) {
    uint64_t w = load_le64(buf, pos) ^ crc;
    crc = tab[1792 + (w & 0xffULL)] ^ tab[1536 + ((w >> 8) & 0xffULL)] ^
          tab[1280 + ((w >> 16) & 0xffULL)] ^ tab[1024 + ((w >> 24) & 0xffULL)] ^
          tab[768 + ((w >> 32) & 0xffULL)] ^ tab[512 + ((w >> 40) & 0xffULL)] ^
          tab[256 + ((w >> 48) & 0xffULL)] ^ tab[w >> 56];
  }
  for (; pos < n; pos++) crc = (crc >> 8) ^ tab[(crc ^ buf[pos]) & 0xffULL];
  return ~crc;
}

int main(void) {
  uint64_t tab[2048];
  init_crc64_slice8(tab);
  uint8_t *buf = (uint8_t *)malloc(BUF_LEN);
  uint64_t rng = 0x192c0c64ec3a0001ULL;
  for (size_t i = 0; i < BUF_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    buf[i] = (uint8_t)(rng >> 56);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    buf[(r * 131071) % BUF_LEN] ^= (uint8_t)(r + 1);
    uint64_t c = crc64_slice8(buf, BUF_LEN, tab, acc);
    acc = (acc ^ c) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0090_crc64_ecma182_table checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
