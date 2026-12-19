#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_LEN = 4194309, ROUNDS = 8 };
static const uint32_t POLY_IEEE = 0xedb88320U;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void init_crc32_slice8(uint32_t *restrict tab) {
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t c = i;
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (POLY_IEEE & (0U - (c & 1U)));
    tab[i] = c;
  }
  for (size_t s = 1; s < 8; s++) {
    for (size_t i = 0; i < 256; i++) {
      uint32_t c = tab[(s - 1) * 256 + i];
      tab[s * 256 + i] = (c >> 8) ^ tab[c & 0xffU];
    }
  }
}

static inline uint32_t load_le32(const uint8_t *restrict buf, size_t off) {
  return (uint32_t)buf[off] | ((uint32_t)buf[off + 1] << 8) |
         ((uint32_t)buf[off + 2] << 16) | ((uint32_t)buf[off + 3] << 24);
}

static uint32_t crc32_slice8(const uint8_t *restrict buf, size_t n,
                             const uint32_t *restrict tab, uint32_t seed) {
  uint32_t crc = seed ^ 0xffffffffU;
  size_t pos = 0;
  for (; pos + 8 <= n; pos += 8) {
    uint32_t lo = load_le32(buf, pos) ^ crc;
    uint32_t hi = load_le32(buf, pos + 4);
    crc = tab[1792 + (lo & 0xffU)] ^ tab[1536 + ((lo >> 8) & 0xffU)] ^
          tab[1280 + ((lo >> 16) & 0xffU)] ^ tab[1024 + (lo >> 24)] ^
          tab[768 + (hi & 0xffU)] ^ tab[512 + ((hi >> 8) & 0xffU)] ^
          tab[256 + ((hi >> 16) & 0xffU)] ^ tab[hi >> 24];
  }
  for (; pos < n; pos++) crc = (crc >> 8) ^ tab[(crc ^ buf[pos]) & 0xffU];
  return crc ^ 0xffffffffU;
}

int main(void) {
  uint32_t tab[2048];
  init_crc32_slice8(tab);
  uint8_t *buf = (uint8_t *)malloc(BUF_LEN);
  uint64_t rng = 0x190c0c321eee0001ULL;
  for (size_t i = 0; i < BUF_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    buf[i] = (uint8_t)(rng >> 56);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    buf[(r * 16381) % BUF_LEN] ^= (uint8_t)(r + 1);
    uint32_t c = crc32_slice8(buf, BUF_LEN, tab, (uint32_t)acc);
    acc = (acc ^ (uint64_t)c) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0088_crc32_ieee_slice8 checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
