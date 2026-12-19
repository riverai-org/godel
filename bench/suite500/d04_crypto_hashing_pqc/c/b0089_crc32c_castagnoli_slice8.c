#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BUF_LEN = 4194304, CHUNK_SZ = 1048576, ROUNDS = 5 };
static const uint32_t POLY_C = 0x82f63b78U;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void init_crc32c_slice8(uint32_t *restrict tab) {
  for (uint32_t i = 0; i < 256; i++) {
    uint32_t c = i;
    for (int k = 0; k < 8; k++) c = (c >> 1) ^ (POLY_C & (0U - (c & 1U)));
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

static uint32_t crc32c_slice8(const uint8_t *restrict buf, size_t start,
                              size_t len, const uint32_t *restrict tab,
                              uint32_t seed) {
  uint32_t crc = seed ^ 0xffffffffU;
  size_t pos = start, end = start + len;
  for (; pos + 8 <= end; pos += 8) {
    uint32_t lo = load_le32(buf, pos) ^ crc;
    uint32_t hi = load_le32(buf, pos + 4);
    crc = tab[1792 + (lo & 0xffU)] ^ tab[1536 + ((lo >> 8) & 0xffU)] ^
          tab[1280 + ((lo >> 16) & 0xffU)] ^ tab[1024 + (lo >> 24)] ^
          tab[768 + (hi & 0xffU)] ^ tab[512 + ((hi >> 8) & 0xffU)] ^
          tab[256 + ((hi >> 16) & 0xffU)] ^ tab[hi >> 24];
  }
  for (; pos < end; pos++) crc = (crc >> 8) ^ tab[(crc ^ buf[pos]) & 0xffU];
  return crc ^ 0xffffffffU;
}

static uint32_t gf2_mat_vec(const uint32_t *restrict mat, uint32_t vec) {
  uint32_t sum = 0;
  for (int i = 0; i < 32; i++) {
    if (vec & 1U) sum ^= mat[i];
    vec >>= 1;
  }
  return sum;
}

static void gf2_mat_sq(uint32_t *restrict dst, const uint32_t *restrict src) {
  for (int i = 0; i < 32; i++) dst[i] = gf2_mat_vec(src, src[i]);
}

static uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2) {
  uint32_t odd[32], even[32];
  odd[0] = POLY_C;
  uint32_t row = 1;
  for (int n = 1; n < 32; n++) { odd[n] = row; row <<= 1; }
  gf2_mat_sq(even, odd);
  gf2_mat_sq(odd, even);
  while (len2 > 0) {
    gf2_mat_sq(even, odd);
    if (len2 & 1U) crc1 = gf2_mat_vec(even, crc1);
    len2 >>= 1;
    if (len2 == 0) break;
    gf2_mat_sq(odd, even);
    if (len2 & 1U) crc1 = gf2_mat_vec(odd, crc1);
    len2 >>= 1;
  }
  return crc1 ^ crc2;
}

int main(void) {
  uint32_t tab[2048];
  init_crc32c_slice8(tab);
  uint8_t *buf = (uint8_t *)malloc(BUF_LEN);
  uint64_t rng = 0x191c0c32c0000001ULL;
  for (size_t i = 0; i < BUF_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    buf[i] = (uint8_t)(rng >> 56);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    buf[(r * 16381) & (BUF_LEN - 1)] ^= (uint8_t)(r + 1);
    uint32_t c0 = crc32c_slice8(buf, 0, CHUNK_SZ, tab, 0);
    uint32_t c1 = crc32c_slice8(buf, CHUNK_SZ, CHUNK_SZ, tab, 0);
    uint32_t c2 = crc32c_slice8(buf, CHUNK_SZ * 2, CHUNK_SZ, tab, 0);
    uint32_t c3 = crc32c_slice8(buf, CHUNK_SZ * 3, CHUNK_SZ, tab, 0);
    uint32_t comb = crc32c_combine(crc32c_combine(c0, c1, CHUNK_SZ),
                                   crc32c_combine(c2, c3, CHUNK_SZ), CHUNK_SZ * 2);
    uint32_t full = crc32c_slice8(buf, 0, BUF_LEN, tab, 0);
    uint64_t ok = (comb == full) ? 1ULL : 0ULL;
    acc = (acc ^ (uint64_t)comb ^ (ok << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0089_crc32c_castagnoli_slice8 checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(buf);
  return 0;
}
