#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MSG_LEN = 65536, ROUNDS = 80 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t load_be64(const uint8_t *restrict buf, size_t off) {
  return ((uint64_t)buf[off] << 56) | ((uint64_t)buf[off + 1] << 48) |
         ((uint64_t)buf[off + 2] << 40) | ((uint64_t)buf[off + 3] << 32) |
         ((uint64_t)buf[off + 4] << 24) | ((uint64_t)buf[off + 5] << 16) |
         ((uint64_t)buf[off + 6] << 8) | (uint64_t)buf[off + 7];
}

static void init_red4_table(uint64_t *restrict red) {
  for (size_t i = 0; i < 16; i++) {
    uint64_t r = 0;
    for (unsigned bit = 0; bit < 4; bit++) {
      if ((i >> bit) & 1U) r ^= (0xe100000000000000ULL >> (3U - bit));
    }
    red[i] = r;
  }
}

static void shoup_build_m4(uint64_t h_hi, uint64_t h_lo,
                           uint64_t *restrict m_hi, uint64_t *restrict m_lo) {
  m_hi[0] = 0; m_lo[0] = 0;
  m_hi[8] = h_hi; m_lo[8] = h_lo;
  for (size_t idx = 4; idx >= 1; idx >>= 1) {
    uint64_t p_hi = m_hi[idx * 2], p_lo = m_lo[idx * 2];
    uint64_t carry = p_lo & 1ULL;
    m_lo[idx] = (p_lo >> 1) | (p_hi << 63);
    m_hi[idx] = (p_hi >> 1) ^ (carry ? 0xe100000000000000ULL : 0ULL);
  }
  for (size_t base = 2; base < 16; base *= 2) {
    for (size_t j = 1; j < base; j++) {
      m_hi[base + j] = m_hi[base] ^ m_hi[j];
      m_lo[base + j] = m_lo[base] ^ m_lo[j];
    }
  }
}

static inline void ghash_mul(uint64_t x_hi, uint64_t x_lo,
                             const uint64_t *restrict m_hi,
                             const uint64_t *restrict m_lo,
                             const uint64_t *restrict red,
                             uint64_t *restrict out_hi,
                             uint64_t *restrict out_lo) {
  uint64_t z_hi = 0, z_lo = 0;
  for (unsigned step = 0; step < 16; step++) {
    size_t nib = (size_t)((x_lo >> (step * 4)) & 15ULL);
    size_t rem = (size_t)(z_lo & 15ULL);
    z_lo = (z_lo >> 4) | (z_hi << 60);
    z_hi = (z_hi >> 4) ^ red[rem];
    z_hi ^= m_hi[nib];
    z_lo ^= m_lo[nib];
  }
  for (unsigned step = 0; step < 16; step++) {
    size_t nib = (size_t)((x_hi >> (step * 4)) & 15ULL);
    size_t rem = (size_t)(z_lo & 15ULL);
    z_lo = (z_lo >> 4) | (z_hi << 60);
    z_hi = (z_hi >> 4) ^ red[rem];
    z_hi ^= m_hi[nib];
    z_lo ^= m_lo[nib];
  }
  *out_hi = z_hi;
  *out_lo = z_lo;
}

static void ghash_stream(const uint8_t *restrict data, size_t len,
                         const uint64_t *restrict m_hi,
                         const uint64_t *restrict m_lo,
                         const uint64_t *restrict red,
                         uint64_t *restrict out_hi,
                         uint64_t *restrict out_lo) {
  uint64_t y_hi = 0, y_lo = 0;
  for (size_t off = 0; off < len; off += 16) {
    uint64_t b_hi = load_be64(data, off);
    uint64_t b_lo = load_be64(data, off + 8);
    ghash_mul(y_hi ^ b_hi, y_lo ^ b_lo, m_hi, m_lo, red, &y_hi, &y_lo);
  }
  ghash_mul(y_hi, y_lo ^ ((uint64_t)len * 8ULL), m_hi, m_lo, red, out_hi, out_lo);
}

int main(void) {
  uint64_t red[16];
  init_red4_table(red);
  uint8_t *data = (uint8_t *)malloc(MSG_LEN);
  uint64_t rng = 0x1619a54000000001ULL;
  for (size_t i = 0; i < MSG_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    data[i] = (uint8_t)(rng >> 56);
  }
  uint64_t m_hi[16], m_lo[16];
  uint64_t h_hi = 0x66e94bd4ef8a2c3bULL;
  uint64_t h_lo = 0x884cfa59ca342b2eULL;
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    shoup_build_m4(h_hi, h_lo, m_hi, m_lo);
    data[(r * 251) & (MSG_LEN - 1)] ^= (uint8_t)(r + 1);
    uint64_t t_hi = 0, t_lo = 0;
    ghash_stream(data, MSG_LEN, m_hi, m_lo, red, &t_hi, &t_lo);
    h_hi ^= t_hi;
    h_lo += t_lo;
    acc = (acc ^ t_hi ^ t_lo) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0079_ghash_gf128_auth checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(data);
  return 0;
}
