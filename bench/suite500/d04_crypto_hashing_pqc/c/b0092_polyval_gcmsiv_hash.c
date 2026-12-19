#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { WORDS = 8192, ROUNDS = 80 };
static const uint64_t POLYVAL_RED = 0xc200000000000000ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void polyval_mul_x_inv(uint64_t lo, uint64_t hi,
                                     uint64_t *restrict nlo,
                                     uint64_t *restrict nhi) {
  uint64_t mask = 0ULL - (lo & 1ULL);
  *nlo = (lo >> 1) | (hi << 63);
  *nhi = (hi >> 1) ^ ((POLYVAL_RED | 0x2000000000000000ULL) & mask);
}

static inline void polyval_mul_x(uint64_t lo, uint64_t hi,
                                 uint64_t *restrict nlo,
                                 uint64_t *restrict nhi) {
  uint64_t mask = 0ULL - (hi >> 63);
  *nhi = ((hi << 1) | (lo >> 63)) ^ (POLYVAL_RED & mask);
  *nlo = (lo << 1) ^ (1ULL & mask);
}

static void init_polyval_red4(uint64_t *restrict r_lo, uint64_t *restrict r_hi) {
  for (size_t i = 0; i < 16; i++) {
    uint64_t lo = (uint64_t)i, hi = 0;
    for (int k = 0; k < 4; k++) polyval_mul_x_inv(lo, hi, &lo, &hi);
    r_lo[i] = lo; r_hi[i] = hi;
  }
}

static void build_polyval_m4(uint64_t h_lo, uint64_t h_hi,
                             uint64_t *restrict m_lo, uint64_t *restrict m_hi) {
  m_lo[0] = 0; m_hi[0] = 0;
  polyval_mul_x_inv(h_lo, h_hi, &m_lo[8], &m_hi[8]);
  polyval_mul_x_inv(m_lo[8], m_hi[8], &m_lo[4], &m_hi[4]);
  polyval_mul_x_inv(m_lo[4], m_hi[4], &m_lo[2], &m_hi[2]);
  polyval_mul_x_inv(m_lo[2], m_hi[2], &m_lo[1], &m_hi[1]);
  for (size_t base = 2; base < 16; base *= 2) {
    for (size_t j = 1; j < base; j++) {
      m_lo[base + j] = m_lo[base] ^ m_lo[j];
      m_hi[base + j] = m_hi[base] ^ m_hi[j];
    }
  }
}

static inline void polyval_dot(uint64_t x_lo, uint64_t x_hi,
                               const uint64_t *restrict m_lo,
                               const uint64_t *restrict m_hi,
                               const uint64_t *restrict r_lo,
                               const uint64_t *restrict r_hi,
                               uint64_t *restrict out_lo,
                               uint64_t *restrict out_hi) {
  uint64_t z_lo = 0, z_hi = 0;
  for (unsigned step = 0; step < 16; step++) {
    size_t nib = (size_t)((x_lo >> (step * 4)) & 15ULL);
    size_t rem = (size_t)(z_lo & 15ULL);
    z_lo = ((z_lo >> 4) | (z_hi << 60)) ^ r_lo[rem] ^ m_lo[nib];
    z_hi = (z_hi >> 4) ^ r_hi[rem] ^ m_hi[nib];
  }
  for (unsigned step = 0; step < 16; step++) {
    size_t nib = (size_t)((x_hi >> (step * 4)) & 15ULL);
    size_t rem = (size_t)(z_lo & 15ULL);
    z_lo = ((z_lo >> 4) | (z_hi << 60)) ^ r_lo[rem] ^ m_lo[nib];
    z_hi = (z_hi >> 4) ^ r_hi[rem] ^ m_hi[nib];
  }
  *out_lo = z_lo; *out_hi = z_hi;
}

int main(void) {
  uint64_t r_lo[16], r_hi[16], m_lo[16], m_hi[16];
  init_polyval_red4(r_lo, r_hi);
  uint64_t *data = (uint64_t *)malloc(WORDS * sizeof(uint64_t));
  uint64_t rng = 0x1950017a15100001ULL;
  for (size_t i = 0; i < WORDS; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    data[i] = rng;
  }
  uint64_t h_lo = 0x2562934758924276ULL, h_hi = 0x1d31f826ba4b757aULL;
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    build_polyval_m4(h_lo, h_hi, m_lo, m_hi);
    data[(r * 131) & (WORDS - 1)] ^= (uint64_t)(r + 1);
    uint64_t s_lo = 0, s_hi = 0;
    for (size_t pos = 0; pos < WORDS; pos += 2) {
      polyval_dot(s_lo ^ data[pos], s_hi ^ data[pos + 1], m_lo, m_hi, r_lo, r_hi, &s_lo, &s_hi);
    }
    uint64_t fl = 0, fh = 0, xl = 0, xh = 0;
    polyval_dot(s_lo, s_hi ^ ((uint64_t)WORDS * 64ULL), m_lo, m_hi, r_lo, r_hi, &fl, &fh);
    polyval_mul_x(fl, fh, &xl, &xh);
    h_lo ^= xl; h_hi += xh;
    acc = (acc ^ fl ^ fh ^ xl) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0092_polyval_gcmsiv_hash checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(data);
  return 0;
}
