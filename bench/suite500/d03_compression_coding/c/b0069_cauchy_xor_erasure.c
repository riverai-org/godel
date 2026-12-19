#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { K_DATA = 8, M_PAR = 4, W = 4, KW = 32, MW = 16, PKT_WORDS = 256, ROUNDS = 240 };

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

static inline uint32_t gf16_mul(uint32_t a, uint32_t b) {
  a &= 15U;
  b &= 15U;
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) {
    if (b & 1U) r ^= a;
    uint32_t hi = a & 8U;
    a = (a << 1) & 15U;
    if (hi) a ^= 3U;
    b >>= 1;
  }
  return r;
}

static inline uint32_t gf16_inv(uint32_t a) {
  uint32_t a2 = gf16_mul(a, a), a4 = gf16_mul(a2, a2), a8 = gf16_mul(a4, a4);
  return gf16_mul(gf16_mul(a2, a4), a8);
}

static void build_cauchy_bitmatrix(uint32_t *restrict rows) {
  memset(rows, 0, MW * sizeof(uint32_t));
  for (size_t i = 0; i < M_PAR; i++) {
    for (size_t j = 0; j < K_DATA; j++) {
      uint32_t e = gf16_inv((uint32_t)i ^ (uint32_t)(M_PAR + j));
      for (size_t col = 0; col < W; col++) {
        uint32_t prod = gf16_mul(e, 1U << col);
        for (size_t r = 0; r < W; r++) {
          if ((prod >> r) & 1U) rows[i * W + r] |= 1U << (j * W + col);
        }
      }
    }
  }
}

static void invert_gf2_32(uint32_t *restrict mat, uint32_t *restrict inv) {
  for (size_t r = 0; r < KW; r++) inv[r] = 1U << r;
  for (size_t col = 0; col < KW; col++) {
    uint32_t bit = 1U << col;
    size_t piv = col;
    while (piv < KW && (mat[piv] & bit) == 0U) piv++;
    if (piv == KW) continue;
    if (piv != col) {
      uint32_t t = mat[col]; mat[col] = mat[piv]; mat[piv] = t;
      t = inv[col]; inv[col] = inv[piv]; inv[piv] = t;
    }
    for (size_t r = 0; r < KW; r++) {
      if (r != col && (mat[r] & bit) != 0U) {
        mat[r] ^= mat[col];
        inv[r] ^= inv[col];
      }
    }
  }
}

static void xor_schedule_apply(const uint64_t *restrict src, const uint32_t *restrict bitrows,
                               size_t nrows, uint64_t *restrict dst) {
  for (size_t r = 0; r < nrows; r++) {
    uint64_t *d = dst + r * PKT_WORDS;
    uint32_t mask = bitrows[r];
    int first = 1;
    for (size_t c = 0; c < KW; c++) {
      if ((mask >> c) & 1U) {
        const uint64_t *s = src + c * PKT_WORDS;
        if (first) {
          memcpy(d, s, PKT_WORDS * sizeof(uint64_t));
          first = 0;
        } else {
          for (size_t w = 0; w < PKT_WORDS; w++) d[w] ^= s[w];
        }
      }
    }
    if (first) memset(d, 0, PKT_WORDS * sizeof(uint64_t));
  }
}

int main(void) {
  uint32_t parity_rows[MW], sub[KW], inv[KW];
  build_cauchy_bitmatrix(parity_rows);

  uint64_t *data = (uint64_t *)malloc(KW * PKT_WORDS * sizeof(uint64_t));
  uint64_t *parity = (uint64_t *)malloc(MW * PKT_WORDS * sizeof(uint64_t));
  uint64_t *avail = (uint64_t *)malloc(KW * PKT_WORDS * sizeof(uint64_t));
  uint64_t *rec = (uint64_t *)malloc(KW * PKT_WORDS * sizeof(uint64_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t rng = 0x29293a3a4b4b5c5cULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < KW * PKT_WORDS; i++) {
      rng = splitmix64(rng);
      data[i] = rng;
    }
    xor_schedule_apply(data, parity_rows, MW, parity);
    size_t d0 = r % K_DATA, d1 = (d0 + 1) % K_DATA, d2 = (d0 + 3) % K_DATA, d3 = (d0 + 5) % K_DATA;
    size_t row_i = 0;
    for (size_t b = 0; b < K_DATA; b++) {
      if (b != d0 && b != d1 && b != d2 && b != d3) {
        for (size_t s = 0; s < W; s++) {
          size_t sp = b * W + s;
          sub[row_i] = 1U << sp;
          memcpy(avail + row_i * PKT_WORDS, data + sp * PKT_WORDS, PKT_WORDS * sizeof(uint64_t));
          row_i++;
        }
      }
    }
    for (size_t p = 0; p < MW && row_i < KW; p++) {
      sub[row_i] = parity_rows[p];
      memcpy(avail + row_i * PKT_WORDS, parity + p * PKT_WORDS, PKT_WORDS * sizeof(uint64_t));
      row_i++;
    }
    invert_gf2_32(sub, inv);
    xor_schedule_apply(avail, inv, KW, rec);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < KW * PKT_WORDS; i++) {
      if (rec[i] != data[i]) mis++;
      bh = (bh ^ rec[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0069_cauchy_xor_erasure checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(data);
  free(parity);
  free(avail);
  free(rec);
  return 0;
}
