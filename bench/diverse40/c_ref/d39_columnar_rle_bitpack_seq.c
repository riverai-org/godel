#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 2000000, ROUNDS = 6 };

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

static size_t encode_rle_bp4(uint8_t *restrict enc, size_t target_n) {
  uint64_t rng = 0x39c01a0012345678ULL;
  size_t produced = 0, len = 0;
  while (produced < target_n) {
    rng = splitmix64(rng);
    size_t rem = target_n - produced;
    if ((rng & 1ULL) == 0ULL || rem < 8) {
      size_t raw_len = (size_t)((rng >> 1) % 48ULL) + 4;
      size_t run_len = raw_len < rem ? raw_len : rem;
      enc[len++] = (uint8_t)(run_len << 1);
      enc[len++] = (uint8_t)((rng >> 16) & 15ULL);
      produced += run_len;
    } else {
      size_t max_g = rem / 8;
      size_t raw_g = (size_t)((rng >> 1) % 12ULL) + 1;
      size_t groups = raw_g < max_g ? raw_g : max_g;
      enc[len++] = (uint8_t)((groups << 1) | 1U);
      for (size_t g = 0; g < groups; g++) {
        rng = splitmix64(rng);
        enc[len++] = (uint8_t)(rng & 255ULL);
        enc[len++] = (uint8_t)((rng >> 8) & 255ULL);
        enc[len++] = (uint8_t)((rng >> 16) & 255ULL);
        enc[len++] = (uint8_t)((rng >> 24) & 255ULL);
      }
      produced += groups * 8;
    }
  }
  return len;
}

static size_t decode_rle_bp4(const uint8_t *restrict enc, size_t elen,
                             uint32_t *restrict out, size_t n) {
  size_t pos = 0, w = 0;
  while (pos < elen && w < n) {
    size_t hdr = (size_t)enc[pos++];
    if ((hdr & 1U) == 0U) {
      size_t run_len = hdr >> 1;
      if (pos < elen) {
        uint32_t v = (uint32_t)enc[pos++];
        for (size_t k = 0; k < run_len && w < n; k++) out[w++] = v;
      }
    } else {
      size_t groups = hdr >> 1;
      for (size_t g = 0; g < groups && pos + 4 <= elen && w + 8 <= n; g++) {
        uint32_t b0 = enc[pos], b1 = enc[pos + 1], b2 = enc[pos + 2], b3 = enc[pos + 3];
        out[w + 0] = b0 & 15U; out[w + 1] = b0 >> 4;
        out[w + 2] = b1 & 15U; out[w + 3] = b1 >> 4;
        out[w + 4] = b2 & 15U; out[w + 5] = b2 >> 4;
        out[w + 6] = b3 & 15U; out[w + 7] = b3 >> 4;
        pos += 4;
        w += 8;
      }
    }
  }
  return w;
}

static uint64_t query_decoded_col(const uint32_t *restrict vals,
                                  const uint32_t *restrict weights, size_t n) {
  uint64_t dot = 0, hi_cnt = 0;
  for (size_t i = 0; i < n; i++) {
    dot += (uint64_t)vals[i] * (uint64_t)weights[i];
    if (vals[i] >= 10) hi_cnt++;
  }
  return dot ^ (hi_cnt << 36);
}

int main(void) {
  uint8_t *enc = (uint8_t *)calloc(N * 2, 1);
  size_t elen = encode_rle_bp4(enc, N);
  uint32_t *out = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint32_t *weights = (uint32_t *)calloc(N, sizeof(uint32_t));
  uint64_t rng = 0x39beef1122334455ULL;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    weights[i] = (uint32_t)(rng & 31ULL) + 1U;
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    weights[(r * 997) % N] = (uint32_t)(r & 15U) + 1U;
    size_t cnt = decode_rle_bp4(enc, elen, out, N);
    uint64_t q = query_decoded_col(out, weights, N);
    h = (h ^ q ^ (uint64_t)cnt) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d39_columnar_rle_bitpack_seq checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(enc); free(out); free(weights);
  return 0;
}
