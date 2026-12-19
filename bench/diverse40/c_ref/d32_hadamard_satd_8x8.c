#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { BLOCKS = 200000 };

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

static inline int32_t abs_i32(int32_t x) { return x < 0 ? -x : x; }

static uint64_t hadamard_8x8_satd(const uint8_t *restrict src,
                                  const uint8_t *restrict pred, size_t off,
                                  int32_t *restrict tmp,
                                  int32_t *restrict out) {
  for (size_t r = 0; r < 8; r++) {
    size_t base = off + r * 8;
    int32_t d0 = (int32_t)src[base + 0] - (int32_t)pred[base + 0];
    int32_t d1 = (int32_t)src[base + 1] - (int32_t)pred[base + 1];
    int32_t d2 = (int32_t)src[base + 2] - (int32_t)pred[base + 2];
    int32_t d3 = (int32_t)src[base + 3] - (int32_t)pred[base + 3];
    int32_t d4 = (int32_t)src[base + 4] - (int32_t)pred[base + 4];
    int32_t d5 = (int32_t)src[base + 5] - (int32_t)pred[base + 5];
    int32_t d6 = (int32_t)src[base + 6] - (int32_t)pred[base + 6];
    int32_t d7 = (int32_t)src[base + 7] - (int32_t)pred[base + 7];
    int32_t a0 = d0 + d1, a1 = d0 - d1, a2 = d2 + d3, a3 = d2 - d3;
    int32_t a4 = d4 + d5, a5 = d4 - d5, a6 = d6 + d7, a7 = d6 - d7;
    int32_t b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    int32_t b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    size_t tb = r * 8;
    tmp[tb + 0] = b0 + b4; tmp[tb + 1] = b1 + b5;
    tmp[tb + 2] = b2 + b6; tmp[tb + 3] = b3 + b7;
    tmp[tb + 4] = b0 - b4; tmp[tb + 5] = b1 - b5;
    tmp[tb + 6] = b2 - b6; tmp[tb + 7] = b3 - b7;
  }
  for (size_t c = 0; c < 8; c++) {
    int32_t d0 = tmp[0 + c], d1 = tmp[8 + c], d2 = tmp[16 + c], d3 = tmp[24 + c];
    int32_t d4 = tmp[32 + c], d5 = tmp[40 + c], d6 = tmp[48 + c], d7 = tmp[56 + c];
    int32_t a0 = d0 + d1, a1 = d0 - d1, a2 = d2 + d3, a3 = d2 - d3;
    int32_t a4 = d4 + d5, a5 = d4 - d5, a6 = d6 + d7, a7 = d6 - d7;
    int32_t b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    int32_t b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    out[0 + c] = b0 + b4; out[8 + c] = b1 + b5;
    out[16 + c] = b2 + b6; out[24 + c] = b3 + b7;
    out[32 + c] = b0 - b4; out[40 + c] = b1 - b5;
    out[48 + c] = b2 - b6; out[56 + c] = b3 - b7;
  }
  int32_t satd = 0;
  for (size_t i = 0; i < 64; i++) satd += abs_i32(out[i]);
  return (uint64_t)(int64_t)((satd + 2) >> 2);
}

int main(void) {
  uint8_t *src = (uint8_t *)calloc(BLOCKS * 64, 1);
  uint8_t *pred = (uint8_t *)calloc(BLOCKS * 64, 1);
  uint64_t rng = 0x32badc0de1234567ULL;
  for (size_t i = 0; i < BLOCKS * 64; i++) {
    rng = splitmix64(rng);
    src[i] = (uint8_t)(rng & 255ULL);
    pred[i] = (uint8_t)((rng >> 8) & 255ULL);
  }
  int32_t tmp[64], out[64];
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t b = 0; b < BLOCKS; b++) {
    uint64_t s = hadamard_8x8_satd(src, pred, b * 64, tmp, out);
    h = (h ^ s) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d32_hadamard_satd_8x8 checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(src);
  free(pred);
  return 0;
}
