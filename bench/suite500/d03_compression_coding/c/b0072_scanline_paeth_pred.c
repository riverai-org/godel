#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WIDTH = 512, HEIGHT = 256, BPP = 3, STRIDE = 1536, IMG_BYTES = 393216, ROUNDS = 3 };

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

static inline int32_t abs_i32(int32_t x) { return (x >= 0) ? x : -x; }

static inline uint8_t paeth_predictor(uint8_t a, uint8_t b, uint8_t c) {
  int32_t p = (int32_t)a + (int32_t)b - (int32_t)c;
  int32_t pa = abs_i32(p - (int32_t)a);
  int32_t pb = abs_i32(p - (int32_t)b);
  int32_t pc = abs_i32(p - (int32_t)c);
  return (pa <= pb && pa <= pc) ? a : ((pb <= pc) ? b : c);
}

static inline uint32_t signed_sad(uint8_t v) { return (v < 128) ? v : (256U - v); }

static void fill_gradient_image(uint8_t *restrict img, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t y = 0; y < HEIGHT; y++) {
    size_t row_base = y * STRIDE;
    for (size_t x = 0; x < WIDTH; x++) {
      rng = splitmix64(rng);
      size_t p = row_base + x * BPP;
      img[p] = (uint8_t)(((x >> 1) + (y >> 1)) + (rng & 7ULL));
      img[p + 1] = (uint8_t)(((x * 3) >> 2) + ((rng >> 8) & 7ULL));
      img[p + 2] = (uint8_t)(((y * 5) >> 2) + ((rng >> 16) & 7ULL));
    }
  }
}

static uint32_t filter_row_with(const uint8_t *restrict cur, const uint8_t *restrict prev,
                                int has_prev, uint8_t ftype, uint8_t *restrict out) {
  uint32_t sad = 0;
  for (size_t i = 0; i < STRIDE; i++) {
    uint8_t a = (i >= BPP) ? cur[i - BPP] : 0;
    uint8_t b = has_prev ? prev[i] : 0;
    uint8_t c = (has_prev && i >= BPP) ? prev[i - BPP] : 0;
    uint8_t pred;
    if (ftype == 0) pred = 0;
    else if (ftype == 1) pred = a;
    else if (ftype == 2) pred = b;
    else if (ftype == 3) pred = (uint8_t)(((uint32_t)a + (uint32_t)b) >> 1);
    else pred = paeth_predictor(a, b, c);
    uint8_t res = (uint8_t)(cur[i] - pred);
    out[i] = res;
    sad += signed_sad(res);
  }
  return sad;
}

static void encode_scanlines(const uint8_t *restrict img, uint8_t *restrict encoded,
                             uint8_t *restrict ftypes, uint8_t *restrict trial) {
  uint8_t zeros[STRIDE] = {0};
  for (size_t y = 0; y < HEIGHT; y++) {
    size_t base = y * STRIDE;
    const uint8_t *cur = img + base;
    const uint8_t *prev = (y > 0) ? (img + (y - 1) * STRIDE) : zeros;
    uint8_t best_f = 0;
    uint32_t best_sad = 0xffffffffU;
    for (uint8_t f = 0; f < 5; f++) {
      uint32_t s = filter_row_with(cur, prev, y > 0, f, trial);
      if (s < best_sad) {
        best_sad = s;
        best_f = f;
        memcpy(encoded + base, trial, STRIDE);
      }
    }
    ftypes[y] = best_f;
  }
}

static void decode_scanlines(const uint8_t *restrict encoded, const uint8_t *restrict ftypes,
                             uint8_t *restrict dst) {
  for (size_t y = 0; y < HEIGHT; y++) {
    size_t base = y * STRIDE;
    uint8_t ftype = ftypes[y];
    int has_prev = (y > 0);
    size_t pbase = has_prev ? ((y - 1) * STRIDE) : 0;
    for (size_t i = 0; i < STRIDE; i++) {
      uint8_t a = (i >= BPP) ? dst[base + i - BPP] : 0;
      uint8_t b = has_prev ? dst[pbase + i] : 0;
      uint8_t c = (has_prev && i >= BPP) ? dst[pbase + i - BPP] : 0;
      uint8_t pred;
      if (ftype == 0) pred = 0;
      else if (ftype == 1) pred = a;
      else if (ftype == 2) pred = b;
      else if (ftype == 3) pred = (uint8_t)(((uint32_t)a + (uint32_t)b) >> 1);
      else pred = paeth_predictor(a, b, c);
      dst[base + i] = (uint8_t)(encoded[base + i] + pred);
    }
  }
}

int main(void) {
  uint8_t *img = (uint8_t *)malloc(IMG_BYTES);
  uint8_t *encoded = (uint8_t *)malloc(IMG_BYTES);
  uint8_t *dst = (uint8_t *)malloc(IMG_BYTES);
  uint8_t ftypes[HEIGHT], trial[STRIDE];

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_gradient_image(img, 0x4141525263637474ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    encode_scanlines(img, encoded, ftypes, trial);
    decode_scanlines(encoded, ftypes, dst);
    uint64_t mis = 0, fh = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t y = 0; y < HEIGHT; y++) fh = (fh ^ (uint64_t)ftypes[y]) * 0x100000001b3ULL;
    for (size_t i = 0; i < IMG_BYTES; i++) {
      if (dst[i] != img[i]) mis++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ fh ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0072_scanline_paeth_pred checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(img);
  free(encoded);
  free(dst);
  return 0;
}
