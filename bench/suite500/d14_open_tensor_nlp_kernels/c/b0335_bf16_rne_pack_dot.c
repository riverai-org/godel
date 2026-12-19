#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ROWS = 1024, COLS = 512, BATCH = 12, ROUNDS = 2 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline float f32_of_bits(uint32_t b) {
  float f;
  memcpy(&f, &b, sizeof(f));
  return f;
}

static inline uint32_t f32_to_bits(float f) {
  uint32_t b;
  memcpy(&b, &f, sizeof(b));
  return b;
}

static inline uint64_t quantize_f32_e2(float v) {
  const uint32_t magic_bits = 0x4b400000U;
  const float magic = f32_of_bits(magic_bits);
  float sh = v * 100.0f + magic;
  return (uint64_t)(int64_t)(int32_t)(f32_to_bits(sh) - magic_bits);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint16_t f32_to_bf16(float x) {
  uint32_t b = f32_to_bits(x);
  if ((b & 0x7fffffffU) > 0x7f800000U) return (uint16_t)0x7fc0U;
  uint32_t lsb = (b >> 16) & 1U;
  return (uint16_t)((b + 0x7fffU + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t h) { return f32_of_bits(((uint32_t)h) << 16); }

static void init_bf16_src(float *restrict w_f32, float *restrict x_f32, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < ROWS * COLS; i++) {
    rng = splitmix64(rng);
    w_f32[i] = (float)((int32_t)(rng & 2047ULL) - 1024) * 0.001220703125f;
  }
  for (size_t i = 0; i < BATCH * COLS; i++) {
    rng = splitmix64(rng);
    x_f32[i] = (float)((int32_t)(rng & 1023ULL) - 512) * 0.00390625f;
  }
}

static void dot_bf16(const uint16_t *restrict w_bf16, const uint16_t *restrict x_bf16,
                     float *restrict out) {
  for (size_t b = 0; b < BATCH; b++) {
    const uint16_t *xr = x_bf16 + b * COLS;
    float *orow = out + b * ROWS;
    for (size_t r = 0; r < ROWS; r++) {
      const uint16_t *wr = w_bf16 + r * COLS;
      float acc = 0.0f;
      for (size_t c = 0; c < COLS; c += 4) {
        acc += bf16_to_f32(wr[c]) * bf16_to_f32(xr[c]) +
               bf16_to_f32(wr[c + 1]) * bf16_to_f32(xr[c + 1]) +
               bf16_to_f32(wr[c + 2]) * bf16_to_f32(xr[c + 2]) +
               bf16_to_f32(wr[c + 3]) * bf16_to_f32(xr[c + 3]);
      }
      orow[r] = acc;
    }
  }
}

int main(void) {
  float *w_f32 = (float *)calloc(ROWS * COLS, sizeof(float));
  float *x_f32 = (float *)calloc(BATCH * COLS, sizeof(float));
  uint16_t *w_bf16 = (uint16_t *)calloc(ROWS * COLS, sizeof(uint16_t));
  uint16_t *x_bf16 = (uint16_t *)calloc(BATCH * COLS, sizeof(uint16_t));
  float *out = (float *)calloc(BATCH * ROWS, sizeof(float));
  if (!w_f32 || !x_f32 || !w_bf16 || !x_bf16 || !out) return 1;

  init_bf16_src(w_f32, x_f32, 0x6790bf1600004321ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    for (size_t i = 0; i < ROWS * COLS; i++) w_bf16[i] = f32_to_bf16(w_f32[i]);
    for (size_t i = 0; i < BATCH * COLS; i++) x_bf16[i] = f32_to_bf16(x_f32[i]);
    dot_bf16(w_bf16, x_bf16, out);
    for (size_t i = 0; i < (ROWS * COLS) / 251; i++) checksum = fnv_u64(checksum, w_bf16[i * 251]);
    for (size_t i = 0; i < BATCH * COLS; i++) checksum = fnv_u64(checksum, x_bf16[i]);
    for (size_t i = 0; i < BATCH * ROWS; i++) checksum = fnv_u64(checksum, quantize_f32_e2(out[i]));
    float delta = (float)(r + 1) * 0.03125f;
    for (size_t b = 0; b < BATCH; b++) x_f32[b * COLS + r] += delta;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0335_bf16_rne_pack_dot checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(w_f32); free(x_f32); free(w_bf16); free(x_bf16); free(out);
  return 0;
}
