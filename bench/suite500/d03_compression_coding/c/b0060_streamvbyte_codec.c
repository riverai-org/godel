#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 262144, ROUNDS = 8, CTRL_LEN = 65536 };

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

static inline uint32_t svb_code(uint32_t v) {
  if (v < 256U) return 0U;
  if (v < 65536U) return 1U;
  if (v < 16777216U) return 2U;
  return 3U;
}

static void fill_postings(uint32_t *restrict dst, uint64_t seed0) {
  uint64_t rng = seed0;
  uint32_t cur = 100;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    uint64_t m = rng & 15ULL;
    uint32_t delta;
    if (m < 9) delta = (uint32_t)((rng >> 4) & 63ULL) + 1U;
    else if (m < 13) delta = (uint32_t)((rng >> 4) & 4095ULL) + 1U;
    else if (m < 15) delta = (uint32_t)((rng >> 4) & 131071ULL) + 1U;
    else delta = (uint32_t)((rng >> 4) & 0x7fffffULL) + 1U;
    cur += delta;
    dst[i] = cur;
  }
}

static inline size_t write_var(uint32_t v, uint32_t code, uint8_t *restrict data, size_t dp) {
  data[dp] = (uint8_t)(v & 255U);
  if (code >= 1) data[dp + 1] = (uint8_t)((v >> 8) & 255U);
  if (code >= 2) data[dp + 2] = (uint8_t)((v >> 16) & 255U);
  if (code >= 3) data[dp + 3] = (uint8_t)((v >> 24) & 255U);
  return dp + (size_t)code + 1;
}

static size_t svb_encode_delta(const uint32_t *restrict src, uint8_t *restrict ctrl,
                               uint8_t *restrict data) {
  uint32_t prev = 0;
  size_t dp = 0;
  for (size_t g = 0; g < CTRL_LEN; g++) {
    size_t base = g * 4;
    uint32_t d0 = src[base] - prev;
    uint32_t d1 = src[base + 1] - src[base];
    uint32_t d2 = src[base + 2] - src[base + 1];
    uint32_t d3 = src[base + 3] - src[base + 2];
    prev = src[base + 3];
    uint32_t c0 = svb_code(d0), c1 = svb_code(d1), c2 = svb_code(d2), c3 = svb_code(d3);
    ctrl[g] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    dp = write_var(d0, c0, data, dp);
    dp = write_var(d1, c1, data, dp);
    dp = write_var(d2, c2, data, dp);
    dp = write_var(d3, c3, data, dp);
  }
  return dp;
}

static inline uint32_t read_var(const uint8_t *restrict data, size_t *restrict dp, uint32_t code) {
  size_t p = *dp;
  uint32_t v = (uint32_t)data[p];
  if (code >= 1) v |= (uint32_t)data[p + 1] << 8;
  if (code >= 2) v |= (uint32_t)data[p + 2] << 16;
  if (code >= 3) v |= (uint32_t)data[p + 3] << 24;
  *dp = p + (size_t)code + 1;
  return v;
}

static void svb_decode_delta(const uint8_t *restrict ctrl, const uint8_t *restrict data,
                             uint32_t *restrict dst) {
  uint32_t prev = 0;
  size_t dp = 0;
  for (size_t g = 0; g < CTRL_LEN; g++) {
    size_t base = g * 4;
    uint32_t tag = ctrl[g];
    prev += read_var(data, &dp, tag & 3U);
    dst[base] = prev;
    prev += read_var(data, &dp, (tag >> 2) & 3U);
    dst[base + 1] = prev;
    prev += read_var(data, &dp, (tag >> 4) & 3U);
    dst[base + 2] = prev;
    prev += read_var(data, &dp, (tag >> 6) & 3U);
    dst[base + 3] = prev;
  }
}

int main(void) {
  uint32_t *src = (uint32_t *)malloc(N * sizeof(uint32_t));
  uint32_t *dst = (uint32_t *)malloc(N * sizeof(uint32_t));
  uint8_t *ctrl = (uint8_t *)malloc(CTRL_LEN);
  uint8_t *data = (uint8_t *)calloc(N * 4 + 16, 1);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_postings(src, 0x1313242435354646ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t dlen = svb_encode_delta(src, ctrl, data);
    svb_decode_delta(ctrl, data, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < N; i++) {
      if (dst[i] != src[i]) mis++;
      bh = (bh ^ (uint64_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)dlen ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0060_streamvbyte_codec checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(dst);
  free(ctrl);
  free(data);
  return 0;
}
