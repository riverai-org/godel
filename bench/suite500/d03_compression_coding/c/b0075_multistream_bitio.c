#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { SYMS_PER_LANE = 65536, LANE_CAP = 262144, ROUNDS = 6 };

typedef struct { uint64_t acc; uint32_t bits; size_t pos; } BitW;
typedef struct { uint64_t acc; uint32_t avail; size_t pos; } BitR;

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

static inline void lsb_write(BitW *restrict bw, uint32_t val, uint32_t w, uint8_t *restrict buf) {
  uint64_t mask = (1ULL << w) - 1ULL;
  bw->acc |= ((uint64_t)val & mask) << bw->bits;
  bw->bits += w;
  while (bw->bits >= 8 && bw->pos < LANE_CAP) {
    buf[bw->pos++] = (uint8_t)(bw->acc & 255ULL);
    bw->acc >>= 8;
    bw->bits -= 8;
  }
}

static inline size_t lsb_flush(BitW *restrict bw, uint8_t *restrict buf) {
  if (bw->bits > 0 && bw->pos < LANE_CAP) {
    buf[bw->pos++] = (uint8_t)(bw->acc & 255ULL);
    bw->bits = 0;
  }
  return bw->pos;
}

static inline uint32_t lsb_read(BitR *restrict br, uint32_t w, const uint8_t *restrict buf, size_t lim) {
  while (br->avail < w && br->pos < lim) {
    br->acc |= (uint64_t)buf[br->pos++] << br->avail;
    br->avail += 8;
  }
  uint32_t v = (uint32_t)(br->acc & ((1ULL << w) - 1ULL));
  br->acc >>= w;
  br->avail = (br->avail >= w) ? (br->avail - w) : 0;
  return v;
}

static inline void msb_write(BitW *restrict bw, uint32_t val, uint32_t w, uint8_t *restrict buf) {
  uint64_t mask = (1ULL << w) - 1ULL;
  bw->acc = (bw->acc << w) | ((uint64_t)val & mask);
  bw->bits += w;
  while (bw->bits >= 8 && bw->pos < LANE_CAP) {
    bw->bits -= 8;
    buf[bw->pos++] = (uint8_t)((bw->acc >> bw->bits) & 255ULL);
  }
}

static inline size_t msb_flush(BitW *restrict bw, uint8_t *restrict buf) {
  if (bw->bits > 0 && bw->bits < 8 && bw->pos < LANE_CAP) {
    buf[bw->pos++] = (uint8_t)((bw->acc << (8U - bw->bits)) & 255ULL);
    bw->bits = 0;
  }
  return bw->pos;
}

static inline uint32_t msb_read(BitR *restrict br, uint32_t w, const uint8_t *restrict buf, size_t lim) {
  while (br->avail <= 56 && br->pos < lim) {
    br->acc |= (uint64_t)buf[br->pos++] << (56U - br->avail);
    br->avail += 8;
  }
  uint32_t v = (uint32_t)(br->acc >> (64U - w));
  br->acc <<= w;
  br->avail = (br->avail >= w) ? (br->avail - w) : 0;
  return v;
}

static void fill_lanes(uint32_t *restrict vals, uint8_t *restrict widths, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < SYMS_PER_LANE * 4; i++) {
    rng = splitmix64(rng);
    uint32_t w = (uint32_t)(rng & 15ULL) + 1U + (uint32_t)((rng >> 4) & 7ULL);
    widths[i] = (uint8_t)w;
    vals[i] = (uint32_t)(rng >> 12) & ((1U << w) - 1U);
  }
}

int main(void) {
  uint32_t *vals = (uint32_t *)malloc(SYMS_PER_LANE * 4 * sizeof(uint32_t));
  uint32_t *out_vals = (uint32_t *)malloc(SYMS_PER_LANE * 4 * sizeof(uint32_t));
  uint8_t *widths = (uint8_t *)malloc(SYMS_PER_LANE * 4);
  uint8_t *b0 = (uint8_t *)malloc(LANE_CAP);
  uint8_t *b1 = (uint8_t *)malloc(LANE_CAP);
  uint8_t *b2 = (uint8_t *)malloc(LANE_CAP);
  uint8_t *b3 = (uint8_t *)malloc(LANE_CAP);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_lanes(vals, widths, 0x5050616172728383ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    BitW lw0 = {0, 0, 0}, lw1 = {0, 0, 0}, mw2 = {0, 0, 0}, mw3 = {0, 0, 0};
    for (size_t i = 0; i < SYMS_PER_LANE; i++) {
      size_t base = i * 4;
      lsb_write(&lw0, vals[base], widths[base], b0);
      lsb_write(&lw1, vals[base + 1], widths[base + 1], b1);
      msb_write(&mw2, vals[base + 2], widths[base + 2], b2);
      msb_write(&mw3, vals[base + 3], widths[base + 3], b3);
    }
    size_t l0 = lsb_flush(&lw0, b0), l1 = lsb_flush(&lw1, b1);
    size_t l2 = msb_flush(&mw2, b2), l3 = msb_flush(&mw3, b3);
    BitR lr0 = {0, 0, 0}, lr1 = {0, 0, 0}, mr2 = {0, 0, 0}, mr3 = {0, 0, 0};
    for (size_t i = 0; i < SYMS_PER_LANE; i++) {
      size_t base = i * 4;
      out_vals[base] = lsb_read(&lr0, widths[base], b0, l0);
      out_vals[base + 1] = lsb_read(&lr1, widths[base + 1], b1, l1);
      out_vals[base + 2] = msb_read(&mr2, widths[base + 2], b2, l2);
      out_vals[base + 3] = msb_read(&mr3, widths[base + 3], b3, l3);
    }
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < SYMS_PER_LANE * 4; i++) {
      if (out_vals[i] != vals[i]) mis++;
      bh = (bh ^ (uint64_t)out_vals[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)(l0 + l1 + l2 + l3) ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0075_multistream_bitio checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(vals); free(out_vals); free(widths); free(b0); free(b1); free(b2); free(b3);
  return 0;
}
