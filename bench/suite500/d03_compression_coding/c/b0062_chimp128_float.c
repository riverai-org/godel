#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 65536, ROUNDS = 6, BIT_CAP = 786432, RING_N = 128, IDX_SIZE = 16384, IDX_MASK = 16383 };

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

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline void lead_round(uint32_t lz, uint32_t *lead, uint32_t *code) {
  if (lz < 8) { *lead = 0; *code = 0; }
  else if (lz < 12) { *lead = 8; *code = 1; }
  else if (lz < 16) { *lead = 12; *code = 2; }
  else if (lz < 18) { *lead = 16; *code = 3; }
  else if (lz < 20) { *lead = 18; *code = 4; }
  else if (lz < 22) { *lead = 20; *code = 5; }
  else if (lz < 24) { *lead = 22; *code = 6; }
  else { *lead = 24; *code = 7; }
}

static const uint32_t LEAD_TBL[8] = {0, 8, 12, 16, 18, 20, 22, 24};

static void fill_sensor_floats(uint64_t *restrict vals, uint64_t seed0) {
  uint64_t rng = seed0;
  uint64_t palette[32];
  for (size_t k = 0; k < 32; k++) palette[k] = f64_to_bits(20.0 + (double)k * 0.25);
  double cur = 23.75;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    uint64_t m = rng & 15ULL;
    if (m < 6) {
      vals[i] = palette[(rng >> 4) & 31ULL];
    } else if (m < 13) {
      cur += (double)((int32_t)((rng >> 4) & 15ULL) - 8) * 0.125;
      vals[i] = f64_to_bits(cur);
    } else {
      cur += (double)((int32_t)((rng >> 4) & 255ULL) - 128) * 0.03125;
      vals[i] = f64_to_bits(cur);
    }
  }
}

typedef struct { uint64_t acc; uint32_t bits; size_t pos; } Bw;
typedef struct { uint64_t acc; uint32_t avail; size_t pos; } Br;

static void bw_put(Bw *restrict bw, uint64_t val, uint32_t nbits, uint8_t *restrict buf) {
  if (nbits == 0) return;
  if (nbits > 32) {
    bw_put(bw, val >> 32, nbits - 32, buf);
    bw_put(bw, val & 0xffffffffULL, 32, buf);
    return;
  }
  uint64_t mask = (nbits == 32) ? 0xffffffffULL : ((1ULL << nbits) - 1ULL);
  bw->acc = (bw->acc << nbits) | (val & mask);
  bw->bits += nbits;
  while (bw->bits >= 8 && bw->pos < BIT_CAP) {
    bw->bits -= 8;
    buf[bw->pos++] = (uint8_t)((bw->acc >> bw->bits) & 255ULL);
  }
}

static size_t bw_flush(Bw *restrict bw, uint8_t *restrict buf) {
  if (bw->bits > 0 && bw->bits < 8 && bw->pos < BIT_CAP) {
    buf[bw->pos++] = (uint8_t)((bw->acc << (8U - bw->bits)) & 255ULL);
    bw->bits = 0;
  }
  return bw->pos;
}

static inline void br_refill(Br *restrict br, const uint8_t *restrict buf, size_t lim) {
  while (br->avail <= 56 && br->pos < lim) {
    br->acc |= (uint64_t)buf[br->pos++] << (56U - br->avail);
    br->avail += 8;
  }
}

static uint64_t br_get(Br *restrict br, uint32_t nbits, const uint8_t *restrict buf, size_t lim) {
  if (nbits == 0) return 0;
  if (nbits > 32) {
    uint64_t hi = br_get(br, nbits - 32, buf, lim);
    uint64_t lo = br_get(br, 32, buf, lim);
    return (hi << 32) | lo;
  }
  if (br->avail < nbits) br_refill(br, buf, lim);
  uint64_t v = br->acc >> (64U - nbits);
  br->acc <<= nbits;
  br->avail = (br->avail >= nbits) ? (br->avail - nbits) : 0;
  return v;
}

static size_t chimp128_encode(const uint64_t *restrict vals, uint64_t *restrict ring,
                              uint32_t *restrict idx_tbl, uint8_t *restrict out) {
  memset(idx_tbl, 0xff, IDX_SIZE * sizeof(uint32_t));
  Bw bw = {0, 0, 0};
  bw_put(&bw, vals[0], 64, out);
  ring[0] = vals[0];
  idx_tbl[vals[0] & IDX_MASK] = 0;
  uint32_t prev_lead = 64;

  for (size_t i = 1; i < N; i++) {
    uint64_t v = vals[i];
    size_t key = (size_t)(v & IDX_MASK);
    uint32_t cand = idx_tbl[key];
    size_t best_idx = (i - 1) & 127;
    uint32_t best_tz = 0;
    if (cand != 0xffffffffU && i - (size_t)cand <= RING_N) {
      size_t ridx = (size_t)cand & 127;
      uint64_t cx = v ^ ring[ridx];
      uint32_t tz = (cx == 0ULL) ? 64U : (uint32_t)__builtin_ctzll(cx);
      if (cx == 0ULL || tz > 13) {
        best_idx = ridx;
        best_tz = tz;
      }
    }
    uint64_t x = v ^ ring[best_idx];
    if (x == 0ULL) {
      bw_put(&bw, 0, 2, out);
      bw_put(&bw, best_idx, 7, out);
      prev_lead = 64;
    } else if (best_tz > 13) {
      uint32_t lead, lcode;
      lead_round((uint32_t)__builtin_clzll(x), &lead, &lcode);
      uint32_t sig = 64U - lead - best_tz;
      bw_put(&bw, 1, 2, out);
      bw_put(&bw, best_idx, 7, out);
      bw_put(&bw, lcode, 3, out);
      bw_put(&bw, sig - 1, 6, out);
      bw_put(&bw, x >> best_tz, sig, out);
      prev_lead = 64;
    } else {
      uint64_t xprev = v ^ ring[(i - 1) & 127];
      uint32_t lead, lcode;
      lead_round((xprev == 0ULL) ? 64U : (uint32_t)__builtin_clzll(xprev), &lead, &lcode);
      if (lead == prev_lead) {
        bw_put(&bw, 2, 2, out);
        bw_put(&bw, xprev, 64U - lead, out);
      } else {
        bw_put(&bw, 3, 2, out);
        bw_put(&bw, lcode, 3, out);
        bw_put(&bw, xprev, 64U - lead, out);
        prev_lead = lead;
      }
    }
    ring[i & 127] = v;
    idx_tbl[key] = (uint32_t)i;
  }
  return bw_flush(&bw, out);
}

static void chimp128_decode(const uint8_t *restrict comp, size_t clen,
                            uint64_t *restrict ring, uint64_t *restrict dst) {
  Br br = {0, 0, 0};
  uint64_t v0 = br_get(&br, 64, comp, clen);
  dst[0] = v0;
  ring[0] = v0;
  uint32_t prev_lead = 0;

  for (size_t i = 1; i < N; i++) {
    uint64_t flag = br_get(&br, 2, comp, clen);
    uint64_t v;
    if (flag == 0ULL) {
      size_t ridx = (size_t)br_get(&br, 7, comp, clen) & 127;
      v = ring[ridx];
    } else if (flag == 1ULL) {
      size_t ridx = (size_t)br_get(&br, 7, comp, clen) & 127;
      uint32_t lead = LEAD_TBL[br_get(&br, 3, comp, clen) & 7ULL];
      uint32_t sig = (uint32_t)br_get(&br, 6, comp, clen) + 1U;
      uint32_t tz = 64U - lead - sig;
      v = ring[ridx] ^ (br_get(&br, sig, comp, clen) << tz);
    } else if (flag == 2ULL) {
      v = ring[(i - 1) & 127] ^ br_get(&br, 64U - prev_lead, comp, clen);
    } else {
      prev_lead = LEAD_TBL[br_get(&br, 3, comp, clen) & 7ULL];
      v = ring[(i - 1) & 127] ^ br_get(&br, 64U - prev_lead, comp, clen);
    }
    dst[i] = v;
    ring[i & 127] = v;
  }
}

int main(void) {
  uint64_t *src = (uint64_t *)malloc(N * sizeof(uint64_t));
  uint64_t *dst = (uint64_t *)malloc(N * sizeof(uint64_t));
  uint64_t ring[RING_N];
  uint32_t *idx_tbl = (uint32_t *)malloc(IDX_SIZE * sizeof(uint32_t));
  uint8_t *comp = (uint8_t *)malloc(BIT_CAP);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_sensor_floats(src, 0x19192a2a3b3b4c4cULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = chimp128_encode(src, ring, idx_tbl, comp);
    chimp128_decode(comp, clen, ring, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < N; i++) {
      if (dst[i] != src[i]) mis++;
      bh = (bh ^ dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0062_chimp128_float checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(src);
  free(dst);
  free(idx_tbl);
  free(comp);
  return 0;
}
