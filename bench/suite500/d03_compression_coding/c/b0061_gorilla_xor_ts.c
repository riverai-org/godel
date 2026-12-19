#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 65536, ROUNDS = 10, BIT_CAP = 1048576 };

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

static void fill_timeseries(uint64_t *restrict ts, uint64_t *restrict vals, uint64_t seed0) {
  uint64_t rng = seed0;
  uint64_t cur_t = 1700000000ULL;
  double cur_v = 42.5;
  for (size_t i = 0; i < N; i++) {
    rng = splitmix64(rng);
    uint64_t jt = rng & 15ULL;
    uint64_t dt = (jt < 11) ? 60ULL : ((jt < 14) ? (58ULL + ((rng >> 4) & 7ULL))
                                                 : (40ULL + ((rng >> 4) & 63ULL)));
    cur_t += dt;
    ts[i] = cur_t;
    uint64_t vm = (rng >> 16) & 15ULL;
    if (vm >= 5 && vm < 13) {
      cur_v += (double)((int32_t)((rng >> 20) & 31ULL) - 16) * 0.0625;
    } else if (vm >= 13) {
      cur_v += (double)((int32_t)((rng >> 20) & 255ULL) - 128) * 0.125;
    }
    vals[i] = f64_to_bits(cur_v);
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

static size_t gorilla_encode(const uint64_t *restrict ts, const uint64_t *restrict vals,
                             uint8_t *restrict out) {
  Bw bw = {0, 0, 0};
  bw_put(&bw, ts[0], 64, out);
  bw_put(&bw, vals[0], 64, out);
  uint64_t prev_t = ts[0], prev_v = vals[0];
  int64_t prev_dt = 60;
  uint32_t prev_lead = 64, prev_trail = 0;

  for (size_t i = 1; i < N; i++) {
    int64_t dt = (int64_t)(ts[i] - prev_t);
    int64_t dod = dt - prev_dt;
    prev_t = ts[i];
    prev_dt = dt;
    if (dod == 0) {
      bw_put(&bw, 0, 1, out);
    } else if (dod >= -63 && dod <= 64) {
      bw_put(&bw, 2, 2, out);
      bw_put(&bw, (uint64_t)(dod + 63) & 127ULL, 7, out);
    } else if (dod >= -255 && dod <= 256) {
      bw_put(&bw, 6, 3, out);
      bw_put(&bw, (uint64_t)(dod + 255) & 511ULL, 9, out);
    } else {
      bw_put(&bw, 7, 3, out);
      bw_put(&bw, (uint64_t)dod & 0xffffffffULL, 32, out);
    }

    uint64_t x = vals[i] ^ prev_v;
    prev_v = vals[i];
    if (x == 0ULL) {
      bw_put(&bw, 0, 1, out);
    } else {
      bw_put(&bw, 1, 1, out);
      uint32_t lead = (uint32_t)__builtin_clzll(x);
      if (lead > 31) lead = 31;
      uint32_t trail = (uint32_t)__builtin_ctzll(x);
      if (prev_lead < 64 && lead >= prev_lead && trail >= prev_trail) {
        bw_put(&bw, 0, 1, out);
        uint32_t sig = 64U - prev_lead - prev_trail;
        bw_put(&bw, x >> prev_trail, sig, out);
      } else {
        bw_put(&bw, 1, 1, out);
        uint32_t sig = 64U - lead - trail;
        bw_put(&bw, lead, 5, out);
        bw_put(&bw, sig - 1, 6, out);
        bw_put(&bw, x >> trail, sig, out);
        prev_lead = lead;
        prev_trail = trail;
      }
    }
  }
  return bw_flush(&bw, out);
}

static void gorilla_decode(const uint8_t *restrict comp, size_t clen,
                           uint64_t *restrict ts, uint64_t *restrict vals) {
  Br br = {0, 0, 0};
  uint64_t prev_t = br_get(&br, 64, comp, clen);
  uint64_t prev_v = br_get(&br, 64, comp, clen);
  ts[0] = prev_t;
  vals[0] = prev_v;
  int64_t prev_dt = 60;
  uint32_t prev_lead = 0, prev_trail = 0;

  for (size_t i = 1; i < N; i++) {
    int64_t dod = 0;
    if (br_get(&br, 1, comp, clen) != 0ULL) {
      if (br_get(&br, 1, comp, clen) == 0ULL) {
        dod = (int64_t)br_get(&br, 7, comp, clen) - 63;
      } else if (br_get(&br, 1, comp, clen) == 0ULL) {
        dod = (int64_t)br_get(&br, 9, comp, clen) - 255;
      } else {
        dod = (int64_t)(int32_t)br_get(&br, 32, comp, clen);
      }
    }
    prev_dt += dod;
    prev_t += (uint64_t)prev_dt;
    ts[i] = prev_t;

    if (br_get(&br, 1, comp, clen) != 0ULL) {
      if (br_get(&br, 1, comp, clen) == 0ULL) {
        uint32_t sig = 64U - prev_lead - prev_trail;
        prev_v ^= (br_get(&br, sig, comp, clen) << prev_trail);
      } else {
        uint32_t lead = (uint32_t)br_get(&br, 5, comp, clen);
        uint32_t sig = (uint32_t)br_get(&br, 6, comp, clen) + 1U;
        uint32_t trail = 64U - lead - sig;
        prev_v ^= (br_get(&br, sig, comp, clen) << trail);
        prev_lead = lead;
        prev_trail = trail;
      }
    }
    vals[i] = prev_v;
  }
}

int main(void) {
  uint64_t *ts_in = (uint64_t *)malloc(N * sizeof(uint64_t));
  uint64_t *val_in = (uint64_t *)malloc(N * sizeof(uint64_t));
  uint64_t *ts_out = (uint64_t *)malloc(N * sizeof(uint64_t));
  uint64_t *val_out = (uint64_t *)malloc(N * sizeof(uint64_t));
  uint8_t *comp = (uint8_t *)malloc(BIT_CAP);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_timeseries(ts_in, val_in, 0x181829293a3a4b4bULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = gorilla_encode(ts_in, val_in, comp);
    gorilla_decode(comp, clen, ts_out, val_out);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < N; i++) {
      if (ts_out[i] != ts_in[i] || val_out[i] != val_in[i]) mis++;
      bh = (bh ^ val_out[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0061_gorilla_xor_ts checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(ts_in);
  free(val_in);
  free(ts_out);
  free(val_out);
  free(comp);
  return 0;
}
