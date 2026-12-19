#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_SAMPLES = 131072, BUCKET_SZ = 64, N_BUCKETS = 2048, BIT_BUF_WORDS = 262144 };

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

static inline size_t write_bits(uint64_t *restrict buf, size_t bp, uint64_t val, size_t nbits) {
  size_t w = bp >> 6, off = bp & 63;
  uint64_t mask = (nbits == 64) ? ~0ULL : ((1ULL << nbits) - 1ULL);
  uint64_t v = val & mask;
  buf[w] |= v << off;
  if (off + nbits > 64) buf[w + 1] |= v >> (64 - off);
  return bp + nbits;
}

static inline uint64_t read_bits(const uint64_t *restrict buf, size_t bp, size_t nbits) {
  size_t w = bp >> 6, off = bp & 63;
  uint64_t v = buf[w] >> off;
  if (off + nbits > 64) v |= buf[w + 1] << (64 - off);
  uint64_t mask = (nbits == 64) ? ~0ULL : ((1ULL << nbits) - 1ULL);
  return v & mask;
}

static size_t gorilla_encode(const uint64_t *restrict ts, const uint64_t *restrict vals,
                             uint64_t *restrict buf) {
  memset(buf, 0, BIT_BUF_WORDS * sizeof(uint64_t));
  size_t bp = 0;
  bp = write_bits(buf, bp, ts[0], 64);
  bp = write_bits(buf, bp, vals[0], 64);
  uint64_t prev_ts = ts[0], prev_val = vals[0];
  int64_t prev_dt = 1000;
  size_t prev_lead = 64, prev_trail = 0;

  for (size_t i = 1; i < N_SAMPLES; i++) {
    uint64_t cur_ts = ts[i];
    int64_t dt = (int64_t)(cur_ts - prev_ts);
    int64_t dod = dt - prev_dt;
    if (dod == 0) bp = write_bits(buf, bp, 0, 1);
    else if (dod >= -63 && dod <= 64) {
      bp = write_bits(buf, bp, 1, 2);
      bp = write_bits(buf, bp, (uint64_t)(dod + 63), 7);
    } else if (dod >= -255 && dod <= 256) {
      bp = write_bits(buf, bp, 3, 3);
      bp = write_bits(buf, bp, (uint64_t)(dod + 255), 9);
    } else {
      bp = write_bits(buf, bp, 7, 3);
      bp = write_bits(buf, bp, (uint64_t)dod & 0xffffffffULL, 32);
    }
    prev_ts = cur_ts;
    prev_dt = dt;

    uint64_t cur_v = vals[i], x = cur_v ^ prev_val;
    if (x == 0) bp = write_bits(buf, bp, 0, 1);
    else {
      size_t lead = (size_t)__builtin_clzll(x);
      size_t trail = (size_t)__builtin_ctzll(x);
      size_t cl = lead > 31 ? 31 : lead;
      if (prev_lead != 64 && cl >= prev_lead && trail >= prev_trail) {
        bp = write_bits(buf, bp, 1, 2);
        bp = write_bits(buf, bp, x >> prev_trail, 64 - prev_lead - prev_trail);
      } else {
        bp = write_bits(buf, bp, 3, 2);
        size_t sig_bits = 64 - cl - trail;
        bp = write_bits(buf, bp, cl, 5);
        bp = write_bits(buf, bp, sig_bits - 1, 6);
        bp = write_bits(buf, bp, x >> trail, sig_bits);
        prev_lead = cl; prev_trail = trail;
      }
    }
    prev_val = cur_v;
  }
  return bp;
}

static void gorilla_decode_downsample(const uint64_t *restrict buf,
                                      uint64_t *restrict out_da, uint64_t *restrict out_ta) {
  size_t bp = 0;
  uint64_t prev_ts = read_bits(buf, bp, 64); bp += 64;
  uint64_t prev_val = read_bits(buf, bp, 64); bp += 64;
  int64_t prev_dt = 1000;
  size_t prev_lead = 0, prev_trail = 0;

  uint64_t b_min = prev_val, b_max = prev_val, b_sum = prev_val;
  size_t b_cnt = 1;
  uint64_t down_acc = 0, ts_acc = prev_ts;

  for (size_t i = 1; i < N_SAMPLES; i++) {
    uint64_t b0 = read_bits(buf, bp, 1); bp++;
    int64_t dod = 0;
    if (b0) {
      uint64_t b1 = read_bits(buf, bp, 1); bp++;
      if (!b1) { dod = (int64_t)read_bits(buf, bp, 7) - 63; bp += 7; }
      else {
        uint64_t b2 = read_bits(buf, bp, 1); bp++;
        if (!b2) { dod = (int64_t)read_bits(buf, bp, 9) - 255; bp += 9; }
        else { dod = (int32_t)(uint32_t)read_bits(buf, bp, 32); bp += 32; }
      }
    }
    int64_t dt = prev_dt + dod;
    prev_ts += (uint64_t)dt;
    prev_dt = dt;
    ts_acc += prev_ts;

    uint64_t v0 = read_bits(buf, bp, 1); bp++;
    if (v0) {
      uint64_t v1 = read_bits(buf, bp, 1); bp++;
      if (!v1) {
        size_t sig = 64 - prev_lead - prev_trail;
        prev_val ^= read_bits(buf, bp, sig) << prev_trail;
        bp += sig;
      } else {
        size_t cl = (size_t)read_bits(buf, bp, 5); bp += 5;
        size_t sig = (size_t)read_bits(buf, bp, 6) + 1; bp += 6;
        size_t trail = 64 - cl - sig;
        prev_val ^= read_bits(buf, bp, sig) << trail;
        bp += sig;
        prev_lead = cl; prev_trail = trail;
      }
    }
    if (prev_val < b_min) b_min = prev_val;
    if (prev_val > b_max) b_max = prev_val;
    b_sum += prev_val;
    b_cnt++;
    if (b_cnt == BUCKET_SZ) {
      uint64_t avg = b_sum / BUCKET_SZ;
      down_acc = (down_acc * 31ULL) ^ b_min ^ (b_max << 7) ^ avg;
      b_min = UINT64_MAX; b_max = 0; b_sum = 0; b_cnt = 0;
    }
  }
  *out_da = down_acc; *out_ta = ts_acc;
}

int main(void) {
  uint64_t *ts = (uint64_t *)malloc(N_SAMPLES * sizeof(uint64_t));
  uint64_t *vals = (uint64_t *)malloc(N_SAMPLES * sizeof(uint64_t));
  uint64_t *bit_buf = (uint64_t *)malloc(BIT_BUF_WORDS * sizeof(uint64_t));

  uint64_t rng = 0x8460111a84601101ULL;
  uint64_t cur_t = 1700000000000ULL, cur_v = 0x4059000000000000ULL;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    rng = splitmix64(rng);
    uint64_t jitter = ((rng & 3ULL) == 0ULL) ? (((rng >> 2) & 31ULL) - 16ULL) : 0ULL;
    cur_t += 1000ULL + jitter;
    ts[i] = cur_t;
    if ((rng & 7ULL) == 0ULL) cur_v ^= ((rng >> 16) & 0xfffULL) << 36;
    else if ((rng & 1ULL) == 0ULL) cur_v ^= ((rng >> 16) & 0x3fULL) << 40;
    vals[i] = cur_v;
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 6; round++) {
    vals[round * 100] ^= (uint64_t)round << 40;
    size_t nbits = gorilla_encode(ts, vals, bit_buf);
    uint64_t da = 0, ta = 0;
    gorilla_decode_downsample(bit_buf, &da, &ta);
    checksum = (checksum ^ (uint64_t)nbits ^ da ^ ta ^ (uint64_t)N_BUCKETS) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0045_gorilla_ts_downsample checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(ts); free(vals); free(bit_buf);
  return 0;
}
