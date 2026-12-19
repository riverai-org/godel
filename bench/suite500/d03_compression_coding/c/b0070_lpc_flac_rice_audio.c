#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { FRAME_LEN = 4096, N_FRAMES = 160, LPC_ORD = 8, PART_SIZE = 256, N_PARTS = 16 };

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

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline int32_t quantize_i32(double x) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  const double MAGIC_F64 = f64_of_bits(MAGIC_BITS);
  return (int32_t)(f64_to_bits(x + MAGIC_F64) - MAGIC_BITS);
}

static inline uint32_t zigzag_i32(int32_t x) {
  return (x >= 0) ? ((uint32_t)x << 1) : (((uint32_t)(-(int64_t)x) << 1) - 1U);
}

static inline int32_t unzigzag_u32(uint32_t u) {
  uint32_t h = u >> 1;
  return ((u & 1U) == 0U) ? (int32_t)h : -(int32_t)(h + 1U);
}

static inline int32_t arith_shr_q10(int64_t x) {
  return (x >= 0) ? (int32_t)(x >> 10) : -(int32_t)(((-x) + 1023) >> 10);
}

static void fill_audio_frame(int16_t *restrict pcm, uint64_t seed0) {
  uint64_t rng = seed0;
  int32_t s1 = 120, s2 = 80, s3 = 20;
  for (size_t i = 0; i < FRAME_LEN; i++) {
    rng = splitmix64(rng);
    int32_t exc = (int32_t)(rng & 31ULL) - 16;
    int32_t num = s1 * 14 - s2 * 7 + s3;
    int32_t pred = (num >= 0) ? (num / 8) : -((-num) / 8);
    int32_t cur = pred + exc;
    if (cur > 24000) cur = 24000;
    else if (cur < -24000) cur = -24000;
    pcm[i] = (int16_t)cur;
    s3 = s2; s2 = s1; s1 = cur;
  }
}

static void levinson_durbin_q10(const int16_t *restrict pcm, int32_t *restrict qcoef) {
  double r[LPC_ORD + 1];
  for (size_t lag = 0; lag <= LPC_ORD; lag++) {
    int64_t sum = 0;
    for (size_t i = lag; i < FRAME_LEN; i++) sum += (int64_t)pcm[i] * (int64_t)pcm[i - lag];
    r[lag] = (double)sum;
  }
  r[0] += 1024.0;
  double a[LPC_ORD + 1] = {0}, tmp[LPC_ORD + 1] = {0};
  double err = r[0];
  for (size_t m = 1; m <= LPC_ORD; m++) {
    double num = r[m];
    for (size_t j = 1; j < m; j++) num -= a[j] * r[m - j];
    double k = (err > 1.0) ? (num / err) : 0.0;
    double kc = (k > 0.95) ? 0.95 : ((k < -0.95) ? -0.95 : k);
    tmp[m] = kc;
    for (size_t j = 1; j < m; j++) tmp[j] = a[j] - kc * a[m - j];
    for (size_t j = 1; j <= m; j++) a[j] = tmp[j];
    err *= (1.0 - kc * kc);
  }
  for (size_t j = 0; j < LPC_ORD; j++) {
    int32_t q = quantize_i32(a[j + 1] * 1024.0);
    qcoef[j] = (q > 2047) ? 2047 : ((q < -2048) ? -2048 : q);
  }
}

static size_t flac_encode_frame(const int16_t *restrict pcm, const int32_t *restrict qcoef,
                                int32_t *restrict res_buf, uint8_t *restrict part_k,
                                uint8_t *restrict out, size_t cap) {
  for (size_t i = 0; i < LPC_ORD; i++) res_buf[i] = pcm[i];
  for (size_t i = LPC_ORD; i < FRAME_LEN; i++) {
    int64_t sum = 0;
    for (size_t j = 0; j < LPC_ORD; j++) sum += (int64_t)qcoef[j] * (int64_t)pcm[i - 1 - j];
    res_buf[i] = (int32_t)pcm[i] - arith_shr_q10(sum);
  }
  uint64_t acc = 0;
  uint32_t bits = 0;
  size_t op = 0;
  for (size_t p = 0; p < N_PARTS; p++) {
    size_t base = p * PART_SIZE, start = (p == 0) ? LPC_ORD : 0;
    uint64_t sum_u = 0;
    for (size_t j = start; j < PART_SIZE; j++) sum_u += zigzag_i32(res_buf[base + j]);
    uint64_t avg = sum_u / (uint64_t)(PART_SIZE - start);
    uint32_t k = 0;
    uint64_t th = 1;
    while (th < avg && k < 12) { th <<= 1; k++; }
    part_k[p] = (uint8_t)k;
    uint32_t rmask = (1U << k) - 1U;
    for (size_t j = start; j < PART_SIZE; j++) {
      uint32_t u = zigzag_i32(res_buf[base + j]);
      uint32_t q = u >> k, rem = u & rmask;
      if (q < 24) {
        if (q > 0) { acc <<= q; bits += q; }
        acc = (acc << 1) | 1ULL; bits++;
        if (k > 0) { acc = (acc << k) | (uint64_t)rem; bits += k; }
      } else {
        acc <<= 24; bits += 24;
        while (bits >= 8 && op < cap) { bits -= 8; out[op++] = (uint8_t)((acc >> bits) & 255ULL); }
        acc = (acc << 1) | 1ULL; bits++;
        acc = (acc << 18) | ((uint64_t)u & 0x3ffffULL); bits += 18;
      }
      while (bits >= 8 && op < cap) { bits -= 8; out[op++] = (uint8_t)((acc >> bits) & 255ULL); }
    }
  }
  if (bits > 0 && bits < 8 && op < cap) out[op++] = (uint8_t)((acc << (8U - bits)) & 255ULL);
  return op;
}

static void flac_decode_frame(const int16_t *restrict warmup, const int32_t *restrict qcoef,
                              const uint8_t *restrict part_k, const uint8_t *restrict comp,
                              size_t clen, int16_t *restrict dst) {
  for (size_t i = 0; i < LPC_ORD; i++) dst[i] = warmup[i];
  uint64_t acc = 0;
  uint32_t avail = 0;
  size_t ip = 0;
  for (size_t p = 0; p < N_PARTS; p++) {
    size_t base = p * PART_SIZE, start = (p == 0) ? LPC_ORD : 0;
    uint32_t k = part_k[p] & 15U;
    for (size_t j = start; j < PART_SIZE; j++) {
      while (avail <= 56 && ip < clen) { acc |= (uint64_t)comp[ip++] << (56U - avail); avail += 8; }
      uint32_t q = 0;
      while (q < 25 && (acc >> 63) == 0ULL) { acc <<= 1; if (avail > 0) avail--; q++; }
      acc <<= 1; if (avail > 0) avail--;
      uint32_t u;
      if (q < 24) {
        uint32_t rem = 0;
        if (k > 0) {
          while (avail < k && ip < clen) { acc |= (uint64_t)comp[ip++] << (56U - avail); avail += 8; }
          rem = (uint32_t)(acc >> (64U - k));
          acc <<= k;
          avail = (avail >= k) ? (avail - k) : 0;
        }
        u = (q << k) | rem;
      } else {
        while (avail < 18 && ip < clen) { acc |= (uint64_t)comp[ip++] << (56U - avail); avail += 8; }
        u = (uint32_t)(acc >> 46);
        acc <<= 18;
        avail = (avail >= 18) ? (avail - 18) : 0;
      }
      size_t idx = base + j;
      int64_t sum = 0;
      for (size_t m = 0; m < LPC_ORD; m++) sum += (int64_t)qcoef[m] * (int64_t)dst[idx - 1 - m];
      dst[idx] = (int16_t)(arith_shr_q10(sum) + unzigzag_u32(u));
    }
  }
}

int main(void) {
  int16_t pcm[FRAME_LEN], dst[FRAME_LEN];
  int32_t qcoef[LPC_ORD], res_buf[FRAME_LEN];
  uint8_t part_k[N_PARTS], comp[FRAME_LEN * 4];

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t f = 0; f < N_FRAMES; f++) {
    fill_audio_frame(pcm, 0x383849495a5a6b6bULL + (uint64_t)f * 0x9e3779b97f4a7c15ULL);
    levinson_durbin_q10(pcm, qcoef);
    size_t clen = flac_encode_frame(pcm, qcoef, res_buf, part_k, comp, sizeof(comp));
    flac_decode_frame(pcm, qcoef, part_k, comp, clen, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < FRAME_LEN; i++) {
      if (dst[i] != pcm[i]) mis++;
      bh = (bh ^ (uint64_t)(uint16_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0070_lpc_flac_rice_audio checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  return 0;
}
