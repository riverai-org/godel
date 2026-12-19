#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { SAMPLES = 65536, ROUNDS = 16, BIT_CAP = 262144 };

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

static inline uint32_t zigzag_i32(int32_t x) {
  return (x >= 0) ? ((uint32_t)x << 1) : (((uint32_t)(-(int64_t)x) << 1) - 1U);
}

static inline int32_t unzigzag_u32(uint32_t u) {
  uint32_t half = u >> 1;
  return ((u & 1U) == 0U) ? (int32_t)half : -(int32_t)(half + 1U);
}

static inline uint32_t rice_k(uint32_t avg) {
  uint32_t k = 0, t = 16;
  while (t < avg && k < 12) {
    t <<= 1;
    k++;
  }
  return k;
}

static void fill_audio(int16_t *restrict pcm, uint64_t seed0) {
  uint64_t rng = seed0;
  int32_t s0 = 0, v0 = 12;
  for (size_t i = 0; i < SAMPLES; i++) {
    rng = splitmix64(rng);
    int32_t accel = ((int32_t)(rng & 31ULL) - 16) - (s0 / 256);
    v0 += accel;
    if (v0 > 400) v0 = 400;
    else if (v0 < -400) v0 = -400;
    s0 += v0;
    if (s0 > 24000) { s0 = 24000; v0 = -v0; }
    else if (s0 < -24000) { s0 = -24000; v0 = -v0; }
    int32_t noise = ((rng & 127ULL) == 0) ? ((int32_t)((rng >> 8) & 127ULL) - 64) : 0;
    pcm[i] = (int16_t)(s0 + noise);
  }
}

static size_t rice_encode(const int16_t *restrict pcm, uint8_t *restrict out) {
  uint64_t acc = 0;
  uint32_t bits = 0, avg = 64;
  size_t op = 0;
  int32_t p1 = 0, p2 = 0;

  for (size_t i = 0; i < SAMPLES; i++) {
    int32_t cur = (int32_t)pcm[i];
    int32_t res = cur - ((p1 * 2) - p2);
    uint32_t u = zigzag_i32(res);
    uint32_t k = rice_k(avg);
    uint32_t q = u >> k;
    uint32_t r = u & ((1U << k) - 1U);

    if (q < 24) {
      uint32_t qrem = q;
      while (qrem > 0) {
        uint32_t chunk = (qrem > 16) ? 16U : qrem;
        acc <<= chunk;
        bits += chunk;
        qrem -= chunk;
        while (bits >= 8 && op < BIT_CAP) {
          bits -= 8;
          out[op++] = (uint8_t)((acc >> bits) & 255ULL);
        }
      }
      acc = (acc << 1) | 1ULL;
      bits++;
      if (k > 0) {
        acc = (acc << k) | (uint64_t)r;
        bits += k;
      }
    } else {
      acc <<= 24;
      bits += 24;
      while (bits >= 8 && op < BIT_CAP) {
        bits -= 8;
        out[op++] = (uint8_t)((acc >> bits) & 255ULL);
      }
      acc = (acc << 1) | 1ULL;
      bits++;
      acc = (acc << 18) | ((uint64_t)u & 0x3ffffULL);
      bits += 18;
    }
    while (bits >= 8 && op < BIT_CAP) {
      bits -= 8;
      out[op++] = (uint8_t)((acc >> bits) & 255ULL);
    }
    avg = avg - (avg >> 3) + u * 2U;
    p2 = p1;
    p1 = cur;
  }
  if (bits > 0 && bits < 8 && op < BIT_CAP) {
    out[op++] = (uint8_t)((acc << (8U - bits)) & 255ULL);
  }
  return op;
}

static void rice_decode(const uint8_t *restrict comp, size_t clen, int16_t *restrict dst) {
  uint64_t acc = 0;
  uint32_t avail = 0, avg = 64;
  size_t ip = 0;
  int32_t p1 = 0, p2 = 0;

  for (size_t i = 0; i < SAMPLES; i++) {
    while (avail <= 56 && ip < clen) {
      acc |= (uint64_t)comp[ip++] << (56U - avail);
      avail += 8;
    }
    uint32_t q = 0;
    while (q < 25 && (acc >> 63) == 0ULL) {
      acc <<= 1;
      if (avail > 0) avail--;
      q++;
    }
    acc <<= 1;
    if (avail > 0) avail--;

    uint32_t k = rice_k(avg);
    uint32_t u;
    if (q < 24) {
      uint32_t r = 0;
      if (k > 0) {
        while (avail < k && ip < clen) {
          acc |= (uint64_t)comp[ip++] << (56U - avail);
          avail += 8;
        }
        r = (uint32_t)(acc >> (64U - k));
        acc <<= k;
        avail = (avail >= k) ? (avail - k) : 0;
      }
      u = (q << k) | r;
    } else {
      while (avail < 18 && ip < clen) {
        acc |= (uint64_t)comp[ip++] << (56U - avail);
        avail += 8;
      }
      u = (uint32_t)(acc >> 46);
      acc <<= 18;
      avail = (avail >= 18) ? (avail - 18) : 0;
    }
    int32_t cur = ((p1 * 2) - p2) + unzigzag_u32(u);
    dst[i] = (int16_t)cur;
    avg = avg - (avg >> 3) + u * 2U;
    p2 = p1;
    p1 = cur;
  }
}

int main(void) {
  int16_t *pcm = (int16_t *)malloc(SAMPLES * sizeof(int16_t));
  int16_t *dst = (int16_t *)malloc(SAMPLES * sizeof(int16_t));
  uint8_t *comp = (uint8_t *)malloc(BIT_CAP);

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_audio(pcm, 0x1212232334344545ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    size_t clen = rice_encode(pcm, comp);
    rice_decode(comp, clen, dst);
    uint64_t mis = 0, bh = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < SAMPLES; i++) {
      if (dst[i] != pcm[i]) mis++;
      bh = (bh ^ (uint64_t)(uint16_t)dst[i]) * 0x100000001b3ULL;
    }
    acc = (acc ^ (uint64_t)clen ^ bh ^ (mis << 40)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0059_golomb_rice_audio checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(pcm);
  free(dst);
  free(comp);
  return 0;
}
