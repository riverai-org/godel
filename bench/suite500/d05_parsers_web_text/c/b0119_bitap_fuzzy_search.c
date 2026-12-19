#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

typedef struct {
  uint64_t mask[256];
  uint64_t hit_bit;
} BitapPattern;

static void bitap_compile(BitapPattern *restrict bp, const char *restrict pat) {
  size_t m = strlen(pat);
  for (size_t i = 0; i < 256; i++) bp->mask[i] = ~0ULL;
  bp->hit_bit = 1ULL << (m - 1);
  for (size_t i = 0; i < m; i++) bp->mask[(uint8_t)pat[i]] &= ~(1ULL << i);
}

static uint64_t bitap_exact(const BitapPattern *restrict bp, const uint8_t *restrict hay, size_t n) {
  uint64_t r = ~0ULL, hits = 0, acc = 0xcbf29ce484222325ULL;
  const uint64_t hb = bp->hit_bit;
  for (size_t i = 0; i < n; i++) {
    r = (r << 1) | bp->mask[hay[i]];
    if ((r & hb) == 0) { hits++; acc = fnv_mix(acc, i); }
  }
  return fnv_mix(acc, hits);
}

static uint64_t bitap_fuzzy_k2(const BitapPattern *restrict bp, const uint8_t *restrict hay, size_t n) {
  uint64_t r0 = ~0ULL, r1 = ~1ULL, r2 = ~3ULL;
  uint64_t hits = 0, acc = 0xcbf29ce484222325ULL;
  const uint64_t hb = bp->hit_bit;
  for (size_t i = 0; i < n; i++) {
    uint64_t pm = bp->mask[hay[i]];
    uint64_t old_r0 = r0, old_r1 = r1;
    r0 = (old_r0 << 1) | pm;
    r1 = ((old_r1 << 1) | pm) & ((old_r0 & r0) << 1) & old_r0;
    r2 = ((r2 << 1) | pm) & ((old_r1 & r1) << 1) & old_r1;
    if ((r2 & hb) == 0) {
      hits++;
      uint64_t d = ((r0 & hb) == 0) ? 0ULL : ((r1 & hb) == 0) ? 1ULL : 2ULL;
      acc = fnv_mix(acc, ((uint64_t)i << 2) | d);
    }
  }
  return fnv_mix(acc, hits);
}

static uint8_t *generate_text(size_t n_bytes) {
  uint8_t *buf = (uint8_t *)malloc(n_bytes);
  const char *seeds[4] = {"telemetry_ok", "telmetry_ok", "telemxtry_ok", "telemetry_0k"};
  uint64_t rng = 0x2370b17a90000001ULL;
  size_t pos = 0;
  while (pos < n_bytes) {
    rng = splitmix64(rng);
    if ((rng & 127ULL) == 0) {
      const char *s = seeds[(rng >> 8) & 3ULL];
      for (size_t j = 0; s[j] && pos < n_bytes; j++) buf[pos++] = (uint8_t)s[j];
    } else {
      buf[pos++] = (uint8_t)('a' + ((rng >> 7) % 26ULL));
    }
  }
  return buf;
}

int main(void) {
  const size_t n_bytes = 1000000;
  uint8_t *hay = generate_text(n_bytes);
  BitapPattern bp;
  bitap_compile(&bp, "telemetry_ok");
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 8; r++) {
    uint64_t h0 = bitap_exact(&bp, hay, n_bytes);
    uint64_t h2 = bitap_fuzzy_k2(&bp, hay, n_bytes);
    checksum = fnv_mix(checksum, h0 ^ h2 ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0119_bitap_fuzzy_search checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(hay);
  return 0;
}
