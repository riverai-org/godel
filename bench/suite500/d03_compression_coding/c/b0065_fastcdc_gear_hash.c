#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  STREAM_LEN = 2097152,
  ROUNDS = 6,
  MIN_CHUNK = 512,
  AVG_CHUNK = 2048,
  MAX_CHUNK = 8192,
  DEDUP_SIZE = 4096,
  DEDUP_MASK = 4095
};

static const uint64_t MASK_S = 0x0000d90303530000ULL;
static const uint64_t MASK_L = 0x0000d90003530000ULL;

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

static void init_gear_table(uint64_t *restrict gear) {
  uint64_t rng = 0x2468ace013579bdfULL;
  for (size_t i = 0; i < 256; i++) {
    rng = splitmix64(rng);
    gear[i] = rng;
  }
}

static void fill_backup_stream(uint8_t *restrict buf, uint64_t seed0) {
  uint64_t rng = seed0;
  const size_t half = STREAM_LEN / 2;
  for (size_t i = 0; i < half; i++) {
    rng = splitmix64(rng);
    buf[i] = (uint8_t)(rng & 255ULL);
  }
  size_t dst_p = half, src_p = 0;
  while (dst_p < STREAM_LEN) {
    rng = splitmix64(rng);
    if ((rng & 3ULL) == 0 && dst_p + 64 <= STREAM_LEN) {
      for (size_t k = 0; k < 64; k++) {
        rng = splitmix64(rng);
        buf[dst_p + k] = (uint8_t)(rng & 255ULL);
      }
      dst_p += 64;
    } else {
      size_t chunk = (dst_p + 2048 <= STREAM_LEN) ? 2048 : (STREAM_LEN - dst_p);
      size_t base = src_p % (half - 2048);
      memcpy(buf + dst_p, buf + base, chunk);
      dst_p += chunk;
      src_p += chunk;
    }
  }
}

static size_t fastcdc_cut(const uint8_t *restrict buf, size_t start,
                          const uint64_t *restrict gear) {
  size_t rem = STREAM_LEN - start;
  if (rem <= MIN_CHUNK) return STREAM_LEN;
  size_t max_end = (rem < MAX_CHUNK) ? STREAM_LEN : (start + MAX_CHUNK);
  size_t normal_end = (rem < AVG_CHUNK) ? max_end : (start + AVG_CHUNK);
  uint64_t fp = 0;
  size_t i = start + MIN_CHUNK;
  for (; i < normal_end; i++) {
    fp = (fp << 1) + gear[buf[i]];
    if ((fp & MASK_S) == 0ULL) return i + 1;
  }
  for (; i < max_end; i++) {
    fp = (fp << 1) + gear[buf[i]];
    if ((fp & MASK_L) == 0ULL) return i + 1;
  }
  return max_end;
}

static uint64_t rabin_fingerprint(const uint8_t *restrict buf, size_t start, size_t end_p) {
  uint64_t h1 = 0xcbf29ce484222325ULL, h2 = 0x9e3779b97f4a7c15ULL;
  for (size_t i = start; i < end_p; i++) {
    uint64_t b = (uint64_t)buf[i];
    h1 = (h1 * 1315423911ULL) ^ (b + 1ULL);
    h2 = (h2 ^ b) * 0x100000001b3ULL;
  }
  uint64_t res = h1 ^ (h2 << 13) ^ (h2 >> 7);
  return (res == 0ULL) ? 1ULL : res;
}

static uint64_t chunk_and_dedup(const uint8_t *restrict buf, const uint64_t *restrict gear,
                                uint64_t *restrict ht, uint64_t *out_chunks, uint64_t *out_dedup) {
  memset(ht, 0, DEDUP_SIZE * sizeof(uint64_t));
  size_t pos = 0;
  uint64_t n_chunks = 0, dedup_bytes = 0, summary = 0xcbf29ce484222325ULL;
  while (pos < STREAM_LEN) {
    size_t nxt = fastcdc_cut(buf, pos, gear);
    size_t clen = nxt - pos;
    uint64_t fp = rabin_fingerprint(buf, pos, nxt);
    size_t slot = (size_t)fp & DEDUP_MASK;
    int hit = 0;
    for (size_t p = 0; p < 32; p++) {
      uint64_t cur = ht[slot];
      if (cur == 0ULL) { ht[slot] = fp; break; }
      if (cur == fp) { hit = 1; break; }
      slot = (slot + 1) & DEDUP_MASK;
    }
    if (hit) dedup_bytes += (uint64_t)clen;
    n_chunks++;
    summary = (summary ^ fp ^ ((uint64_t)clen << 11)) * 0x100000001b3ULL;
    pos = nxt;
  }
  *out_chunks = n_chunks;
  *out_dedup = dedup_bytes;
  return summary;
}

int main(void) {
  uint64_t gear[256];
  init_gear_table(gear);
  uint8_t *stream = (uint8_t *)malloc(STREAM_LEN);
  uint64_t *ht = (uint64_t *)malloc(DEDUP_SIZE * sizeof(uint64_t));

  uint64_t t0 = clock_ns();
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < ROUNDS; r++) {
    fill_backup_stream(stream, 0x2424353546465757ULL + (uint64_t)r * 0x9e3779b97f4a7c15ULL);
    uint64_t nc = 0, db = 0;
    uint64_t sum = chunk_and_dedup(stream, gear, ht, &nc, &db);
    acc = (acc ^ nc ^ (db << 13) ^ sum) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0065_fastcdc_gear_hash checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(stream);
  free(ht);
  return 0;
}
