#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0497_sandpile_abelian_btw`): Bak-Tang-Wiesenfeld 2D
   abelian sandpile model computing the exact group identity element
   `I = (6 - (6)^o)^o` on a 64x64 lattice plus 12,000 critical avalanches. */

enum { N = 64, CELLS = 4096, Q_CAP = 8192, Q_MASK = 8191, DROPS = 2500 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static uint64_t relax(uint32_t *restrict h, uint8_t *restrict in_q, uint16_t *restrict queue) {
  size_t head = 0, tail = 0;
  for (size_t i = 0; i < CELLS; i++) {
    if (h[i] >= 4U) {
      queue[tail++ & Q_MASK] = (uint16_t)i;
      in_q[i] = 1;
    } else {
      in_q[i] = 0;
    }
  }
  uint64_t topplings = 0;
  while (head != tail) {
    size_t cur = queue[head++ & Q_MASK];
    in_q[cur] = 0;
    uint32_t v = h[cur];
    if (v < 4U) continue;
    uint32_t spills = v >> 2;
    h[cur] = v & 3U;
    topplings += (uint64_t)spills;
    size_t r = cur / N, c = cur % N;
    if (r > 0) {
      size_t nb = cur - N;
      h[nb] += spills;
      if (h[nb] >= 4U && !in_q[nb]) { queue[tail++ & Q_MASK] = (uint16_t)nb; in_q[nb] = 1; }
    }
    if (r + 1 < N) {
      size_t nb = cur + N;
      h[nb] += spills;
      if (h[nb] >= 4U && !in_q[nb]) { queue[tail++ & Q_MASK] = (uint16_t)nb; in_q[nb] = 1; }
    }
    if (c > 0) {
      size_t nb = cur - 1;
      h[nb] += spills;
      if (h[nb] >= 4U && !in_q[nb]) { queue[tail++ & Q_MASK] = (uint16_t)nb; in_q[nb] = 1; }
    }
    if (c + 1 < N) {
      size_t nb = cur + 1;
      h[nb] += spills;
      if (h[nb] >= 4U && !in_q[nb]) { queue[tail++ & Q_MASK] = (uint16_t)nb; in_q[nb] = 1; }
    }
  }
  return topplings;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint32_t h[CELLS], id_copy[CELLS];
  uint8_t in_q[CELLS];
  uint16_t queue[Q_CAP];

  for (size_t i = 0; i < CELLS; i++) h[i] = 6U;
  uint64_t t1_top = relax(h, in_q, queue);
  for (size_t i = 0; i < CELLS; i++) h[i] = 6U - h[i];
  uint64_t t2_top = relax(h, in_q, queue);

  uint64_t checksum = fnv_mix(FNV_OFFSET, t1_top + t2_top);
  for (size_t i = 0; i < CELLS; i++) checksum = fnv_mix(checksum, h[i]);

  memcpy(id_copy, h, sizeof(h));
  for (size_t i = 0; i < CELLS; i++) h[i] *= 2U;
  relax(h, in_q, queue);
  uint64_t id_ok = 1;
  for (size_t i = 0; i < CELLS; i++) {
    if (h[i] != id_copy[i]) id_ok = 0;
  }
  checksum = fnv_mix(checksum, id_ok);

  uint64_t rng = 0x992b705a4d911e01ULL, total_av = 0, max_av = 0;
  for (size_t d = 0; d < DROPS; d++) {
    rng = splitmix64(rng);
    size_t pos = (size_t)rng & (CELLS - 1);
    if (++h[pos] >= 4U) {
      uint64_t av = relax(h, in_q, queue);
      total_av += av;
      if (av > max_av) max_av = av;
    }
  }
  checksum = fnv_mix(fnv_mix(checksum, total_av), max_av);
  for (size_t i = 0; i < CELLS; i++) checksum = fnv_mix(checksum, h[i]);

  uint64_t t1 = clock_ns();
  printf("RESULT b0497_sandpile_abelian_btw checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
