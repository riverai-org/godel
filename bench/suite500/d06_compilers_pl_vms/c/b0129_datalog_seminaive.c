#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_ENT = 128, MAX_TUPLES = 16384, HT_CAP = 32768, HT_MASK = 32767 };
static const uint32_t EMPTY_KEY = 0xffffffffU;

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

static inline uint32_t pack_pair(uint16_t a, uint16_t b) {
  return ((uint32_t)a << 16) | (uint32_t)b;
}

typedef struct {
  uint32_t e_off[N_ENT + 1], up_rev_off[N_ENT + 1], dn_off[N_ENT + 1];
  uint16_t e_to[1024], up_rev_x[1024], dn_y[1024];
  uint32_t ht[HT_CAP];
  uint32_t delta[MAX_TUPLES], next_delta[MAX_TUPLES];
} DatalogEngine;

static void dl_build(DatalogEngine *restrict d, uint64_t seed0) {
  uint64_t rng = seed0;
  size_t ec = 0;
  for (size_t u = 0; u < N_ENT; u++) {
    d->e_off[u] = (uint32_t)ec;
    rng = splitmix64(rng);
    size_t deg = 2 + (size_t)(rng & 3ULL);
    for (size_t k = 0; k < deg && ec < 1024; k++) {
      rng = splitmix64(rng);
      d->e_to[ec++] = (uint16_t)((u + 1 + ((size_t)rng & 15U)) & (N_ENT - 1));
    }
  }
  d->e_off[N_ENT] = (uint32_t)ec;

  uint32_t udeg[N_ENT];
  memset(udeg, 0, sizeof(udeg));
  uint16_t up_x[512], up_a[512];
  size_t up_n = 0;
  for (size_t x = 0; x < N_ENT; x++) {
    for (size_t k = 0; k < 2; k++) {
      rng = splitmix64(rng);
      if (x > 0 && up_n < 512) {
        size_t a = (x - 1) & (N_ENT - 1);
        size_t a2 = ((rng & 1ULL) == 0ULL && x > 3) ? (x - 3) : a;
        up_x[up_n] = (uint16_t)x;
        up_a[up_n] = (uint16_t)a2;
        udeg[a2]++;
        up_n++;
      }
    }
  }
  uint32_t sum = 0;
  for (size_t i = 0; i < N_ENT; i++) { d->up_rev_off[i] = sum; sum += udeg[i]; udeg[i] = d->up_rev_off[i]; }
  d->up_rev_off[N_ENT] = sum;
  for (size_t i = 0; i < up_n; i++) d->up_rev_x[udeg[up_a[i]]++] = up_x[i];

  size_t dc = 0;
  for (size_t b = 0; b < N_ENT; b++) {
    d->dn_off[b] = (uint32_t)dc;
    for (size_t k = 0; k < 2; k++) {
      rng = splitmix64(rng);
      if (b + 1 < N_ENT && dc < 1024) {
        size_t y = b + 1 + ((size_t)rng & 3U);
        d->dn_y[dc++] = (uint16_t)(y < N_ENT ? y : N_ENT - 1);
      }
    }
  }
  d->dn_off[N_ENT] = (uint32_t)dc;
}

static inline bool dl_ht_insert(uint32_t *restrict ht, uint32_t key) {
  size_t slot = (size_t)(((uint64_t)key * 0x9e3779b97f4a7c15ULL) >> 49) & HT_MASK;
  for (;;) {
    uint32_t cur = ht[slot];
    if (cur == EMPTY_KEY) { ht[slot] = key; return true; }
    if (cur == key) return false;
    slot = (slot + 1) & HT_MASK;
  }
}

static uint64_t dl_eval_tc(DatalogEngine *restrict d, uint64_t *restrict out_tot) {
  memset(d->ht, 0xff, sizeof(d->ht));
  size_t dlen = 0;
  uint64_t total = 0, h = 0xcbf29ce484222325ULL;
  for (size_t u = 0; u < N_ENT; u++) {
    for (uint32_t k = d->e_off[u]; k < d->e_off[u + 1]; k++) {
      uint32_t key = pack_pair((uint16_t)u, d->e_to[k]);
      if (dl_ht_insert(d->ht, key) && dlen < MAX_TUPLES) {
        d->delta[dlen++] = key;
        total++;
        h = (h ^ (uint64_t)key) * 0x100000001b3ULL;
      }
    }
  }
  for (size_t step = 0; step < 16 && dlen > 0; step++) {
    size_t ndlen = 0;
    for (size_t i = 0; i < dlen; i++) {
      uint32_t tup = d->delta[i];
      uint16_t x = (uint16_t)(tup >> 16);
      size_t y = tup & 0xffffU;
      for (uint32_t k = d->e_off[y]; k < d->e_off[y + 1]; k++) {
        uint32_t nk = pack_pair(x, d->e_to[k]);
        if (dl_ht_insert(d->ht, nk)) {
          total++;
          h = (h ^ (uint64_t)nk) * 0x100000001b3ULL;
          if (ndlen < MAX_TUPLES) d->next_delta[ndlen++] = nk;
        }
      }
    }
    memcpy(d->delta, d->next_delta, ndlen * sizeof(uint32_t));
    dlen = ndlen;
  }
  *out_tot = total;
  return h;
}

static uint64_t dl_eval_sg(DatalogEngine *restrict d, uint64_t *restrict out_tot) {
  memset(d->ht, 0xff, sizeof(d->ht));
  size_t dlen = 0;
  uint64_t total = 0, h = 0x517cc1b727220a95ULL;
  for (size_t x = 0; x < N_ENT; x++) {
    uint32_t key = pack_pair((uint16_t)x, (uint16_t)x);
    if (dl_ht_insert(d->ht, key)) { d->delta[dlen++] = key; total++; }
  }
  for (size_t step = 0; step < 16 && dlen > 0; step++) {
    size_t ndlen = 0;
    for (size_t i = 0; i < dlen; i++) {
      uint32_t tup = d->delta[i];
      size_t a = tup >> 16, b = tup & 0xffffU;
      for (uint32_t ui = d->up_rev_off[a]; ui < d->up_rev_off[a + 1]; ui++) {
        uint16_t x = d->up_rev_x[ui];
        for (uint32_t di = d->dn_off[b]; di < d->dn_off[b + 1]; di++) {
          uint32_t nk = pack_pair(x, d->dn_y[di]);
          if (dl_ht_insert(d->ht, nk)) {
            total++;
            h = (h ^ (uint64_t)nk) * 0x100000001b3ULL;
            if (ndlen < MAX_TUPLES) d->next_delta[ndlen++] = nk;
          }
        }
      }
    }
    memcpy(d->delta, d->next_delta, ndlen * sizeof(uint32_t));
    dlen = ndlen;
  }
  *out_tot = total;
  return h;
}

int main(void) {
  DatalogEngine *dl = (DatalogEngine *)calloc(1, sizeof(DatalogEngine));
  dl_build(dl, 0x275da7a000000275ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 32; round++) {
    if ((round & 7) == 0) {
      dl_build(dl, 0x275da7a000000275ULL + (uint64_t)round * 0x9e3779b97f4a7c15ULL);
    }
    uint64_t t0c = 0, s0c = 0;
    uint64_t th = dl_eval_tc(dl, &t0c);
    uint64_t sh = dl_eval_sg(dl, &s0c);
    checksum = (checksum ^ t0c ^ th ^ s0c ^ sh) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0129_datalog_seminaive checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(dl);
  return 0;
}
