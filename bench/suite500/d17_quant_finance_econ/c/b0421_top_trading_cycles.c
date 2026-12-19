#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 256, MARKETS = 48 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint64_t cycles, rank_sum, ir_violations, alloc_hash;
} TtcResult;

typedef struct {
  uint16_t prefs[N * N];
  uint16_t rank_of[N * N];
  size_t ptr[N];
  uint8_t active[N];
  size_t point[N];
  uint32_t stamp[N];
  size_t assigned[N];
} TtcMarket;

static void generate_ttc(TtcMarket *restrict m, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t a = 0; a < N; a++) {
    uint16_t *row = &m->prefs[a * N];
    for (size_t h = 0; h < N; h++) row[h] = (uint16_t)h;
    for (size_t rev = 0; rev + 1 < N; rev++) {
      size_t i = N - 1 - rev;
      rng = splitmix64(rng);
      size_t j = (size_t)(rng % (uint64_t)(i + 1));
      uint16_t tmp = row[i];
      row[i] = row[j];
      row[j] = tmp;
    }
    uint16_t *rk = &m->rank_of[a * N];
    for (size_t pos = 0; pos < N; pos++) rk[row[pos]] = (uint16_t)pos;
  }
}

static TtcResult run_ttc(TtcMarket *restrict m) {
  for (size_t a = 0; a < N; a++) {
    m->ptr[a] = 0;
    m->active[a] = 1;
    m->stamp[a] = 0;
    m->assigned[a] = a;
  }
  size_t remaining = N;
  uint64_t cycles = 0;
  uint32_t epoch = 0;
  while (remaining > 0) {
    for (size_t a = 0; a < N; a++) {
      if (m->active[a]) {
        size_t p = m->ptr[a];
        const uint16_t *row = &m->prefs[a * N];
        while (p < N && m->active[row[p]] == 0) p++;
        m->ptr[a] = p;
        m->point[a] = (p < N) ? (size_t)row[p] : a;
      }
    }
    uint32_t round_base = epoch;
    for (size_t start = 0; start < N; start++) {
      if (m->active[start] && m->stamp[start] <= round_base) {
        uint32_t cur_tag = ++epoch;
        size_t cur = start;
        while (m->stamp[cur] == 0) {
          m->stamp[cur] = cur_tag;
          cur = m->point[cur];
        }
        if (m->stamp[cur] == cur_tag) {
          cycles++;
          size_t head = cur, node = head;
          do {
            size_t target = m->point[node];
            m->assigned[node] = target;
            m->active[node] = 0;
            remaining--;
            node = target;
          } while (node != head);
        }
      }
    }
    for (size_t a = 0; a < N; a++) {
      if (m->active[a]) m->stamp[a] = 0;
    }
  }
  uint64_t rank_sum = 0, ir_bad = 0, ah = FNV_OFFSET;
  for (size_t a = 0; a < N; a++) {
    size_t got = m->assigned[a];
    uint16_t rk_got = m->rank_of[a * N + got];
    uint16_t rk_own = m->rank_of[a * N + a];
    if (rk_got > rk_own) ir_bad++;
    rank_sum += (uint64_t)rk_got;
    ah = fnv_u64(ah, (((uint64_t)a) << 10) ^ (uint64_t)got);
  }
  return (TtcResult){cycles, rank_sum, ir_bad, ah};
}

int main(void) {
  TtcMarket *mkt = (TtcMarket *)malloc(sizeof(TtcMarket));
  uint64_t t0 = clock_ns();
  uint64_t h = FNV_OFFSET;
  for (size_t m = 0; m < MARKETS; m++) {
    generate_ttc(mkt, 0x84277c0000000001ULL + (uint64_t)m * 0x9e3779b97f4a7c15ULL);
    TtcResult res = run_ttc(mkt);
    h = fnv_u64(h, res.cycles);
    h = fnv_u64(h, res.rank_sum);
    h = fnv_u64(h, res.ir_violations);
    h = fnv_u64(h, res.alloc_hash);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0421_top_trading_cycles checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(mkt);
  return 0;
}
