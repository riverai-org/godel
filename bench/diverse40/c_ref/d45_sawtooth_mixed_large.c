#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum {
  RING_LEN = 8,
  REPLACEMENTS = 400
};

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

static inline size_t sawtooth_words_for(size_t k) {
  static const size_t tbl[6] = {12288, 20480, 36864, 61440, 102400, 172032};
  return tbl[k % 6];
}

typedef struct {
  uint64_t *data;
  size_t len;
} BufU64;

static BufU64 fill_seed_buf(size_t nwords, uint64_t seed) {
  uint64_t *d = (uint64_t *)malloc(nwords * sizeof(uint64_t));
  if (!d) abort();
  uint64_t st = seed;
  for (size_t i = 0; i < nwords; i++) {
    st = (st * 0xbf58476d1ce4e5b9ULL + (uint64_t)i) ^ (st >> 29);
    d[i] = st;
  }
  BufU64 b = {d, nwords};
  return b;
}

static BufU64 build_sawtooth_buf(size_t nwords, uint64_t seed,
                                 const uint64_t *restrict prev_buf, size_t plen,
                                 const uint64_t *restrict opp_buf, size_t olen) {
  uint64_t *d = (uint64_t *)malloc(nwords * sizeof(uint64_t));
  if (!d) abort();
  size_t pi = 0, oi = 0;
  for (size_t i = 0; i < nwords; i++) {
    uint64_t a = prev_buf[pi];
    uint64_t b = opp_buf[oi];
    d[i] = ((a + (b >> 5)) ^ seed ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL)) * 0x94d049bb133111ebULL;
    if (++pi == plen) pi = 0;
    if (++oi == olen) oi = 0;
  }
  BufU64 out = {d, nwords};
  return out;
}

int main(void) {
  BufU64 ring[RING_LEN];
  uint64_t rng = 0x455a070012345678ULL;
  for (size_t s = 0; s < RING_LEN; s++) {
    rng = splitmix64(rng ^ (uint64_t)s);
    ring[s] = fill_seed_buf(sawtooth_words_for(s), rng);
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < REPLACEMENTS; r++) {
    size_t slot = r % RING_LEN;
    size_t prev_slot = (r + 7) % RING_LEN;
    size_t opp_slot = (r + 4) % RING_LEN;
    size_t nw = sawtooth_words_for(r + RING_LEN);
    uint64_t seed = splitmix64(h ^ (uint64_t)r);
    BufU64 next_buf = build_sawtooth_buf(nw, seed,
                                         ring[prev_slot].data, ring[prev_slot].len,
                                         ring[opp_slot].data, ring[opp_slot].len);
    uint64_t sum_v = 0, xor_v = 0;
    const uint64_t *restrict p = next_buf.data;
    for (size_t i = 0; i < nw; i++) {
      uint64_t x = p[i];
      sum_v += x;
      xor_v ^= (x >> 17);
    }
    h = (h ^ sum_v ^ (xor_v << 9) ^ (uint64_t)nw) * 0x100000001b3ULL;
    free(ring[slot].data);
    ring[slot] = next_buf;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT d45_sawtooth_mixed_large checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  for (size_t s = 0; s < RING_LEN; s++) free(ring[s].data);
  return 0;
}
