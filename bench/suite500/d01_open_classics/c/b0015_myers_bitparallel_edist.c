#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { TEXT_LEN = 262144, PAT_LEN = 64, QUERIES = 16 };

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

static void build_peq(const uint8_t *restrict pat, uint64_t *restrict peq) {
  for (size_t c = 0; c < 4; c++) peq[c] = 0;
  for (size_t j = 0; j < PAT_LEN; j++) {
    peq[pat[j] & 3U] |= (1ULL << j);
  }
}

static uint64_t myers_search(const uint8_t *restrict text,
                             const uint64_t *restrict peq, size_t n) {
  uint64_t p0 = peq[0], p1 = peq[1], p2 = peq[2], p3 = peq[3];
  const uint64_t top_bit = 1ULL << 63;
  uint64_t pv = ~0ULL, mv = 0;
  int64_t score = 64, best = 64;
  uint64_t sum_scores = 0;
  for (size_t i = 0; i < n; i++) {
    uint8_t ch = text[i];
    uint64_t eq = (ch == 0) ? p0 : ((ch == 1) ? p1 : ((ch == 2) ? p2 : p3));
    uint64_t xv = eq | mv;
    uint64_t xh = (((eq & pv) + pv) ^ pv) | eq;
    uint64_t ph = mv | ~(xh | pv);
    uint64_t mh = pv & xh;
    if (ph & top_bit) score++;
    else if (mh & top_bit) score--;
    uint64_t ph_s = (ph << 1) | 1ULL;
    uint64_t mh_s = mh << 1;
    pv = mh_s | ~(xv | ph_s);
    mv = ph_s & xv;
    if (score < best) best = score;
    sum_scores += (uint64_t)score;
  }
  return ((uint64_t)best << 40) ^ sum_scores;
}

int main(void) {
  uint8_t *text = (uint8_t *)calloc(TEXT_LEN, 1);
  uint8_t pat[PAT_LEN];
  uint64_t peq[4];
  uint64_t rng = 0x24deadc0de123456ULL;
  for (size_t i = 0; i < TEXT_LEN; i++) {
    rng = splitmix64(rng);
    text[i] = (uint8_t)(rng & 3ULL);
  }
  uint64_t h = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < QUERIES; q++) {
    size_t base = (q * 15013) % (TEXT_LEN - PAT_LEN);
    for (size_t j = 0; j < PAT_LEN; j++) {
      uint8_t c = text[base + j];
      pat[j] = ((j % 11) == (q % 11)) ? (uint8_t)((c + 1U) & 3U) : c;
    }
    build_peq(pat, peq);
    uint64_t res = myers_search(text, peq, TEXT_LEN);
    h = (h ^ res) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0015_myers_bitparallel_edist checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(text);
  return 0;
}
