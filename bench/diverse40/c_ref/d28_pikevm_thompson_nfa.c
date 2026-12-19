#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { TEXT_LEN = 4000000, NSTATES = 32 };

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

static void build_nfa_tables(uint64_t *restrict char_accept,
                             uint64_t *restrict next_mask) {
  for (size_t c = 0; c < 16; c++) char_accept[c] = 0;
  for (size_t s = 0; s < NSTATES; s++) {
    uint64_t bit = 1ULL << s;
    char_accept[s % 8] |= bit;
    char_accept[(s + 3) % 8] |= bit;
    if ((s & 1U) == 0U) char_accept[(s + 5) % 8] |= bit;
    uint64_t out = 0;
    if (s + 1 < NSTATES) out |= (1ULL << (s + 1));
    if ((s % 3) == 1) out |= bit;
    if ((s % 4) == 2 && s + 2 < NSTATES) out |= (1ULL << (s + 2));
    if (s == 7 || s == 15) out |= (1ULL << 16);
    if (s == 23 || s == 27) out |= (1ULL << 28);
    next_mask[s] = out;
  }
}

static uint64_t pikevm_scan(const uint8_t *restrict text,
                            const uint64_t *restrict char_accept,
                            const uint64_t *restrict next_mask, size_t n) {
  const uint64_t start_mask = 1ULL | (1ULL << 16);
  const uint64_t accept_mask = (1ULL << 7) | (1ULL << 15) | (1ULL << 23) | (1ULL << 31);
  uint64_t active = start_mask;
  uint64_t matches = 0;
  for (size_t i = 0; i < n; i++) {
    size_t ch = (size_t)(text[i] & 7U);
    uint64_t matched = (active | start_mask) & char_accept[ch];
    if (matched & accept_mask) matches++;
    uint64_t m = matched & 0xffffffffULL;
    uint64_t nxt = 0;
    while (m != 0) {
      unsigned s = (unsigned)__builtin_ctzll(m);
      nxt |= next_mask[s];
      m &= (m - 1ULL);
    }
    active = nxt;
  }
  return (matches << 32) ^ active;
}

int main(void) {
  uint64_t char_accept[16], next_mask[NSTATES];
  build_nfa_tables(char_accept, next_mask);
  uint8_t *text = (uint8_t *)calloc(TEXT_LEN, 1);
  uint64_t rng = 0x28a1fa0012345678ULL;
  for (size_t i = 0; i < TEXT_LEN; i++) {
    rng = splitmix64(rng);
    text[i] = (uint8_t)(rng & 7ULL);
  }
  uint64_t t0 = clock_ns();
  uint64_t h = pikevm_scan(text, char_accept, next_mask, TEXT_LEN);
  uint64_t t1 = clock_ns();
  printf("RESULT d28_pikevm_thompson_nfa checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  free(text);
  return 0;
}
