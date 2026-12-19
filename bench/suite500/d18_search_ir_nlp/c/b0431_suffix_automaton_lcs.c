#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPHA = 16, TEXT_LEN = 65536, QUERY_LEN = 4096, N_QUERIES = 96 };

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
  uint32_t len;
  int32_t link;
  uint32_t occ;
} SamState;

typedef struct {
  SamState *states;
  int32_t *next;
  size_t last;
  size_t size;
} SuffixAutomaton;

static SuffixAutomaton sam_new(size_t max_len) {
  size_t cap = max_len * 2 + 2;
  SuffixAutomaton s;
  s.states = (SamState *)calloc(cap, sizeof(SamState));
  s.next = (int32_t *)malloc(cap * ALPHA * sizeof(int32_t));
  memset(s.next, -1, cap * ALPHA * sizeof(int32_t));
  s.states[0] = (SamState){ 0, -1, 0 };
  s.last = 0;
  s.size = 1;
  return s;
}

static void sam_extend(SuffixAutomaton *restrict s, size_t c) {
  size_t cur = s->size++;
  s->states[cur] = (SamState){ s->states[s->last].len + 1U, 0, 1U };
  int32_t p = (int32_t)s->last;
  while (p >= 0 && s->next[(size_t)p * ALPHA + c] == -1) {
    s->next[(size_t)p * ALPHA + c] = (int32_t)cur;
    p = s->states[p].link;
  }
  if (p == -1) {
    s->states[cur].link = 0;
  } else {
    size_t q = (size_t)s->next[(size_t)p * ALPHA + c];
    if (s->states[p].len + 1U == s->states[q].len) {
      s->states[cur].link = (int32_t)q;
    } else {
      size_t clone = s->size++;
      s->states[clone] = (SamState){ s->states[p].len + 1U, s->states[q].link, 0U };
      memcpy(s->next + clone * ALPHA, s->next + q * ALPHA, ALPHA * sizeof(int32_t));
      int32_t r = p;
      while (r >= 0 && s->next[(size_t)r * ALPHA + c] == (int32_t)q) {
        s->next[(size_t)r * ALPHA + c] = (int32_t)clone;
        r = s->states[r].link;
      }
      s->states[q].link = (int32_t)clone;
      s->states[cur].link = (int32_t)clone;
    }
  }
  s->last = cur;
}

static void sam_propagate(SuffixAutomaton *restrict s, size_t max_len,
                          uint64_t *restrict distinct_out, uint64_t *restrict weighted_out) {
  size_t sz = s->size;
  uint32_t *cnt = (uint32_t *)calloc(max_len + 2, sizeof(uint32_t));
  for (size_t i = 0; i < sz; i++) cnt[s->states[i].len]++;
  for (size_t i = 1; i <= max_len; i++) cnt[i] += cnt[i - 1];
  uint32_t *order = (uint32_t *)malloc(sz * sizeof(uint32_t));
  for (size_t i = 0; i < sz; i++) order[--cnt[s->states[i].len]] = (uint32_t)i;
  for (size_t idx = sz; idx-- > 1;) {
    size_t v = order[idx];
    int32_t lk = s->states[v].link;
    if (lk >= 0) s->states[lk].occ += s->states[v].occ;
  }
  uint64_t distinct = 0, weighted = 0;
  for (size_t i = 1; i < sz; i++) {
    uint64_t span = s->states[i].len - s->states[s->states[i].link].len;
    distinct += span;
    weighted += span * s->states[i].occ;
  }
  free(order);
  free(cnt);
  *distinct_out = distinct;
  *weighted_out = weighted;
}

static uint64_t sam_lcs(const SuffixAutomaton *restrict s, const uint8_t *restrict pat, size_t plen) {
  size_t v = 0;
  uint32_t l = 0, best_l = 0, best_pos = 0;
  uint64_t sum_l = 0;
  for (size_t i = 0; i < plen; i++) {
    size_t c = pat[i];
    while (v > 0 && s->next[v * ALPHA + c] == -1) {
      int32_t lk = s->states[v].link;
      v = lk >= 0 ? (size_t)lk : 0;
      l = s->states[v].len;
    }
    int32_t nxt = s->next[v * ALPHA + c];
    if (nxt != -1) { v = (size_t)nxt; l++; }
    else { v = 0; l = 0; }
    sum_l += l;
    if (l > best_l) { best_l = l; best_pos = (uint32_t)i; }
  }
  return ((uint64_t)best_l << 32) ^ ((uint64_t)best_pos << 16) ^ sum_l;
}

static void gen_seq(uint8_t *restrict s, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    if (i >= 48 && (i & 7) < 4) s[i] = s[i - 43];
    else { rng = splitmix64(rng); s[i] = (uint8_t)(rng & 15ULL); }
  }
}

int main(void) {
  uint8_t *text = (uint8_t *)malloc(TEXT_LEN);
  uint8_t *pat = (uint8_t *)malloc(QUERY_LEN);
  gen_seq(text, TEXT_LEN, 0x8610123456789abcULL);
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  SuffixAutomaton sam = sam_new(TEXT_LEN);
  for (size_t i = 0; i < TEXT_LEN; i++) sam_extend(&sam, text[i]);
  uint64_t distinct = 0, weighted = 0;
  sam_propagate(&sam, TEXT_LEN, &distinct, &weighted);
  checksum = fnv_mix(checksum, distinct);
  checksum = fnv_mix(checksum, weighted);
  for (size_t q = 0; q < N_QUERIES; q++) {
    gen_seq(pat, QUERY_LEN, 0x861feedface0000ULL ^ ((uint64_t)q * 0x9e3779b97f4a7c15ULL));
    size_t src = (q * 1193) % (TEXT_LEN - 96);
    size_t dst = (q * 157) % (QUERY_LEN - 96);
    memcpy(pat + dst, text + src, 96);
    checksum = fnv_mix(checksum, sam_lcs(&sam, pat, QUERY_LEN));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0431_suffix_automaton_lcs checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(sam.next); free(sam.states); free(pat); free(text);
  return 0;
}
