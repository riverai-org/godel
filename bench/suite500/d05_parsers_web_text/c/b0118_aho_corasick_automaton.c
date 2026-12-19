#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPHA = 32, MAX_STATES = 512 };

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

static inline size_t char_sym(uint8_t c) {
  if (c >= 'a' && c <= 'z') return (size_t)(c - 'a');
  if (c >= 'A' && c <= 'Z') return (size_t)(c - 'A');
  if (c == '_') return 26;
  if (c == '-') return 27;
  if (c == '/') return 28;
  if (c == ':') return 29;
  if (c == '.') return 30;
  return 31;
}

typedef struct {
  uint16_t next[MAX_STATES * ALPHA];
  uint16_t fail[MAX_STATES];
  uint32_t out_mask[MAX_STATES];
  size_t states;
} AhoAutomaton;

static void ac_add(AhoAutomaton *restrict ac, const char *restrict pat, uint32_t pat_id) {
  size_t st = 0;
  for (size_t i = 0; pat[i]; i++) {
    size_t cell = st * ALPHA + char_sym((uint8_t)pat[i]);
    size_t nxt = ac->next[cell];
    if (nxt == 0) { nxt = ac->states++; ac->next[cell] = (uint16_t)nxt; }
    st = nxt;
  }
  ac->out_mask[st] |= (1U << (pat_id & 31U));
}

static void ac_build_dfa(AhoAutomaton *restrict ac) {
  uint16_t queue[MAX_STATES];
  size_t qh = 0, qt = 0;
  for (size_t c = 0; c < ALPHA; c++) {
    size_t nxt = ac->next[c];
    if (nxt != 0) { ac->fail[nxt] = 0; queue[qt++] = (uint16_t)nxt; }
  }
  while (qh < qt) {
    size_t u = queue[qh++];
    size_t fu = ac->fail[u];
    for (size_t c = 0; c < ALPHA; c++) {
      size_t cell = u * ALPHA + c;
      size_t v = ac->next[cell];
      if (v != 0) {
        uint16_t fv = ac->next[fu * ALPHA + c];
        ac->fail[v] = fv;
        ac->out_mask[v] |= ac->out_mask[fv];
        queue[qt++] = (uint16_t)v;
      } else {
        ac->next[cell] = ac->next[fu * ALPHA + c];
      }
    }
  }
}

static uint64_t ac_scan(const AhoAutomaton *restrict ac, const uint8_t *restrict hay, size_t n) {
  size_t st = 0;
  uint64_t hits = 0, acc = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) {
    st = ac->next[st * ALPHA + char_sym(hay[i])];
    uint32_t m = ac->out_mask[st];
    if (m) { hits++; acc = fnv_mix(acc, ((uint64_t)i << 16) ^ m); }
  }
  return fnv_mix(acc, hits);
}

static uint8_t *generate_corpus(size_t n_bytes) {
  uint8_t *buf = (uint8_t *)malloc(n_bytes);
  const char *words[8] = {"error", "timeout", "select", "script", "admin", "token", "panic", "trace"};
  uint64_t rng = 0x2350a40c0a51c001ULL;
  size_t pos = 0;
  while (pos < n_bytes) {
    rng = splitmix64(rng);
    if ((rng & 31ULL) == 0) {
      const char *w = words[(rng >> 8) & 7ULL];
      for (size_t j = 0; w[j] && pos < n_bytes; j++) buf[pos++] = (uint8_t)w[j];
    } else {
      buf[pos++] = (uint8_t)('a' + ((rng >> 5) % 26ULL));
    }
  }
  return buf;
}

int main(void) {
  AhoAutomaton ac;
  memset(&ac, 0, sizeof(ac));
  ac.states = 1;
  const char *pats[16] = {
    "error", "fatal", "panic", "timeout", "select", "union", "script", "alert",
    "admin", "token", "passwd", "shadow", "trace", "debug", "overflow", "corrupt"
  };
  for (uint32_t i = 0; i < 16; i++) ac_add(&ac, pats[i], i);
  ac_build_dfa(&ac);
  const size_t n_bytes = 1500000;
  uint8_t *hay = generate_corpus(n_bytes);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t r = 0; r < 6; r++) {
    checksum = fnv_mix(checksum, ac_scan(&ac, hay, n_bytes) ^ (uint64_t)r);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0118_aho_corasick_automaton checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(hay);
  return 0;
}
