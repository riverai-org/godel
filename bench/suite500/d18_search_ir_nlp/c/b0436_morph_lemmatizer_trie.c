#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPHA = 26, N_LEMMAS = 4096, N_QUERIES = 160000 };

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
  int32_t *child;
  int32_t *lemma_id;
  size_t n_nodes;
} LemmaTrie;

static LemmaTrie trie_new(size_t max_nodes) {
  LemmaTrie t;
  t.child = (int32_t *)malloc(max_nodes * ALPHA * sizeof(int32_t));
  t.lemma_id = (int32_t *)malloc(max_nodes * sizeof(int32_t));
  memset(t.child, -1, max_nodes * ALPHA * sizeof(int32_t));
  memset(t.lemma_id, -1, max_nodes * sizeof(int32_t));
  t.n_nodes = 1;
  return t;
}

static void trie_insert(LemmaTrie *restrict t, const uint8_t *restrict w, size_t n, int32_t id) {
  size_t node = 0;
  for (size_t i = 0; i < n; i++) {
    size_t slot = node * ALPHA + (size_t)(w[i] - 'a');
    int32_t nxt = t->child[slot];
    if (nxt == -1) { nxt = (int32_t)t->n_nodes++; t->child[slot] = nxt; }
    node = (size_t)nxt;
  }
  t->lemma_id[node] = id;
}

static inline int32_t trie_lookup(const LemmaTrie *restrict t, const uint8_t *restrict w, size_t n) {
  size_t node = 0;
  for (size_t i = 0; i < n; i++) {
    int32_t nxt = t->child[node * ALPHA + (size_t)(w[i] - 'a')];
    if (nxt == -1) return -1;
    node = (size_t)nxt;
  }
  return t->lemma_id[node];
}

static inline int32_t trie_lookup_app(const LemmaTrie *restrict t, const uint8_t *restrict p, size_t pn,
                                      const char *restrict s, size_t sn) {
  size_t node = 0;
  for (size_t i = 0; i < pn; i++) {
    int32_t nxt = t->child[node * ALPHA + (size_t)(p[i] - 'a')];
    if (nxt == -1) return -1;
    node = (size_t)nxt;
  }
  for (size_t i = 0; i < sn; i++) {
    int32_t nxt = t->child[node * ALPHA + (size_t)(s[i] - 'a')];
    if (nxt == -1) return -1;
    node = (size_t)nxt;
  }
  return t->lemma_id[node];
}

static inline bool ends_with(const uint8_t *restrict w, size_t n, const char *restrict s, size_t m) {
  return m <= n && memcmp(w + (n - m), s, m) == 0;
}

static int32_t lemmatize(const LemmaTrie *restrict trie, const LemmaTrie *restrict exc,
                         const uint8_t *restrict w, size_t n) {
  int32_t hit = trie_lookup(exc, w, n);
  if (hit >= 0) return hit;
  hit = trie_lookup(trie, w, n);
  if (hit >= 0) return hit;
  if (n > 4 && ends_with(w, n, "ies", 3)) {
    hit = trie_lookup_app(trie, w, n - 3, "y", 1);
    if (hit >= 0) return hit;
  }
  if (n > 4 && ends_with(w, n, "ves", 3)) {
    hit = trie_lookup_app(trie, w, n - 3, "f", 1);
    if (hit >= 0) return hit;
    hit = trie_lookup_app(trie, w, n - 3, "fe", 2);
    if (hit >= 0) return hit;
  }
  if (n > 4 && ends_with(w, n, "ing", 3)) {
    hit = trie_lookup(trie, w, n - 3);
    if (hit >= 0) return hit;
    hit = trie_lookup_app(trie, w, n - 3, "e", 1);
    if (hit >= 0) return hit;
    if (n > 5 && w[n - 4] == w[n - 5]) {
      hit = trie_lookup(trie, w, n - 4);
      if (hit >= 0) return hit;
    }
  }
  if (n > 4 && ends_with(w, n, "ied", 3)) {
    hit = trie_lookup_app(trie, w, n - 3, "y", 1);
    if (hit >= 0) return hit;
  }
  if (n > 3 && ends_with(w, n, "ed", 2)) {
    hit = trie_lookup(trie, w, n - 2);
    if (hit >= 0) return hit;
    hit = trie_lookup(trie, w, n - 1);
    if (hit >= 0) return hit;
    if (n > 4 && w[n - 3] == w[n - 4]) {
      hit = trie_lookup(trie, w, n - 3);
      if (hit >= 0) return hit;
    }
  }
  if (n > 4 && ends_with(w, n, "est", 3)) {
    hit = trie_lookup(trie, w, n - 3);
    if (hit >= 0) return hit;
    hit = trie_lookup(trie, w, n - 2);
    if (hit >= 0) return hit;
  }
  if (n > 3 && ends_with(w, n, "es", 2)) {
    hit = trie_lookup(trie, w, n - 2);
    if (hit >= 0) return hit;
    hit = trie_lookup(trie, w, n - 1);
    if (hit >= 0) return hit;
  }
  if (n > 2 && w[n - 1] == 's') {
    hit = trie_lookup(trie, w, n - 1);
    if (hit >= 0) return hit;
  }
  return -1;
}

int main(void) {
  LemmaTrie trie = trie_new(N_LEMMAS * 8);
  LemmaTrie exc = trie_new(2048);
  size_t *voff = (size_t *)malloc(N_LEMMAS * sizeof(size_t));
  size_t *vlen = (size_t *)malloc(N_LEMMAS * sizeof(size_t));
  uint8_t *vchars = (uint8_t *)malloc(N_LEMMAS * 12);
  size_t used = 0;
  uint64_t rng = 0x8720123456789abcULL;
  for (size_t i = 0; i < N_LEMMAS; i++) {
    voff[i] = used;
    rng = splitmix64(rng);
    size_t wlen = 5 + (size_t)(rng & 3ULL);
    for (size_t k = 0; k < wlen; k++) {
      rng = splitmix64(rng);
      uint8_t ch;
      if (k + 1 == wlen) {
        size_t s = i & 7;
        if (s == 0) ch = 'y';
        else if (s == 1) ch = 'e';
        else if (s == 2) ch = 'f';
        else ch = (uint8_t)('a' + (rng % 20ULL));
      } else ch = (uint8_t)('a' + (rng % 26ULL));
      vchars[used++] = ch;
    }
    vlen[i] = wlen;
    trie_insert(&trie, vchars + voff[i], wlen, (int32_t)i);
  }
  trie_insert(&exc, (const uint8_t *)"ran", 3, 10);
  trie_insert(&exc, (const uint8_t *)"went", 4, 20);
  trie_insert(&exc, (const uint8_t *)"better", 6, 30);
  trie_insert(&exc, (const uint8_t *)"children", 8, 40);
  trie_insert(&exc, (const uint8_t *)"mice", 4, 50);
  trie_insert(&exc, (const uint8_t *)"brought", 7, 60);

  uint8_t qbuf[24];
  rng = 0x872cafe99887766ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    size_t id = (size_t)(rng % N_LEMMAS);
    size_t wlen = vlen[id];
    memcpy(qbuf, vchars + voff[id], wlen);
    size_t qlen = wlen;
    size_t infl = q % 7;
    if (infl == 0 && qbuf[qlen - 1] == 'y') { qbuf[qlen - 1] = 'i'; qbuf[qlen] = 'e'; qbuf[qlen + 1] = 's'; qlen += 2; }
    else if (infl == 1 && qbuf[qlen - 1] == 'f') { qbuf[qlen - 1] = 'v'; qbuf[qlen] = 'e'; qbuf[qlen + 1] = 's'; qlen += 2; }
    else if (infl == 2) { if (qbuf[qlen - 1] == 'e') qlen--; qbuf[qlen] = 'i'; qbuf[qlen + 1] = 'n'; qbuf[qlen + 2] = 'g'; qlen += 3; }
    else if (infl == 3) { if (qbuf[qlen - 1] == 'e') qbuf[qlen++] = 'd'; else { qbuf[qlen++] = 'e'; qbuf[qlen++] = 'd'; } }
    else if (infl == 4) { qbuf[qlen++] = 's'; }
    else if (infl == 5) { qbuf[qlen++] = 'e'; qbuf[qlen++] = 's'; qbuf[qlen++] = 't'; }
    int32_t res = lemmatize(&trie, &exc, qbuf, qlen);
    checksum = fnv_mix(checksum, (uint64_t)(int64_t)res ^ (uint64_t)qlen);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0436_morph_lemmatizer_trie checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(vchars); free(vlen); free(voff);
  free(exc.lemma_id); free(exc.child); free(trie.lemma_id); free(trie.child);
  return 0;
}
