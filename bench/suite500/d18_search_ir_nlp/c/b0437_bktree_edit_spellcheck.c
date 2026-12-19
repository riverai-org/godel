#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_DICT = 4096, MAX_DIST = 16, N_QUERIES = 64 };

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

static size_t edit_distance(const uint8_t *restrict a, size_t na, const uint8_t *restrict b, size_t nb) {
  uint8_t prev[20], curr[20];
  for (size_t j = 0; j <= nb; j++) prev[j] = (uint8_t)j;
  for (size_t i = 1; i <= na; i++) {
    curr[0] = (uint8_t)i;
    uint8_t ca = a[i - 1];
    for (size_t j = 1; j <= nb; j++) {
      uint8_t mn = (uint8_t)(prev[j] + 1);
      uint8_t ins = (uint8_t)(curr[j - 1] + 1);
      uint8_t sub = (uint8_t)(prev[j - 1] + (ca != b[j - 1]));
      if (ins < mn) mn = ins;
      if (sub < mn) mn = sub;
      curr[j] = mn;
    }
    memcpy(prev, curr, nb + 1);
  }
  return prev[nb];
}

typedef struct {
  uint32_t *word_off;
  uint8_t *word_len;
  uint8_t *chars;
  int32_t *children;
} BkTree;

static BkTree build_bk(size_t n_dict, uint64_t seed) {
  BkTree t;
  t.word_off = (uint32_t *)malloc(n_dict * sizeof(uint32_t));
  t.word_len = (uint8_t *)malloc(n_dict);
  t.chars = (uint8_t *)malloc(n_dict * 16);
  t.children = (int32_t *)malloc(n_dict * MAX_DIST * sizeof(int32_t));
  memset(t.children, -1, n_dict * MAX_DIST * sizeof(int32_t));
  size_t c_used = 0;
  uint64_t rng = seed;

  for (size_t i = 0; i < n_dict; i++) {
    t.word_off[i] = (uint32_t)c_used;
    rng = splitmix64(rng);
    size_t wl = 7 + (size_t)(rng & 3ULL);
    t.word_len[i] = (uint8_t)wl;
    if (i >= 16 && (i & 3) == 0) {
      size_t src = i - 13;
      size_t sl = t.word_len[src];
      t.word_len[i] = (uint8_t)sl;
      memcpy(t.chars + c_used, t.chars + t.word_off[src], sl);
      size_t mp = (size_t)((rng >> 8) % sl);
      t.chars[c_used + mp] = (uint8_t)('a' + ((rng >> 16) % 26ULL));
      c_used += sl;
    } else {
      for (size_t k = 0; k < wl; k++) { rng = splitmix64(rng); t.chars[c_used++] = (uint8_t)('a' + (rng % 26ULL)); }
    }
    if (i > 0) {
      const uint8_t *wi = t.chars + t.word_off[i];
      size_t wil = t.word_len[i];
      size_t cur = 0;
      for (;;) {
        size_t d = edit_distance(wi, wil, t.chars + t.word_off[cur], t.word_len[cur]);
        if (d == 0) break;
        if (d >= MAX_DIST) d = MAX_DIST - 1;
        size_t slot = cur * MAX_DIST + d;
        if (t.children[slot] == -1) { t.children[slot] = (int32_t)i; break; }
        cur = (size_t)t.children[slot];
      }
    }
  }
  return t;
}

static uint64_t query_bk(const BkTree *restrict t, const uint8_t *restrict pat, size_t plen,
                         size_t radius, size_t *restrict stack) {
  size_t sp = 0;
  stack[sp++] = 0;
  uint64_t hits = 0, visited = 0, mix = 0xcbf29ce484222325ULL;
  while (sp > 0) {
    size_t node = stack[--sp];
    visited++;
    size_t d = edit_distance(pat, plen, t->chars + t->word_off[node], t->word_len[node]);
    if (d <= radius) {
      hits++;
      mix = fnv_mix(mix, ((uint64_t)node << 4) | d);
    }
    size_t lo = (d > radius) ? (d - radius) : 1;
    size_t hi = (d + radius < MAX_DIST) ? (d + radius) : (MAX_DIST - 1);
    const int32_t *restrict ch = t->children + node * MAX_DIST;
    for (size_t k = lo; k <= hi; k++) {
      if (ch[k] != -1) stack[sp++] = (size_t)ch[k];
    }
  }
  return fnv_mix(mix, hits) ^ visited;
}

int main(void) {
  BkTree tree = build_bk(N_DICT, 0x8730123456789abcULL);
  size_t *stack = (size_t *)malloc(N_DICT * sizeof(size_t));
  uint8_t qbuf[16];
  uint64_t rng = 0x873deadbeef1234ULL, checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    size_t src = (size_t)(rng % N_DICT);
    size_t sl = tree.word_len[src];
    memcpy(qbuf, tree.chars + tree.word_off[src], sl);
    size_t p0 = (size_t)((rng >> 8) % sl);
    qbuf[p0] = (uint8_t)('a' + (((qbuf[p0] - 'a') + 1U) % 26U));
    size_t ql = sl;
    if ((q & 1) == 0 && ql > 5) {
      size_t p1 = (size_t)((rng >> 16) % (ql - 1));
      memmove(qbuf + p1, qbuf + p1 + 1, ql - 1 - p1);
      ql--;
    }
    size_t radius = ((q % 3) == 0) ? 1 : 2;
    checksum = fnv_mix(checksum, query_bk(&tree, qbuf, ql, radius, stack));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0437_bktree_edit_spellcheck checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(stack); free(tree.children); free(tree.chars); free(tree.word_len); free(tree.word_off);
  return 0;
}
