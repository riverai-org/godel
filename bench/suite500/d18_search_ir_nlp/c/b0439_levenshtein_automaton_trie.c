#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPHA = 26, N_WORDS = 4096, MAX_WLEN = 14, MAX_D = 2, N_QUERIES = 320 };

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
  int32_t *first_child;
  int32_t *next_sib;
  uint8_t *edge_ch;
  int32_t *word_id;
  size_t n_nodes;
} FuzzyTrie;

static FuzzyTrie trie_new(size_t cap) {
  FuzzyTrie t;
  t.first_child = (int32_t *)malloc(cap * sizeof(int32_t));
  t.next_sib = (int32_t *)malloc(cap * sizeof(int32_t));
  t.edge_ch = (uint8_t *)calloc(cap, 1);
  t.word_id = (int32_t *)malloc(cap * sizeof(int32_t));
  memset(t.first_child, -1, cap * sizeof(int32_t));
  memset(t.next_sib, -1, cap * sizeof(int32_t));
  memset(t.word_id, -1, cap * sizeof(int32_t));
  t.n_nodes = 1;
  return t;
}

static void trie_insert(FuzzyTrie *restrict t, const uint8_t *restrict w, size_t n, int32_t id) {
  size_t node = 0;
  for (size_t i = 0; i < n; i++) {
    uint8_t c = w[i];
    int32_t found = -1;
    for (int32_t ch = t->first_child[node]; ch != -1; ch = t->next_sib[ch]) {
      if (t->edge_ch[ch] == c) { found = ch; break; }
    }
    if (found == -1) {
      size_t nid = t->n_nodes++;
      t->edge_ch[nid] = c;
      t->next_sib[nid] = t->first_child[node];
      t->first_child[node] = (int32_t)nid;
      node = nid;
    } else node = (size_t)found;
  }
  t->word_id[node] = id;
}

static void dfs_damerau(const FuzzyTrie *restrict t, size_t node, size_t depth, uint8_t prev_ch,
                        const uint8_t *restrict pat, size_t m, uint8_t *restrict rows, size_t stride,
                        uint64_t *restrict hits_io, uint64_t *restrict mix_io) {
  int32_t wid = t->word_id[node];
  const uint8_t *cur = rows + depth * stride;
  if (wid >= 0 && cur[m] <= MAX_D) {
    (*hits_io)++;
    *mix_io ^= (((uint64_t)wid << 4) | cur[m]);
  }
  if (depth + 1 >= MAX_WLEN) return;
  uint8_t *nxt = rows + (depth + 1) * stride;
  const uint8_t *prv = (depth > 0) ? (rows + (depth - 1) * stride) : rows;
  for (int32_t ch = t->first_child[node]; ch != -1; ch = t->next_sib[ch]) {
    uint8_t c = t->edge_ch[ch];
    nxt[0] = (uint8_t)(depth + 1);
    uint8_t rmin = nxt[0];
    for (size_t j = 1; j <= m; j++) {
      uint8_t pj = pat[j - 1];
      uint8_t v = (uint8_t)(cur[j] + 1);
      uint8_t ins = (uint8_t)(nxt[j - 1] + 1);
      uint8_t sub = (uint8_t)(cur[j - 1] + (c != pj));
      if (ins < v) v = ins;
      if (sub < v) v = sub;
      if (depth > 0 && j > 1 && c == pat[j - 2] && prev_ch == pj) {
        uint8_t tr = (uint8_t)(prv[j - 2] + 1);
        if (tr < v) v = tr;
      }
      nxt[j] = v;
      if (v < rmin) rmin = v;
    }
    if (rmin <= MAX_D) {
      dfs_damerau(t, (size_t)ch, depth + 1, c, pat, m, rows, stride, hits_io, mix_io);
    }
  }
}

int main(void) {
  FuzzyTrie trie = trie_new(N_WORDS * 10);
  uint32_t *woff = (uint32_t *)malloc(N_WORDS * sizeof(uint32_t));
  uint8_t *wlen = (uint8_t *)malloc(N_WORDS);
  uint8_t *chars = (uint8_t *)malloc(N_WORDS * 12);
  size_t used = 0;
  uint64_t rng = 0x8760123456789abcULL;

  for (size_t w = 0; w < N_WORDS; w++) {
    woff[w] = (uint32_t)used;
    rng = splitmix64(rng);
    size_t wl = 7 + (size_t)(rng & 3ULL);
    wlen[w] = (uint8_t)wl;
    for (size_t k = 0; k < wl; k++) {
      rng = splitmix64(rng);
      chars[used++] = (k < 2) ? (uint8_t)('a' + (rng & 7ULL)) : (uint8_t)('a' + (rng % 26ULL));
    }
    trie_insert(&trie, chars + woff[w], wl, (int32_t)w);
  }

  uint8_t rows[MAX_WLEN * 20];
  uint8_t qbuf[16];
  rng = 0x876cafe11223344ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    size_t src = (size_t)(rng % N_WORDS);
    size_t wl = wlen[src];
    memcpy(qbuf, chars + woff[src], wl);
    size_t p = (size_t)((rng >> 8) % (wl - 1));
    uint8_t tmp = qbuf[p]; qbuf[p] = qbuf[p + 1]; qbuf[p + 1] = tmp;
    if ((q & 1) == 0) {
      size_t p2 = (p + 3) % wl;
      qbuf[p2] = (uint8_t)('a' + (((qbuf[p2] - 'a') + 2U) % 26U));
    }
    size_t stride = wl + 1;
    for (size_t j = 0; j < stride; j++) rows[j] = (uint8_t)j;
    uint64_t hits = 0, mix = 0;
    dfs_damerau(&trie, 0, 0, 0, qbuf, wl, rows, stride, &hits, &mix);
    checksum = fnv_mix(checksum, (hits << 24) ^ mix);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0439_levenshtein_automaton_trie checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(chars); free(wlen); free(woff);
  free(trie.word_id); free(trie.edge_ch); free(trie.next_sib); free(trie.first_child);
  return 0;
}
