#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  ALPHA = 26,
  MAX_NODES = 4096,
  NWORDS = 4096,
  MAX_WLEN = 20,
  UNK_ID = 1,
  NO_CHILD = 0,
  ROUNDS = 24
};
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
  uint32_t child[MAX_NODES * ALPHA];
  uint32_t tok_id[MAX_NODES];
  size_t node_count;
  uint32_t next_id;
} WordPieceTrie;

static void trie_insert(WordPieceTrie *t, size_t root, const uint8_t *letters, size_t len) {
  size_t node = root;
  for (size_t i = 0; i < len; i++) {
    size_t edge = node * ALPHA + letters[i];
    uint32_t nxt = t->child[edge];
    if (nxt == NO_CHILD) {
      if (t->node_count >= MAX_NODES) return;
      uint32_t nid = (uint32_t)t->node_count++;
      t->child[edge] = nid;
      node = nid;
    } else {
      node = nxt;
    }
  }
  if (t->tok_id[node] == 0) t->tok_id[node] = t->next_id++;
}

static void trie_init(WordPieceTrie *t, uint64_t seed) {
  memset(t, 0, sizeof(*t));
  t->node_count = 2;
  t->next_id = 10;
  uint8_t buf[8];
  for (size_t c = 0; c < ALPHA; c++) {
    buf[0] = (uint8_t)c;
    trie_insert(t, 0, buf, 1);
    if (c != 25) trie_insert(t, 1, buf, 1);
  }
  uint64_t rng = seed;
  for (size_t i = 0; i < 480; i++) {
    rng = splitmix64(rng);
    size_t root = ((i & 1) == 0) ? 0 : 1;
    size_t len = 2 + ((size_t)rng % 5);
    for (size_t k = 0; k < len; k++) {
      rng = splitmix64(rng);
      buf[k] = (uint8_t)((size_t)rng % 18);
    }
    trie_insert(t, root, buf, len);
  }
}

static size_t tokenize_word(const WordPieceTrie *restrict t, const uint8_t *restrict letters,
                            size_t n, uint32_t *restrict out) {
  size_t start = 0, count = 0;
  while (start < n) {
    size_t node = (start == 0) ? 0 : 1;
    size_t best_end = start;
    uint32_t best_tok = 0;
    for (size_t pos = start; pos < n; pos++) {
      uint32_t nxt = t->child[node * ALPHA + letters[pos]];
      if (nxt == NO_CHILD) break;
      node = nxt;
      if (t->tok_id[node] != 0) {
        best_end = pos + 1;
        best_tok = t->tok_id[node];
      }
    }
    if (best_tok == 0) {
      out[0] = UNK_ID;
      return 1;
    }
    out[count++] = best_tok;
    start = best_end;
  }
  return count;
}

static void init_words(uint8_t *restrict chars, size_t *restrict lens, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t w = 0; w < NWORDS; w++) {
    rng = splitmix64(rng);
    size_t len = 4 + ((size_t)rng % 13);
    lens[w] = len;
    uint8_t *row = chars + w * MAX_WLEN;
    for (size_t k = 0; k < len; k++) {
      rng = splitmix64(rng);
      row[k] = ((rng & 127ULL) == 0ULL) ? 25 : (uint8_t)((size_t)rng % 18);
    }
  }
}

int main(void) {
  WordPieceTrie *trie = (WordPieceTrie *)malloc(sizeof(WordPieceTrie));
  uint8_t *chars = (uint8_t *)calloc(NWORDS * MAX_WLEN, sizeof(uint8_t));
  size_t *lens = (size_t *)calloc(NWORDS, sizeof(size_t));
  uint32_t tok_buf[MAX_WLEN];
  if (!trie || !chars || !lens) return 1;

  trie_init(trie, 0x6820a02d00001234ULL);
  init_words(chars, lens, 0x6820c02000009999ULL);
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    uint64_t total_toks = 0, unk_cnt = 0;
    for (size_t w = 0; w < NWORDS; w++) {
      size_t cnt = tokenize_word(trie, chars + w * MAX_WLEN, lens[w], tok_buf);
      total_toks += cnt;
      if (cnt == 1 && tok_buf[0] == UNK_ID) unk_cnt++;
      if ((w + r) % 7 == 0) {
        for (size_t i = 0; i < cnt; i++) checksum = fnv_u64(checksum, tok_buf[i]);
      }
    }
    checksum = fnv_u64(checksum, total_toks);
    checksum = fnv_u64(checksum, unk_cnt);
    chars[(r * 31) % (NWORDS * MAX_WLEN)] = (uint8_t)(r % 18);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0337_wordpiece_trie_tokenizer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(trie); free(chars); free(lens);
  return 0;
}
