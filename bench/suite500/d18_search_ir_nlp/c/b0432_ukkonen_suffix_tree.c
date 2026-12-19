#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPHA = 17, TEXT_LEN = 32768, ROUNDS = 6 };
#define INF_END 0x3fffffffU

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
  uint32_t start;
  uint32_t end;
  int32_t link;
} StNode;

typedef struct {
  StNode *nodes;
  int32_t *child;
  size_t size;
  size_t active_node;
  size_t active_edge;
  size_t active_len;
  size_t remainder;
} SuffixTree;

static SuffixTree st_new(size_t n) {
  size_t cap = n * 2 + 4;
  SuffixTree st;
  st.nodes = (StNode *)malloc(cap * sizeof(StNode));
  st.child = (int32_t *)malloc(cap * ALPHA * sizeof(int32_t));
  memset(st.child, -1, cap * ALPHA * sizeof(int32_t));
  st.nodes[0] = (StNode){ 0, 0, 0 };
  st.size = 1;
  st.active_node = 0;
  st.active_edge = 0;
  st.active_len = 0;
  st.remainder = 0;
  return st;
}

static inline size_t st_edge_len(const SuffixTree *restrict st, size_t node, size_t pos) {
  size_t en = st->nodes[node].end;
  size_t eff = (en > pos + 1) ? (pos + 1) : en;
  return eff - st->nodes[node].start;
}

static inline size_t st_new_node(SuffixTree *restrict st, uint32_t start, uint32_t end) {
  size_t id = st->size++;
  st->nodes[id] = (StNode){ start, end, 0 };
  return id;
}

static void st_extend(SuffixTree *restrict st, const uint8_t *restrict s, size_t pos) {
  st->remainder++;
  int32_t last_new = -1;
  size_t ch = s[pos];
  while (st->remainder > 0) {
    if (st->active_len == 0) st->active_edge = pos;
    size_t edge_ch = s[st->active_edge];
    int32_t nxt = st->child[st->active_node * ALPHA + edge_ch];
    if (nxt == -1) {
      size_t leaf = st_new_node(st, (uint32_t)pos, INF_END);
      st->child[st->active_node * ALPHA + edge_ch] = (int32_t)leaf;
      if (last_new != -1) { st->nodes[last_new].link = (int32_t)st->active_node; last_new = -1; }
    } else {
      size_t nxt_u = (size_t)nxt;
      size_t elen = st_edge_len(st, nxt_u, pos);
      if (st->active_len >= elen) {
        st->active_edge += elen;
        st->active_len -= elen;
        st->active_node = nxt_u;
        continue;
      }
      if (s[st->nodes[nxt_u].start + st->active_len] == (uint8_t)ch) {
        if (last_new != -1 && st->active_node != 0) st->nodes[last_new].link = (int32_t)st->active_node;
        st->active_len++;
        break;
      }
      uint32_t split_end = st->nodes[nxt_u].start + (uint32_t)st->active_len;
      size_t split = st_new_node(st, st->nodes[nxt_u].start, split_end);
      st->child[st->active_node * ALPHA + edge_ch] = (int32_t)split;
      size_t leaf = st_new_node(st, (uint32_t)pos, INF_END);
      st->child[split * ALPHA + ch] = (int32_t)leaf;
      st->nodes[nxt_u].start = split_end;
      st->child[split * ALPHA + s[split_end]] = nxt;
      if (last_new != -1) st->nodes[last_new].link = (int32_t)split;
      last_new = (int32_t)split;
    }
    st->remainder--;
    if (st->active_node == 0 && st->active_len > 0) {
      st->active_len--;
      st->active_edge = pos - st->remainder + 1;
    } else if (st->active_node != 0) {
      st->active_node = (size_t)st->nodes[st->active_node].link;
    }
  }
}

static void st_summarize(const SuffixTree *restrict st, size_t n,
                         uint64_t *restrict leaves_out, uint64_t *restrict lrs_out,
                         uint64_t *restrict chars_out) {
  size_t *stk_n = (size_t *)malloc(st->size * sizeof(size_t));
  size_t *stk_d = (size_t *)malloc(st->size * sizeof(size_t));
  size_t sp = 0;
  stk_n[sp] = 0; stk_d[sp] = 0; sp++;
  uint64_t leaves = 0, max_internal = 0, total_chars = 0;
  while (sp > 0) {
    sp--;
    size_t u = stk_n[sp], depth = stk_d[sp];
    bool has_child = false;
    const int32_t *restrict ch = st->child + u * ALPHA;
    for (size_t c = 0; c < ALPHA; c++) {
      int32_t v = ch[c];
      if (v != -1) {
        has_child = true;
        size_t vu = (size_t)v;
        size_t en = st->nodes[vu].end;
        size_t eff = (en > n) ? n : en;
        size_t elen = eff - st->nodes[vu].start;
        total_chars += elen;
        stk_n[sp] = vu; stk_d[sp] = depth + elen; sp++;
      }
    }
    if (!has_child) leaves++;
    else if (u != 0 && depth > max_internal) max_internal = depth;
  }
  free(stk_d); free(stk_n);
  *leaves_out = leaves; *lrs_out = max_internal; *chars_out = total_chars;
}

static void build_text(uint8_t *restrict s, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    if (i >= 40 && (i & 7) < 4) s[i] = s[i - 37];
    else { rng = splitmix64(rng); s[i] = (uint8_t)(rng & 15ULL); }
  }
  s[n] = 16;
}

int main(void) {
  uint8_t *text = (uint8_t *)malloc(TEXT_LEN + 1);
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    build_text(text, TEXT_LEN, 0x862123456789abcULL ^ ((uint64_t)r * 0xbf58476d1ce4e5b9ULL));
    SuffixTree st = st_new(TEXT_LEN + 1);
    for (size_t i = 0; i <= TEXT_LEN; i++) st_extend(&st, text, i);
    uint64_t leaves = 0, lrs = 0, chars = 0;
    st_summarize(&st, TEXT_LEN + 1, &leaves, &lrs, &chars);
    checksum = fnv_mix(checksum, leaves);
    checksum = fnv_mix(checksum, lrs);
    checksum = fnv_mix(checksum, chars);
    checksum = fnv_mix(checksum, st.size);
    free(st.child); free(st.nodes);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0432_ukkonen_suffix_tree checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(text);
  return 0;
}
