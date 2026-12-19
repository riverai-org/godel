#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_KEYS = 16384, MAX_KEY = 16, REG_SIZE = 65536, REG_MASK = 65535, N_QUERIES = 120000 };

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
  uint8_t ch;
  uint32_t target;
  uint64_t out;
} FstTrans;

typedef struct {
  uint32_t trans_off;
  uint16_t trans_len;
  uint8_t is_final;
  uint64_t final_out;
} FstNode;

typedef struct {
  FstTrans trans[32];
  size_t len;
  uint8_t is_final;
  uint64_t final_out;
} Unfinished;

typedef struct {
  FstNode *nodes;
  size_t n_nodes, node_cap;
  FstTrans *trans;
  size_t n_trans, trans_cap;
  uint64_t *reg_hash;
  int32_t *reg_id;
  Unfinished frontier[MAX_KEY + 2];
  uint8_t prev_key[MAX_KEY];
  size_t prev_len;
} FstBuilder;

static inline uint32_t push_node(FstBuilder *restrict b, const Unfinished *restrict u) {
  if (b->n_trans + u->len > b->trans_cap) {
    b->trans_cap *= 2;
    b->trans = (FstTrans *)realloc(b->trans, b->trans_cap * sizeof(FstTrans));
  }
  uint32_t off = (uint32_t)b->n_trans;
  memcpy(b->trans + off, u->trans, u->len * sizeof(FstTrans));
  b->n_trans += u->len;
  if (b->n_nodes == b->node_cap) {
    b->node_cap *= 2;
    b->nodes = (FstNode *)realloc(b->nodes, b->node_cap * sizeof(FstNode));
  }
  uint32_t nid = (uint32_t)b->n_nodes++;
  b->nodes[nid] = (FstNode){ off, (uint16_t)u->len, u->is_final, u->final_out };
  return nid;
}

static uint32_t freeze_node(FstBuilder *restrict b, size_t depth) {
  Unfinished *u = &b->frontier[depth];
  uint64_t h = fnv_mix(fnv_mix(0xcbf29ce484222325ULL, u->is_final), u->final_out);
  for (size_t i = 0; i < u->len; i++) {
    h = fnv_mix(h, ((uint64_t)u->trans[i].ch << 40) ^ ((uint64_t)u->trans[i].target << 8) ^ u->trans[i].out);
  }
  if (h == 0) h = 1;
  size_t slot = (size_t)splitmix64(h) & REG_MASK;
  for (size_t p = 0; p < 32; p++) {
    uint64_t rh = b->reg_hash[slot];
    if (rh == 0) {
      uint32_t nid = push_node(b, u);
      b->reg_hash[slot] = h;
      b->reg_id[slot] = (int32_t)nid;
      u->len = 0; u->is_final = 0; u->final_out = 0;
      return nid;
    }
    if (rh == h) {
      uint32_t nid = (uint32_t)b->reg_id[slot];
      const FstNode *nd = &b->nodes[nid];
      if (nd->is_final == u->is_final && nd->final_out == u->final_out && nd->trans_len == u->len) {
        const FstTrans *bt = b->trans + nd->trans_off;
        bool eq = true;
        for (size_t i = 0; i < u->len; i++) {
          if (bt[i].ch != u->trans[i].ch || bt[i].target != u->trans[i].target || bt[i].out != u->trans[i].out) {
            eq = false; break;
          }
        }
        if (eq) { u->len = 0; u->is_final = 0; u->final_out = 0; return nid; }
      }
    }
    slot = (slot + 1) & REG_MASK;
  }
  uint32_t nid = push_node(b, u);
  u->len = 0; u->is_final = 0; u->final_out = 0;
  return nid;
}

static void insert_sorted(FstBuilder *restrict b, const uint8_t *restrict key, size_t klen, uint64_t val) {
  size_t min_l = (b->prev_len < klen) ? b->prev_len : klen;
  size_t lcp = 0;
  while (lcp < min_l && b->prev_key[lcp] == key[lcp]) lcp++;
  for (size_t d = b->prev_len; d > lcp; d--) {
    uint32_t fr = freeze_node(b, d);
    Unfinished *pu = &b->frontier[d - 1];
    pu->trans[pu->len - 1].target = fr;
  }
  for (size_t i = lcp; i < klen; i++) {
    Unfinished *u = &b->frontier[i];
    u->trans[u->len++] = (FstTrans){ key[i], 0, 0 };
  }
  b->frontier[klen].is_final = 1;
  b->frontier[klen].final_out = 0;

  uint64_t rem = val;
  for (size_t i = 0; i < lcp; i++) {
    Unfinished *u = &b->frontier[i];
    FstTrans *tr = &u->trans[u->len - 1];
    uint64_t common = (tr->out < rem) ? tr->out : rem;
    uint64_t diff = tr->out - common;
    tr->out = common;
    if (diff > 0) {
      Unfinished *nx = &b->frontier[i + 1];
      for (size_t j = 0; j < nx->len; j++) nx->trans[j].out += diff;
      if (nx->is_final) nx->final_out += diff;
    }
    rem -= common;
  }
  if (lcp < klen) b->frontier[lcp].trans[b->frontier[lcp].len - 1].out = rem;
  else b->frontier[klen].final_out = rem;

  memcpy(b->prev_key, key, klen);
  b->prev_len = klen;
}

static inline bool fst_get(const FstNode *restrict nodes, const FstTrans *restrict trans,
                           uint32_t root, const uint8_t *restrict key, size_t klen, uint64_t *restrict out) {
  uint32_t cur = root;
  uint64_t acc = 0;
  for (size_t i = 0; i < klen; i++) {
    uint8_t c = key[i];
    const FstNode *nd = &nodes[cur];
    const FstTrans *base = trans + nd->trans_off;
    size_t lo = 0, hi = nd->trans_len;
    bool found = false;
    while (lo < hi) {
      size_t mid = lo + ((hi - lo) >> 1);
      if (base[mid].ch == c) { acc += base[mid].out; cur = base[mid].target; found = true; break; }
      else if (base[mid].ch < c) lo = mid + 1;
      else hi = mid;
    }
    if (!found) return false;
  }
  if (!nodes[cur].is_final) return false;
  *out = acc + nodes[cur].final_out;
  return true;
}

static inline void fill_sorted_key(size_t idx, uint8_t *restrict buf) {
  size_t k0 = (idx / 2048) & 7, k1 = (idx / 256) & 7, k2 = (idx / 32) & 7, k3 = (idx / 4) & 7, k4 = idx & 3;
  buf[0] = (uint8_t)('a' + k0); buf[1] = (uint8_t)('a' + k1);
  buf[2] = (uint8_t)('a' + k2); buf[3] = (uint8_t)('a' + k3);
  buf[4] = (uint8_t)('a' + k4); buf[5] = (uint8_t)('a' + ((k1 ^ k3) & 7));
}

int main(void) {
  FstBuilder *b = (FstBuilder *)calloc(1, sizeof(FstBuilder));
  b->node_cap = 32768; b->trans_cap = 65536;
  b->nodes = (FstNode *)malloc(b->node_cap * sizeof(FstNode));
  b->trans = (FstTrans *)malloc(b->trans_cap * sizeof(FstTrans));
  b->reg_hash = (uint64_t *)calloc(REG_SIZE, sizeof(uint64_t));
  b->reg_id = (int32_t *)malloc(REG_SIZE * sizeof(int32_t));
  memset(b->reg_id, -1, REG_SIZE * sizeof(int32_t));

  uint8_t kbuf[6];
  uint64_t t0 = clock_ns();
  for (size_t i = 0; i < N_KEYS; i++) {
    fill_sorted_key(i, kbuf);
    insert_sorted(b, kbuf, 6, (uint64_t)i * 17ULL + (i & 63));
  }
  for (size_t d = b->prev_len; d > 0; d--) {
    uint32_t fr = freeze_node(b, d);
    Unfinished *pu = &b->frontier[d - 1];
    pu->trans[pu->len - 1].target = fr;
  }
  uint32_t root = freeze_node(b, 0);

  uint64_t rng = 0x886feedface0011ULL;
  uint64_t checksum = fnv_mix(0xcbf29ce484222325ULL, b->n_nodes);
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    fill_sorted_key((size_t)(rng % N_KEYS), kbuf);
    if ((q & 7) == 0) kbuf[5] = 'z';
    uint64_t v = 0;
    bool ok = fst_get(b->nodes, b->trans, root, kbuf, 6, &v);
    checksum = fnv_mix(checksum, ok ? v : 0xdeadbeefULL);
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0446_fst_minimal_acyclic_map checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(b->reg_id); free(b->reg_hash); free(b->trans); free(b->nodes); free(b);
  return 0;
}
