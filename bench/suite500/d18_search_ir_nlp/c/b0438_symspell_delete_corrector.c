#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_DICT = 4096, HT_SIZE = 262144, HT_MASK = 262143, N_QUERIES = 32000 };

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

static inline uint64_t hash_bytes(const uint8_t *restrict s, size_t n) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = fnv_mix(h, s[i]);
  return h == 0 ? 1ULL : h;
}

static size_t damerau_dist(const uint8_t *restrict a, size_t na, const uint8_t *restrict b, size_t nb) {
  uint8_t d[256];
  size_t st = nb + 1;
  for (size_t i = 0; i <= na; i++) d[i * st] = (uint8_t)i;
  for (size_t j = 0; j <= nb; j++) d[j] = (uint8_t)j;
  for (size_t i = 1; i <= na; i++) {
    uint8_t ca = a[i - 1];
    for (size_t j = 1; j <= nb; j++) {
      uint8_t cb = b[j - 1];
      uint8_t mn = (uint8_t)(d[(i - 1) * st + j] + 1);
      uint8_t ins = (uint8_t)(d[i * st + j - 1] + 1);
      uint8_t sub = (uint8_t)(d[(i - 1) * st + j - 1] + (ca != cb));
      if (ins < mn) mn = ins;
      if (sub < mn) mn = sub;
      if (i > 1 && j > 1 && ca == b[j - 2] && a[i - 2] == cb) {
        uint8_t tr = (uint8_t)(d[(i - 2) * st + j - 2] + 1);
        if (tr < mn) mn = tr;
      }
      d[i * st + j] = mn;
    }
  }
  return d[na * st + nb];
}

typedef struct {
  uint32_t *word_off;
  uint8_t *word_len;
  uint32_t *word_freq;
  uint8_t *chars;
  uint64_t *ht_key;
  int32_t *ht_head;
  uint32_t *node_wid;
  int32_t *node_next;
  size_t n_nodes, node_cap;
} SymSpell;

static inline void ss_add_key(SymSpell *restrict ss, uint64_t key, uint32_t wid) {
  size_t slot = (size_t)splitmix64(key) & HT_MASK;
  for (size_t p = 0; p < 32; p++) {
    uint64_t cur = ss->ht_key[slot];
    if (cur == 0 || cur == key) {
      ss->ht_key[slot] = key;
      int32_t head = ss->ht_head[slot];
      if (head >= 0 && ss->node_wid[head] == wid) return;
      if (ss->n_nodes == ss->node_cap) {
        ss->node_cap *= 2;
        ss->node_wid = (uint32_t *)realloc(ss->node_wid, ss->node_cap * sizeof(uint32_t));
        ss->node_next = (int32_t *)realloc(ss->node_next, ss->node_cap * sizeof(int32_t));
      }
      int32_t nid = (int32_t)ss->n_nodes++;
      ss->node_wid[nid] = wid;
      ss->node_next[nid] = head;
      ss->ht_head[slot] = nid;
      return;
    }
    slot = (slot + 1) & HT_MASK;
  }
}

static SymSpell ss_build(size_t n_dict, uint64_t seed) {
  SymSpell ss;
  ss.word_off = (uint32_t *)malloc(n_dict * sizeof(uint32_t));
  ss.word_len = (uint8_t *)malloc(n_dict);
  ss.word_freq = (uint32_t *)malloc(n_dict * sizeof(uint32_t));
  ss.chars = (uint8_t *)malloc(n_dict * 12);
  ss.ht_key = (uint64_t *)calloc(HT_SIZE, sizeof(uint64_t));
  ss.ht_head = (int32_t *)malloc(HT_SIZE * sizeof(int32_t));
  memset(ss.ht_head, -1, HT_SIZE * sizeof(int32_t));
  ss.node_cap = n_dict * 50;
  ss.node_wid = (uint32_t *)malloc(ss.node_cap * sizeof(uint32_t));
  ss.node_next = (int32_t *)malloc(ss.node_cap * sizeof(int32_t));
  ss.n_nodes = 0;

  size_t c_used = 0;
  uint64_t rng = seed;
  uint8_t d1[16], d2[16];
  for (size_t w = 0; w < n_dict; w++) {
    ss.word_off[w] = (uint32_t)c_used;
    rng = splitmix64(rng);
    size_t wl = 6 + (size_t)(rng & 3ULL);
    ss.word_len[w] = (uint8_t)wl;
    ss.word_freq[w] = 10U + (uint32_t)((rng >> 16) & 65535ULL);
    for (size_t k = 0; k < wl; k++) { rng = splitmix64(rng); ss.chars[c_used++] = (uint8_t)('a' + (rng % 26ULL)); }
    const uint8_t *base = ss.chars + ss.word_off[w];
    ss_add_key(&ss, hash_bytes(base, wl), (uint32_t)w);
    for (size_t i = 0; i < wl; i++) {
      size_t p1 = 0;
      for (size_t k = 0; k < wl; k++) if (k != i) d1[p1++] = base[k];
      ss_add_key(&ss, hash_bytes(d1, p1), (uint32_t)w);
      for (size_t j = i; j < p1; j++) {
        size_t p2 = 0;
        for (size_t k = 0; k < p1; k++) if (k != j) d2[p2++] = d1[k];
        ss_add_key(&ss, hash_bytes(d2, p2), (uint32_t)w);
      }
    }
  }
  return ss;
}

static inline void probe_bucket(const SymSpell *restrict ss, uint64_t key,
                                const uint8_t *restrict query, size_t qlen,
                                uint32_t *restrict seen, uint32_t stamp,
                                size_t *restrict best_d, uint32_t *restrict best_f, uint32_t *restrict best_w) {
  size_t slot = (size_t)splitmix64(key) & HT_MASK;
  for (size_t p = 0; p < 32; p++) {
    uint64_t cur = ss->ht_key[slot];
    if (cur == 0) break;
    if (cur == key) {
      size_t walk = 0;
      for (int32_t nid = ss->ht_head[slot]; nid >= 0 && walk < 64; nid = ss->node_next[nid], walk++) {
        uint32_t wid = ss->node_wid[nid];
        if (seen[wid] != stamp) {
          seen[wid] = stamp;
          size_t dist = damerau_dist(query, qlen, ss->chars + ss->word_off[wid], ss->word_len[wid]);
          if (dist <= 2) {
            uint32_t freq = ss->word_freq[wid];
            if (dist < *best_d || (dist == *best_d && freq > *best_f)) {
              *best_d = dist; *best_f = freq; *best_w = wid;
            }
          }
        }
      }
      break;
    }
    slot = (slot + 1) & HT_MASK;
  }
}

static uint64_t ss_lookup(const SymSpell *restrict ss, const uint8_t *restrict query, size_t qlen,
                          uint32_t *restrict seen, uint32_t stamp) {
  size_t best_d = 3;
  uint32_t best_f = 0, best_w = 0xffffffffU;
  probe_bucket(ss, hash_bytes(query, qlen), query, qlen, seen, stamp, &best_d, &best_f, &best_w);
  if (best_d == 0) return best_w;
  uint8_t d1[16], d2[16];
  for (size_t i = 0; i < qlen; i++) {
    size_t p1 = 0;
    for (size_t k = 0; k < qlen; k++) if (k != i) d1[p1++] = query[k];
    probe_bucket(ss, hash_bytes(d1, p1), query, qlen, seen, stamp, &best_d, &best_f, &best_w);
    if (best_d > 1) {
      for (size_t j = i; j < p1; j++) {
        size_t p2 = 0;
        for (size_t k = 0; k < p1; k++) if (k != j) d2[p2++] = d1[k];
        probe_bucket(ss, hash_bytes(d2, p2), query, qlen, seen, stamp, &best_d, &best_f, &best_w);
      }
    }
  }
  return ((uint64_t)best_d << 24) ^ best_w;
}

int main(void) {
  SymSpell ss = ss_build(N_DICT, 0x8740123456789abcULL);
  uint32_t *seen = (uint32_t *)calloc(N_DICT, sizeof(uint32_t));
  uint8_t qbuf[16];
  uint64_t rng = 0x874cafe12345678ULL, checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    rng = splitmix64(rng);
    size_t src = (size_t)(rng % N_DICT);
    size_t wl = ss.word_len[src];
    memcpy(qbuf, ss.chars + ss.word_off[src], wl);
    size_t ql = wl, mode = q % 4;
    if (mode == 0) {
      size_t p = (size_t)((rng >> 8) % ql);
      qbuf[p] = (uint8_t)('a' + (((qbuf[p] - 'a') + 3U) % 26U));
    } else if (mode == 1) {
      size_t p = (size_t)((rng >> 8) % (ql - 1));
      uint8_t tmp = qbuf[p]; qbuf[p] = qbuf[p + 1]; qbuf[p + 1] = tmp;
    } else if (mode == 2) {
      size_t p0 = (size_t)((rng >> 8) % ql), p1 = (p0 + 2) % ql;
      qbuf[p0] = (uint8_t)('a' + (((qbuf[p0] - 'a') + 5U) % 26U));
      qbuf[p1] = (uint8_t)('a' + (((qbuf[p1] - 'a') + 7U) % 26U));
    } else {
      size_t p = (size_t)((rng >> 8) % ql);
      memmove(qbuf + p, qbuf + p + 1, ql - 1 - p);
      ql--;
    }
    checksum = fnv_mix(checksum, ss_lookup(&ss, qbuf, ql, seen, (uint32_t)(q + 1)));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0438_symspell_delete_corrector checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(seen); free(ss.node_next); free(ss.node_wid); free(ss.ht_head);
  free(ss.ht_key); free(ss.chars); free(ss.word_freq); free(ss.word_len); free(ss.word_off);
  return 0;
}
