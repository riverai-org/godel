#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPHA = 16, N_PATTERNS = 512, TEXT_LEN = 1048576, DA_CAP = 16384 };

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
  int32_t base[DA_CAP];
  int32_t check[DA_CAP];
  int32_t fail[DA_CAP];
  uint16_t out_cnt[DA_CAP];
  uint32_t out_xor[DA_CAP];
} DoubleArrayAc;

static void daac_build(DoubleArrayAc *restrict da, const uint8_t *restrict pats,
                       const uint32_t *restrict pat_off, const uint8_t *restrict pat_len, size_t n_pats) {
  size_t max_t = n_pats * 10 + 16;
  int32_t *t_child = (int32_t *)malloc(max_t * ALPHA * sizeof(int32_t));
  uint16_t *t_oc = (uint16_t *)calloc(max_t, sizeof(uint16_t));
  uint32_t *t_ox = (uint32_t *)calloc(max_t, sizeof(uint32_t));
  memset(t_child, -1, max_t * ALPHA * sizeof(int32_t));
  size_t t_size = 1;

  for (size_t p = 0; p < n_pats; p++) {
    const uint8_t *s = pats + pat_off[p];
    size_t pl = pat_len[p], u = 0;
    for (size_t k = 0; k < pl; k++) {
      size_t slot = u * ALPHA + s[k];
      int32_t nxt = t_child[slot];
      if (nxt == -1) { nxt = (int32_t)t_size++; t_child[slot] = nxt; }
      u = (size_t)nxt;
    }
    t_oc[u]++;
    t_ox[u] ^= (uint32_t)(p + 1);
  }

  memset(da->base, 0, sizeof(da->base));
  memset(da->check, -1, sizeof(da->check));
  memset(da->fail, 0, sizeof(da->fail));
  memset(da->out_cnt, 0, sizeof(da->out_cnt));
  memset(da->out_xor, 0, sizeof(da->out_xor));
  uint8_t used[DA_CAP] = {0};
  size_t *da_pos = (size_t *)calloc(t_size, sizeof(size_t));
  size_t *q_trie = (size_t *)malloc(t_size * sizeof(size_t));
  used[0] = 1; da->check[0] = 0;
  size_t qh = 0, qt = 0, first_free = 1;
  q_trie[qt++] = 0;

  while (qh < qt) {
    size_t u = q_trie[qh++], du = da_pos[u];
    da->out_cnt[du] = t_oc[u];
    da->out_xor[du] = t_ox[u];
    size_t ch_c[ALPHA], ch_v[ALPHA], nc = 0;
    const int32_t *uc = t_child + u * ALPHA;
    for (size_t c = 0; c < ALPHA; c++) {
      if (uc[c] != -1) { ch_c[nc] = c; ch_v[nc] = (size_t)uc[c]; nc++; }
    }
    if (nc == 0) { da->base[du] = -1; continue; }
    while (first_free < DA_CAP && used[first_free]) first_free++;
    size_t b_cand = (first_free > ch_c[0]) ? (first_free - ch_c[0]) : 1;
    for (; b_cand + ALPHA < DA_CAP; b_cand++) {
      bool ok = true;
      for (size_t k = 0; k < nc; k++) { if (used[b_cand + ch_c[k]]) { ok = false; break; } }
      if (ok) break;
    }
    da->base[du] = (int32_t)b_cand;
    for (size_t k = 0; k < nc; k++) {
      size_t dst = b_cand + ch_c[k];
      used[dst] = 1;
      da->check[dst] = (int32_t)du;
      da_pos[ch_v[k]] = dst;
      q_trie[qt++] = ch_v[k];
    }
  }

  size_t *bfs = (size_t *)malloc(DA_CAP * sizeof(size_t));
  size_t bh = 0, bt = 0;
  if (da->base[0] > 0) {
    for (size_t c = 0; c < ALPHA; c++) {
      size_t dst = (size_t)da->base[0] + c;
      if (dst < DA_CAP && da->check[dst] == 0) { da->fail[dst] = 0; bfs[bt++] = dst; }
    }
  }
  while (bh < bt) {
    size_t u = bfs[bh++];
    int32_t ub = da->base[u];
    if (ub <= 0) continue;
    for (size_t c = 0; c < ALPHA; c++) {
      size_t v = (size_t)ub + c;
      if (v < DA_CAP && da->check[v] == (int32_t)u) {
        size_t f = (size_t)da->fail[u];
        while (f > 0) {
          int32_t fb = da->base[f];
          if (fb > 0 && (size_t)fb + c < DA_CAP && da->check[(size_t)fb + c] == (int32_t)f) break;
          f = (size_t)da->fail[f];
        }
        int32_t fb = da->base[f];
        size_t f_next = (fb > 0 && (size_t)fb + c < DA_CAP && da->check[(size_t)fb + c] == (int32_t)f)
                            ? ((size_t)fb + c) : 0;
        da->fail[v] = (int32_t)f_next;
        da->out_cnt[v] = (uint16_t)(da->out_cnt[v] + da->out_cnt[f_next]);
        da->out_xor[v] ^= da->out_xor[f_next];
        bfs[bt++] = v;
      }
    }
  }
  free(bfs); free(q_trie); free(da_pos); free(t_ox); free(t_oc); free(t_child);
}

static uint64_t daac_scan(const DoubleArrayAc *restrict da, const uint8_t *restrict text, size_t n) {
  size_t state = 0;
  uint64_t matches = 0, digest = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) {
    size_t c = text[i];
    while (state > 0) {
      int32_t b = da->base[state];
      if (b > 0 && (size_t)b + c < DA_CAP && da->check[(size_t)b + c] == (int32_t)state) {
        state = (size_t)b + c;
        break;
      }
      state = (size_t)da->fail[state];
    }
    if (state == 0 && da->base[0] > 0) {
      size_t nxt = (size_t)da->base[0] + c;
      if (nxt < DA_CAP && da->check[nxt] == 0) state = nxt;
    }
    uint16_t oc = da->out_cnt[state];
    if (oc > 0) {
      matches += oc;
      digest = fnv_mix(digest, ((uint64_t)i << 12) ^ da->out_xor[state]);
    }
  }
  return fnv_mix(digest, matches);
}

int main(void) {
  uint8_t *pats = (uint8_t *)malloc(N_PATTERNS * 10);
  uint32_t pat_off[N_PATTERNS];
  uint8_t pat_len[N_PATTERNS];
  size_t used = 0;
  uint64_t rng = 0x8870123456789abcULL;
  for (size_t p = 0; p < N_PATTERNS; p++) {
    pat_off[p] = (uint32_t)used;
    rng = splitmix64(rng);
    size_t pl = 5 + (size_t)(rng & 3ULL);
    pat_len[p] = (uint8_t)pl;
    for (size_t k = 0; k < pl; k++) { rng = splitmix64(rng); pats[used++] = (uint8_t)(rng & 15ULL); }
  }
  uint8_t *text = (uint8_t *)malloc(TEXT_LEN);
  for (size_t i = 0; i < TEXT_LEN; i++) { rng = splitmix64(rng); text[i] = (uint8_t)(rng & 15ULL); }
  for (size_t k = 0; k < 2048; k++) {
    size_t p = k % N_PATTERNS, pl = pat_len[p];
    size_t pos = (k * 499) % (TEXT_LEN - pl);
    memcpy(text + pos, pats + pat_off[p], pl);
  }
  DoubleArrayAc *da = (DoubleArrayAc *)calloc(1, sizeof(DoubleArrayAc));
  uint64_t t0 = clock_ns();
  daac_build(da, pats, pat_off, pat_len, N_PATTERNS);
  uint64_t checksum = daac_scan(da, text, TEXT_LEN);
  uint64_t t1 = clock_ns();
  printf("RESULT b0447_daac_aho_corasick checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(da); free(text); free(pats);
  return 0;
}
