#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_NODES = 8192, ACCOUNTS = 2048, ROUNDS = 6 };
static const uint32_t NONE_NODE = 0xffffffffU;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t rol64(uint64_t x, unsigned k) {
  return k == 0 ? x : ((x << k) | (x >> (64U - k)));
}

static void init_keccak_tables(uint64_t *restrict rc, uint32_t *restrict rho,
                               size_t *restrict pi) {
  uint32_t lfsr = 1;
  for (size_t r = 0; r < 24; r++) {
    uint64_t c = 0;
    for (unsigned j = 0; j < 7; j++) {
      uint32_t bit = lfsr & 1U;
      uint32_t hi = (lfsr >> 7) & 1U;
      lfsr = ((lfsr << 1) ^ (hi * 0x71U)) & 0xffU;
      if (bit) c |= (1ULL << ((1ULL << j) - 1ULL));
    }
    rc[r] = c;
  }
  size_t x = 1, y = 0;
  for (size_t t = 0; t < 24; t++) {
    pi[t] = x + 5 * y;
    rho[t] = (uint32_t)(((t + 1) * (t + 2) / 2) % 64);
    size_t nx = y, ny = (2 * x + 3 * y) % 5;
    x = nx; y = ny;
  }
}

static void keccak_f1600(uint64_t *restrict a, const uint64_t *restrict rc,
                         const uint32_t *restrict rho,
                         const size_t *restrict pi) {
  uint64_t bc[5];
  for (size_t r = 0; r < 24; r++) {
    for (size_t x = 0; x < 5; x++) bc[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    for (size_t x = 0; x < 5; x++) {
      uint64_t d = bc[(x + 4) % 5] ^ rol64(bc[(x + 1) % 5], 1);
      a[x] ^= d; a[x + 5] ^= d; a[x + 10] ^= d; a[x + 15] ^= d; a[x + 20] ^= d;
    }
    uint64_t cur = a[1];
    for (size_t t = 0; t < 24; t++) {
      size_t j = pi[t];
      uint64_t next = a[j];
      a[j] = rol64(cur, rho[t]);
      cur = next;
    }
    for (size_t row = 0; row < 5; row++) {
      size_t b = row * 5;
      uint64_t t0 = a[b], t1 = a[b + 1], t2 = a[b + 2], t3 = a[b + 3], t4 = a[b + 4];
      a[b] = t0 ^ ((~t1) & t2);
      a[b + 1] = t1 ^ ((~t2) & t3);
      a[b + 2] = t2 ^ ((~t3) & t4);
      a[b + 3] = t3 ^ ((~t4) & t0);
      a[b + 4] = t4 ^ ((~t0) & t1);
    }
    a[0] ^= rc[r];
  }
}

static void trie_insert(uint32_t *restrict children, uint8_t *restrict kind,
                        uint64_t *restrict leaf_key, uint64_t *restrict leaf_val,
                        size_t *restrict node_cnt, uint64_t key, uint64_t val) {
  size_t cur = 0;
  for (size_t depth = 0; depth < 16; depth++) {
    size_t nib = (size_t)((key >> (60 - depth * 4)) & 15ULL);
    size_t slot = cur * 16 + nib;
    uint32_t ch = children[slot];
    if (ch == NONE_NODE) {
      size_t nid = *node_cnt;
      if (nid >= MAX_NODES) return;
      *node_cnt = nid + 1;
      kind[nid] = 1;
      leaf_key[nid] = key;
      leaf_val[nid] = val;
      children[slot] = (uint32_t)nid;
      return;
    }
    size_t ci = (size_t)ch & (MAX_NODES - 1);
    if (kind[ci] == 1) {
      if (leaf_key[ci] == key) { leaf_val[ci] = val; return; }
      uint64_t old_k = leaf_key[ci], old_v = leaf_val[ci];
      kind[ci] = 2; leaf_val[ci] = 0;
      for (size_t z = 0; z < 16; z++) children[ci * 16 + z] = NONE_NODE;
      size_t next_d = depth + 1;
      if (next_d < 16) {
        size_t onib = (size_t)((old_k >> (60 - next_d * 4)) & 15ULL);
        size_t lnid = *node_cnt;
        if (lnid >= MAX_NODES) return;
        *node_cnt = lnid + 1;
        kind[lnid] = 1; leaf_key[lnid] = old_k; leaf_val[lnid] = old_v;
        children[ci * 16 + onib] = (uint32_t)lnid;
      }
      cur = ci;
    } else {
      cur = ci;
    }
  }
}

int main(void) {
  uint64_t rc[24]; uint32_t rho[24]; size_t pi[24];
  init_keccak_tables(rc, rho, pi);
  uint32_t *children = (uint32_t *)malloc(MAX_NODES * 16 * sizeof(uint32_t));
  uint8_t *kind = (uint8_t *)calloc(MAX_NODES, 1);
  uint64_t *leaf_key = (uint64_t *)calloc(MAX_NODES, sizeof(uint64_t));
  uint64_t *leaf_val = (uint64_t *)calloc(MAX_NODES, sizeof(uint64_t));
  uint64_t *hashes = (uint64_t *)calloc(MAX_NODES * 4, sizeof(uint64_t));
  uint64_t keys[ACCOUNTS], vals[ACCOUNTS];
  uint64_t rng = 0x17900771e0000001ULL;
  for (size_t i = 0; i < ACCOUNTS; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; keys[i] = rng;
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; vals[i] = rng;
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    for (size_t i = 0; i < 16; i++) children[i] = NONE_NODE;
    kind[0] = 2; leaf_val[0] = 0;
    size_t node_cnt = 1;
    for (size_t i = 0; i < ACCOUNTS; i++) {
      trie_insert(children, kind, leaf_key, leaf_val, &node_cnt, keys[i], vals[i] + r * 997ULL);
    }
    uint64_t st[25];
    for (size_t idx = node_cnt; idx > 0; idx--) {
      size_t id = idx - 1;
      memset(st, 0, sizeof(st));
      if (kind[id] == 1) {
        st[0] = 0x20; st[1] = leaf_key[id]; st[2] = leaf_val[id];
        st[3] = 0x01; st[16] = 0x8000000000000000ULL;
        keccak_f1600(st, rc, rho, pi);
        memcpy(hashes + id * 4, st, 4 * sizeof(uint64_t));
      } else if (kind[id] == 2) {
        for (size_t nib = 0; nib < 16; nib++) {
          uint32_t ch = children[id * 16 + nib];
          if (ch != NONE_NODE) {
            size_t ci = (size_t)ch & (MAX_NODES - 1);
            st[nib] = hashes[ci * 4] ^ rol64(hashes[ci * 4 + 1], 13) ^
                      rol64(hashes[ci * 4 + 2], 29) ^ rol64(hashes[ci * 4 + 3], 47);
          }
        }
        st[16] = leaf_val[id] ^ 0x8000000000000001ULL;
        keccak_f1600(st, rc, rho, pi);
        memcpy(hashes + id * 4, st, 4 * sizeof(uint64_t));
      }
    }
    acc = (acc ^ hashes[0] ^ hashes[1] ^ hashes[2] ^ hashes[3] ^ (uint64_t)node_cnt) *
          0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0083_merkle_patricia_trie checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(children); free(kind); free(leaf_key); free(leaf_val); free(hashes);
  return 0;
}
