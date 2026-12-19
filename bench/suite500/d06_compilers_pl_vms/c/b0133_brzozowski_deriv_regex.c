#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPH = 8, MAX_RE = 4096, HT_CAP = 8192, HT_MASK = 8191 };
enum { RE_ZERO = 0, RE_EPS = 1, RE_CHAR = 2, RE_CAT = 3, RE_ALT = 4, RE_STAR = 5, RE_AND = 6 };
static const uint16_t EMPTY16 = 0xffffU;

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

typedef struct { uint8_t tag, nullable; uint16_t a, b; } ReNode;

typedef struct {
  ReNode nodes[MAX_RE];
  size_t n_nodes;
  uint64_t ht_key[HT_CAP];
  uint16_t ht_val[HT_CAP];
  uint16_t memo[MAX_RE * ALPH];
  uint16_t id_zero, id_eps;
  uint8_t corpus[4096];
} Brzozowski;

static uint16_t bz_intern(Brzozowski *restrict z, uint8_t tag, uint16_t a, uint16_t b, uint8_t nu) {
  uint64_t key = ((uint64_t)tag << 32) | ((uint64_t)a << 16) | (uint64_t)b;
  size_t slot = (size_t)((key * 0x9e3779b97f4a7c15ULL) >> 51) & HT_MASK;
  for (;;) {
    uint16_t cur = z->ht_val[slot];
    if (cur == EMPTY16) {
      if (z->n_nodes >= MAX_RE) return z->id_zero;
      uint16_t id = (uint16_t)z->n_nodes++;
      z->nodes[id] = (ReNode){tag, nu, a, b};
      z->ht_key[slot] = key;
      z->ht_val[slot] = id;
      return id;
    }
    if (z->ht_key[slot] == key) return cur;
    slot = (slot + 1) & HT_MASK;
  }
}

static void bz_reset(Brzozowski *restrict z) {
  z->n_nodes = 0;
  memset(z->ht_val, 0xff, sizeof(z->ht_val));
  memset(z->memo, 0xff, sizeof(z->memo));
  z->id_zero = bz_intern(z, RE_ZERO, 0, 0, 0);
  z->id_eps = bz_intern(z, RE_EPS, 0, 0, 1);
}

static inline uint16_t re_char(Brzozowski *restrict z, uint8_t m) {
  return m == 0 ? z->id_zero : bz_intern(z, RE_CHAR, m, 0, 0);
}
static inline uint16_t re_cat(Brzozowski *restrict z, uint16_t a, uint16_t b) {
  if (a == z->id_zero || b == z->id_zero) return z->id_zero;
  if (a == z->id_eps) return b;
  if (b == z->id_eps) return a;
  uint8_t nu = (z->nodes[a].nullable && z->nodes[b].nullable) ? 1 : 0;
  return bz_intern(z, RE_CAT, a, b, nu);
}
static inline uint16_t re_alt(Brzozowski *restrict z, uint16_t a0, uint16_t b0) {
  if (a0 == z->id_zero) return b0;
  if (b0 == z->id_zero || a0 == b0) return a0;
  uint16_t a = a0 < b0 ? a0 : b0, b = a0 < b0 ? b0 : a0;
  uint8_t nu = (z->nodes[a].nullable || z->nodes[b].nullable) ? 1 : 0;
  return bz_intern(z, RE_ALT, a, b, nu);
}
static inline uint16_t re_and(Brzozowski *restrict z, uint16_t a0, uint16_t b0) {
  if (a0 == z->id_zero || b0 == z->id_zero) return z->id_zero;
  if (a0 == b0) return a0;
  uint16_t a = a0 < b0 ? a0 : b0, b = a0 < b0 ? b0 : a0;
  uint8_t nu = (z->nodes[a].nullable && z->nodes[b].nullable) ? 1 : 0;
  return bz_intern(z, RE_AND, a, b, nu);
}
static inline uint16_t re_star(Brzozowski *restrict z, uint16_t a) {
  if (a == z->id_zero || a == z->id_eps) return z->id_eps;
  if (z->nodes[a].tag == RE_STAR) return a;
  return bz_intern(z, RE_STAR, a, 0, 1);
}

static uint16_t bz_deriv(Brzozowski *restrict z, uint16_t id, size_t ch, size_t depth) {
  if (depth == 0) return z->id_zero;
  size_t midx = (size_t)id * ALPH + ch;
  uint16_t cached = z->memo[midx];
  if (cached != EMPTY16) return cached;
  ReNode nd = z->nodes[id];
  uint16_t res;
  if (nd.tag == RE_ZERO || nd.tag == RE_EPS) res = z->id_zero;
  else if (nd.tag == RE_CHAR) res = (nd.a & (1U << ch)) ? z->id_eps : z->id_zero;
  else if (nd.tag == RE_CAT) {
    uint16_t p1 = re_cat(z, bz_deriv(z, nd.a, ch, depth - 1), nd.b);
    res = z->nodes[nd.a].nullable ? re_alt(z, p1, bz_deriv(z, nd.b, ch, depth - 1)) : p1;
  } else if (nd.tag == RE_ALT) {
    res = re_alt(z, bz_deriv(z, nd.a, ch, depth - 1), bz_deriv(z, nd.b, ch, depth - 1));
  } else if (nd.tag == RE_AND) {
    res = re_and(z, bz_deriv(z, nd.a, ch, depth - 1), bz_deriv(z, nd.b, ch, depth - 1));
  } else {
    res = re_cat(z, bz_deriv(z, nd.a, ch, depth - 1), id);
  }
  z->memo[midx] = res;
  return res;
}

static uint64_t bz_run_round(Brzozowski *restrict z, size_t variant) {
  bz_reset(z);
  uint16_t any_ch = re_star(z, re_char(z, 0xff));
  uint8_t m0 = (uint8_t)((1U << (variant & 7U)) | (1U << ((variant + 1) & 7U)));
  uint8_t m1 = (uint8_t)((1U << ((variant + 2) & 7U)) | (1U << ((variant + 3) & 7U)));
  uint8_t m2 = (uint8_t)((1U << ((variant + 4) & 7U)) | (1U << ((variant + 5) & 7U)));
  uint8_t m3 = (uint8_t)(1U << ((variant + 6) & 7U));
  uint16_t p1 = re_cat(z, any_ch, re_cat(z, re_char(z, m0), re_cat(z, re_star(z, re_char(z, m1)), re_char(z, m2))));
  uint16_t p2 = re_cat(z, any_ch, re_cat(z, re_char(z, (uint8_t)(m1 | m3)), re_char(z, (uint8_t)(m2 | m0))));
  uint16_t p3 = re_cat(z, any_ch, re_cat(z, re_char(z, (uint8_t)(m0 | m2)), re_cat(z, re_char(z, m1), re_char(z, (uint8_t)(m3 | m2)))));
  uint16_t root = re_alt(z, re_and(z, p1, p2), p3);

  uint16_t st = root;
  uint64_t matches = 0, h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < 4096; i++) {
    st = bz_deriv(z, st, z->corpus[i], 48);
    if (z->nodes[st].nullable) matches++;
    h = (h ^ (uint64_t)st) * 0x100000001b3ULL;
    if ((i & 63U) == 63U) st = root;
  }
  uint64_t null_cnt = 0;
  for (size_t i = 0; i < z->n_nodes; i++) if (z->nodes[i].nullable) null_cnt++;
  return h ^ (matches * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)z->n_nodes << 16) ^ null_cnt;
}

int main(void) {
  Brzozowski *bz = (Brzozowski *)calloc(1, sizeof(Brzozowski));
  uint64_t rng = 0x281b702000000281ULL;
  for (size_t i = 0; i < 4096; i++) { rng = splitmix64(rng); bz->corpus[i] = (uint8_t)(rng & 7ULL); }
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0x517cc1b727220a95ULL;
  for (size_t round = 0; round < 640; round++) {
    checksum = (checksum ^ bz_run_round(bz, round)) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0133_brzozowski_deriv_regex checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(bz);
  return 0;
}
