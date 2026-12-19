#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DEPTH = 256, PROOFS = 80 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t ror32(uint32_t x, unsigned k) {
  return (x >> k) | (x << (32U - k));
}

static int is_prime(uint64_t n) {
  if (n < 2) return 0;
  for (uint64_t d = 2; d * d <= n; d++) {
    if (n % d == 0) return 0;
  }
  return 1;
}

static void fill_primes(uint64_t *restrict out, size_t count) {
  size_t found = 0;
  for (uint64_t cand = 2; found < count; cand++) {
    if (is_prime(cand)) out[found++] = cand;
  }
}

static uint32_t frac_sqrt32(uint64_t p) {
  uint64_t ip = 1;
  while ((ip + 1) * (ip + 1) <= p) ip++;
  uint64_t lo = 0, hi = 0x100000000ULL;
  for (int i = 0; i < 32; i++) {
    uint64_t mid = (lo + hi) >> 1;
    __uint128_t full = ((__uint128_t)ip << 32) | mid;
    if ((uint64_t)((full * full) >> 64) < p) lo = mid;
    else hi = mid;
  }
  return (uint32_t)lo;
}

static uint32_t frac_cbrt32(uint64_t p) {
  uint64_t ip = 1;
  while ((ip + 1) * (ip + 1) * (ip + 1) <= p) ip++;
  uint64_t lo = 0, hi = 0x100000000ULL;
  for (int i = 0; i < 32; i++) {
    uint64_t mid = (lo + hi) >> 1;
    uint64_t x = (ip << 32) | mid;
    uint64_t a = (uint64_t)(((__uint128_t)x * x) >> 32);
    uint64_t int_part = (uint64_t)(((__uint128_t)a * x) >> 32);
    if (int_part < p) lo = mid;
    else hi = mid;
  }
  return (uint32_t)lo;
}

static void sha256_block(uint32_t *restrict st, const uint32_t *restrict w_in,
                         const uint32_t *restrict ktab) {
  uint32_t w[64];
  memcpy(w, w_in, 16 * sizeof(uint32_t));
  for (size_t i = 16; i < 64; i++) {
    uint32_t w15 = w[i - 15], w2 = w[i - 2];
    uint32_t s0 = ror32(w15, 7) ^ ror32(w15, 18) ^ (w15 >> 3);
    uint32_t s1 = ror32(w2, 17) ^ ror32(w2, 19) ^ (w2 >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
  uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
  for (size_t i = 0; i < 64; i++) {
    uint32_t s1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + s1 + ch + ktab[i] + w[i];
    uint32_t s0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = s0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  st[0] += a; st[1] += b; st[2] += c; st[3] += d;
  st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static inline void hash_pair(const uint32_t *restrict h0,
                             const uint32_t *restrict ktab,
                             const uint32_t *restrict left,
                             const uint32_t *restrict right,
                             uint32_t *restrict out) {
  uint32_t st[8];
  memcpy(st, h0, sizeof(st));
  uint32_t b1[16];
  memcpy(b1, left, 8 * sizeof(uint32_t));
  memcpy(b1 + 8, right, 8 * sizeof(uint32_t));
  sha256_block(st, b1, ktab);
  uint32_t b2[16] = {0x80000000U, 0, 0, 0, 0, 0, 0, 0,
                     0, 0, 0, 0, 0, 0, 0, 512U};
  sha256_block(st, b2, ktab);
  memcpy(out, st, sizeof(st));
}

static void smt_compute_root(const uint32_t *restrict h0,
                             const uint32_t *restrict ktab,
                             const uint64_t *restrict key,
                             const uint32_t *restrict leaf,
                             const uint32_t *restrict siblings,
                             uint32_t *restrict root) {
  uint32_t cur[8], next[8];
  memcpy(cur, leaf, sizeof(cur));
  for (size_t lvl = 0; lvl < DEPTH; lvl++) {
    size_t bit_idx = DEPTH - 1 - lvl;
    uint64_t dir = (key[bit_idx >> 6] >> (bit_idx & 63)) & 1ULL;
    const uint32_t *sib = siblings + lvl * 8;
    if (dir == 0) hash_pair(h0, ktab, cur, sib, next);
    else hash_pair(h0, ktab, sib, cur, next);
    memcpy(cur, next, sizeof(cur));
  }
  memcpy(root, cur, sizeof(cur));
}

int main(void) {
  uint64_t primes[64];
  fill_primes(primes, 64);
  uint32_t h0[8], ktab[64];
  for (size_t i = 0; i < 8; i++) h0[i] = frac_sqrt32(primes[i]);
  for (size_t i = 0; i < 64; i++) ktab[i] = frac_cbrt32(primes[i]);
  uint32_t *defaults = (uint32_t *)calloc((DEPTH + 1) * 8, sizeof(uint32_t));
  uint32_t *siblings = (uint32_t *)calloc(DEPTH * 8, sizeof(uint32_t));
  uint64_t key[4];
  uint32_t leaf[8], root1[8], root2[8];
  uint64_t t0 = clock_ns();
  for (size_t lvl = 0; lvl < DEPTH; lvl++) {
    hash_pair(h0, ktab, defaults + lvl * 8, defaults + lvl * 8, defaults + (lvl + 1) * 8);
  }
  memcpy(siblings, defaults, DEPTH * 8 * sizeof(uint32_t));
  uint64_t rng = 0x1805372560000001ULL;
  uint64_t acc = 0xcbf29ce484222325ULL;
  for (size_t p = 0; p < PROOFS; p++) {
    for (size_t k = 0; k < 4; k++) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      key[k] = rng;
    }
    for (size_t k = 0; k < 8; k++) leaf[k] = (uint32_t)(p * 37 + k * 13) ^ (uint32_t)rng;
    if (p > 0 && (p & 3U) == 0U) {
      memcpy(siblings + (p % DEPTH) * 8, root1, 8 * sizeof(uint32_t));
    }
    smt_compute_root(h0, ktab, key, leaf, siblings, root1);
    smt_compute_root(h0, ktab, key, leaf, siblings, root2);
    uint64_t ok = (memcmp(root1, root2, sizeof(root1)) == 0) ? 1ULL : 0ULL;
    uint64_t w = ((uint64_t)root1[0] << 32) | (uint64_t)root1[7];
    acc = (acc ^ w ^ ok) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0084_sparse_merkle_tree_256 checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(defaults); free(siblings);
  return 0;
}
