#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0483_bsgs_pollard_kangaroo`): Discrete logarithm mod
   prime `p` via open-addressed Baby-Step Giant-Step and Pollard's Kangaroo
   (tame/wild interval walks). */

enum {
  HT_SIZE = 65536,
  HT_MASK = 65535,
  BSGS_TRIALS = 16,
  KANGAROO_TRIALS = 24
};

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;
static const uint64_t MOD_P = 998244353ULL;
static const uint64_t GEN_G = 3ULL;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static uint64_t pow_mod(uint64_t b, uint64_t e, uint64_t p) {
  uint64_t res = 1ULL;
  b %= p;
  while (e != 0ULL) {
    if (e & 1ULL) res = (res * b) % p;
    b = (b * b) % p;
    e >>= 1;
  }
  return res;
}

typedef struct {
  uint32_t ht_key[HT_SIZE];
  uint32_t ht_val[HT_SIZE];
  uint16_t ht_gen[HT_SIZE];
  uint16_t gen_id;
  uint64_t step_exp[32];
  uint64_t step_pow[32];
} DlogSolver;

static void dlog_init(DlogSolver *restrict d) {
  memset(d->ht_gen, 0, sizeof(d->ht_gen));
  d->gen_id = 0;
  uint64_t s = 1ULL;
  for (size_t i = 0; i < 32; i++) {
    uint64_t jump = ((uint64_t)i * 37ULL + 13ULL) ^ (s & 0x1ffULL);
    uint64_t e = (jump % 4096ULL) + 1ULL;
    d->step_exp[i] = e;
    d->step_pow[i] = pow_mod(GEN_G, e, MOD_P);
    s = splitmix64(s + (uint64_t)i);
  }
}

static inline size_t ht_slot(uint32_t key) {
  return (size_t)(((uint64_t)key * 0x9e3779b185ebca87ULL) >> 48) & HT_MASK;
}

static inline void ht_insert(DlogSolver *restrict d, uint32_t key, uint32_t val) {
  size_t idx = ht_slot(key);
  uint16_t g = d->gen_id;
  for (;;) {
    if (d->ht_gen[idx] != g) {
      d->ht_gen[idx] = g;
      d->ht_key[idx] = key;
      d->ht_val[idx] = val;
      return;
    }
    if (d->ht_key[idx] == key) return;
    idx = (idx + 1) & HT_MASK;
  }
}

static inline int64_t ht_find(const DlogSolver *restrict d, uint32_t key) {
  size_t idx = ht_slot(key);
  uint16_t g = d->gen_id;
  for (;;) {
    if (d->ht_gen[idx] != g) return -1;
    if (d->ht_key[idx] == key) return (int64_t)d->ht_val[idx];
    idx = (idx + 1) & HT_MASK;
  }
}

static uint64_t solve_bsgs(DlogSolver *restrict d, uint64_t target) {
  const size_t m = 31623;
  d->gen_id++;
  uint64_t cur = 1ULL;
  for (size_t j = 0; j < m; j++) {
    ht_insert(d, (uint32_t)cur, (uint32_t)j);
    cur = (cur * GEN_G) % MOD_P;
  }
  uint64_t factor = pow_mod(GEN_G, MOD_P - 1ULL - (uint64_t)m, MOD_P);
  uint64_t gamma = target % MOD_P;
  for (size_t i = 0; i <= m; i++) {
    int64_t j = ht_find(d, (uint32_t)gamma);
    if (j >= 0) return (uint64_t)i * (uint64_t)m + (uint64_t)j;
    gamma = (gamma * factor) % MOD_P;
  }
  return 0ULL;
}

static uint64_t solve_kangaroo(const DlogSolver *restrict d, uint64_t target, uint64_t lo,
                               uint64_t span) {
  const size_t tame_steps = 12000;
  uint64_t xt = pow_mod(GEN_G, lo + span, MOD_P);
  uint64_t dt = 0;
  for (size_t i = 0; i < tame_steps; i++) {
    size_t idx = (size_t)(xt & 31ULL);
    dt += d->step_exp[idx];
    xt = (xt * d->step_pow[idx]) % MOD_P;
  }
  uint64_t tame_total = span + dt;
  uint64_t xw = target % MOD_P;
  uint64_t dw = 0;
  for (size_t i = 0; i < 160000; i++) {
    if (xw == xt) return lo + tame_total - dw;
    if (dw > tame_total) break;
    size_t idx = (size_t)(xw & 31ULL);
    dw += d->step_exp[idx];
    xw = (xw * d->step_pow[idx]) % MOD_P;
  }
  return 0ULL;
}

int main(void) {
  uint64_t t0 = clock_ns();
  DlogSolver *solver = malloc(sizeof(DlogSolver));
  dlog_init(solver);
  uint64_t rng = 0x960b5651a46a7001ULL;
  uint64_t checksum = FNV_OFFSET, ok_bsgs = 0, ok_kang = 0;

  for (size_t i = 0; i < BSGS_TRIALS; i++) {
    rng = splitmix64(rng);
    uint64_t x_true = rng % (MOD_P - 1ULL);
    uint64_t h = pow_mod(GEN_G, x_true, MOD_P);
    uint64_t x_found = solve_bsgs(solver, h);
    if (pow_mod(GEN_G, x_found, MOD_P) == h) ok_bsgs++;
    checksum = fnv_mix(checksum, x_found);
  }

  const uint64_t span = 8000000ULL;
  for (size_t i = 0; i < KANGAROO_TRIALS; i++) {
    rng = splitmix64(rng);
    uint64_t lo = rng % 500000000ULL;
    rng = splitmix64(rng);
    uint64_t x_true = lo + (rng % span);
    uint64_t h = pow_mod(GEN_G, x_true, MOD_P);
    uint64_t x_found = solve_kangaroo(solver, h, lo, span);
    if (x_found == x_true) ok_kang++;
    checksum = fnv_mix(checksum, x_found);
  }
  checksum = fnv_mix(checksum, ok_bsgs);
  checksum = fnv_mix(checksum, ok_kang);

  free(solver);
  uint64_t t1 = clock_ns();
  printf("RESULT b0483_bsgs_pollard_kangaroo checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
