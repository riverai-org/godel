#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0485_ntt_998244353_conv`): Iterative Cooley-Tukey
   Number-Theoretic Transform (`NTT` mod `998244353`, primitive root `g = 3`)
   performing exact polynomial convolution and 10-bit-limb BigInt multiplication. */

enum { LOG_N = 14, NTT_N = 16384, TRIALS = 12 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;
static const uint64_t MOD_P = 998244353ULL;
static const uint64_t PRIM_ROOT = 3ULL;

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

static inline uint64_t add_m(uint64_t a, uint64_t b) {
  uint64_t s = a + b;
  return s >= MOD_P ? (s - MOD_P) : s;
}

static inline uint64_t sub_m(uint64_t a, uint64_t b) { return a >= b ? (a - b) : (a + MOD_P - b); }

static uint64_t pow_m(uint64_t b, uint64_t e) {
  uint64_t res = 1ULL;
  b %= MOD_P;
  while (e != 0ULL) {
    if (e & 1ULL) res = (res * b) % MOD_P;
    b = (b * b) % MOD_P;
    e >>= 1;
  }
  return res;
}

typedef struct {
  uint32_t rev[NTT_N];
  uint32_t roots_fwd[NTT_N];
  uint32_t roots_inv[NTT_N];
  uint64_t inv_n;
} NttPlan;

static void ntt_init(NttPlan *restrict p) {
  p->rev[0] = 0U;
  for (size_t i = 1; i < NTT_N; i++) {
    p->rev[i] = (p->rev[i >> 1] >> 1) | ((i & 1U) ? (uint32_t)(NTT_N >> 1) : 0U);
  }
  uint64_t inv_g = pow_m(PRIM_ROOT, MOD_P - 2ULL);
  for (size_t half = 1; half < NTT_N; half <<= 1) {
    size_t step_len = half << 1;
    uint64_t wf = pow_m(PRIM_ROOT, (MOD_P - 1ULL) / (uint64_t)step_len);
    uint64_t wi = pow_m(inv_g, (MOD_P - 1ULL) / (uint64_t)step_len);
    uint64_t cf = 1ULL, ci = 1ULL;
    for (size_t j = 0; j < half; j++) {
      p->roots_fwd[half + j] = (uint32_t)cf;
      p->roots_inv[half + j] = (uint32_t)ci;
      cf = (cf * wf) % MOD_P;
      ci = (ci * wi) % MOD_P;
    }
  }
  p->inv_n = pow_m((uint64_t)NTT_N, MOD_P - 2ULL);
}

static void ntt_transform(const NttPlan *restrict p, uint32_t *restrict a, bool inverse) {
  for (size_t i = 0; i < NTT_N; i++) {
    size_t r = p->rev[i];
    if (i < r) {
      uint32_t tmp = a[i];
      a[i] = a[r];
      a[r] = tmp;
    }
  }
  const uint32_t *restrict tw = inverse ? p->roots_inv : p->roots_fwd;
  for (size_t half = 1; half < NTT_N; half <<= 1) {
    size_t step = half << 1;
    for (size_t base = 0; base < NTT_N; base += step) {
      for (size_t j = 0; j < half; j++) {
        uint64_t u = (uint64_t)a[base + j];
        uint64_t v = ((uint64_t)a[base + j + half] * (uint64_t)tw[half + j]) % MOD_P;
        a[base + j] = (uint32_t)add_m(u, v);
        a[base + j + half] = (uint32_t)sub_m(u, v);
      }
    }
  }
  if (inverse) {
    uint64_t inv = p->inv_n;
    for (size_t i = 0; i < NTT_N; i++) a[i] = (uint32_t)(((uint64_t)a[i] * inv) % MOD_P);
  }
}

int main(void) {
  uint64_t t0 = clock_ns();
  NttPlan *plan = malloc(sizeof(NttPlan));
  ntt_init(plan);
  uint32_t *a = malloc(NTT_N * sizeof(uint32_t));
  uint32_t *b = malloc(NTT_N * sizeof(uint32_t));
  uint16_t *carry_out = malloc(NTT_N * sizeof(uint16_t));
  uint64_t rng = 0x964998244353aa01ULL;
  uint64_t checksum = FNV_OFFSET;
  const size_t half_n = NTT_N >> 1;

  for (size_t tr = 0; tr < TRIALS; tr++) {
    if ((tr & 1) == 0) {
      for (size_t i = 0; i < half_n; i++) {
        rng = splitmix64(rng);
        a[i] = (uint32_t)(rng % MOD_P);
        b[i] = (uint32_t)((rng >> 17) % MOD_P);
      }
      memset(a + half_n, 0, half_n * sizeof(uint32_t));
      memset(b + half_n, 0, half_n * sizeof(uint32_t));
      ntt_transform(plan, a, false);
      ntt_transform(plan, b, false);
      for (size_t i = 0; i < NTT_N; i++) a[i] = (uint32_t)(((uint64_t)a[i] * (uint64_t)b[i]) % MOD_P);
      ntt_transform(plan, a, true);
      for (size_t i = 0; i < 32; i++) {
        checksum = fnv_mix(checksum, (uint64_t)a[(i * 509 + tr * 13) & (NTT_N - 1)]);
      }
    } else {
      for (size_t i = 0; i < half_n; i++) {
        rng = splitmix64(rng);
        a[i] = (uint32_t)(rng & 0x3ffULL);
        b[i] = (uint32_t)((rng >> 10) & 0x3ffULL);
      }
      memset(a + half_n, 0, half_n * sizeof(uint32_t));
      memset(b + half_n, 0, half_n * sizeof(uint32_t));
      ntt_transform(plan, a, false);
      ntt_transform(plan, b, false);
      for (size_t i = 0; i < NTT_N; i++) a[i] = (uint32_t)(((uint64_t)a[i] * (uint64_t)b[i]) % MOD_P);
      ntt_transform(plan, a, true);
      uint64_t carry = 0;
      for (size_t i = 0; i < NTT_N; i++) {
        uint64_t s = (uint64_t)a[i] + carry;
        carry_out[i] = (uint16_t)(s & 0x3ffULL);
        carry = s >> 10;
      }
      checksum = fnv_mix(checksum, carry);
      for (size_t i = 0; i < 32; i++) {
        checksum = fnv_mix(checksum, (uint64_t)carry_out[(i * 509 + tr * 19) & (NTT_N - 1)]);
      }
    }
  }

  free(plan);
  free(a);
  free(b);
  free(carry_out);
  uint64_t t1 = clock_ns();
  printf("RESULT b0485_ntt_998244353_conv checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
