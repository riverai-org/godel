#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SECRET_LEN = 16384, K_THRESH = 10, N_SHARES = 16, ROUNDS = 8 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t xtime(uint32_t b) {
  return ((b << 1) ^ (((b >> 7) & 1U) * 0x1bU)) & 0xffU;
}

static void init_gf256(uint8_t *restrict exp_t, uint8_t *restrict log_t) {
  uint32_t p = 1;
  for (size_t i = 0; i < 255; i++) {
    exp_t[i] = (uint8_t)p;
    exp_t[i + 255] = (uint8_t)p;
    log_t[p] = (uint8_t)i;
    p ^= xtime(p);
  }
  exp_t[510] = 1;
  log_t[0] = 0;
}

static inline uint8_t gf_mul(uint8_t a, uint8_t b, const uint8_t *restrict exp_t,
                             const uint8_t *restrict log_t) {
  return (a == 0 || b == 0) ? 0 : exp_t[(size_t)log_t[a] + (size_t)log_t[b]];
}

static inline uint8_t gf_div(uint8_t a, uint8_t b, const uint8_t *restrict exp_t,
                             const uint8_t *restrict log_t) {
  return (a == 0) ? 0 : exp_t[(size_t)log_t[a] + 255 - (size_t)log_t[b]];
}

static void compute_lagrange_weights(const uint8_t *restrict xs,
                                     const uint8_t *restrict exp_t,
                                     const uint8_t *restrict log_t,
                                     uint8_t *restrict w) {
  for (size_t i = 0; i < K_THRESH; i++) {
    uint8_t num = 1, den = 1, xi = xs[i];
    for (size_t j = 0; j < K_THRESH; j++) {
      if (j != i) {
        num = gf_mul(num, xs[j], exp_t, log_t);
        den = gf_mul(den, (uint8_t)(xi ^ xs[j]), exp_t, log_t);
      }
    }
    w[i] = den ? gf_div(num, den, exp_t, log_t) : 0;
  }
}

static uint64_t split_and_recover(const uint8_t *restrict secret,
                                  const uint8_t *restrict coeffs,
                                  uint8_t *restrict shares,
                                  uint8_t *restrict rec,
                                  const uint8_t *restrict xs,
                                  const uint8_t *restrict w,
                                  const uint8_t *restrict exp_t,
                                  const uint8_t *restrict log_t) {
  for (size_t s = 0; s < N_SHARES; s++) {
    uint8_t x = (uint8_t)(s + 1);
    uint8_t *sh = shares + s * SECRET_LEN;
    for (size_t i = 0; i < SECRET_LEN; i++) {
      const uint8_t *c = coeffs + i * (K_THRESH - 1);
      uint8_t acc = c[K_THRESH - 2];
      for (size_t deg = K_THRESH - 2; deg > 0; deg--) {
        acc = (uint8_t)(gf_mul(acc, x, exp_t, log_t) ^ c[deg - 1]);
      }
      sh[i] = (uint8_t)(gf_mul(acc, x, exp_t, log_t) ^ secret[i]);
    }
  }
  for (size_t i = 0; i < SECRET_LEN; i++) {
    uint8_t val = 0;
    for (size_t j = 0; j < K_THRESH; j++) {
      uint8_t y = shares[(size_t)(xs[j] - 1) * SECRET_LEN + i];
      val ^= gf_mul(y, w[j], exp_t, log_t);
    }
    rec[i] = val;
  }
  uint64_t ok = (memcmp(rec, secret, SECRET_LEN) == 0) ? 1ULL : 0ULL;
  uint64_t h = 0;
  for (size_t i = 0; i < SECRET_LEN; i += 32) {
    h = (h ^ (uint64_t)shares[i] ^ ((uint64_t)rec[i] << 8)) * 0x100000001b3ULL;
  }
  return h ^ (ok << 63);
}

int main(void) {
  uint8_t exp_t[512], log_t[256];
  init_gf256(exp_t, log_t);
  uint8_t *secret = (uint8_t *)malloc(SECRET_LEN);
  uint8_t *coeffs = (uint8_t *)malloc(SECRET_LEN * (K_THRESH - 1));
  uint8_t *shares = (uint8_t *)malloc(N_SHARES * SECRET_LEN);
  uint8_t *rec = (uint8_t *)malloc(SECRET_LEN);
  uint8_t xs[K_THRESH], w[K_THRESH];
  uint64_t rng = 0x17754a3102560001ULL;
  for (size_t i = 0; i < SECRET_LEN; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    secret[i] = (uint8_t)(rng >> 56);
  }
  for (size_t i = 0; i < SECRET_LEN * (K_THRESH - 1); i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    coeffs[i] = (uint8_t)(rng >> 56);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    for (size_t j = 0; j < K_THRESH; j++) xs[j] = (uint8_t)(((r + j) % N_SHARES) + 1);
    compute_lagrange_weights(xs, exp_t, log_t, w);
    secret[(r * 137) & (SECRET_LEN - 1)] ^= (uint8_t)(r + 1);
    acc = (acc ^ split_and_recover(secret, coeffs, shares, rec, xs, w, exp_t, log_t)) *
          0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0082_shamir_gf256_sss checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  free(secret); free(coeffs); free(shares); free(rec);
  return 0;
}
