#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { Q = 12289, QINV = 12287, N = 512, ROUNDS = 1000 };

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static size_t bitrev9(size_t x) {
  size_t r = 0;
  for (int i = 0; i < 9; i++) { r = (r << 1) | (x & 1U); x >>= 1; }
  return r;
}

static uint32_t pow_mod_q(uint64_t base, size_t exp) {
  uint64_t res = 1, b = base % Q;
  for (int i = 0; i < 16; i++) {
    if (exp & 1U) res = (res * b) % Q;
    b = (b * b) % Q;
    exp >>= 1;
  }
  return (uint32_t)res;
}

static inline uint32_t mq_add(uint32_t a, uint32_t b) {
  uint32_t d = a + b - Q;
  return d + (Q & (0U - (d >> 31)));
}

static inline uint32_t mq_sub(uint32_t a, uint32_t b) {
  uint32_t d = a - b;
  return d + (Q & (0U - (d >> 31)));
}

static inline uint32_t mq_montymul(uint32_t x, uint32_t y) {
  uint32_t z = x * y;
  uint32_t w = ((z * QINV) & 0xffffU) * Q;
  uint32_t d = ((z + w) >> 16) - Q;
  return d + (Q & (0U - (d >> 31)));
}

static void init_falcon_tables(uint32_t *restrict gmb, uint32_t *restrict igmb) {
  uint64_t r_mod = 65536ULL % Q;
  uint64_t inv_g = pow_mod_q(49, 1023);
  for (size_t i = 0; i < N; i++) {
    size_t br = bitrev9(i);
    gmb[i] = (uint32_t)(((uint64_t)pow_mod_q(49, br) * r_mod) % Q);
    igmb[i] = (uint32_t)(((uint64_t)pow_mod_q(inv_g, br) * r_mod) % Q);
  }
}

static void falcon_ntt(uint32_t *restrict a, const uint32_t *restrict gmb) {
  size_t t = N;
  for (size_t m = 1; m < N; m <<= 1) {
    size_t ht = t >> 1;
    for (size_t i = 0, j1 = 0; i < m; i++, j1 += t) {
      uint32_t s = gmb[m + i];
      for (size_t j = j1; j < j1 + ht; j++) {
        uint32_t u = a[j];
        uint32_t v = mq_montymul(a[j + ht], s);
        a[j] = mq_add(u, v);
        a[j + ht] = mq_sub(u, v);
      }
    }
    t = ht;
  }
}

static void falcon_invntt(uint32_t *restrict a, const uint32_t *restrict igmb,
                          uint32_t ni_mont) {
  size_t t = 1;
  for (size_t m = N; m > 1; m >>= 1) {
    size_t hm = m >> 1;
    size_t dt = t << 1;
    for (size_t i = 0, j1 = 0; i < hm; i++, j1 += dt) {
      uint32_t s = igmb[hm + i];
      for (size_t j = j1; j < j1 + t; j++) {
        uint32_t u = a[j];
        uint32_t v = a[j + t];
        a[j] = mq_add(u, v);
        a[j + t] = mq_montymul(mq_sub(u, v), s);
      }
    }
    t = dt;
  }
  for (size_t j = 0; j < N; j++) a[j] = mq_montymul(a[j], ni_mont);
}

int main(void) {
  uint32_t gmb[N], igmb[N];
  init_falcon_tables(gmb, igmb);
  uint64_t r2_mod = (65536ULL % Q) * (65536ULL % Q) % Q;
  uint32_t ni_mont = (uint32_t)(((uint64_t)pow_mod_q(512, 12287) * r2_mod) % Q);
  uint32_t f[N], g[N], h[N];
  uint64_t rng = 0x173fa1c012289001ULL;
  for (size_t i = 0; i < N; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    f[i] = (uint32_t)((rng >> 48) % Q);
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    g[i] = (uint32_t)((rng >> 48) % Q);
  }
  uint64_t acc = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    memcpy(h, f, sizeof(h));
    falcon_ntt(h, gmb);
    falcon_ntt(g, gmb);
    for (size_t i = 0; i < N; i++) h[i] = mq_montymul(h[i], g[i]);
    falcon_invntt(h, igmb, ni_mont);
    falcon_invntt(g, igmb, ni_mont);
    for (size_t i = 0; i < N; i++) f[i] = mq_add(h[i], (uint32_t)(r & 127U));
    uint64_t w = ((uint64_t)h[0] << 32) | ((uint64_t)h[255] << 16) | (uint64_t)h[511];
    acc = (acc ^ w) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0081_falcon_ntru_ntt12289 checksum=%llu ns=%llu\n",
         (unsigned long long)acc, (unsigned long long)(t1 - t0));
  return 0;
}
