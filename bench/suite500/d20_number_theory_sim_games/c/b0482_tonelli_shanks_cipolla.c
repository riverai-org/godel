#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

/* Suite500 Domain 20 (`b0482_tonelli_shanks_cipolla`): Tonelli-Shanks modular
   square-root and Cipolla `F_{p^2}` quadratic extension solver cross-checked
   across 61-bit high-2-adicity primes. */

enum { QUERIES_PER_PRIME = 750 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;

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

typedef struct {
  uint64_t p;
  uint64_t p_inv;
  uint64_t r2;
  uint64_t one_m;
} Fp64;

static inline uint64_t fp_mul(Fp64 fp, uint64_t a, uint64_t b) {
  unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
  uint64_t lo = (uint64_t)prod, hi = (uint64_t)(prod >> 64);
  uint64_t q = lo * fp.p_inv;
  unsigned __int128 mq = (unsigned __int128)q * (unsigned __int128)fp.p;
  uint64_t mlo = (uint64_t)mq, mhi = (uint64_t)(mq >> 64);
  uint64_t carry = (lo + mlo < lo) ? 1ULL : 0ULL;
  uint64_t t = hi + mhi + carry;
  bool ov = (t < hi) || (carry == 1ULL && hi + mhi == 0xffffffffffffffffULL);
  return (ov || t >= fp.p) ? (t - fp.p) : t;
}

static inline uint64_t fp_to_m(Fp64 fp, uint64_t a) { return fp_mul(fp, a % fp.p, fp.r2); }
static inline uint64_t fp_from_m(Fp64 fp, uint64_t a) { return fp_mul(fp, a, 1ULL); }

static inline uint64_t fp_add(Fp64 fp, uint64_t a, uint64_t b) {
  uint64_t s = a + b;
  return (s < a || s >= fp.p) ? (s - fp.p) : s;
}

static inline uint64_t fp_sub(Fp64 fp, uint64_t a, uint64_t b) {
  return a >= b ? (a - b) : (a + (fp.p - b));
}

static Fp64 fp_new(uint64_t p) {
  uint64_t inv = 1ULL;
  for (int i = 0; i < 6; i++) inv *= (2ULL - p * inv);
  uint64_t p_inv = 0ULL - inv;
  uint64_t r = (0ULL - p) % p;
  for (int i = 0; i < 64; i++) {
    uint64_t dbl = r << 1;
    bool ov = (r >> 63) != 0ULL;
    r = (ov || dbl >= p) ? (dbl - p) : dbl;
  }
  Fp64 fp = {p, p_inv, r, 0ULL};
  fp.one_m = fp_to_m(fp, 1ULL);
  return fp;
}

static uint64_t fp_pow(Fp64 fp, uint64_t base_m, uint64_t e) {
  uint64_t acc = fp.one_m, b = base_m;
  while (e != 0ULL) {
    if (e & 1ULL) acc = fp_mul(fp, acc, b);
    b = fp_mul(fp, b, b);
    e >>= 1;
  }
  return acc;
}

static uint64_t tonelli_shanks(Fp64 fp, uint64_t n_m) {
  if (n_m == 0ULL) return 0ULL;
  uint64_t q = fp.p - 1ULL;
  uint32_t s = 0;
  while ((q & 1ULL) == 0ULL) {
    q >>= 1;
    s++;
  }
  if (s == 1U) return fp_pow(fp, n_m, (fp.p + 1ULL) >> 2);
  uint64_t neg_one = fp_sub(fp, 0ULL, fp.one_m);
  uint64_t z = 2ULL, zm = fp_to_m(fp, z);
  for (int k = 0; k < 64; k++) {
    if (fp_pow(fp, zm, (fp.p - 1ULL) >> 1) == neg_one) break;
    z++;
    zm = fp_to_m(fp, z);
  }
  uint32_t m = s;
  uint64_t c = fp_pow(fp, zm, q);
  uint64_t t = fp_pow(fp, n_m, q);
  uint64_t r = fp_pow(fp, n_m, (q + 1ULL) >> 1);
  while (t != fp.one_m) {
    uint32_t i = 1;
    uint64_t tt = fp_mul(fp, t, t);
    while (tt != fp.one_m && i < m) {
      tt = fp_mul(fp, tt, tt);
      i++;
    }
    uint64_t b = c;
    for (uint32_t sh = m - i - 1; sh > 0; sh--) b = fp_mul(fp, b, b);
    m = i;
    c = fp_mul(fp, b, b);
    t = fp_mul(fp, t, c);
    r = fp_mul(fp, r, b);
  }
  return r;
}

static uint64_t cipolla(Fp64 fp, uint64_t n_m) {
  if (n_m == 0ULL) return 0ULL;
  uint64_t neg_one = fp_sub(fp, 0ULL, fp.one_m);
  uint64_t a = 1ULL, a_m = fp.one_m;
  uint64_t w2 = fp_sub(fp, fp_mul(fp, a_m, a_m), n_m);
  for (int k = 0; k < 128; k++) {
    if (w2 != 0ULL && fp_pow(fp, w2, (fp.p - 1ULL) >> 1) == neg_one) break;
    a++;
    a_m = fp_to_m(fp, a);
    w2 = fp_sub(fp, fp_mul(fp, a_m, a_m), n_m);
  }
  uint64_t rx = fp.one_m, ry = 0ULL;
  uint64_t bx = a_m, by = fp.one_m;
  uint64_t e = (fp.p + 1ULL) >> 1;
  while (e != 0ULL) {
    if (e & 1ULL) {
      uint64_t nx = fp_add(fp, fp_mul(fp, rx, bx), fp_mul(fp, fp_mul(fp, ry, by), w2));
      uint64_t ny = fp_add(fp, fp_mul(fp, rx, by), fp_mul(fp, ry, bx));
      rx = nx;
      ry = ny;
    }
    uint64_t nbx = fp_add(fp, fp_mul(fp, bx, bx), fp_mul(fp, fp_mul(fp, by, by), w2));
    uint64_t nby = fp_add(fp, fp_mul(fp, bx, by), fp_mul(fp, bx, by));
    bx = nbx;
    by = nby;
    e >>= 1;
  }
  return rx;
}

int main(void) {
  uint64_t t0 = clock_ns();
  static const uint64_t real_primes[4] = {
      2305843009213693951ULL,
      4179340454199820289ULL,
      1945555039024054273ULL,
      2281701377ULL};
  uint64_t rng = 0x959c1b011a554433ULL;
  uint64_t checksum = FNV_OFFSET, ok_cnt = 0;

  for (int pi = 0; pi < 4; pi++) {
    uint64_t p = real_primes[pi];
    Fp64 fp = fp_new(p);
    for (size_t q = 0; q < QUERIES_PER_PRIME; q++) {
      rng = splitmix64(rng);
      uint64_t x = rng % p;
      uint64_t xm = fp_to_m(fp, x);
      uint64_t n_m = fp_mul(fp, xm, xm);
      uint64_t r1_m = tonelli_shanks(fp, n_m);
      uint64_t r2_m = cipolla(fp, n_m);
      uint64_t r1 = fp_from_m(fp, r1_m), r2 = fp_from_m(fp, r2_m);
      uint64_t c1 = r1 < p - r1 ? r1 : p - r1;
      uint64_t c2 = r2 < p - r2 ? r2 : p - r2;
      if (c1 == c2 && fp_mul(fp, r1_m, r1_m) == n_m) ok_cnt++;
      checksum = fnv_mix(checksum, c1);
    }
  }
  checksum = fnv_mix(checksum, ok_cnt);

  uint64_t t1 = clock_ns();
  printf("RESULT b0482_tonelli_shanks_cipolla checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
