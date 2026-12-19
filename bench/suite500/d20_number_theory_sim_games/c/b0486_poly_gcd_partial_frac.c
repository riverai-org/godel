#define _POSIX_C_SOURCE 200809L
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0486_poly_gcd_partial_frac`): Univariate polynomial
   Extended Euclidean GCD and Bezout partial-fraction decomposition of rational
   functions `A(x) / (Q0(x) * Q1(x) * Q2(x) * Q3(x))` over `GF(998244353)`. */

enum { MAX_C = 36, TRIALS = 2000 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;
static const uint64_t MOD_P = 998244353ULL;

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
  size_t deg;
  uint64_t c[MAX_C];
} Poly;

static inline Poly poly_zero(void) {
  Poly p;
  memset(&p, 0, sizeof(p));
  return p;
}

static inline Poly poly_one(void) {
  Poly p = poly_zero();
  p.c[0] = 1ULL;
  return p;
}

static inline bool poly_is_zero(const Poly *p) { return p->deg == 0 && p->c[0] == 0ULL; }
static inline void poly_trim(Poly *p) { while (p->deg > 0 && p->c[p->deg] == 0ULL) p->deg--; }

static Poly poly_sub(const Poly *a, const Poly *b) {
  size_t md = a->deg > b->deg ? a->deg : b->deg;
  Poly r = poly_zero();
  r.deg = md;
  for (size_t i = 0; i <= md; i++) {
    uint64_t av = i <= a->deg ? a->c[i] : 0ULL;
    uint64_t bv = i <= b->deg ? b->c[i] : 0ULL;
    r.c[i] = sub_m(av, bv);
  }
  poly_trim(&r);
  return r;
}

static Poly poly_mul(const Poly *a, const Poly *b) {
  Poly r = poly_zero();
  if (poly_is_zero(a) || poly_is_zero(b)) return r;
  r.deg = a->deg + b->deg;
  for (size_t i = 0; i <= a->deg; i++) {
    uint64_t ai = a->c[i];
    if (ai == 0ULL) continue;
    for (size_t j = 0; j <= b->deg; j++) r.c[i + j] = (r.c[i + j] + ai * b->c[j]) % MOD_P;
  }
  poly_trim(&r);
  return r;
}

static void poly_div_rem(const Poly *a, const Poly *b, Poly *out_q, Poly *out_r) {
  Poly rem = *a;
  poly_trim(&rem);
  Poly q = poly_zero();
  if (rem.deg < b->deg) {
    *out_q = q;
    *out_r = rem;
    return;
  }
  q.deg = rem.deg - b->deg;
  uint64_t inv_lc = pow_m(b->c[b->deg], MOD_P - 2ULL);
  for (size_t k = rem.deg;; k--) {
    uint64_t v = rem.c[k];
    if (v != 0ULL) {
      uint64_t factor = (v * inv_lc) % MOD_P;
      size_t shift = k - b->deg;
      q.c[shift] = factor;
      for (size_t j = 0; j <= b->deg; j++) {
        rem.c[shift + j] = sub_m(rem.c[shift + j], (factor * b->c[j]) % MOD_P);
      }
    }
    if (k == b->deg) break;
  }
  poly_trim(&q);
  poly_trim(&rem);
  *out_q = q;
  *out_r = rem;
}

static void poly_ext_gcd(Poly r0, Poly r1, Poly *out_g, Poly *out_u, Poly *out_v) {
  Poly s0 = poly_one(), s1 = poly_zero(), t0 = poly_zero(), t1 = poly_one();
  for (int it = 0; it < 48 && !poly_is_zero(&r1); it++) {
    Poly q, rem;
    poly_div_rem(&r0, &r1, &q, &rem);
    Poly qs = poly_mul(&q, &s1), qt = poly_mul(&q, &t1);
    Poly ns = poly_sub(&s0, &qs), nt = poly_sub(&t0, &qt);
    r0 = r1;
    r1 = rem;
    s0 = s1;
    s1 = ns;
    t0 = t1;
    t1 = nt;
  }
  uint64_t lc = r0.c[r0.deg];
  if (lc != 0ULL && lc != 1ULL) {
    uint64_t inv = pow_m(lc, MOD_P - 2ULL);
    for (size_t i = 0; i <= r0.deg; i++) r0.c[i] = (r0.c[i] * inv) % MOD_P;
    for (size_t i = 0; i <= s0.deg; i++) s0.c[i] = (s0.c[i] * inv) % MOD_P;
    for (size_t i = 0; i <= t0.deg; i++) t0.c[i] = (t0.c[i] * inv) % MOD_P;
  }
  *out_g = r0;
  *out_u = s0;
  *out_v = t0;
}

static uint64_t poly_eval(const Poly *p, uint64_t x) {
  uint64_t acc = 0;
  for (size_t i = p->deg + 1; i > 0;) {
    i--;
    acc = (acc * x + p->c[i]) % MOD_P;
  }
  return acc;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x965a1b2c3d4e5f01ULL;
  uint64_t checksum = FNV_OFFSET, verified = 0;
  static const size_t degs[4] = {3, 3, 4, 4};

  for (size_t tr = 0; tr < TRIALS; tr++) {
    Poly qs[4];
    for (size_t fi = 0; fi < 4; fi++) {
      Poly q = poly_zero();
      q.deg = degs[fi];
      for (size_t k = 0; k < degs[fi]; k++) {
        rng = splitmix64(rng);
        q.c[k] = rng % MOD_P;
      }
      q.c[degs[fi]] = 1ULL;
      qs[fi] = q;
    }
    Poly q01 = poly_mul(&qs[0], &qs[1]);
    Poly q23 = poly_mul(&qs[2], &qs[3]);
    Poly full_den = poly_mul(&q01, &q23);

    Poly num = poly_zero();
    num.deg = 15;
    for (size_t k = 0; k <= 15; k++) {
      rng = splitmix64(rng);
      num.c[k] = rng % MOD_P;
    }
    Poly poly_part, rem_num;
    poly_div_rem(&num, &full_den, &poly_part, &rem_num);

    Poly g_top, u_top, v_top;
    poly_ext_gcd(q01, q23, &g_top, &u_top, &v_top);
    if (g_top.deg == 0) {
      Poly dummy, a01, a23, rv, ru;
      rv = poly_mul(&rem_num, &v_top);
      poly_div_rem(&rv, &q01, &dummy, &a01);
      ru = poly_mul(&rem_num, &u_top);
      poly_div_rem(&ru, &q23, &dummy, &a23);

      Poly g0, u0, v0, g2, u2, v2;
      poly_ext_gcd(qs[0], qs[1], &g0, &u0, &v0);
      poly_ext_gcd(qs[2], qs[3], &g2, &u2, &v2);
      if (g0.deg == 0 && g2.deg == 0) {
        Poly p0, p1, p2, p3, m0, m1, m2, m3;
        m0 = poly_mul(&a01, &v0);
        poly_div_rem(&m0, &qs[0], &dummy, &p0);
        m1 = poly_mul(&a01, &u0);
        poly_div_rem(&m1, &qs[1], &dummy, &p1);
        m2 = poly_mul(&a23, &v2);
        poly_div_rem(&m2, &qs[2], &dummy, &p2);
        m3 = poly_mul(&a23, &u2);
        poly_div_rem(&m3, &qs[3], &dummy, &p3);

        uint64_t x = 42ULL;
        uint64_t lhs = (poly_eval(&num, x) * pow_m(poly_eval(&full_den, x), MOD_P - 2ULL)) % MOD_P;
        uint64_t t_0 = (poly_eval(&p0, x) * pow_m(poly_eval(&qs[0], x), MOD_P - 2ULL)) % MOD_P;
        uint64_t t_1 = (poly_eval(&p1, x) * pow_m(poly_eval(&qs[1], x), MOD_P - 2ULL)) % MOD_P;
        uint64_t t_2 = (poly_eval(&p2, x) * pow_m(poly_eval(&qs[2], x), MOD_P - 2ULL)) % MOD_P;
        uint64_t t_3 = (poly_eval(&p3, x) * pow_m(poly_eval(&qs[3], x), MOD_P - 2ULL)) % MOD_P;
        uint64_t rhs = (poly_eval(&poly_part, x) + t_0 + t_1 + t_2 + t_3) % MOD_P;
        if (lhs == rhs) verified++;
        checksum = fnv_mix(checksum, p0.c[0] ^ p1.c[0] ^ p2.c[0] ^ p3.c[0]);
        checksum = fnv_mix(checksum, rhs);
      }
    }
  }
  checksum = fnv_mix(checksum, verified);

  uint64_t t1 = clock_ns();
  printf("RESULT b0486_poly_gcd_partial_frac checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
