#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0484_cantor_zassenhaus_gfp`): Cantor-Zassenhaus
   distinct-degree (DDF) + equal-degree (EDF) polynomial factorization over
   `GF(p)` using exact monic polynomial arithmetic and Frobenius exponentiation. */

enum { MAX_D = 40, TRIALS = 160 };

static const uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
static const uint64_t FNV_PRIME = 0x100000001b3ULL;
static const uint64_t MOD_P = 1000003ULL;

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
  uint64_t c[42];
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

static inline void poly_trim(Poly *p) {
  while (p->deg > 0 && p->c[p->deg] == 0ULL) p->deg--;
}

static void poly_make_monic(Poly *p) {
  poly_trim(p);
  uint64_t lc = p->c[p->deg];
  if (lc != 0ULL && lc != 1ULL) {
    uint64_t inv = pow_m(lc, MOD_P - 2ULL);
    for (size_t i = 0; i <= p->deg; i++) p->c[i] = (p->c[i] * inv) % MOD_P;
  }
}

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

static Poly poly_mul_mod(const Poly *a, const Poly *b, const Poly *m) {
  uint64_t prod[84];
  memset(prod, 0, sizeof(prod));
  for (size_t i = 0; i <= a->deg; i++) {
    uint64_t ai = a->c[i];
    if (ai == 0ULL) continue;
    for (size_t j = 0; j <= b->deg; j++) prod[i + j] = (prod[i + j] + ai * b->c[j]) % MOD_P;
  }
  size_t pd = a->deg + b->deg;
  uint64_t inv_lc = pow_m(m->c[m->deg], MOD_P - 2ULL);
  if (pd >= m->deg) {
    for (size_t k = pd;; k--) {
      uint64_t v = prod[k];
      if (v != 0ULL) {
        uint64_t factor = (v * inv_lc) % MOD_P;
        size_t shift = k - m->deg;
        for (size_t j = 0; j <= m->deg; j++) {
          prod[shift + j] = sub_m(prod[shift + j], (factor * m->c[j]) % MOD_P);
        }
      }
      if (k == m->deg) break;
    }
  }
  Poly r = poly_zero();
  r.deg = m->deg > 0 ? m->deg - 1 : 0;
  for (size_t i = 0; i <= r.deg; i++) r.c[i] = prod[i];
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

static Poly poly_gcd(Poly a, Poly b) {
  poly_trim(&a);
  poly_trim(&b);
  for (int it = 0; it < 64; it++) {
    if (b.deg == 0 && b.c[0] == 0ULL) break;
    Poly q, rem;
    poly_div_rem(&a, &b, &q, &rem);
    a = b;
    b = rem;
  }
  poly_make_monic(&a);
  return a;
}

static Poly poly_pow_mod(Poly b, uint64_t e, const Poly *m) {
  Poly res = poly_one();
  while (e != 0ULL) {
    if (e & 1ULL) res = poly_mul_mod(&res, &b, m);
    b = poly_mul_mod(&b, &b, m);
    e >>= 1;
  }
  return res;
}

static void factor_cz(Poly f, uint64_t rng, uint64_t *out_nf, uint64_t *out_hash) {
  poly_make_monic(&f);
  Poly h_deg = poly_zero();
  h_deg.deg = 1;
  h_deg.c[1] = 1ULL;
  Poly x_poly = h_deg;
  uint64_t nfacs = 0, fhash = 0;

  for (size_t d = 1; d <= MAX_D && f.deg >= 2 * d; d++) {
    h_deg = poly_pow_mod(h_deg, MOD_P, &f);
    Poly diff = poly_sub(&h_deg, &x_poly);
    Poly g = poly_gcd(diff, f);
    if (g.deg > 0) {
      Poly fq, dummy, hr;
      poly_div_rem(&f, &g, &fq, &dummy);
      f = fq;
      poly_div_rem(&h_deg, &f, &dummy, &hr);
      h_deg = hr;

      Poly stk[16];
      stk[0] = g;
      size_t sp = 1;
      for (int edf = 0; edf < 64 && sp > 0; edf++) {
        Poly cur = stk[--sp];
        if (cur.deg == d) {
          nfacs++;
          fhash ^= ((uint64_t)cur.deg * 0x9e3779b97f4a7c15ULL + cur.c[0] * 131ULL + cur.c[1]);
          continue;
        }
        Poly a = poly_zero();
        a.deg = cur.deg - 1;
        for (size_t i = 0; i < cur.deg; i++) {
          rng = splitmix64(rng);
          a.c[i] = rng % MOD_P;
        }
        poly_trim(&a);
        Poly ap = poly_pow_mod(a, (MOD_P - 1ULL) >> 1, &cur);
        if (d > 1) {
          Poly acc = ap, frob = ap;
          for (size_t k = 1; k < d; k++) {
            frob = poly_pow_mod(frob, MOD_P, &cur);
            acc = poly_mul_mod(&acc, &frob, &cur);
          }
          ap = acc;
        }
        ap.c[0] = sub_m(ap.c[0], 1ULL);
        poly_trim(&ap);
        Poly split = poly_gcd(ap, cur);
        if (split.deg > 0 && split.deg < cur.deg && sp + 2 <= 16) {
          Poly other;
          poly_div_rem(&cur, &split, &other, &dummy);
          stk[sp++] = split;
          stk[sp++] = other;
        } else if (sp + 1 <= 16) {
          stk[sp++] = cur;
        }
      }
    }
  }
  if (f.deg > 0) {
    nfacs++;
    fhash ^= ((uint64_t)f.deg * 0x9e3779b97f4a7c15ULL + f.c[0] * 131ULL + f.c[1]);
  }
  *out_nf = nfacs;
  *out_hash = fhash;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x963ca4707fa55123ULL;
  uint64_t checksum = FNV_OFFSET, total_facs = 0;

  for (size_t tr = 0; tr < TRIALS; tr++) {
    Poly f = poly_one();
    size_t nlin = 4 + (tr % 4);
    for (size_t k = 0; k < nlin; k++) {
      rng = splitmix64(rng);
      uint64_t r = (rng % 500000ULL) + (uint64_t)k * 50000ULL + 1ULL;
      uint64_t l0 = sub_m(0ULL, r % MOD_P);
      Poly nf = poly_zero();
      nf.deg = f.deg + 1;
      for (size_t i = 0; i <= f.deg; i++) {
        nf.c[i] = (nf.c[i] + f.c[i] * l0) % MOD_P;
        nf.c[i + 1] = (nf.c[i + 1] + f.c[i]) % MOD_P;
      }
      f = nf;
    }
    for (int q = 0; q < 2; q++) {
      rng = splitmix64(rng);
      uint64_t q0 = (rng % (MOD_P - 1ULL)) + 1ULL;
      rng = splitmix64(rng);
      uint64_t q1 = rng % MOD_P;
      Poly nf = poly_zero();
      nf.deg = f.deg + 2;
      for (size_t i = 0; i <= f.deg; i++) {
        nf.c[i] = (nf.c[i] + f.c[i] * q0) % MOD_P;
        nf.c[i + 1] = (nf.c[i + 1] + f.c[i] * q1) % MOD_P;
        nf.c[i + 2] = (nf.c[i + 2] + f.c[i]) % MOD_P;
      }
      f = nf;
    }
    uint64_t nf_cnt = 0, fhash = 0;
    factor_cz(f, rng ^ 0xabcdef01ULL, &nf_cnt, &fhash);
    total_facs += nf_cnt;
    checksum = fnv_mix(checksum, nf_cnt);
    checksum = fnv_mix(checksum, fhash);
  }
  checksum = fnv_mix(checksum, total_facs);

  uint64_t t1 = clock_ns();
  printf("RESULT b0484_cantor_zassenhaus_gfp checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
