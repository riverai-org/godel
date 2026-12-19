#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

/* Suite500 Domain 20 (`b0488_sturm_interval_roots`): Validated real root
   isolation combining Sturm remainder sequences with outward-rounded `f64`
   interval arithmetic bisection across degree-8 polynomials. */

#pragma STDC FP_CONTRACT OFF

enum { MAX_D = 12, TRIALS = 2500 };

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

static inline int64_t quantize_1e7(double x) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double mr;
  memcpy(&mr, &MAGIC_BITS, sizeof(mr));
  double sh = x * 10000000.0 + mr;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return (int64_t)(bits - MAGIC_BITS);
}

static inline double dabs(double x) { return x < 0.0 ? -x : x; }

typedef struct {
  double lo, hi;
} Iv;

static inline Iv iv_inflate(double lo, double hi) {
  double eps = 1.0e-15 * (dabs(lo) + dabs(hi) + 1.0);
  return (Iv){lo - eps, hi + eps};
}

static inline Iv iv_add(Iv a, Iv b) { return iv_inflate(a.lo + b.lo, a.hi + b.hi); }

static inline Iv iv_mul(Iv a, Iv b) {
  double p0 = a.lo * b.lo, p1 = a.lo * b.hi, p2 = a.hi * b.lo, p3 = a.hi * b.hi;
  double mn = p0 < p1 ? p0 : p1;
  if (p2 < mn) mn = p2;
  if (p3 < mn) mn = p3;
  double mx = p0 > p1 ? p0 : p1;
  if (p2 > mx) mx = p2;
  if (p3 > mx) mx = p3;
  return iv_inflate(mn, mx);
}

typedef struct {
  size_t deg;
  double c[MAX_D];
} RPoly;

static inline RPoly rpoly_zero(void) {
  RPoly p;
  memset(&p, 0, sizeof(p));
  return p;
}

static void rpoly_normalize(RPoly *p) {
  while (p->deg > 0 && dabs(p->c[p->deg]) < 1.0e-12) p->deg--;
  double lc = dabs(p->c[p->deg]);
  if (lc > 1.0e-12) {
    double inv = 1.0 / lc;
    for (size_t i = 0; i <= p->deg; i++) p->c[i] *= inv;
  }
}

static RPoly rpoly_deriv(const RPoly *p) {
  RPoly d = rpoly_zero();
  if (p->deg == 0) return d;
  d.deg = p->deg - 1;
  for (size_t i = 1; i <= p->deg; i++) d.c[i - 1] = p->c[i] * (double)i;
  rpoly_normalize(&d);
  return d;
}

static RPoly rpoly_neg_rem(const RPoly *a, const RPoly *b) {
  RPoly r = *a;
  double lc = b->c[b->deg];
  if (dabs(lc) < 1.0e-12 || r.deg < b->deg) return rpoly_zero();
  for (size_t k = r.deg;; k--) {
    double coef = r.c[k] / lc;
    size_t shift = k - b->deg;
    for (size_t j = 0; j <= b->deg; j++) r.c[shift + j] -= coef * b->c[j];
    if (k == b->deg) break;
  }
  r.deg = b->deg > 0 ? b->deg - 1 : 0;
  for (size_t i = 0; i <= r.deg; i++) r.c[i] = -r.c[i];
  rpoly_normalize(&r);
  return r;
}

static double rpoly_eval(const RPoly *p, double x) {
  double acc = p->c[p->deg];
  for (size_t k = p->deg; k > 0;) {
    k--;
    acc = acc * x + p->c[k];
  }
  return acc;
}

static Iv rpoly_eval_iv(const RPoly *p, Iv x) {
  Iv acc = {p->c[p->deg], p->c[p->deg]};
  for (size_t k = p->deg; k > 0;) {
    k--;
    acc = iv_add(iv_mul(acc, x), (Iv){p->c[k], p->c[k]});
  }
  return acc;
}

typedef struct {
  size_t len;
  RPoly chain[MAX_D];
} SturmChain;

static SturmChain sturm_build(RPoly p) {
  SturmChain sc;
  rpoly_normalize(&p);
  sc.chain[0] = p;
  sc.chain[1] = rpoly_deriv(&p);
  sc.len = 2;
  while (sc.len < MAX_D && sc.chain[sc.len - 1].deg > 0) {
    RPoly nxt = rpoly_neg_rem(&sc.chain[sc.len - 2], &sc.chain[sc.len - 1]);
    if (nxt.deg == 0 && dabs(nxt.c[0]) < 1.0e-12) break;
    sc.chain[sc.len++] = nxt;
  }
  return sc;
}

static uint32_t sturm_vars(const SturmChain *sc, double x) {
  int prev = 0;
  uint32_t vars = 0;
  for (size_t i = 0; i < sc->len; i++) {
    double v = rpoly_eval(&sc->chain[i], x);
    int s = v > 1.0e-13 ? 1 : (v < -1.0e-13 ? -1 : 0);
    if (s != 0) {
      if (prev != 0 && s != prev) vars++;
      prev = s;
    }
  }
  return vars;
}

static void isolate_and_refine(const SturmChain *sc, double a, double b, uint64_t *out_rc,
                               uint64_t *out_h) {
  const RPoly *p = &sc->chain[0];
  const RPoly *dp = &sc->chain[1];
  double stk_lo[48], stk_hi[48];
  stk_lo[0] = a;
  stk_hi[0] = b;
  size_t sp = 1;
  uint64_t root_cnt = 0, h = FNV_OFFSET;

  for (int it = 0; it < 256 && sp > 0; it++) {
    sp--;
    double lo = stk_lo[sp], hi = stk_hi[sp];
    Iv pv = rpoly_eval_iv(p, (Iv){lo, hi});
    if (!(pv.lo <= 0.0 && pv.hi >= 0.0)) continue;
    uint32_t va = sturm_vars(sc, lo), vb = sturm_vars(sc, hi);
    uint32_t nroots = va > vb ? (va - vb) : 0U;
    if (nroots == 0U) continue;
    if (nroots == 1U) {
      double rl = lo, rh = hi, fl = rpoly_eval(p, rl);
      for (int bstep = 0; bstep < 36; bstep++) {
        double mid = 0.5 * (rl + rh);
        double fm = rpoly_eval(p, mid);
        if ((fl <= 0.0 && fm <= 0.0) || (fl >= 0.0 && fm >= 0.0)) {
          rl = mid;
          fl = fm;
        } else {
          rh = mid;
        }
      }
      Iv dpv = rpoly_eval_iv(dp, (Iv){rl, rh});
      bool mono = !(dpv.lo <= 0.0 && dpv.hi >= 0.0);
      root_cnt++;
      h = fnv_mix(h, (uint64_t)quantize_1e7(0.5 * (rl + rh)));
      h = fnv_mix(h, mono ? 1ULL : 0ULL);
    } else if (hi - lo > 1.0e-7 && sp + 2 <= 48) {
      double mid = 0.5 * (lo + hi);
      stk_lo[sp] = mid;
      stk_hi[sp] = hi;
      stk_lo[sp + 1] = lo;
      stk_hi[sp + 1] = mid;
      sp += 2;
    }
  }
  *out_rc = root_cnt;
  *out_h = h;
}

int main(void) {
  uint64_t t0 = clock_ns();
  uint64_t rng = 0x9705704a1b2c3d4eULL;
  uint64_t checksum = FNV_OFFSET, total_roots = 0;

  for (size_t tr = 0; tr < TRIALS; tr++) {
    RPoly p = rpoly_zero();
    p.c[0] = 1.0;
    for (size_t k = 0; k < 6; k++) {
      rng = splitmix64(rng);
      double root = -2.8 + (double)k * 0.95 + (double)(rng & 1023ULL) * 0.0005;
      RPoly np = rpoly_zero();
      np.deg = p.deg + 1;
      for (size_t i = 0; i <= p.deg; i++) {
        np.c[i] -= p.c[i] * root;
        np.c[i + 1] += p.c[i];
      }
      p = np;
    }
    RPoly np2 = rpoly_zero();
    np2.deg = p.deg + 2;
    for (size_t i = 0; i <= p.deg; i++) {
      np2.c[i] += p.c[i] * 1.25;
      np2.c[i + 1] += p.c[i] * 0.5;
      np2.c[i + 2] += p.c[i];
    }
    SturmChain sc = sturm_build(np2);
    uint64_t rc = 0, rh = 0;
    isolate_and_refine(&sc, -4.13, 4.07, &rc, &rh);
    total_roots += rc;
    checksum = fnv_mix(checksum, rh);
  }
  checksum = fnv_mix(checksum, total_roots);

  uint64_t t1 = clock_ns();
  printf("RESULT b0488_sturm_interval_roots checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
