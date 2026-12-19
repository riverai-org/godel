#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { M_OBS = 256, P_DIM = 10, ROUNDS = 20 };
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  double sh = v * 10000.0 + f64_of_bits(magic_bits);
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline double eval_model(const double *restrict th, double x) {
  double s = th[9] * exp(-0.35 * x);
  for (size_t g = 0; g < 3; g++) {
    double z = (x - th[3 * g + 1]) / th[3 * g + 2];
    s += th[3 * g] * exp(-0.5 * z * z);
  }
  return s;
}

static double eval_cost(const double *restrict th, const double *restrict xs,
                        const double *restrict ys, size_t m) {
  double cost = 0.0;
  for (size_t i = 0; i < m; i++) {
    double r = eval_model(th, xs[i]) - ys[i];
    cost += 0.5 * r * r;
  }
  return cost;
}

static void solve_small_linear(double *restrict a, double *restrict rhs,
                               double *restrict sol, size_t p) {
  for (size_t k = 0; k < p; k++) {
    size_t pk = k;
    double best = fabs(a[k * p + k]);
    for (size_t i = k + 1; i < p; i++) {
      double ab = fabs(a[i * p + k]);
      if (ab > best) { best = ab; pk = i; }
    }
    if (pk != k) {
      for (size_t j = k; j < p; j++) {
        double t = a[k * p + j]; a[k * p + j] = a[pk * p + j]; a[pk * p + j] = t;
      }
      double tr = rhs[k]; rhs[k] = rhs[pk]; rhs[pk] = tr;
    }
    double inv = 1.0 / a[k * p + k];
    for (size_t i = k + 1; i < p; i++) {
      double mult = a[i * p + k] * inv;
      for (size_t j = k + 1; j < p; j++) a[i * p + j] -= mult * a[k * p + j];
      rhs[i] -= mult * rhs[k];
    }
  }
  for (size_t rev = 0; rev < p; rev++) {
    size_t i = p - 1 - rev;
    double s = rhs[i];
    for (size_t j = i + 1; j < p; j++) s -= a[i * p + j] * sol[j];
    sol[i] = s / a[i * p + i];
  }
}

static double lm_fit(const double *restrict xs, const double *restrict ys,
                     double *restrict theta, size_t m, size_t max_iters) {
  double jtj[P_DIM * P_DIM], amat[P_DIM * P_DIM];
  double jtr[P_DIM], rhs[P_DIM], delta[P_DIM], cand[P_DIM], jrow[P_DIM];
  double lam = 0.01, cost = eval_cost(theta, xs, ys, m);
  for (size_t it = 0; it < max_iters; it++) {
    memset(jtj, 0, sizeof(jtj));
    memset(jtr, 0, sizeof(jtr));
    for (size_t i = 0; i < m; i++) {
      double x = xs[i], eb = exp(-0.35 * x);
      double pred = theta[9] * eb;
      jrow[9] = eb;
      for (size_t g = 0; g < 3; g++) {
        double amp = theta[3 * g], mu = theta[3 * g + 1], sig = theta[3 * g + 2];
        double z = (x - mu) / sig, e = exp(-0.5 * z * z);
        pred += amp * e;
        jrow[3 * g] = e;
        jrow[3 * g + 1] = amp * e * z / sig;
        jrow[3 * g + 2] = amp * e * z * z / sig;
      }
      double r = pred - ys[i];
      for (size_t a = 0; a < P_DIM; a++) {
        double ja = jrow[a];
        jtr[a] -= ja * r;
        for (size_t b = a; b < P_DIM; b++) jtj[a * P_DIM + b] += ja * jrow[b];
      }
    }
    for (size_t a = 0; a < P_DIM; a++) {
      for (size_t b = a; b < P_DIM; b++) {
        double v = jtj[a * P_DIM + b];
        amat[a * P_DIM + b] = v; amat[b * P_DIM + a] = v;
      }
      double d = amat[a * P_DIM + a];
      amat[a * P_DIM + a] = d + lam * ((d > 1.0e-4) ? d : 1.0e-4);
      rhs[a] = jtr[a];
    }
    solve_small_linear(amat, rhs, delta, P_DIM);
    for (size_t k = 0; k < P_DIM; k++) cand[k] = theta[k] + delta[k];
    double new_cost = eval_cost(cand, xs, ys, m);
    if (new_cost < cost) {
      memcpy(theta, cand, sizeof(cand));
      cost = new_cost;
      lam = (lam * 0.35 > 1.0e-8) ? (lam * 0.35) : 1.0e-8;
    } else {
      lam = (lam * 4.0 < 1.0e6) ? (lam * 4.0) : 1.0e6;
    }
  }
  return cost;
}

int main(void) {
  double xs[M_OBS], ys[M_OBS], theta[P_DIM], truth[P_DIM];
  uint64_t h = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t rd = 0; rd < ROUNDS; rd++) {
    double f = (double)rd * 0.015;
    truth[0] = 2.4 + 0.3 * f; truth[1] = 1.6 + 0.2 * f; truth[2] = 0.42;
    truth[3] = 3.1 - 0.2 * f; truth[4] = 3.8 + 0.15 * f; truth[5] = 0.55;
    truth[6] = 1.9 + 0.25 * f; truth[7] = 6.2 - 0.1 * f; truth[8] = 0.48;
    truth[9] = 0.85 + 0.1 * f;
    uint64_t rng = 0x4381e7e000000001ULL + (uint64_t)rd * 0x9e3779b97f4a7c15ULL;
    double dx = 8.0 / (double)M_OBS;
    for (size_t i = 0; i < M_OBS; i++) {
      double x = (double)i * dx;
      xs[i] = x;
      rng = splitmix64(rng);
      double noise = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.00005;
      ys[i] = eval_model(truth, x) + noise;
    }
    theta[0] = 2.0; theta[1] = 1.45; theta[2] = 0.52;
    theta[3] = 2.6; theta[4] = 3.65; theta[5] = 0.65;
    theta[6] = 1.5; theta[7] = 6.05; theta[8] = 0.58;
    theta[9] = 0.65;
    double c = lm_fit(xs, ys, theta, M_OBS, 28);
    h = fnv_u64(h, quantize_e4(c * 1000.0));
    for (size_t k = 0; k < P_DIM; k++) h = fnv_u64(h, quantize_e4(theta[k]));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0216_levenberg_marquardt checksum=%llu ns=%llu\n",
         (unsigned long long)h, (unsigned long long)(t1 - t0));
  return 0;
}
