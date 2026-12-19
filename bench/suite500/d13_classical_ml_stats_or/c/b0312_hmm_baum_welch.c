#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define S 12
#define V 24
#define T_LEN 1024
#define EM_ITERS 25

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

static inline double u01(uint64_t r) {
  return (double)((r >> 16) & 0x7fffffffULL) * (1.0 / 2147483648.0);
}

static inline uint64_t quantize_1e4(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 10000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static double forward_backward(const uint8_t *restrict obs, const double *restrict pi,
                               const double *restrict trans, const double *restrict emit,
                               double *restrict alpha, double *restrict beta,
                               double *restrict scale) {
  size_t o0 = obs[0];
  double s0 = 0.0;
  for (size_t i = 0; i < S; i++) { alpha[i] = pi[i] * emit[i * V + o0]; s0 += alpha[i]; }
  double c0 = 1.0 / (s0 + 1e-30);
  scale[0] = c0;
  for (size_t i = 0; i < S; i++) alpha[i] *= c0;

  for (size_t t = 1; t < T_LEN; t++) {
    size_t ot = obs[t];
    const double *restrict ap = alpha + (t - 1) * S;
    double *restrict ac = alpha + t * S;
    double st = 0.0;
    for (size_t j = 0; j < S; j++) {
      double acc = 0.0;
      for (size_t i = 0; i < S; i++) acc += ap[i] * trans[i * S + j];
      ac[j] = acc * emit[j * V + ot];
      st += ac[j];
    }
    double ct = 1.0 / (st + 1e-30);
    scale[t] = ct;
    for (size_t j = 0; j < S; j++) ac[j] *= ct;
  }

  double *restrict blast = beta + (T_LEN - 1) * S;
  for (size_t i = 0; i < S; i++) blast[i] = scale[T_LEN - 1];
  for (size_t rev = 0; rev + 1 < T_LEN; rev++) {
    size_t t = T_LEN - 2 - rev;
    size_t o_next = obs[t + 1];
    double *restrict bc = beta + t * S;
    const double *restrict bn = beta + (t + 1) * S;
    double ct = scale[t];
    for (size_t i = 0; i < S; i++) {
      double acc = 0.0;
      const double *restrict ti = trans + i * S;
      for (size_t j = 0; j < S; j++) acc += ti[j] * emit[j * V + o_next] * bn[j];
      bc[i] = acc * ct;
    }
  }
  double ll = 0.0;
  for (size_t t = 0; t < T_LEN; t++) ll -= log(scale[t]);
  return ll;
}

static void m_step(const uint8_t *restrict obs, const double *restrict alpha,
                   const double *restrict beta, double *restrict pi,
                   double *restrict trans, double *restrict emit) {
  double xi_acc[S * S], gam_acc[S], emit_acc[S * V];
  for (size_t k = 0; k < S * S; k++) xi_acc[k] = 1e-6;
  for (size_t k = 0; k < S * V; k++) emit_acc[k] = 1e-6;
  for (size_t i = 0; i < S; i++) gam_acc[i] = 1e-6;

  for (size_t t = 0; t + 1 < T_LEN; t++) {
    const double *restrict ac = alpha + t * S;
    const double *restrict bn = beta + (t + 1) * S;
    size_t o_next = obs[t + 1], o_cur = obs[t];
    double denom = 1e-30;
    for (size_t i = 0; i < S; i++) {
      const double *restrict ti = trans + i * S;
      for (size_t j = 0; j < S; j++) denom += ac[i] * ti[j] * emit[j * V + o_next] * bn[j];
    }
    double inv_d = 1.0 / denom;
    for (size_t i = 0; i < S; i++) {
      const double *restrict ti = trans + i * S;
      double *restrict xi = xi_acc + i * S;
      double gi = 0.0;
      for (size_t j = 0; j < S; j++) {
        double xij = ac[i] * ti[j] * emit[j * V + o_next] * bn[j] * inv_d;
        xi[j] += xij;
        gi += xij;
      }
      gam_acc[i] += gi;
      emit_acc[i * V + o_cur] += gi;
      if (t == 0) pi[i] = gi;
    }
  }
  const double *restrict alast = alpha + (T_LEN - 1) * S;
  size_t o_last = obs[T_LEN - 1];
  double pi_s = 1e-30;
  for (size_t i = 0; i < S; i++) { pi_s += pi[i]; emit_acc[i * V + o_last] += alast[i]; }
  for (size_t i = 0; i < S; i++) {
    pi[i] /= pi_s;
    double inv_g = 1.0 / gam_acc[i];
    for (size_t j = 0; j < S; j++) trans[i * S + j] = xi_acc[i * S + j] * inv_g;
    double e_sum = 0.0;
    for (size_t o = 0; o < V; o++) e_sum += emit_acc[i * V + o];
    double inv_e = 1.0 / e_sum;
    for (size_t o = 0; o < V; o++) emit[i * V + o] = emit_acc[i * V + o] * inv_e;
  }
}

int main(void) {
  uint8_t obs[T_LEN];
  uint64_t rng = 0x0626ba0000112233ULL;
  size_t state = 0;
  for (size_t t = 0; t < T_LEN; t++) {
    rng = splitmix64(rng);
    if ((rng & 3ULL) == 0ULL) state = (state + 1 + (size_t)((rng >> 4) % 3)) % S;
    rng = splitmix64(rng);
    obs[t] = (uint8_t)((state * 2 + (size_t)(rng % 5)) % V);
  }
  double pi[S], trans[S * S], emit[S * V];
  rng = 0x0626112233445566ULL;
  double ps = 0.0;
  for (size_t i = 0; i < S; i++) { rng = splitmix64(rng); pi[i] = 0.2 + u01(rng); ps += pi[i]; }
  for (size_t i = 0; i < S; i++) {
    pi[i] /= ps;
    double ts = 0.0;
    for (size_t j = 0; j < S; j++) {
      rng = splitmix64(rng);
      trans[i * S + j] = (i == j ? 1.5 : 0.2) + u01(rng);
      ts += trans[i * S + j];
    }
    for (size_t j = 0; j < S; j++) trans[i * S + j] /= ts;
    double es = 0.0;
    for (size_t o = 0; o < V; o++) { rng = splitmix64(rng); emit[i * V + o] = 0.1 + u01(rng); es += emit[i * V + o]; }
    for (size_t o = 0; o < V; o++) emit[i * V + o] /= es;
  }

  double *alpha = (double *)malloc(T_LEN * S * sizeof(double));
  double *beta = (double *)malloc(T_LEN * S * sizeof(double));
  double *scale = (double *)malloc(T_LEN * sizeof(double));

  uint64_t t0 = clock_ns();
  double ll_first = 0.0, ll_last = 0.0;
  for (size_t it = 0; it < EM_ITERS; it++) {
    double ll = forward_backward(obs, pi, trans, emit, alpha, beta, scale);
    if (it == 0) ll_first = ll;
    ll_last = ll;
    m_step(obs, alpha, beta, pi, trans, emit);
  }
  double diag_sum = 0.0;
  for (size_t i = 0; i < S; i++) diag_sum += trans[i * S + i];
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, quantize_1e4(ll_first));
  checksum = fnv_mix(checksum, quantize_1e4(ll_last));
  checksum = fnv_mix(checksum, quantize_1e4(diag_sum));
  printf("RESULT b0312_hmm_baum_welch checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(alpha); free(beta); free(scale);
  return 0;
}
