#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SAMPLES 2048
#define DIM 24
#define K 4
#define N_PARAMS 96
#define M_HIST 8
#define MAX_ITERS 30
#define L2_REG 0.01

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

static inline double u_sym(uint64_t r) {
  int64_t s = (int64_t)((r >> 16) & 0x7fffffffULL) - 1073741824LL;
  return (double)s * (1.0 / 1073741824.0);
}

static inline uint64_t quantize_1e5(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x * 100000.0 + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline double dot_p(const double *restrict a, const double *restrict b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

static double eval_loss_grad(const double *restrict x, const uint8_t *restrict y,
                             const double *restrict w, double *restrict grad) {
  for (size_t p = 0; p < N_PARAMS; p++) grad[p] = L2_REG * w[p];
  double loss = 0.0;
  const double inv_n = 1.0 / (double)N_SAMPLES;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    const double *restrict xi = x + i * DIM;
    double z0 = 0.0, z1 = 0.0, z2 = 0.0, z3 = 0.0;
    for (size_t d = 0; d < DIM; d++) {
      double xv = xi[d];
      z0 += w[d] * xv;
      z1 += w[DIM + d] * xv;
      z2 += w[2 * DIM + d] * xv;
      z3 += w[3 * DIM + d] * xv;
    }
    double mx = z0;
    if (z1 > mx) mx = z1;
    if (z2 > mx) mx = z2;
    if (z3 > mx) mx = z3;
    double e0 = exp(z0 - mx), e1 = exp(z1 - mx), e2 = exp(z2 - mx), e3 = exp(z3 - mx);
    double se = e0 + e1 + e2 + e3, inv_se = 1.0 / se;
    double p0 = e0 * inv_se, p1 = e1 * inv_se, p2 = e2 * inv_se, p3 = e3 * inv_se;
    uint8_t yi = y[i];
    double zy = (yi == 0) ? z0 : (yi == 1 ? z1 : (yi == 2 ? z2 : z3));
    loss += (mx + log(se) - zy);
    double g0 = ((yi == 0) ? p0 - 1.0 : p0) * inv_n;
    double g1 = ((yi == 1) ? p1 - 1.0 : p1) * inv_n;
    double g2 = ((yi == 2) ? p2 - 1.0 : p2) * inv_n;
    double g3 = ((yi == 3) ? p3 - 1.0 : p3) * inv_n;
    for (size_t d = 0; d < DIM; d++) {
      double xv = xi[d];
      grad[d] += g0 * xv;
      grad[DIM + d] += g1 * xv;
      grad[2 * DIM + d] += g2 * xv;
      grad[3 * DIM + d] += g3 * xv;
    }
  }
  return loss * inv_n + 0.5 * L2_REG * dot_p(w, w, N_PARAMS);
}

static void lbfgs_two_loop(const double *restrict g, const double *restrict s_hist,
                           const double *restrict y_hist, const double *restrict rho,
                           size_t hist_len, size_t hist_head, double *restrict q,
                           double *restrict alpha) {
  memcpy(q, g, N_PARAMS * sizeof(double));
  for (size_t idx = hist_len; idx > 0; idx--) {
    size_t slot = (hist_head + M_HIST - (hist_len - idx + 1)) % M_HIST;
    double a = rho[slot] * dot_p(s_hist + slot * N_PARAMS, q, N_PARAMS);
    alpha[slot] = a;
    const double *restrict ys = y_hist + slot * N_PARAMS;
    for (size_t p = 0; p < N_PARAMS; p++) q[p] -= a * ys[p];
  }
  if (hist_len > 0) {
    size_t last = (hist_head + M_HIST - 1) % M_HIST;
    double yy = dot_p(y_hist + last * N_PARAMS, y_hist + last * N_PARAMS, N_PARAMS);
    double sy = dot_p(s_hist + last * N_PARAMS, y_hist + last * N_PARAMS, N_PARAMS);
    double gamma = yy > 1e-18 ? sy / yy : 1.0;
    for (size_t p = 0; p < N_PARAMS; p++) q[p] *= gamma;
  }
  for (size_t k = 0; k < hist_len; k++) {
    size_t slot = (hist_head + M_HIST - hist_len + k) % M_HIST;
    double beta = rho[slot] * dot_p(y_hist + slot * N_PARAMS, q, N_PARAMS);
    double diff = alpha[slot] - beta;
    const double *restrict ss = s_hist + slot * N_PARAMS;
    for (size_t p = 0; p < N_PARAMS; p++) q[p] += diff * ss[p];
  }
  for (size_t p = 0; p < N_PARAMS; p++) q[p] = -q[p];
}

int main(void) {
  double *x = (double *)malloc(N_SAMPLES * DIM * sizeof(double));
  uint8_t *y = (uint8_t *)malloc(N_SAMPLES);
  double true_w[N_PARAMS], w[N_PARAMS] = {0}, w_try[N_PARAMS];
  double g[N_PARAMS], g_try[N_PARAMS], dir[N_PARAMS];
  double s_hist[M_HIST * N_PARAMS] = {0}, y_hist[M_HIST * N_PARAMS] = {0};
  double rho[M_HIST] = {0}, alpha[M_HIST] = {0};

  uint64_t rng = 0x06151b4900112233ULL;
  for (size_t p = 0; p < N_PARAMS; p++) { rng = splitmix64(rng); true_w[p] = u_sym(rng) * 1.4; }
  for (size_t i = 0; i < N_SAMPLES; i++) {
    double *xi = x + i * DIM;
    for (size_t d = 0; d < DIM; d++) { rng = splitmix64(rng); xi[d] = u_sym(rng); }
    uint8_t best_c = 0;
    double best_s = -1e30;
    for (size_t c = 0; c < K; c++) {
      double s = dot_p(true_w + c * DIM, xi, DIM);
      if (s > best_s) { best_s = s; best_c = (uint8_t)c; }
    }
    y[i] = best_c;
  }

  uint64_t t0 = clock_ns();
  double f_cur = eval_loss_grad(x, y, w, g);
  size_t hist_len = 0, hist_head = 0;
  for (size_t it = 0; it < MAX_ITERS; it++) {
    lbfgs_two_loop(g, s_hist, y_hist, rho, hist_len, hist_head, dir, alpha);
    double dg = dot_p(dir, g, N_PARAMS);
    if (dg >= 0.0) {
      for (size_t p = 0; p < N_PARAMS; p++) dir[p] = -g[p];
      dg = dot_p(dir, g, N_PARAMS);
    }
    double step = 1.0, f_next = f_cur;
    for (size_t ls = 0; ls < 10; ls++) {
      for (size_t p = 0; p < N_PARAMS; p++) w_try[p] = w[p] + step * dir[p];
      f_next = eval_loss_grad(x, y, w_try, g_try);
      if (f_next <= f_cur + 0.0001 * step * dg) break;
      step *= 0.5;
    }
    size_t slot = hist_head;
    double *ss = s_hist + slot * N_PARAMS, *ys = y_hist + slot * N_PARAMS;
    double sy = 0.0;
    for (size_t p = 0; p < N_PARAMS; p++) {
      double sp_v = w_try[p] - w[p], yp_v = g_try[p] - g[p];
      ss[p] = sp_v; ys[p] = yp_v;
      sy += sp_v * yp_v;
      w[p] = w_try[p]; g[p] = g_try[p];
    }
    if (sy > 1e-12) {
      rho[slot] = 1.0 / sy;
      hist_head = (hist_head + 1) % M_HIST;
      if (hist_len < M_HIST) hist_len++;
    }
    f_cur = f_next;
  }
  uint64_t correct = 0;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    uint8_t best_c = 0;
    double best_s = -1e30;
    for (size_t c = 0; c < K; c++) {
      double s = dot_p(w + c * DIM, x + i * DIM, DIM);
      if (s > best_s) { best_s = s; best_c = (uint8_t)c; }
    }
    if (best_c == y[i]) correct++;
  }
  uint64_t t1 = clock_ns();
  double w_norm = sqrt(dot_p(w, w, N_PARAMS));
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, correct);
  checksum = fnv_mix(checksum, quantize_1e5(f_cur));
  checksum = fnv_mix(checksum, quantize_1e5(w_norm));
  printf("RESULT b0304_lbfgs_multinomial_logreg checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(x); free(y);
  return 0;
}
