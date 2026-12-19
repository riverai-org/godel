#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_ARMS 16
#define UCB_ROUNDS 16384
#define LIN_ARMS 12
#define DIM 12
#define LIN_ROUNDS 4096
#define LIN_ALPHA 0.85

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

static void run_ucb1_and_thompson(uint64_t seed, double *out_u, double *out_t, uint64_t *out_best) {
  double true_p[N_ARMS], ucb_s[N_ARMS] = {0}, ts_a[N_ARMS], ts_b[N_ARMS];
  uint32_t ucb_n[N_ARMS] = {0};
  for (size_t a = 0; a < N_ARMS; a++) { true_p[a] = 0.15 + 0.045 * (double)a; ts_a[a] = 1.0; ts_b[a] = 1.0; }
  uint64_t rng = seed, best_pulls = 0;
  double ucb_rew = 0.0, ts_rew = 0.0;
  for (size_t t = 1; t <= UCB_ROUNDS; t++) {
    size_t chosen_u = 0;
    if (t <= N_ARMS) chosen_u = t - 1;
    else {
      double ln_t = log((double)t), best_v = -1e30;
      for (size_t a = 0; a < N_ARMS; a++) {
        double na = (double)ucb_n[a];
        double score = ucb_s[a] / na + sqrt(2.0 * ln_t / na);
        if (score > best_v + 1e-12) { best_v = score; chosen_u = a; }
      }
    }
    rng = splitmix64(rng);
    double r_u = u01(rng) < true_p[chosen_u] ? 1.0 : 0.0;
    ucb_n[chosen_u]++; ucb_s[chosen_u] += r_u; ucb_rew += r_u;
    if (chosen_u == N_ARMS - 1) best_pulls++;

    size_t chosen_t = 0;
    double best_sample = -1e30;
    for (size_t a = 0; a < N_ARMS; a++) {
      double al = ts_a[a], be = ts_b[a], ab = al + be;
      double mean = al / ab, std_d = sqrt(al * be / (ab * ab * (ab + 1.0)));
      double z = 0.0;
      for (size_t k = 0; k < 4; k++) { rng = splitmix64(rng); z += u01(rng); }
      double sample = mean + std_d * (z - 2.0) * 1.7320508075688772;
      if (sample > best_sample + 1e-12) { best_sample = sample; chosen_t = a; }
    }
    rng = splitmix64(rng);
    double r_t = u01(rng) < true_p[chosen_t] ? 1.0 : 0.0;
    ts_a[chosen_t] += r_t; ts_b[chosen_t] += (1.0 - r_t); ts_rew += r_t;
  }
  *out_u = ucb_rew; *out_t = ts_rew; *out_best = best_pulls;
}

static double run_linucb(double *restrict a_inv, double *restrict b_vec, double *restrict theta,
                         const double *restrict true_w, uint64_t seed, uint64_t *restrict out_h) {
  uint64_t rng = seed, arm_hash = 0xcbf29ce484222325ULL;
  double total_rew = 0.0, ctx[DIM], ax[DIM];
  for (size_t t = 0; t < LIN_ROUNDS; t++) {
    double n2 = 0.0;
    for (size_t d = 0; d < DIM; d++) { rng = splitmix64(rng); ctx[d] = u01(rng) - 0.5; n2 += ctx[d] * ctx[d]; }
    double inv_n = 1.0 / (sqrt(n2) + 1e-12);
    for (size_t d = 0; d < DIM; d++) ctx[d] *= inv_n;

    size_t best_a = 0;
    double best_p = -1e30;
    for (size_t a = 0; a < LIN_ARMS; a++) {
      const double *restrict am = a_inv + a * DIM * DIM;
      const double *restrict th = theta + a * DIM;
      double mean = 0.0, quad = 0.0;
      for (size_t r = 0; r < DIM; r++) {
        mean += th[r] * ctx[r];
        double row_s = 0.0;
        const double *restrict ar = am + r * DIM;
        for (size_t c = 0; c < DIM; c++) row_s += ar[c] * ctx[c];
        quad += ctx[r] * row_s;
      }
      double ucb = mean + LIN_ALPHA * sqrt(quad > 0.0 ? quad : 0.0);
      if (ucb > best_p + 1e-12) { best_p = ucb; best_a = a; }
    }
    const double *restrict tw = true_w + best_a * DIM;
    double rew = 0.0;
    for (size_t d = 0; d < DIM; d++) rew += tw[d] * ctx[d];
    rng = splitmix64(rng);
    rew += (u01(rng) - 0.5) * 0.2;
    total_rew += rew;
    arm_hash = fnv_mix(arm_hash, (uint64_t)best_a);

    double *restrict am = a_inv + best_a * DIM * DIM;
    double *restrict bv = b_vec + best_a * DIM;
    double *restrict th = theta + best_a * DIM;
    double denom = 1.0;
    for (size_t r = 0; r < DIM; r++) {
      double s = 0.0;
      const double *restrict ar = am + r * DIM;
      for (size_t c = 0; c < DIM; c++) s += ar[c] * ctx[c];
      ax[r] = s;
      denom += ctx[r] * s;
    }
    double inv_den = 1.0 / denom;
    for (size_t r = 0; r < DIM; r++) {
      double ar_s = ax[r] * inv_den;
      double *restrict row = am + r * DIM;
      for (size_t c = 0; c < DIM; c++) row[c] -= ar_s * ax[c];
      bv[r] += rew * ctx[r];
    }
    for (size_t r = 0; r < DIM; r++) {
      double s = 0.0;
      const double *restrict row = am + r * DIM;
      for (size_t c = 0; c < DIM; c++) s += row[c] * bv[c];
      th[r] = s;
    }
  }
  *out_h = arm_hash;
  return total_rew;
}

int main(void) {
  double a_inv[LIN_ARMS * DIM * DIM] = {0}, b_vec[LIN_ARMS * DIM] = {0};
  double theta[LIN_ARMS * DIM] = {0}, true_w[LIN_ARMS * DIM];
  uint64_t rng = 0x0629110011223344ULL;
  for (size_t a = 0; a < LIN_ARMS; a++) {
    for (size_t d = 0; d < DIM; d++) {
      a_inv[a * DIM * DIM + d * DIM + d] = 1.0;
      rng = splitmix64(rng);
      true_w[a * DIM + d] = (u01(rng) - 0.5) * 1.6;
    }
  }
  uint64_t t0 = clock_ns();
  double ucb_r, ts_r;
  uint64_t best_u, arm_h;
  run_ucb1_and_thompson(0x0629aa55bb66cc77ULL, &ucb_r, &ts_r, &best_u);
  double lin_r = run_linucb(a_inv, b_vec, theta, true_w, 0x0629dd88ee99ff00ULL, &arm_h);
  uint64_t t1 = clock_ns();

  uint64_t checksum = fnv_mix(arm_h, best_u);
  checksum = fnv_mix(checksum, quantize_1e4(ucb_r + ts_r));
  checksum = fnv_mix(checksum, quantize_1e4(lin_r));
  printf("RESULT b0314_bandit_thompson_linucb checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
