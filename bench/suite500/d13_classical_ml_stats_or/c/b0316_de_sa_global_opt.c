#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 16
#define NP 80
#define DE_GENS 400
#define SA_STEPS 20000
#define TWO_PI 6.283185307179586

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

static inline double clamp_box(double v) {
  return v < -5.12 ? -5.12 : (v > 5.12 ? 5.12 : v);
}

static inline double eval_rastrigin(const double *restrict x) {
  double s = 10.0 * (double)D;
  for (size_t d = 0; d < D; d++) s += x[d] * x[d] - 10.0 * cos(TWO_PI * x[d]);
  return s;
}

int main(void) {
  double pop[NP * D], fit[NP], trial[D], best_x[D];
  uint64_t rng = 0x0637de5a00112233ULL;
  size_t best_idx = 0;
  double best_f = 1e30;
  for (size_t i = 0; i < NP; i++) {
    for (size_t d = 0; d < D; d++) { rng = splitmix64(rng); pop[i * D + d] = (u01(rng) - 0.5) * 10.24; }
    fit[i] = eval_rastrigin(pop + i * D);
    if (fit[i] < best_f) { best_f = fit[i]; best_idx = i; }
  }
  memcpy(best_x, pop + best_idx * D, D * sizeof(double));

  uint64_t t0 = clock_ns();
  uint64_t de_imp = 0;
  for (size_t gen = 0; gen < DE_GENS; gen++) {
    for (size_t i = 0; i < NP; i++) {
      rng = splitmix64(rng); size_t a = (size_t)(rng % NP); if (a == i) a = (a + 1) % NP;
      rng = splitmix64(rng); size_t b = (size_t)(rng % NP); if (b == i || b == a) b = (b + 2) % NP;
      rng = splitmix64(rng); size_t c = (size_t)(rng % NP); if (c == i || c == a || c == b) c = (c + 3) % NP;
      rng = splitmix64(rng); size_t j_rand = (size_t)(rng % D);
      const double *pa = pop + a * D, *pb = pop + b * D, *pc = pop + c * D;
      double *pi = pop + i * D;
      for (size_t d = 0; d < D; d++) {
        rng = splitmix64(rng);
        trial[d] = (d == j_rand || u01(rng) < 0.8) ? clamp_box(pa[d] + 0.65 * (pb[d] - pc[d])) : pi[d];
      }
      double ft = eval_rastrigin(trial);
      if (ft + 1e-12 < fit[i]) {
        memcpy(pi, trial, D * sizeof(double));
        fit[i] = ft; de_imp++;
        if (ft + 1e-12 < best_f) { best_f = ft; memcpy(best_x, trial, D * sizeof(double)); }
      }
    }
  }
  double de_best = best_f, cur_f = best_f, temp = 2.0;
  memcpy(trial, best_x, D * sizeof(double));
  uint64_t sa_acc = 0;
  for (size_t st = 0; st < SA_STEPS; st++) {
    rng = splitmix64(rng); size_t dim = (size_t)(rng % D);
    rng = splitmix64(rng); double old_v = trial[dim];
    double step_w = 0.15 * (sqrt(temp) + 0.02);
    trial[dim] = clamp_box(old_v + (u01(rng) - 0.5) * 2.0 * step_w);
    double nf = eval_rastrigin(trial), delta = nf - cur_f;
    rng = splitmix64(rng);
    if (delta <= 0.0 || u01(rng) < exp(-delta / temp)) {
      cur_f = nf; sa_acc++;
      if (nf + 1e-12 < best_f) { best_f = nf; memcpy(best_x, trial, D * sizeof(double)); }
    } else {
      trial[dim] = old_v;
    }
    temp *= 0.9996;
    if (temp < 1e-5) temp = 1e-5;
  }
  uint64_t t1 = clock_ns();
  double norm_x = 0.0;
  for (size_t d = 0; d < D; d++) norm_x += best_x[d] * best_x[d];
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, de_imp);
  checksum = fnv_mix(checksum, sa_acc);
  checksum = fnv_mix(checksum, quantize_1e4(de_best));
  checksum = fnv_mix(checksum, quantize_1e4(best_f));
  checksum = fnv_mix(checksum, quantize_1e4(sqrt(norm_x)));
  printf("RESULT b0316_de_sa_global_opt checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  return 0;
}
