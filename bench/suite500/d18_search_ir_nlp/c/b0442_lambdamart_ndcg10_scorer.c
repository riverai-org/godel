#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_GROUPS = 160, DOCS_PER_GROUP = 32, N_FEATS = 8, N_ROUNDS = 16 };
static const double SIGMA = 1.0, LR = 0.15;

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

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static inline uint64_t quantize_1e4(double x) {
  return (uint64_t)(int64_t)llrint(x * 10000.0);
}

static inline double gain_of_label(uint8_t lbl) {
  static const double g[5] = {0.0, 1.0, 3.0, 7.0, 15.0};
  return lbl < 5 ? g[lbl] : 15.0;
}

typedef struct {
  double *feats;
  uint8_t *labels;
  double *scores;
  double *lambdas;
  double *hess;
  double disc[DOCS_PER_GROUP];
  double *idcg10;
} LambdaMart;

static LambdaMart lm_build(size_t n_groups, uint64_t seed) {
  LambdaMart lm;
  size_t total = n_groups * DOCS_PER_GROUP;
  lm.feats = (double *)malloc(total * N_FEATS * sizeof(double));
  lm.labels = (uint8_t *)malloc(total);
  lm.scores = (double *)malloc(total * sizeof(double));
  lm.lambdas = (double *)calloc(total, sizeof(double));
  lm.hess = (double *)calloc(total, sizeof(double));
  lm.idcg10 = (double *)malloc(n_groups * sizeof(double));

  double inv_ln2 = 1.0 / log(2.0);
  for (size_t r = 0; r < DOCS_PER_GROUP; r++) {
    lm.disc[r] = (r < 10) ? (1.0 / (log((double)(r + 2)) * inv_ln2)) : 0.0;
  }
  uint64_t rng = seed;
  for (size_t g = 0; g < n_groups; g++) {
    size_t gbase = g * DOCS_PER_GROUP;
    double gg[DOCS_PER_GROUP];
    for (size_t d = 0; d < DOCS_PER_GROUP; d++) {
      size_t row = gbase + d;
      double true_sig = 0.0;
      for (size_t f = 0; f < N_FEATS; f++) {
        rng = splitmix64(rng);
        double fv = (double)((int64_t)(rng & 255ULL) - 128) * 0.01;
        lm.feats[row * N_FEATS + f] = fv;
        true_sig += ((f & 1) == 0 ? 1.2 : -0.7) * fv;
      }
      uint8_t lbl = (true_sig > 1.8) ? 4 : (true_sig > 0.9) ? 3 : (true_sig > 0.1) ? 2 : (true_sig > -0.6) ? 1 : 0;
      lm.labels[row] = lbl;
      gg[d] = gain_of_label(lbl);
      lm.scores[row] = lm.feats[row * N_FEATS] * 0.2;
    }
    for (size_t i = 1; i < DOCS_PER_GROUP; i++) {
      double key = gg[i]; size_t j = i;
      while (j > 0 && gg[j - 1] < key) { gg[j] = gg[j - 1]; j--; }
      gg[j] = key;
    }
    double idcg = 0.0;
    for (size_t r = 0; r < 10; r++) idcg += gg[r] * lm.disc[r];
    lm.idcg10[g] = idcg > 0.0 ? idcg : 1.0;
  }
  return lm;
}

static double compute_lambdas(LambdaMart *restrict lm, size_t n_groups) {
  double ndcg_sum = 0.0;
  size_t ord[DOCS_PER_GROUP];
  for (size_t g = 0; g < n_groups; g++) {
    size_t base = g * DOCS_PER_GROUP;
    double *restrict sc = lm->scores + base;
    double *restrict la = lm->lambdas + base;
    double *restrict he = lm->hess + base;
    const uint8_t *restrict lb = lm->labels + base;
    for (size_t d = 0; d < DOCS_PER_GROUP; d++) { ord[d] = d; la[d] = 0.0; he[d] = 0.0; }
    for (size_t i = 1; i < DOCS_PER_GROUP; i++) {
      size_t kd = ord[i]; double ks = sc[kd]; size_t j = i;
      while (j > 0 && sc[ord[j - 1]] < ks) { ord[j] = ord[j - 1]; j--; }
      ord[j] = kd;
    }
    double inv_idcg = 1.0 / lm->idcg10[g], dcg = 0.0;
    for (size_t r = 0; r < 10; r++) dcg += gain_of_label(lb[ord[r]]) * lm->disc[r];
    ndcg_sum += dcg * inv_idcg;

    for (size_t ri = 0; ri < DOCS_PER_GROUP; ri++) {
      size_t di = ord[ri]; uint8_t li = lb[di]; double gi = gain_of_label(li), si = sc[di];
      for (size_t rj = ri + 1; rj < DOCS_PER_GROUP; rj++) {
        size_t dj = ord[rj]; uint8_t lj = lb[dj];
        if (li == lj) continue;
        double gj = gain_of_label(lj), sj = sc[dj];
        double dd = lm->disc[ri] - lm->disc[rj];
        double delta = fabs(gi - gj) * fabs(dd) * inv_idcg;
        if (delta <= 0.0) continue;
        double s_diff = (li > lj) ? (si - sj) : (sj - si);
        double clamped = (SIGMA * s_diff > 30.0) ? 30.0 : (SIGMA * s_diff < -30.0 ? -30.0 : SIGMA * s_diff);
        double rho = 1.0 / (1.0 + exp(clamped));
        double lam = SIGMA * rho * delta;
        double hes = SIGMA * SIGMA * rho * (1.0 - rho) * delta;
        if (li > lj) { la[di] -= lam; la[dj] += lam; }
        else { la[di] += lam; la[dj] -= lam; }
        he[di] += hes; he[dj] += hes;
      }
    }
  }
  return ndcg_sum / (double)n_groups;
}

static void boost_stump(LambdaMart *restrict lm, size_t n_groups, size_t fidx) {
  size_t total = n_groups * DOCS_PER_GROUP;
  double gl = 0.0, hl = 1.0, gr = 0.0, hr = 1.0;
  for (size_t r = 0; r < total; r++) {
    if (lm->feats[r * N_FEATS + fidx] <= 0.0) { gl += lm->lambdas[r]; hl += lm->hess[r]; }
    else { gr += lm->lambdas[r]; hr += lm->hess[r]; }
  }
  double wl = -LR * (gl / hl), wr = -LR * (gr / hr);
  for (size_t r = 0; r < total; r++) {
    lm->scores[r] += (lm->feats[r * N_FEATS + fidx] <= 0.0) ? wl : wr;
  }
}

int main(void) {
  LambdaMart lm = lm_build(N_GROUPS, 0x8800123456789abcULL);
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < N_ROUNDS; r++) {
    double ndcg = compute_lambdas(&lm, N_GROUPS);
    boost_stump(&lm, N_GROUPS, r % N_FEATS);
    checksum = fnv_mix(checksum, quantize_1e4(ndcg));
  }
  double final_ndcg = compute_lambdas(&lm, N_GROUPS);
  double score_sum = 0.0;
  for (size_t i = 0; i < N_GROUPS * DOCS_PER_GROUP; i++) score_sum += lm.scores[i];
  checksum = fnv_mix(fnv_mix(checksum, quantize_1e4(final_ndcg)), quantize_1e4(score_sum));
  uint64_t t1 = clock_ns();
  printf("RESULT b0442_lambdamart_ndcg10_scorer checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(lm.idcg10); free(lm.hess); free(lm.lambdas); free(lm.scores); free(lm.labels); free(lm.feats);
  return 0;
}
