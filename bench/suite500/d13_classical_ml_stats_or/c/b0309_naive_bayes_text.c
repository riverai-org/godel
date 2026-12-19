#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_TRAIN 8192
#define N_TEST 8192
#define N_CLASS 6
#define VOCAB 256
#define DOC_LEN 20
#define G_DIM 12
#define LOG_2PI 1.8378770664093453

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

static void gen_corpus(size_t n, uint64_t seed, uint16_t *restrict toks,
                       double *restrict feats, uint8_t *restrict labels) {
  uint64_t rng = seed;
  for (size_t i = 0; i < n; i++) {
    size_t c = i % N_CLASS;
    labels[i] = (uint8_t)c;
    uint16_t *tb = toks + i * DOC_LEN;
    for (size_t k = 0; k < DOC_LEN; k++) {
      rng = splitmix64(rng);
      uint64_t tok = (rng & 3ULL) == 0ULL
                         ? ((rng >> 8) % VOCAB)
                         : ((c * 40 + (size_t)((rng >> 8) % 64)) % VOCAB);
      tb[k] = (uint16_t)tok;
    }
    double *fb = feats + i * G_DIM;
    double cf = (double)c * 0.45;
    for (size_t d = 0; d < G_DIM; d++) {
      rng = splitmix64(rng);
      double shift = (d == c) ? 1.4 : cf * 0.2;
      fb[d] = shift + u_sym(rng) * 1.2;
    }
  }
}

int main(void) {
  uint16_t *tr_toks = (uint16_t *)malloc(N_TRAIN * DOC_LEN * sizeof(uint16_t));
  double *tr_feats = (double *)malloc(N_TRAIN * G_DIM * sizeof(double));
  uint8_t *tr_y = (uint8_t *)malloc(N_TRAIN);
  uint16_t *te_toks = (uint16_t *)malloc(N_TEST * DOC_LEN * sizeof(uint16_t));
  double *te_feats = (double *)malloc(N_TEST * G_DIM * sizeof(double));
  uint8_t *te_y = (uint8_t *)malloc(N_TEST);

  gen_corpus(N_TRAIN, 0x0623aa1100112233ULL, tr_toks, tr_feats, tr_y);
  gen_corpus(N_TEST, 0x0623bb2244556677ULL, te_toks, te_feats, te_y);

  uint64_t t0 = clock_ns();
  uint32_t c_cnt[N_CLASS] = {0}, tok_cnt[N_CLASS * VOCAB] = {0}, c_tok_tot[N_CLASS] = {0};
  double g_sum[N_CLASS * G_DIM] = {0}, g_sq[N_CLASS * G_DIM] = {0};
  for (size_t i = 0; i < N_TRAIN; i++) {
    size_t c = tr_y[i];
    c_cnt[c]++;
    const uint16_t *restrict tb = tr_toks + i * DOC_LEN;
    uint32_t *restrict tc = tok_cnt + c * VOCAB;
    for (size_t k = 0; k < DOC_LEN; k++) tc[tb[k]]++;
    c_tok_tot[c] += DOC_LEN;
    const double *restrict fb = tr_feats + i * G_DIM;
    double *restrict gs = g_sum + c * G_DIM, *restrict gq = g_sq + c * G_DIM;
    for (size_t d = 0; d < G_DIM; d++) { double v = fb[d]; gs[d] += v; gq[d] += v * v; }
  }
  double log_prior[N_CLASS], log_tok[N_CLASS * VOCAB];
  double g_mean[N_CLASS * G_DIM], g_inv_var[N_CLASS * G_DIM], g_log_norm[N_CLASS];
  double log_n = log((double)N_TRAIN);
  for (size_t c = 0; c < N_CLASS; c++) {
    double nc = (double)c_cnt[c];
    log_prior[c] = log(nc) - log_n;
    double den = log((double)c_tok_tot[c] + (double)VOCAB);
    for (size_t w = 0; w < VOCAB; w++) {
      log_tok[c * VOCAB + w] = log((double)tok_cnt[c * VOCAB + w] + 1.0) - den;
    }
    double inv_c = 1.0 / nc, ldet = 0.0;
    for (size_t d = 0; d < G_DIM; d++) {
      double m = g_sum[c * G_DIM + d] * inv_c;
      double v = g_sq[c * G_DIM + d] * inv_c - m * m;
      double vf = v > 0.01 ? v : 0.01;
      g_mean[c * G_DIM + d] = m;
      g_inv_var[c * G_DIM + d] = 1.0 / vf;
      ldet += log(vf);
    }
    g_log_norm[c] = -0.5 * ((double)G_DIM * LOG_2PI + ldet);
  }

  uint64_t correct = 0, pred_hash = 0xcbf29ce484222325ULL;
  double score_sum = 0.0;
  for (size_t i = 0; i < N_TEST; i++) {
    const uint16_t *restrict tb = te_toks + i * DOC_LEN;
    const double *restrict fb = te_feats + i * G_DIM;
    size_t best_c = 0;
    double best_lp = -1e30;
    for (size_t c = 0; c < N_CLASS; c++) {
      double lp = log_prior[c] + g_log_norm[c];
      const double *restrict lt = log_tok + c * VOCAB;
      for (size_t k = 0; k < DOC_LEN; k++) lp += lt[tb[k]];
      const double *restrict gm = g_mean + c * G_DIM;
      const double *restrict iv = g_inv_var + c * G_DIM;
      double quad = 0.0;
      for (size_t d = 0; d < G_DIM; d++) { double diff = fb[d] - gm[d]; quad += diff * diff * iv[d]; }
      lp -= 0.5 * quad;
      if (lp > best_lp + 1e-11) { best_lp = lp; best_c = c; }
    }
    if (best_c == te_y[i]) correct++;
    pred_hash = fnv_mix(pred_hash, (uint64_t)best_c);
    score_sum += best_lp;
  }
  uint64_t t1 = clock_ns();

  uint64_t checksum = fnv_mix(pred_hash, correct);
  checksum = fnv_mix(checksum, quantize_1e4(score_sum / (double)N_TEST));
  printf("RESULT b0309_naive_bayes_text checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(tr_toks); free(tr_feats); free(tr_y); free(te_toks); free(te_feats); free(te_y);
  return 0;
}
