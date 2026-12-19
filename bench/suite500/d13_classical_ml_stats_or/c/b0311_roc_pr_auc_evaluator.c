#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SAMPLES 32768
#define N_MODELS 6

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

static inline int64_t round_nearest_i64(double x) {
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double sh = x + MAGIC_ROUND;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return (int64_t)(bits - MAGIC_BITS);
}

static inline uint64_t quantize_1e6(double x) {
  return (uint64_t)round_nearest_i64(x * 1000000.0);
}

static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
  return (h ^ v) * 0x100000001b3ULL;
}

static void heap_sort_desc(double *restrict scores, uint8_t *restrict labels, size_t n) {
  for (size_t start = n >> 1; start > 0; ) {
    start--;
    size_t root = start;
    for (;;) {
      size_t left = (root << 1) + 1;
      if (left >= n) break;
      size_t right = left + 1;
      size_t best = (right < n && scores[right] < scores[left]) ? right : left;
      if (scores[root] <= scores[best]) break;
      double ts = scores[root]; scores[root] = scores[best]; scores[best] = ts;
      uint8_t tl = labels[root]; labels[root] = labels[best]; labels[best] = tl;
      root = best;
    }
  }
  for (size_t end = n; end > 1; ) {
    end--;
    double ts = scores[0]; scores[0] = scores[end]; scores[end] = ts;
    uint8_t tl = labels[0]; labels[0] = labels[end]; labels[end] = tl;
    size_t root = 0;
    for (;;) {
      size_t left = (root << 1) + 1;
      if (left >= end) break;
      size_t right = left + 1;
      size_t best = (right < end && scores[right] < scores[left]) ? right : left;
      if (scores[root] <= scores[best]) break;
      double s0 = scores[root]; scores[root] = scores[best]; scores[best] = s0;
      uint8_t l0 = labels[root]; labels[root] = labels[best]; labels[best] = l0;
      root = best;
    }
  }
}

static void eval_roc_pr(const double *restrict scores, const uint8_t *restrict labels, size_t n,
                        double *restrict out_roc, double *restrict out_mwu,
                        double *restrict out_pr) {
  size_t tot_pos = 0;
  for (size_t i = 0; i < n; i++) if (labels[i]) tot_pos++;
  size_t tot_neg = n - tot_pos;
  double inv_p = 1.0 / (double)tot_pos, inv_n = 1.0 / (double)tot_neg;
  size_t tp = 0, fp = 0;
  double prev_tpr = 0.0, prev_fpr = 0.0, prev_rec = 0.0, prev_prec = 1.0;
  double roc_auc = 0.0, pr_auc = 0.0, rank_sum_pos = 0.0;
  for (size_t i = 0; i < n; ) {
    double sc = scores[i];
    size_t j = i + 1;
    while (j < n && scores[j] == sc) j++;
    size_t g_pos = 0, g_neg = 0;
    for (size_t k = i; k < j; k++) { if (labels[k]) g_pos++; else g_neg++; }
    double avg_rank = 0.5 * (double)((n - i) + (n - j + 1));
    rank_sum_pos += (double)g_pos * avg_rank;
    tp += g_pos; fp += g_neg;
    double tpr = (double)tp * inv_p, fpr = (double)fp * inv_n;
    double prec = (double)tp / (double)(tp + fp);
    roc_auc += 0.5 * (tpr + prev_tpr) * (fpr - prev_fpr);
    pr_auc += 0.5 * (prec + prev_prec) * (tpr - prev_rec);
    prev_tpr = tpr; prev_fpr = fpr; prev_rec = tpr; prev_prec = prec;
    i = j;
  }
  double pf = (double)tot_pos, nf = (double)tot_neg;
  *out_roc = roc_auc;
  *out_mwu = (rank_sum_pos - 0.5 * pf * (pf + 1.0)) / (pf * nf);
  *out_pr = pr_auc;
}

int main(void) {
  double *scores = (double *)malloc(N_SAMPLES * sizeof(double));
  uint8_t *labels = (uint8_t *)malloc(N_SAMPLES);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t rng = 0x0625a0c000112233ULL;
  for (size_t m = 0; m < N_MODELS; m++) {
    double sep = 0.25 + 0.12 * (double)m;
    for (size_t i = 0; i < N_SAMPLES; i++) {
      rng = splitmix64(rng);
      uint8_t y = (rng & 3ULL) == 0ULL ? 1 : 0;
      rng = splitmix64(rng);
      double base = u01(rng) + (y ? sep : 0.0);
      scores[i] = (double)round_nearest_i64(base * 2048.0) * (1.0 / 2048.0);
      labels[i] = y;
    }
    heap_sort_desc(scores, labels, N_SAMPLES);
    double roc, mwu, pr;
    eval_roc_pr(scores, labels, N_SAMPLES, &roc, &mwu, &pr);
    uint64_t gap = fabs(roc - mwu) < 1e-9 ? 0ULL : 1ULL;
    checksum = fnv_mix(checksum, gap);
    checksum = fnv_mix(checksum, quantize_1e6(roc));
    checksum = fnv_mix(checksum, quantize_1e6(pr));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0311_roc_pr_auc_evaluator checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(scores); free(labels);
  return 0;
}
