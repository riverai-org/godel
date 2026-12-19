#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_SAMPLES 32768
#define N_BINS 20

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

static void heap_sort_pairs(double *restrict scores, double *restrict labels, size_t n) {
  for (size_t start = n >> 1; start > 0; ) {
    start--;
    size_t root = start;
    for (;;) {
      size_t left = (root << 1) + 1;
      if (left >= n) break;
      size_t right = left + 1;
      size_t best = (right < n && scores[right] > scores[left]) ? right : left;
      if (scores[root] >= scores[best]) break;
      double ts = scores[root]; scores[root] = scores[best]; scores[best] = ts;
      double tl = labels[root]; labels[root] = labels[best]; labels[best] = tl;
      root = best;
    }
  }
  for (size_t end = n; end > 1; ) {
    end--;
    double ts = scores[0]; scores[0] = scores[end]; scores[end] = ts;
    double tl = labels[0]; labels[0] = labels[end]; labels[end] = tl;
    size_t root = 0;
    for (;;) {
      size_t left = (root << 1) + 1;
      if (left >= end) break;
      size_t right = left + 1;
      size_t best = (right < end && scores[right] > scores[left]) ? right : left;
      if (scores[root] >= scores[best]) break;
      double s0 = scores[root]; scores[root] = scores[best]; scores[best] = s0;
      double l0 = labels[root]; labels[root] = labels[best]; labels[best] = l0;
      root = best;
    }
  }
}

static void fit_platt(const double *restrict scores, const double *restrict labels, size_t n,
                      double *restrict out_a, double *restrict out_b) {
  double n_pos = 0.0;
  for (size_t i = 0; i < n; i++) n_pos += labels[i];
  double n_neg = (double)n - n_pos;
  double hi_t = (n_pos + 1.0) / (n_pos + 2.0), lo_t = 1.0 / (n_neg + 2.0);
  double a = 0.0, b = log((n_neg + 1.0) / (n_pos + 1.0));
  const double sigma = 1e-6;
  for (size_t it = 0; it < 24; it++) {
    double h11 = sigma, h22 = sigma, h21 = 0.0, g1 = 0.0, g2 = 0.0;
    for (size_t i = 0; i < n; i++) {
      double s = scores[i], t = labels[i] > 0.5 ? hi_t : lo_t;
      double fap = s * a + b;
      double p = fap >= 0.0 ? exp(-fap) / (1.0 + exp(-fap)) : 1.0 / (1.0 + exp(fap));
      double d1 = t - p, d2 = p * (1.0 - p);
      h11 += s * s * d2; h22 += d2; h21 += s * d2;
      g1 += s * d1; g2 += d1;
    }
    double det = h11 * h22 - h21 * h21;
    double da = -(h22 * g1 - h21 * g2) / det;
    double db = -(-h21 * g1 + h11 * g2) / det;
    a += da; b += db;
    if (fabs(da) + fabs(db) < 1e-9) break;
  }
  *out_a = a; *out_b = b;
}

static size_t run_pava(const double *restrict labels, size_t n, double *restrict blk_val,
                       double *restrict blk_w, uint32_t *restrict blk_cnt,
                       double *restrict iso_out) {
  size_t sp = 0;
  for (size_t i = 0; i < n; i++) {
    blk_val[sp] = labels[i]; blk_w[sp] = 1.0; blk_cnt[sp] = 1; sp++;
    while (sp >= 2 && blk_val[sp - 2] > blk_val[sp - 1]) {
      size_t top = sp - 1, prev = sp - 2;
      double nw = blk_w[prev] + blk_w[top];
      blk_val[prev] = (blk_val[prev] * blk_w[prev] + blk_val[top] * blk_w[top]) / nw;
      blk_w[prev] = nw;
      blk_cnt[prev] += blk_cnt[top];
      sp--;
    }
  }
  size_t pos = 0;
  for (size_t k = 0; k < sp; k++) {
    double val = blk_val[k];
    for (uint32_t j = 0; j < blk_cnt[k]; j++) iso_out[pos++] = val;
  }
  return sp;
}

static void eval_brier_ece(const double *restrict probs, const double *restrict labels, size_t n,
                           double *restrict out_brier, double *restrict out_ece) {
  double bin_p[N_BINS] = {0}, bin_y[N_BINS] = {0};
  uint32_t bin_c[N_BINS] = {0};
  double brier = 0.0;
  const double MAGIC_ROUND = 6755399441055744.0;
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  for (size_t i = 0; i < n; i++) {
    double p = probs[i], y = labels[i], d = p - y;
    brier += d * d;
    double sh = (p * (double)N_BINS - 0.5) + MAGIC_ROUND;
    uint64_t bits;
    memcpy(&bits, &sh, sizeof(bits));
    int64_t bi_raw = (int64_t)(bits - MAGIC_BITS);
    size_t bi = bi_raw < 0 ? 0 : (bi_raw >= N_BINS ? N_BINS - 1 : (size_t)bi_raw);
    bin_p[bi] += p; bin_y[bi] += y; bin_c[bi]++;
  }
  double ece = 0.0;
  for (size_t b = 0; b < N_BINS; b++) if (bin_c[b] > 0) ece += fabs(bin_p[b] - bin_y[b]);
  double inv_n = 1.0 / (double)n;
  *out_brier = brier * inv_n;
  *out_ece = ece * inv_n;
}

int main(void) {
  double *scores = (double *)malloc(N_SAMPLES * sizeof(double));
  double *labels = (double *)malloc(N_SAMPLES * sizeof(double));
  double *blk_val = (double *)malloc(N_SAMPLES * sizeof(double));
  double *blk_w = (double *)malloc(N_SAMPLES * sizeof(double));
  uint32_t *blk_cnt = (uint32_t *)malloc(N_SAMPLES * sizeof(uint32_t));
  double *iso_p = (double *)malloc(N_SAMPLES * sizeof(double));
  double *platt_p = (double *)malloc(N_SAMPLES * sizeof(double));

  uint64_t rng = 0x0624ca1100112233ULL;
  for (size_t i = 0; i < N_SAMPLES; i++) {
    rng = splitmix64(rng);
    double s = (u01(rng) - 0.5) * 8.0;
    double true_p = 1.0 / (1.0 + exp(-(0.65 * s - 0.4)));
    rng = splitmix64(rng);
    scores[i] = s;
    labels[i] = u01(rng) < true_p ? 1.0 : 0.0;
  }

  uint64_t t0 = clock_ns();
  heap_sort_pairs(scores, labels, N_SAMPLES);
  double pa, pb;
  fit_platt(scores, labels, N_SAMPLES, &pa, &pb);
  for (size_t i = 0; i < N_SAMPLES; i++) platt_p[i] = 1.0 / (1.0 + exp(pa * scores[i] + pb));
  size_t n_blocks = run_pava(labels, N_SAMPLES, blk_val, blk_w, blk_cnt, iso_p);
  double bp, ep, bi, ei;
  eval_brier_ece(platt_p, labels, N_SAMPLES, &bp, &ep);
  eval_brier_ece(iso_p, labels, N_SAMPLES, &bi, &ei);
  uint64_t t1 = clock_ns();

  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, (uint64_t)n_blocks);
  checksum = fnv_mix(checksum, quantize_1e5(pa));
  checksum = fnv_mix(checksum, quantize_1e5(pb));
  checksum = fnv_mix(checksum, quantize_1e5(bp + ep));
  checksum = fnv_mix(checksum, quantize_1e5(bi + ei));
  printf("RESULT b0310_platt_pava_calibration checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(scores); free(labels); free(blk_val); free(blk_w); free(blk_cnt);
  free(iso_p); free(platt_p);
  return 0;
}
