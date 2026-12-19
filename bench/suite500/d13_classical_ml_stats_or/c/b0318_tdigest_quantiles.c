#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_STREAM 131072
#define BUF_CAP 2048
#define DELTA 100.0
#define MAX_CAP 3072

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

static void heap_sort_cw(double *restrict means, double *restrict weights, size_t n) {
  for (size_t rev = 0; rev < (n >> 1); rev++) {
    size_t root = (n >> 1) - 1 - rev;
    for (;;) {
      size_t left = (root << 1) + 1;
      if (left >= n) break;
      size_t right = left + 1;
      size_t best = (right < n && means[right] > means[left]) ? right : left;
      if (means[root] >= means[best]) break;
      double tm = means[root]; means[root] = means[best]; means[best] = tm;
      double tw = weights[root]; weights[root] = weights[best]; weights[best] = tw;
      root = best;
    }
  }
  for (size_t rev = 0; rev + 1 < n; rev++) {
    size_t end = n - 1 - rev;
    double tm = means[0]; means[0] = means[end]; means[end] = tm;
    double tw = weights[0]; weights[0] = weights[end]; weights[end] = tw;
    size_t root = 0;
    for (;;) {
      size_t left = (root << 1) + 1;
      if (left >= end) break;
      size_t right = left + 1;
      size_t best = (right < end && means[right] > means[left]) ? right : left;
      if (means[root] >= means[best]) break;
      double m0 = means[root]; means[root] = means[best]; means[best] = m0;
      double w0 = weights[root]; weights[root] = weights[best]; weights[best] = w0;
      root = best;
    }
  }
}

typedef struct {
  double c_mean[MAX_CAP], c_wt[MAX_CAP], tmp_m[MAX_CAP], tmp_w[MAX_CAP];
  size_t c_len;
  double total_w, min_v, max_v;
} TDigest;

static void td_compress(TDigest *restrict td, const double *restrict buf, size_t buf_len) {
  size_t n = td->c_len + buf_len;
  memcpy(td->tmp_m, td->c_mean, td->c_len * sizeof(double));
  memcpy(td->tmp_w, td->c_wt, td->c_len * sizeof(double));
  for (size_t i = 0; i < buf_len; i++) {
    double v = buf[i];
    if (v < td->min_v) td->min_v = v;
    if (v > td->max_v) td->max_v = v;
    td->tmp_m[td->c_len + i] = v;
    td->tmp_w[td->c_len + i] = 1.0;
    td->total_w += 1.0;
  }
  if (n > 1) heap_sort_cw(td->tmp_m, td->tmp_w, n);
  size_t out_len = 0;
  double w_so_far = 0.0, cur_m = td->tmp_m[0], cur_w = td->tmp_w[0];
  double inv_tot = 1.0 / td->total_w;
  for (size_t i = 1; i < n; i++) {
    double nw_in = td->tmp_w[i], nm_in = td->tmp_m[i];
    double q = (w_so_far + 0.5 * (cur_w + nw_in)) * inv_tot;
    double lim = 4.0 * td->total_w * q * (1.0 - q) / DELTA;
    double cap = lim > 1.0 ? lim : 1.0;
    if (cur_w + nw_in <= cap) {
      double nw = cur_w + nw_in;
      cur_m = (cur_m * cur_w + nm_in * nw_in) / nw;
      cur_w = nw;
    } else {
      td->c_mean[out_len] = cur_m; td->c_wt[out_len] = cur_w; out_len++;
      w_so_far += cur_w; cur_m = nm_in; cur_w = nw_in;
    }
  }
  td->c_mean[out_len] = cur_m; td->c_wt[out_len] = cur_w;
  td->c_len = out_len + 1;
}

static double td_quantile(const TDigest *restrict td, double q) {
  if (td->c_len == 0) return 0.0;
  double target = q * td->total_w;
  if (target < 0.5 * td->c_wt[0]) {
    return td->min_v + (td->c_mean[0] - td->min_v) * (target / (0.5 * td->c_wt[0]));
  }
  double cum = 0.5 * td->c_wt[0];
  for (size_t i = 0; i + 1 < td->c_len; i++) {
    double dw = 0.5 * (td->c_wt[i] + td->c_wt[i + 1]);
    if (cum + dw >= target) {
      double frac = (target - cum) / dw;
      return td->c_mean[i] + frac * (td->c_mean[i + 1] - td->c_mean[i]);
    }
    cum += dw;
  }
  return td->max_v;
}

int main(void) {
  double *stream = (double *)malloc(N_STREAM * sizeof(double));
  uint64_t rng = 0x06397d1900112233ULL;
  for (size_t i = 0; i < N_STREAM; i++) {
    rng = splitmix64(rng);
    double u = u01(rng) + 1e-6;
    stream[i] = (i & 3) == 0 ? -3.0 * log(u) + 8.0 : -log(u) * 2.0;
  }
  TDigest *td = (TDigest *)calloc(1, sizeof(TDigest));
  td->min_v = 1e30; td->max_v = -1e30;

  uint64_t t0 = clock_ns();
  for (size_t ch = 0; ch < N_STREAM / BUF_CAP; ch++) td_compress(td, stream + ch * BUF_CAP, BUF_CAP);
  uint64_t checksum = 0xcbf29ce484222325ULL;
  checksum = fnv_mix(checksum, (uint64_t)td->c_len);
  for (size_t k = 1; k < 20; k++) checksum = fnv_mix(checksum, quantize_1e4(td_quantile(td, (double)k * 0.05)));
  checksum = fnv_mix(checksum, quantize_1e4(td_quantile(td, 0.99)));
  uint64_t t1 = clock_ns();
  printf("RESULT b0318_tdigest_quantiles checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(stream); free(td);
  return 0;
}
