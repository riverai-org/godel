#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define S 16
#define SEQ_LEN 128
#define N_BATCH 96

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

static uint64_t score_and_decode(const double *restrict trans, const double *restrict start_w,
                                 const double *restrict end_w, const double *restrict emit,
                                 double *restrict out_lz, double *restrict out_vit) {
  double alpha[S], alpha_nxt[S], viterbi[S], vit_nxt[S];
  uint8_t bp[SEQ_LEN * S], path[SEQ_LEN];
  for (size_t j = 0; j < S; j++) {
    double v = start_w[j] + emit[j];
    alpha[j] = v; viterbi[j] = v; bp[j] = 0;
  }
  for (size_t t = 1; t < SEQ_LEN; t++) {
    const double *restrict et = emit + t * S;
    uint8_t *restrict bpt = bp + t * S;
    for (size_t j = 0; j < S; j++) {
      double mx_lse = -1e30, best_v = -1e30;
      size_t best_i = 0;
      for (size_t i = 0; i < S; i++) {
        double tr = trans[i * S + j];
        double ac = alpha[i] + tr;
        if (ac > mx_lse) mx_lse = ac;
        double vc = viterbi[i] + tr;
        if (vc > best_v + 1e-12) { best_v = vc; best_i = i; }
      }
      double sum_e = 0.0;
      for (size_t i = 0; i < S; i++) sum_e += exp(alpha[i] + trans[i * S + j] - mx_lse);
      alpha_nxt[j] = mx_lse + log(sum_e) + et[j];
      vit_nxt[j] = best_v + et[j];
      bpt[j] = (uint8_t)best_i;
    }
    memcpy(alpha, alpha_nxt, sizeof(alpha));
    memcpy(viterbi, vit_nxt, sizeof(viterbi));
  }
  double mx_end = -1e30, best_end = -1e30;
  size_t best_last = 0;
  for (size_t j = 0; j < S; j++) {
    double ae = alpha[j] + end_w[j];
    if (ae > mx_end) mx_end = ae;
    double ve = viterbi[j] + end_w[j];
    if (ve > best_end + 1e-12) { best_end = ve; best_last = j; }
  }
  double se = 0.0;
  for (size_t j = 0; j < S; j++) se += exp(alpha[j] + end_w[j] - mx_end);
  *out_lz = mx_end + log(se);
  *out_vit = best_end;
  size_t cur = best_last;
  path[SEQ_LEN - 1] = (uint8_t)cur;
  for (size_t rev = 0; rev + 1 < SEQ_LEN; rev++) {
    size_t t = SEQ_LEN - 1 - rev;
    cur = bp[t * S + cur];
    path[t - 1] = (uint8_t)cur;
  }
  uint64_t ph = 0xcbf29ce484222325ULL;
  for (size_t t = 0; t < SEQ_LEN; t++) ph = fnv_mix(ph, (uint64_t)path[t]);
  return ph;
}

int main(void) {
  double *emit = (double *)malloc(N_BATCH * SEQ_LEN * S * sizeof(double));
  uint64_t rng = 0x0627c4f000112233ULL;
  for (size_t i = 0; i < N_BATCH * SEQ_LEN * S; i++) { rng = splitmix64(rng); emit[i] = u_sym(rng) * 1.8; }

  double trans[S * S], start_w[S], end_w[S];
  rng = 0x0627998877665544ULL;
  for (size_t i = 0; i < S; i++) {
    rng = splitmix64(rng); start_w[i] = u_sym(rng) * 0.6;
    rng = splitmix64(rng); end_w[i] = u_sym(rng) * 0.6;
    for (size_t j = 0; j < S; j++) {
      rng = splitmix64(rng);
      trans[i * S + j] = (i == j ? 0.8 : 0.0) + u_sym(rng) * 0.9;
    }
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  double sum_logz = 0.0, sum_vit = 0.0;
  for (size_t b = 0; b < N_BATCH; b++) {
    double lz, vs;
    uint64_t ph = score_and_decode(trans, start_w, end_w, emit + b * SEQ_LEN * S, &lz, &vs);
    sum_logz += lz;
    sum_vit += vs;
    checksum = fnv_mix(checksum, ph);
  }
  uint64_t t1 = clock_ns();
  checksum = fnv_mix(checksum, quantize_1e4(sum_logz));
  checksum = fnv_mix(checksum, quantize_1e4(sum_vit));
  printf("RESULT b0313_crf_viterbi_forward checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(emit);
  return 0;
}
