#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BATCH = 32, STEPS = 32, BEAM = 8, VOCAB = 256, EOS_ID = 1, ROUNDS = 2 };
static const double ALPHA = 0.7;
static const double NEG_INF = -1.0e30;
static const uint64_t FNV_OFFSET = 14695981039346656037ULL;
static const uint64_t FNV_PRIME = 1099511628211ULL;

static inline uint64_t clock_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline double f64_of_bits(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof(d));
  return d;
}

static inline uint64_t f64_to_bits(double d) {
  uint64_t b;
  memcpy(&b, &d, sizeof(b));
  return b;
}

static inline uint64_t quantize_e4(double v) {
  const uint64_t magic_bits = 0x4338000000000000ULL;
  const double magic = f64_of_bits(magic_bits);
  double sh = v * 10000.0 + magic;
  return f64_to_bits(sh) - magic_bits;
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) { return (h ^ v) * FNV_PRIME; }

static inline double length_penalty(size_t len) {
  return exp(ALPHA * log((5.0 + (double)len) / 6.0));
}

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  double score;
  size_t len;
  size_t last_tok;
  uint64_t sig;
} Hypothesis;

static inline void insert_top_beam(Hypothesis *restrict nb, Hypothesis cand) {
  if (cand.score <= nb[BEAM - 1].score) return;
  size_t pos = BEAM - 1;
  while (pos > 0 && cand.score > nb[pos - 1].score) {
    nb[pos] = nb[pos - 1];
    pos--;
  }
  nb[pos] = cand;
}

static void decode_one(const double *restrict trans, const double *restrict step_bias,
                       double *restrict logp, Hypothesis *restrict finished,
                       size_t bos_tok, double ctx_shift,
                       double *out_sc, uint64_t *out_sig, size_t *out_len) {
  Hypothesis active[BEAM], next_beam[BEAM];
  const Hypothesis empty_h = {NEG_INF, 0, 0, FNV_OFFSET};
  for (size_t b = 0; b < BEAM; b++) active[b] = empty_h;
  active[0] = (Hypothesis){0.0, 0, bos_tok, fnv_u64(FNV_OFFSET, (uint64_t)bos_tok)};
  size_t nfin = 0;
  for (size_t step = 0; step < STEPS; step++) {
    for (size_t b = 0; b < BEAM; b++) next_beam[b] = empty_h;
    const double *sb = step_bias + step * VOCAB;
    for (size_t b = 0; b < BEAM; b++) {
      Hypothesis hyp = active[b];
      if (hyp.score > -1.0e29) {
        const double *tr = trans + hyp.last_tok * VOCAB;
        double max_l = -1.0e30;
        for (size_t v = 0; v < VOCAB; v++) {
          double l = tr[v] + sb[v] + ctx_shift * (double)(v & 7);
          logp[v] = l;
          if (l > max_l) max_l = l;
        }
        double sum_e = 0.0;
        for (size_t v = 0; v < VOCAB; v++) sum_e += exp(logp[v] - max_l);
        double lse = max_l + log(sum_e);
        for (size_t v = 0; v < VOCAB; v++) {
          Hypothesis cand = {hyp.score + (logp[v] - lse), hyp.len + 1, v, fnv_u64(hyp.sig, v)};
          if (v == EOS_ID) finished[nfin++] = cand;
          else insert_top_beam(next_beam, cand);
        }
      }
    }
    memcpy(active, next_beam, sizeof(active));
  }
  double best_norm = NEG_INF;
  uint64_t best_sig = 0;
  size_t best_len = 0;
  for (size_t i = 0; i < nfin; i++) {
    double ns = finished[i].score / length_penalty(finished[i].len);
    if (ns > best_norm) { best_norm = ns; best_sig = finished[i].sig; best_len = finished[i].len; }
  }
  for (size_t b = 0; b < BEAM; b++) {
    if (active[b].score > -1.0e29) {
      double ns = active[b].score / length_penalty(active[b].len);
      if (ns > best_norm) { best_norm = ns; best_sig = active[b].sig; best_len = active[b].len; }
    }
  }
  *out_sc = best_norm;
  *out_sig = best_sig;
  *out_len = best_len;
}

int main(void) {
  double *trans = (double *)calloc(VOCAB * VOCAB, sizeof(double));
  double *step_bias = (double *)calloc(STEPS * VOCAB, sizeof(double));
  double *logp = (double *)calloc(VOCAB, sizeof(double));
  Hypothesis *finished = (Hypothesis *)calloc(STEPS * BEAM + 8, sizeof(Hypothesis));
  if (!trans || !step_bias || !logp || !finished) return 1;

  uint64_t rng = 0x6860bea000001234ULL;
  for (size_t i = 0; i < VOCAB * VOCAB; i++) {
    rng = splitmix64(rng);
    trans[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.008;
  }
  for (size_t s = 0; s < STEPS; s++) {
    for (size_t v = 0; v < VOCAB; v++) {
      rng = splitmix64(rng);
      double b = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.004;
      if (v == EOS_ID) b = b - 2.4 + (double)s * 0.14;
      step_bias[s * VOCAB + v] = b;
    }
  }
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    for (size_t b = 0; b < BATCH; b++) {
      size_t bos = (b * 7 + r * 3 + 2) % VOCAB;
      double shift = (double)((int64_t)((b + r) % 9) - 4) * 0.015;
      double sc = 0.0; uint64_t sig = 0; size_t blen = 0;
      decode_one(trans, step_bias, logp, finished, bos, shift, &sc, &sig, &blen);
      checksum = fnv_u64(checksum, quantize_e4(sc));
      checksum = fnv_u64(checksum, sig);
      checksum = fnv_u64(checksum, (uint64_t)blen);
    }
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0341_beam_search_seq_decoder checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(trans); free(step_bias); free(logp); free(finished);
  return 0;
}
