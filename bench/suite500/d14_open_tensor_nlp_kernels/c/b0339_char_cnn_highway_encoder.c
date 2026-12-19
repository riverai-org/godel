#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  CHAR_VOCAB = 64,
  DCHAR = 16,
  MAX_CHARS = 16,
  NWORDS = 512,
  F2 = 32,
  F3 = 32,
  F4 = 32,
  DOUT = 96,
  ROUNDS = 2
};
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

static inline double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
static inline double relu(double x) { return (x > 0.0) ? x : 0.0; }

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static void conv_maxpool(const double *restrict word_emb, const double *restrict filters,
                         size_t nfilt, size_t klen, double *restrict dst) {
  const size_t npos = MAX_CHARS - klen + 1;
  const size_t flen = klen * DCHAR;
  for (size_t f = 0; f < nfilt; f++) {
    const double *fp = filters + f * flen;
    double best = -1.0e30;
    for (size_t p = 0; p < npos; p++) {
      const double *ep = word_emb + p * DCHAR;
      double dot = 0.0;
      for (size_t i = 0; i < flen; i++) dot += ep[i] * fp[i];
      double v = tanh(dot);
      if (v > best) best = v;
    }
    dst[f] = best;
  }
}

static void highway_layer(const double *restrict x, const double *restrict wh,
                          const double *restrict wt, double *restrict y) {
  for (size_t o = 0; o < DOUT; o++) {
    const double *rh = wh + o * DOUT;
    const double *rt = wt + o * DOUT;
    double dh = 0.0, dt = 0.0;
    for (size_t i = 0; i < DOUT; i++) {
      dh += x[i] * rh[i];
      dt += x[i] * rt[i];
    }
    double gate = sigmoid(dt - 1.0);
    y[o] = gate * relu(dh) + (1.0 - gate) * x[o];
  }
}

int main(void) {
  double *emb = (double *)calloc(CHAR_VOCAB * DCHAR, sizeof(double));
  double *conv2 = (double *)calloc(F2 * 2 * DCHAR, sizeof(double));
  double *conv3 = (double *)calloc(F3 * 3 * DCHAR, sizeof(double));
  double *conv4 = (double *)calloc(F4 * 4 * DCHAR, sizeof(double));
  double *wh1 = (double *)calloc(DOUT * DOUT, sizeof(double));
  double *wt1 = (double *)calloc(DOUT * DOUT, sizeof(double));
  double *wh2 = (double *)calloc(DOUT * DOUT, sizeof(double));
  double *wt2 = (double *)calloc(DOUT * DOUT, sizeof(double));
  size_t *word_chars = (size_t *)calloc(NWORDS * MAX_CHARS, sizeof(size_t));
  double *word_emb = (double *)calloc(MAX_CHARS * DCHAR, sizeof(double));
  double *pooled = (double *)calloc(DOUT, sizeof(double));
  double *mid = (double *)calloc(DOUT, sizeof(double));
  double *out = (double *)calloc(NWORDS * DOUT, sizeof(double));
  if (!emb || !conv2 || !conv3 || !conv4 || !wh1 || !wt1 || !wh2 || !wt2 ||
      !word_chars || !word_emb || !pooled || !mid || !out) return 1;

  uint64_t rng = 0x6840c4a200001234ULL;
  for (size_t i = 0; i < CHAR_VOCAB * DCHAR; i++) {
    rng = splitmix64(rng);
    emb[i] = ((double)(int64_t)(rng & 1023ULL) - 512.0) * 0.0025;
  }
  for (size_t i = 0; i < F2 * 2 * DCHAR; i++) {
    rng = splitmix64(rng);
    conv2[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.003;
  }
  for (size_t i = 0; i < F3 * 3 * DCHAR; i++) {
    rng = splitmix64(rng);
    conv3[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0025;
  }
  for (size_t i = 0; i < F4 * 4 * DCHAR; i++) {
    rng = splitmix64(rng);
    conv4[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0022;
  }
  for (size_t i = 0; i < DOUT * DOUT; i++) {
    rng = splitmix64(rng); wh1[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0012;
    rng = splitmix64(rng); wt1[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0012;
    rng = splitmix64(rng); wh2[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0012;
    rng = splitmix64(rng); wt2[i] = ((double)(int64_t)(rng & 511ULL) - 256.0) * 0.0012;
  }
  for (size_t i = 0; i < NWORDS * MAX_CHARS; i++) {
    rng = splitmix64(rng);
    word_chars[i] = (size_t)rng % CHAR_VOCAB;
  }

  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    for (size_t w = 0; w < NWORDS; w++) {
      const size_t *wc = word_chars + w * MAX_CHARS;
      for (size_t p = 0; p < MAX_CHARS; p++) {
        memcpy(word_emb + p * DCHAR, emb + wc[p] * DCHAR, DCHAR * sizeof(double));
      }
      conv_maxpool(word_emb, conv2, F2, 2, pooled);
      conv_maxpool(word_emb, conv3, F3, 3, pooled + F2);
      conv_maxpool(word_emb, conv4, F4, 4, pooled + F2 + F3);
      highway_layer(pooled, wh1, wt1, mid);
      highway_layer(mid, wh2, wt2, out + w * DOUT);
    }
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < NWORDS * DOUT; i++) { sum += out[i]; sq += out[i] * out[i]; }
    for (size_t i = 0; i < (NWORDS * DOUT) / 61; i++) {
      checksum = fnv_u64(checksum, quantize_e4(out[i * 61]));
    }
    checksum = fnv_u64(checksum, quantize_e4(sum));
    checksum = fnv_u64(checksum, quantize_e4(sq));
    emb[r * DCHAR] += 0.01;
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0339_char_cnn_highway_encoder checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(emb); free(conv2); free(conv3); free(conv4); free(wh1); free(wt1);
  free(wh2); free(wt2); free(word_chars); free(word_emb); free(pooled); free(mid); free(out);
  return 0;
}
