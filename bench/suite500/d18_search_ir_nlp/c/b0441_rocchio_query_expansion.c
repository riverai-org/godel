#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_DOCS = 4096, N_VOCAB = 1024, DOC_TERMS = 20, N_QUERIES = 2000, EXPAND_K = 16 };
static const double ALPHA_W = 1.0, BETA_W = 0.75, GAMMA_W = 0.25;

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

typedef struct {
  uint16_t term;
  double weight;
} SparseEntry;

static uint64_t rocchio_step(const SparseEntry *restrict entries,
                             const size_t *restrict q_tids, size_t ql,
                             const size_t *restrict rel, size_t nr,
                             const size_t *restrict nonrel, size_t nn,
                             double *restrict qvec) {
  memset(qvec, 0, N_VOCAB * sizeof(double));
  for (size_t i = 0; i < ql; i++) qvec[q_tids[i]] += ALPHA_W;
  double inv_rel = BETA_W / (double)nr;
  for (size_t i = 0; i < nr; i++) {
    const SparseEntry *restrict es = entries + rel[i] * DOC_TERMS;
    for (size_t k = 0; k < DOC_TERMS; k++) qvec[es[k].term] += inv_rel * es[k].weight;
  }
  double inv_non = GAMMA_W / (double)nn;
  for (size_t i = 0; i < nn; i++) {
    const SparseEntry *restrict es = entries + nonrel[i] * DOC_TERMS;
    for (size_t k = 0; k < DOC_TERMS; k++) qvec[es[k].term] -= inv_non * es[k].weight;
  }
  size_t top_t[EXPAND_K];
  double top_w[EXPAND_K];
  size_t top_n = 0;
  for (size_t t = 0; t < N_VOCAB; t++) {
    double w = qvec[t];
    if (w <= 0.0) { qvec[t] = 0.0; continue; }
    if (top_n < EXPAND_K || w > top_w[top_n - 1]) {
      size_t pos = (top_n < EXPAND_K) ? top_n++ : (EXPAND_K - 1);
      while (pos > 0 && top_w[pos - 1] < w) {
        top_w[pos] = top_w[pos - 1];
        top_t[pos] = top_t[pos - 1];
        pos--;
      }
      top_w[pos] = w;
      top_t[pos] = t;
    }
  }
  double sq = 0.0;
  for (size_t i = 0; i < top_n; i++) sq += top_w[i] * top_w[i];
  double inv_q = (sq > 0.0) ? (1.0 / sqrt(sq)) : 1.0;
  memset(qvec, 0, N_VOCAB * sizeof(double));
  for (size_t i = 0; i < top_n; i++) qvec[top_t[i]] = top_w[i] * inv_q;

  size_t best_doc = 0;
  double best_sc = -1.0, sc_sum = 0.0;
  size_t start_d = (rel[0] * 17) % (N_DOCS - 256);
  for (size_t d = start_d; d < start_d + 256; d++) {
    const SparseEntry *restrict es = entries + d * DOC_TERMS;
    double dot = 0.0;
    for (size_t k = 0; k < DOC_TERMS; k++) dot += qvec[es[k].term] * es[k].weight;
    sc_sum += dot;
    if (dot > best_sc) { best_sc = dot; best_doc = d; }
  }
  return fnv_mix(fnv_mix(quantize_1e4(sc_sum), quantize_1e4(best_sc)), best_doc);
}

int main(void) {
  SparseEntry *entries = (SparseEntry *)malloc(N_DOCS * DOC_TERMS * sizeof(SparseEntry));
  uint64_t rng = 0x8790123456789abcULL;
  for (size_t d = 0; d < N_DOCS; d++) {
    SparseEntry *es = entries + d * DOC_TERMS;
    size_t topic = d & 15;
    double sq = 0.0;
    for (size_t k = 0; k < DOC_TERMS; k++) {
      rng = splitmix64(rng);
      size_t tid = (k < 10) ? ((topic * 64 + ((size_t)(rng >> 8) & 63)) % N_VOCAB)
                            : ((size_t)(rng >> 8) % N_VOCAB);
      double w = 0.25 + (double)(rng & 31ULL) * 0.1;
      es[k] = (SparseEntry){ (uint16_t)tid, w };
      sq += w * w;
    }
    double inv = 1.0 / sqrt(sq);
    for (size_t k = 0; k < DOC_TERMS; k++) es[k].weight *= inv;
  }

  double *qvec = (double *)calloc(N_VOCAB, sizeof(double));
  size_t q_tids[4], rel[8], nonrel[8];
  rng = 0x879feedface1234ULL;
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    size_t topic = q & 15;
    for (size_t i = 0; i < 4; i++) { rng = splitmix64(rng); q_tids[i] = (topic * 64 + ((size_t)rng & 63)) % N_VOCAB; }
    for (size_t i = 0; i < 8; i++) {
      rng = splitmix64(rng);
      size_t br = ((size_t)rng % (N_DOCS / 16)) * 16;
      rel[i] = br + topic;
      nonrel[i] = br + ((topic + 5) & 15);
    }
    checksum = fnv_mix(checksum, rocchio_step(entries, q_tids, 4, rel, 8, nonrel, 8, qvec));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0441_rocchio_query_expansion checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(qvec); free(entries);
  return 0;
}
