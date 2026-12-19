#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_DOCS = 32768, N_TERMS = 512, TERMS_PER_DOC = 16, TOP_K = 16, N_QUERIES = 900 };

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
  uint32_t doc;
  double weight;
} Posting;

typedef struct {
  size_t *term_off;
  size_t *term_len;
  double *idf;
  Posting *postings;
} SparseTfIdf;

static SparseTfIdf build_tfidf(size_t n_docs, size_t n_terms, uint64_t seed) {
  SparseTfIdf idx;
  size_t *df = (size_t *)calloc(n_terms, sizeof(size_t));
  uint16_t *dtids = (uint16_t *)malloc(n_docs * TERMS_PER_DOC * sizeof(uint16_t));
  uint8_t *dtfs = (uint8_t *)malloc(n_docs * TERMS_PER_DOC);
  uint64_t rng = seed;

  for (size_t d = 0; d < n_docs; d++) {
    size_t base = d * TERMS_PER_DOC;
    for (size_t k = 0; k < TERMS_PER_DOC; k++) {
      rng = splitmix64(rng);
      size_t tid = ((rng & 3ULL) == 0) ? (size_t)((rng >> 8) % 64) : (size_t)((rng >> 8) % n_terms);
      for (size_t attempt = 0; attempt < TERMS_PER_DOC; attempt++) {
        bool dup = false;
        for (size_t p = 0; p < k; p++) {
          if (dtids[base + p] == tid) { dup = true; tid = (tid + 1) % n_terms; }
        }
        if (!dup) break;
      }
      dtids[base + k] = (uint16_t)tid;
      dtfs[base + k] = (uint8_t)(1U + ((rng >> 24) & 7ULL));
      df[tid]++;
    }
  }

  idx.idf = (double *)malloc(n_terms * sizeof(double));
  idx.term_off = (size_t *)malloc(n_terms * sizeof(size_t));
  idx.term_len = (size_t *)malloc(n_terms * sizeof(size_t));
  size_t *cursor = (size_t *)malloc(n_terms * sizeof(size_t));
  size_t total = 0;
  for (size_t t = 0; t < n_terms; t++) {
    idx.idf[t] = log(((double)n_docs + 1.0) / ((double)df[t] + 1.0)) + 1.0;
    idx.term_off[t] = total;
    cursor[t] = total;
    idx.term_len[t] = df[t];
    total += df[t];
  }
  idx.postings = (Posting *)malloc(total * sizeof(Posting));
  double w_buf[TERMS_PER_DOC];
  for (size_t d = 0; d < n_docs; d++) {
    size_t base = d * TERMS_PER_DOC;
    double sq = 0.0;
    for (size_t k = 0; k < TERMS_PER_DOC; k++) {
      size_t tid = dtids[base + k];
      double w = (1.0 + log((double)dtfs[base + k])) * idx.idf[tid];
      w_buf[k] = w;
      sq += w * w;
    }
    double inv = 1.0 / sqrt(sq);
    for (size_t k = 0; k < TERMS_PER_DOC; k++) {
      size_t tid = dtids[base + k];
      idx.postings[cursor[tid]++] = (Posting){ (uint32_t)d, w_buf[k] * inv };
    }
  }
  free(cursor); free(dtfs); free(dtids); free(df);
  return idx;
}

static uint64_t query_topk(const SparseTfIdf *restrict idx, const size_t *restrict qterms, size_t ql,
                           double *restrict acc, uint32_t *restrict tstamp, uint32_t *restrict touched,
                           uint32_t stamp) {
  double q_w[8], q_sq = 0.0;
  for (size_t i = 0; i < ql; i++) { double w = idx->idf[qterms[i]]; q_w[i] = w; q_sq += w * w; }
  double q_inv = 1.0 / sqrt(q_sq);
  size_t tlen = 0;
  for (size_t i = 0; i < ql; i++) {
    size_t t = qterms[i];
    double qw = q_w[i] * q_inv;
    const Posting *restrict ps = idx->postings + idx->term_off[t];
    size_t plen = idx->term_len[t];
    for (size_t k = 0; k < plen; k++) {
      uint32_t d = ps[k].doc;
      if (tstamp[d] != stamp) { tstamp[d] = stamp; acc[d] = qw * ps[k].weight; touched[tlen++] = d; }
      else acc[d] += qw * ps[k].weight;
    }
  }

  double h_sc[TOP_K];
  uint32_t h_doc[TOP_K];
  size_t h_len = 0;
  for (size_t idx_t = 0; idx_t < tlen; idx_t++) {
    uint32_t doc = touched[idx_t];
    double sc = acc[doc];
    if (h_len < TOP_K) {
      size_t i = h_len++;
      h_sc[i] = sc; h_doc[i] = doc;
      while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h_sc[p] < h_sc[i] || (h_sc[p] == h_sc[i] && h_doc[p] >= h_doc[i])) break;
        double ts = h_sc[p]; uint32_t td = h_doc[p];
        h_sc[p] = h_sc[i]; h_doc[p] = h_doc[i]; h_sc[i] = ts; h_doc[i] = td; i = p;
      }
    } else if (sc > h_sc[0] || (sc == h_sc[0] && doc < h_doc[0])) {
      h_sc[0] = sc; h_doc[0] = doc;
      size_t i = 0;
      while (i * 2 + 1 < h_len) {
        size_t l = i * 2 + 1, r = l + 1, sm = l;
        if (r < h_len && (h_sc[r] < h_sc[l] || (h_sc[r] == h_sc[l] && h_doc[r] > h_doc[l]))) sm = r;
        if (h_sc[i] < h_sc[sm] || (h_sc[i] == h_sc[sm] && h_doc[i] >= h_doc[sm])) break;
        double ts = h_sc[i]; uint32_t td = h_doc[i];
        h_sc[i] = h_sc[sm]; h_doc[i] = h_doc[sm]; h_sc[sm] = ts; h_doc[sm] = td; i = sm;
      }
    }
  }
  double sum_sc = 0.0;
  uint64_t sum_doc = 0;
  for (size_t i = 0; i < h_len; i++) { sum_sc += h_sc[i]; sum_doc += h_doc[i]; }
  return fnv_mix(fnv_mix(quantize_1e4(sum_sc), sum_doc), tlen);
}

int main(void) {
  SparseTfIdf idx = build_tfidf(N_DOCS, N_TERMS, 0x8780123456789abcULL);
  double *acc = (double *)calloc(N_DOCS, sizeof(double));
  uint32_t *stamp = (uint32_t *)calloc(N_DOCS, sizeof(uint32_t));
  uint32_t *touched = (uint32_t *)malloc(N_DOCS * sizeof(uint32_t));
  size_t qterms[6];
  uint64_t rng = 0x878deadbeef0011ULL, checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    size_t ql = 3 + (q % 4);
    for (size_t j = 0; j < ql; j++) {
      rng = splitmix64(rng);
      size_t tid = (size_t)(rng % N_TERMS);
      for (size_t a = 0; a < ql; a++) {
        bool dup = false;
        for (size_t k = 0; k < j; k++) if (qterms[k] == tid) { dup = true; tid = (tid + 1) % N_TERMS; }
        if (!dup) break;
      }
      qterms[j] = tid;
    }
    checksum = fnv_mix(checksum, query_topk(&idx, qterms, ql, acc, stamp, touched, (uint32_t)(q + 1)));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0440_tfidf_sparse_cosine_topk checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(touched); free(stamp); free(acc);
  free(idx.postings); free(idx.idf); free(idx.term_len); free(idx.term_off);
  return 0;
}
