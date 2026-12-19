#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_DOCS = 65536, LIST_LEN = 200, N_LISTS = 4, TOP_K = 20, N_QUERIES = 1200 };
static const double RRF_K = 60.0;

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
  double score;
} RankedHit;

typedef struct {
  uint32_t *stamp;
  double *rrf_sc;
  double *mnz_sum;
  uint8_t *mnz_cnt;
  uint32_t cand[N_LISTS * LIST_LEN];
  RankedHit lists[N_LISTS * LIST_LEN];
} FusionWorkspace;

static void generate_lists(FusionWorkspace *restrict ws, uint64_t seed) {
  uint64_t rng = seed;
  uint32_t core[64];
  for (size_t i = 0; i < 64; i++) { rng = splitmix64(rng); core[i] = (uint32_t)rng % N_DOCS; }
  for (size_t l = 0; l < N_LISTS; l++) {
    RankedHit *dst = ws->lists + l * LIST_LEN;
    double cur = 12.0 + (double)l * 2.5;
    for (size_t r = 0; r < LIST_LEN; r++) {
      rng = splitmix64(rng);
      uint32_t doc = ((r & 3) == 0) ? core[(rng >> 8) & 63ULL] : ((uint32_t)rng % N_DOCS);
      cur -= 0.04 + (double)(rng & 15ULL) * 0.002;
      dst[r] = (RankedHit){ doc, cur };
    }
  }
}

static uint64_t fuse_and_topk(FusionWorkspace *restrict ws, uint32_t sv) {
  size_t clen = 0;
  for (size_t l = 0; l < N_LISTS; l++) {
    const RankedHit *restrict hits = ws->lists + l * LIST_LEN;
    double hi = hits[0].score, lo = hits[LIST_LEN - 1].score;
    double inv_span = 1.0 / (hi > lo ? (hi - lo) : 1.0);
    for (size_t r = 0; r < LIST_LEN; r++) {
      uint32_t doc = hits[r].doc;
      double rrf_term = 1.0 / (RRF_K + (double)(r + 1));
      double norm_sc = (hits[r].score - lo) * inv_span;
      if (ws->stamp[doc] != sv) {
        ws->stamp[doc] = sv;
        ws->rrf_sc[doc] = rrf_term;
        ws->mnz_sum[doc] = norm_sc;
        ws->mnz_cnt[doc] = 1;
        ws->cand[clen++] = doc;
      } else {
        ws->rrf_sc[doc] += rrf_term;
        ws->mnz_sum[doc] += norm_sc;
        ws->mnz_cnt[doc]++;
      }
    }
  }
  double top_sc[TOP_K];
  uint32_t top_doc[TOP_K];
  size_t tlen = 0;
  for (size_t i = 0; i < clen; i++) {
    uint32_t doc = ws->cand[i];
    double blended = ws->rrf_sc[doc] * 30.0 + ws->mnz_sum[doc] * (double)ws->mnz_cnt[doc];
    if (tlen < TOP_K || blended > top_sc[tlen - 1] || (blended == top_sc[tlen - 1] && doc < top_doc[tlen - 1])) {
      size_t pos = (tlen < TOP_K) ? tlen++ : (TOP_K - 1);
      while (pos > 0 && (top_sc[pos - 1] < blended || (top_sc[pos - 1] == blended && top_doc[pos - 1] > doc))) {
        top_sc[pos] = top_sc[pos - 1];
        top_doc[pos] = top_doc[pos - 1];
        pos--;
      }
      top_sc[pos] = blended;
      top_doc[pos] = doc;
    }
  }
  double sc_sum = 0.0;
  uint64_t doc_xor = 0;
  for (size_t i = 0; i < tlen; i++) { sc_sum += top_sc[i]; doc_xor = fnv_mix(doc_xor, top_doc[i]); }
  return fnv_mix(fnv_mix(quantize_1e4(sc_sum), doc_xor), clen);
}

int main(void) {
  FusionWorkspace *ws = (FusionWorkspace *)calloc(1, sizeof(FusionWorkspace));
  ws->stamp = (uint32_t *)calloc(N_DOCS, sizeof(uint32_t));
  ws->rrf_sc = (double *)calloc(N_DOCS, sizeof(double));
  ws->mnz_sum = (double *)calloc(N_DOCS, sizeof(double));
  ws->mnz_cnt = (uint8_t *)calloc(N_DOCS, 1);
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t q = 0; q < N_QUERIES; q++) {
    generate_lists(ws, 0x8810123456789abcULL ^ ((uint64_t)q * 0x9e3779b97f4a7c15ULL));
    checksum = fnv_mix(checksum, fuse_and_topk(ws, (uint32_t)(q + 1)));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0443_rrf_combmnz_hybrid_ranker checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ws->mnz_cnt); free(ws->mnz_sum); free(ws->rrf_sc); free(ws->stamp); free(ws);
  return 0;
}
