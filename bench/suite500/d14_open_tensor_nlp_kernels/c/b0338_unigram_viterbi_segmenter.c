#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ALPHA = 20, MAX_NODES = 4096, NSENTS = 512, SLEN = 128, ROUNDS = 12 };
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

static inline uint64_t splitmix64(uint64_t x0) {
  uint64_t z = x0 + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

typedef struct {
  uint32_t child[MAX_NODES * ALPHA];
  uint32_t tok_id[MAX_NODES];
  double logp[MAX_NODES];
  size_t node_count;
  uint32_t next_id;
  double best_score[SLEN + 1];
  size_t best_prev[SLEN + 1];
  uint32_t best_tok[SLEN + 1];
} UnigramModel;

static void model_insert(UnigramModel *m, const uint8_t *piece, size_t len, double score) {
  size_t node = 0;
  for (size_t i = 0; i < len; i++) {
    size_t edge = node * ALPHA + piece[i];
    uint32_t nxt = m->child[edge];
    if (nxt == 0) {
      if (m->node_count >= MAX_NODES) return;
      uint32_t nid = (uint32_t)m->node_count++;
      m->child[edge] = nid;
      node = nid;
    } else {
      node = nxt;
    }
  }
  if (m->tok_id[node] == 0) {
    m->tok_id[node] = m->next_id++;
    m->logp[node] = score;
  }
}

static void model_init(UnigramModel *m, uint64_t seed) {
  memset(m->child, 0, sizeof(m->child));
  memset(m->tok_id, 0, sizeof(m->tok_id));
  for (size_t i = 0; i < MAX_NODES; i++) m->logp[i] = NEG_INF;
  m->node_count = 1;
  m->next_id = 1;
  uint8_t buf[8];
  for (size_t c = 0; c < ALPHA; c++) {
    buf[0] = (uint8_t)c;
    model_insert(m, buf, 1, -6.5 - (double)c * 0.05);
  }
  uint64_t rng = seed;
  for (size_t i = 0; i < 720; i++) {
    rng = splitmix64(rng);
    size_t len = 2 + ((size_t)rng % 6);
    for (size_t k = 0; k < len; k++) {
      rng = splitmix64(rng);
      buf[k] = (uint8_t)((size_t)rng % ALPHA);
    }
    rng = splitmix64(rng);
    double score = -2.0 - (double)(int64_t)(rng & 1023ULL) * 0.005;
    model_insert(m, buf, len, score);
  }
}

static double viterbi_segment(UnigramModel *restrict m, const uint8_t *restrict text, size_t n,
                              uint32_t *restrict out_toks, size_t *out_cnt) {
  for (size_t i = 0; i <= n; i++) {
    m->best_score[i] = NEG_INF;
    m->best_prev[i] = 0;
    m->best_tok[i] = 0;
  }
  m->best_score[0] = 0.0;
  for (size_t i = 0; i < n; i++) {
    double base_sc = m->best_score[i];
    if (base_sc > -1.0e29) {
      size_t node = 0;
      for (size_t j = i; j < n; j++) {
        uint32_t nxt = m->child[node * ALPHA + text[j]];
        if (nxt == 0) break;
        node = nxt;
        uint32_t tid = m->tok_id[node];
        if (tid != 0) {
          double cand = base_sc + m->logp[node];
          if (cand > m->best_score[j + 1]) {
            m->best_score[j + 1] = cand;
            m->best_prev[j + 1] = i;
            m->best_tok[j + 1] = tid;
          }
        }
      }
    }
  }
  size_t cnt = 0, cur = n;
  while (cur > 0 && cnt < n) {
    out_toks[cnt++] = m->best_tok[cur];
    cur = m->best_prev[cur];
  }
  *out_cnt = cnt;
  return m->best_score[n];
}

int main(void) {
  UnigramModel *model = (UnigramModel *)malloc(sizeof(UnigramModel));
  uint8_t *sents = (uint8_t *)calloc(NSENTS * SLEN, sizeof(uint8_t));
  uint32_t out_toks[SLEN];
  if (!model || !sents) return 1;

  model_init(model, 0x68300a1600001234ULL);
  uint64_t rng = 0x68305ea700004321ULL;
  for (size_t i = 0; i < NSENTS * SLEN; i++) {
    rng = splitmix64(rng);
    sents[i] = (uint8_t)((size_t)rng % ALPHA);
  }
  uint64_t checksum = FNV_OFFSET;
  uint64_t t0 = clock_ns();
  for (size_t r = 0; r < ROUNDS; r++) {
    double sum_lp = 0.0;
    uint64_t total_pieces = 0;
    for (size_t s = 0; s < NSENTS; s++) {
      size_t cnt = 0;
      double lp = viterbi_segment(model, sents + s * SLEN, SLEN, out_toks, &cnt);
      sum_lp += lp;
      total_pieces += cnt;
      if ((s + r) % 13 == 0) {
        for (size_t i = 0; i < cnt; i++) checksum = fnv_u64(checksum, out_toks[i]);
      }
    }
    checksum = fnv_u64(checksum, quantize_e4(sum_lp));
    checksum = fnv_u64(checksum, total_pieces);
    sents[(r * 17) % (NSENTS * SLEN)] = (uint8_t)(r % ALPHA);
  }
  uint64_t t1 = clock_ns();

  printf("RESULT b0338_unigram_viterbi_segmenter checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(model); free(sents);
  return 0;
}
