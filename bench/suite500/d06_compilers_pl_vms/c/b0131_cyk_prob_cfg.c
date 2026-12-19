#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N_LEN = 36, N_NT = 16, N_VOCAB = 32, N_BIN_RULES = 96, NEG_INF = -1000000000 };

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

typedef struct { uint8_t lhs, rhs0, rhs1; int32_t logp; } BinRule;

typedef struct {
  BinRule rules[N_BIN_RULES];
  int32_t lex_score[N_VOCAB * N_NT];
  int32_t score[N_LEN * N_LEN * N_NT];
  uint16_t split[N_LEN * N_LEN * N_NT];
  uint8_t best_rule[N_LEN * N_LEN * N_NT];
  uint8_t sent[N_LEN];
} CykParser;

static inline size_t cell(size_t span_m1, size_t i, size_t nt) {
  return (span_m1 * N_LEN + i) * N_NT + nt;
}

static void cyk_build(CykParser *restrict c, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t w = 0; w < N_VOCAB; w++) {
    for (size_t nt = 0; nt < N_NT; nt++) c->lex_score[w * N_NT + nt] = NEG_INF;
    for (size_t k = 0; k < 4; k++) {
      rng = splitmix64(rng);
      size_t nt = (w + k * 3 + ((size_t)rng & 3U)) & (N_NT - 1);
      c->lex_score[w * N_NT + nt] = -10 - (int32_t)((rng >> 8) & 511ULL);
    }
  }
  for (size_t r = 0; r < N_BIN_RULES; r++) {
    rng = splitmix64(rng);
    c->rules[r] = (BinRule){
        (uint8_t)(r % N_NT),
        (uint8_t)((rng >> 4) & 15ULL),
        (uint8_t)((rng >> 12) & 15ULL),
        -20 - (int32_t)((rng >> 20) & 511ULL)
    };
  }
}

static uint64_t cyk_trace(const CykParser *restrict c, size_t span, size_t i, size_t nt, size_t depth) {
  if (depth == 0 || span <= 1) return (((uint64_t)nt + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ (uint64_t)i;
  size_t idx = cell(span - 1, i, nt);
  size_t k = c->split[idx];
  if (k == 0 || k >= span) return (uint64_t)nt + 3ULL;
  BinRule rl = c->rules[c->best_rule[idx]];
  uint64_t hl = cyk_trace(c, k, i, rl.rhs0, depth - 1);
  uint64_t hr = cyk_trace(c, span - k, i + k, rl.rhs1, depth - 1);
  return (hl * 31ULL) ^ (hr * 0x517cc1b727220a95ULL) ^ ((uint64_t)rl.lhs << 8);
}

static uint64_t cyk_parse(CykParser *restrict c, uint64_t seed0) {
  uint64_t rng = seed0;
  for (size_t i = 0; i < N_LEN; i++) { rng = splitmix64(rng); c->sent[i] = (uint8_t)(rng & 31ULL); }
  size_t total = N_LEN * N_LEN * N_NT;
  int32_t *restrict score = c->score;
  uint16_t *restrict split = c->split;
  uint8_t *restrict best_rule = c->best_rule;
  for (size_t i = 0; i < total; i++) { score[i] = NEG_INF; split[i] = 0; best_rule[i] = 0; }
  for (size_t i = 0; i < N_LEN; i++) {
    size_t base = cell(0, i, 0), lbase = (size_t)c->sent[i] * N_NT;
    for (size_t nt = 0; nt < N_NT; nt++) score[base + nt] = c->lex_score[lbase + nt];
  }
  const BinRule *restrict rules = c->rules;
  for (size_t span = 2; span <= N_LEN; span++) {
    size_t max_i = N_LEN - span + 1;
    for (size_t i = 0; i < max_i; i++) {
      size_t db = cell(span - 1, i, 0);
      for (size_t k = 1; k < span; k++) {
        size_t lb = cell(k - 1, i, 0), rb = cell(span - k - 1, i + k, 0);
        for (size_t r = 0; r < N_BIN_RULES; r++) {
          BinRule rl = rules[r];
          int32_t sl = score[lb + rl.rhs0];
          if (sl <= NEG_INF / 2) continue;
          int32_t sr = score[rb + rl.rhs1];
          if (sr <= NEG_INF / 2) continue;
          int32_t cand = sl + sr + rl.logp;
          size_t di = db + rl.lhs;
          if (cand > score[di]) { score[di] = cand; split[di] = (uint16_t)k; best_rule[di] = (uint8_t)r; }
        }
      }
    }
  }
  int32_t root_score = score[cell(N_LEN - 1, 0, 0)];
  uint64_t th = cyk_trace(c, N_LEN, 0, 0, 40);
  return ((uint64_t)(int64_t)root_score * 0x9e3779b97f4a7c15ULL) ^ th;
}

int main(void) {
  CykParser *cyk = (CykParser *)calloc(1, sizeof(CykParser));
  cyk_build(cyk, 0x277c740000000277ULL);
  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t round = 0; round < 10; round++) {
    uint64_t h = cyk_parse(cyk, 0x277c740000000277ULL + (uint64_t)round * 0x517cc1b727220a95ULL);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0131_cyk_prob_cfg checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(cyk);
  return 0;
}
