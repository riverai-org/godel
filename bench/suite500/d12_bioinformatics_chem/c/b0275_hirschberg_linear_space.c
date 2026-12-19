#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MATCH_SC = 3, MISMATCH_SC = -2, GAP_SC = -3 };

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

static inline int32_t max3(int32_t a, int32_t b, int32_t c) {
  int32_t ab = a >= b ? a : b;
  return ab >= c ? ab : c;
}

static uint8_t *gen_seq(size_t len, uint64_t seed) {
  uint8_t *out = (uint8_t *)malloc(len);
  uint64_t rng = seed;
  for (size_t i = 0; i < len; i++) {
    rng = splitmix64(rng);
    out[i] = (uint8_t)(rng & 3ULL);
  }
  return out;
}

static uint8_t *mutate_seq(const uint8_t *restrict src, size_t n, uint64_t seed, size_t *out_len) {
  uint8_t *out = (uint8_t *)malloc(n * 2 + 64);
  uint64_t rng = seed;
  size_t i = 0, w = 0;
  while (i < n) {
    rng = splitmix64(rng);
    size_t r = (size_t)(rng & 63ULL);
    if (r < 4) {
      out[w++] = (uint8_t)((rng >> 8) & 3ULL);
      i++;
    } else if (r == 4) {
      out[w++] = (uint8_t)((rng >> 8) & 3ULL);
      out[w++] = src[i++];
    } else if (r == 5 && i + 1 < n) {
      i += 2;
    } else {
      out[w++] = src[i++];
    }
  }
  *out_len = w;
  return out;
}

static void nw_score_fwd(const uint8_t *restrict a, size_t a0, size_t a1,
                         const uint8_t *restrict b, size_t b0, size_t b1,
                         int32_t *restrict prev, int32_t *restrict cur) {
  size_t m = a1 - a0, n = b1 - b0;
  for (size_t j = 0; j <= n; j++) prev[j] = (int32_t)j * GAP_SC;
  for (size_t i = 1; i <= m; i++) {
    uint8_t ai = a[a0 + i - 1];
    cur[0] = (int32_t)i * GAP_SC;
    for (size_t j = 1; j <= n; j++) {
      int32_t sub = (ai == b[b0 + j - 1]) ? MATCH_SC : MISMATCH_SC;
      cur[j] = max3(prev[j - 1] + sub, prev[j] + GAP_SC, cur[j - 1] + GAP_SC);
    }
    memcpy(prev, cur, (n + 1) * sizeof(int32_t));
  }
}

static void nw_score_bwd(const uint8_t *restrict a, size_t a0, size_t a1,
                         const uint8_t *restrict b, size_t b0, size_t b1,
                         int32_t *restrict prev, int32_t *restrict cur) {
  size_t m = a1 - a0, n = b1 - b0;
  for (size_t j = 0; j <= n; j++) prev[j] = (int32_t)j * GAP_SC;
  for (size_t i = 1; i <= m; i++) {
    uint8_t ai = a[a1 - i];
    cur[0] = (int32_t)i * GAP_SC;
    for (size_t j = 1; j <= n; j++) {
      int32_t sub = (ai == b[b1 - j]) ? MATCH_SC : MISMATCH_SC;
      cur[j] = max3(prev[j - 1] + sub, prev[j] + GAP_SC, cur[j - 1] + GAP_SC);
    }
    memcpy(prev, cur, (n + 1) * sizeof(int32_t));
  }
}

typedef struct {
  size_t a0, a1, b0, b1;
} Task;

static int32_t hirschberg_align(const uint8_t *restrict a, size_t alen,
                                const uint8_t *restrict b, size_t blen,
                                int32_t *restrict score_l, int32_t *restrict score_r,
                                int32_t *restrict scratch,
                                uint8_t *restrict ops, size_t *out_ops_len) {
  Task stack[128];
  size_t sp = 0;
  stack[sp++] = (Task){0, alen, 0, blen};
  size_t olen = 0;
  int32_t total_score = 0;

  while (sp > 0) {
    Task t = stack[--sp];
    size_t m = t.a1 - t.a0;
    size_t n = t.b1 - t.b0;
    if (m == 0) {
      for (size_t j = 0; j < n; j++) {
        ops[olen++] = 3u;
        total_score += GAP_SC;
      }
    } else if (n == 0) {
      for (size_t i = 0; i < m; i++) {
        ops[olen++] = 2u;
        total_score += GAP_SC;
      }
    } else if (m == 1) {
      uint8_t ch = a[t.a0];
      int32_t best_sc = (int32_t)(n + 1) * GAP_SC;
      size_t best_j = n;
      for (size_t j = 0; j < n; j++) {
        int32_t sub = (ch == b[t.b0 + j]) ? MATCH_SC : MISMATCH_SC;
        int32_t sc = sub + (int32_t)(n - 1) * GAP_SC;
        if (sc > best_sc) {
          best_sc = sc;
          best_j = j;
        }
      }
      total_score += best_sc;
      if (best_j == n) {
        ops[olen++] = 2u;
        for (size_t j = 0; j < n; j++) ops[olen++] = 3u;
      } else {
        for (size_t j = 0; j < best_j; j++) ops[olen++] = 3u;
        ops[olen++] = 1u;
        for (size_t j = best_j + 1; j < n; j++) ops[olen++] = 3u;
      }
    } else {
      size_t mid = t.a0 + m / 2;
      nw_score_fwd(a, t.a0, mid, b, t.b0, t.b1, score_l, scratch);
      nw_score_bwd(a, mid, t.a1, b, t.b0, t.b1, score_r, scratch);
      size_t best_k = 0;
      int32_t best_sum = score_l[0] + score_r[n];
      for (size_t k = 1; k <= n; k++) {
        int32_t s = score_l[k] + score_r[n - k];
        if (s > best_sum) {
          best_sum = s;
          best_k = k;
        }
      }
      size_t b_mid = t.b0 + best_k;
      stack[sp++] = (Task){mid, t.a1, b_mid, t.b1};
      stack[sp++] = (Task){t.a0, mid, t.b0, b_mid};
    }
  }
  *out_ops_len = olen;
  return total_score;
}

int main(void) {
  const size_t pairs = 10;
  const size_t seq_len = 420;
  const size_t max_n = 520;
  int32_t *score_l = (int32_t *)malloc((max_n + 1) * sizeof(int32_t));
  int32_t *score_r = (int32_t *)malloc((max_n + 1) * sizeof(int32_t));
  int32_t *scratch = (int32_t *)malloc((max_n + 1) * sizeof(int32_t));
  uint8_t *ops = (uint8_t *)malloc((seq_len + max_n + 16) * sizeof(uint8_t));

  uint8_t *seqs_a[10];
  uint8_t *seqs_b[10];
  size_t b_lens[10];
  for (size_t p = 0; p < pairs; p++) {
    seqs_a[p] = gen_seq(seq_len, 0x0553a000ULL + (uint64_t)p * 0x9e3779b9ULL);
    seqs_b[p] = mutate_seq(seqs_a[p], seq_len, 0x0553b000ULL + (uint64_t)p * 0xbf58476dULL, &b_lens[p]);
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 3; rep++) {
    for (size_t p = 0; p < pairs; p++) {
      size_t idx = (p + rep) % pairs;
      size_t olen = 0;
      int32_t sc = hirschberg_align(seqs_a[p], seq_len, seqs_b[idx], b_lens[idx],
                                    score_l, score_r, scratch, ops, &olen);
      uint64_t op_hash = 0xcbf29ce484222325ULL;
      for (size_t k = 0; k < olen; k++) op_hash = (op_hash ^ ops[k]) * 0x100000001b3ULL;
      checksum = (checksum ^ (uint64_t)(int64_t)sc ^ (uint64_t)olen ^ op_hash) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0275_hirschberg_linear_space checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  for (size_t p = 0; p < pairs; p++) {
    free(seqs_a[p]);
    free(seqs_b[p]);
  }
  free(score_l);
  free(score_r);
  free(scratch);
  free(ops);
  return 0;
}
