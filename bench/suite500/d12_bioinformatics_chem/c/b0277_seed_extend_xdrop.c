#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  MATCH_SC = 2,
  MISMATCH_SC = -3,
  GAP_SC = -4,
  XDROP_UNGAPPED = 24,
  XDROP_GAPPED = 40,
  NEG_INF = -1000000000
};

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

static uint8_t *gen_dna(size_t len, uint64_t seed) {
  uint8_t *out = (uint8_t *)malloc(len);
  uint64_t rng = seed;
  for (size_t i = 0; i < len; i++) {
    rng = splitmix64(rng);
    out[i] = (uint8_t)(rng & 3ULL);
  }
  return out;
}

static void ungapped_xdrop_fwd(const uint8_t *restrict q, size_t qlen,
                               const uint8_t *restrict t, size_t tlen,
                               size_t q0, size_t t0, int32_t *out_best, size_t *out_len) {
  size_t rem_q = qlen - q0, rem_t = tlen - t0;
  size_t lim = rem_q < rem_t ? rem_q : rem_t;
  int32_t sc = 0, best = 0;
  size_t best_len = 0;
  for (size_t k = 0; k < lim; k++) {
    sc += (q[q0 + k] == t[t0 + k]) ? MATCH_SC : MISMATCH_SC;
    if (sc > best) {
      best = sc;
      best_len = k + 1;
    } else if (best - sc > XDROP_UNGAPPED) {
      break;
    }
  }
  *out_best = best;
  *out_len = best_len;
}

static void gapped_xdrop_fwd(const uint8_t *restrict q, size_t qlen,
                             const uint8_t *restrict t, size_t tlen,
                             size_t q0, size_t t0, size_t max_ext,
                             int32_t *restrict dp0, int32_t *restrict dp1, int32_t *restrict dp2,
                             int32_t *out_best, size_t *out_i, size_t *out_j) {
  size_t m = (qlen - q0) < max_ext ? (qlen - q0) : max_ext;
  size_t n = (tlen - t0) < max_ext ? (tlen - t0) : max_ext;
  dp0[0] = 0;
  size_t lo0 = 0, hi0 = 0, lo1 = 1, hi1 = 0;
  int32_t best = 0;
  size_t best_i = 0, best_j = 0;
  size_t max_d = m + n;

  for (size_t d = 1; d <= max_d; d++) {
    size_t min_i = d > n ? d - n : 0;
    size_t max_i = d < m ? d : m;
    size_t lo = min_i, hi = max_i;
    if (lo1 <= hi1) {
      if (lo1 > lo) lo = lo1;
      if (hi1 + 1 < hi) hi = hi1 + 1;
    } else if (lo0 <= hi0) {
      if (lo0 > lo) lo = lo0;
      if (hi0 + 1 < hi) hi = hi0 + 1;
    } else {
      break;
    }
    if (d >= 2 && lo0 <= hi0) {
      if (lo0 + 1 < lo) lo = lo0 + 1;
      if (hi0 + 1 > hi) hi = hi0 + 1;
    }
    if (lo < min_i) lo = min_i;
    if (hi > max_i) hi = max_i;

    size_t next_lo = max_i + 1, next_hi = 0;
    int32_t cutoff = best - XDROP_GAPPED;

    for (size_t i = lo; i <= hi; i++) {
      size_t j = d - i;
      int32_t sc = NEG_INF;
      if (i > 0 && j > 0 && d >= 2 && lo0 <= hi0 && (i - 1) >= lo0 && (i - 1) <= hi0) {
        int32_t prev = dp0[i - 1];
        if (prev > NEG_INF / 2) {
          int32_t sub = (q[q0 + i - 1] == t[t0 + j - 1]) ? MATCH_SC : MISMATCH_SC;
          sc = prev + sub;
        }
      }
      int32_t up = NEG_INF;
      if (i > 0) {
        if (d == 1) {
          if (i == 1) up = dp0[0] + GAP_SC;
        } else if (lo1 <= hi1 && (i - 1) >= lo1 && (i - 1) <= hi1) {
          up = dp1[i - 1] + GAP_SC;
        }
      }
      int32_t left = NEG_INF;
      if (j > 0) {
        if (d == 1) {
          if (i == 0) left = dp0[0] + GAP_SC;
        } else if (lo1 <= hi1 && i >= lo1 && i <= hi1) {
          left = dp1[i] + GAP_SC;
        }
      }
      int32_t val = max3(sc, up, left);
      if (val >= cutoff) {
        dp2[i] = val;
        if (next_lo > max_i) next_lo = i;
        next_hi = i;
        if (val > best) {
          best = val;
          best_i = i;
          best_j = j;
        }
      } else {
        dp2[i] = NEG_INF;
      }
    }
    if (next_lo > max_i) break;
    if (d >= 2 && lo1 <= hi1) {
      memcpy(dp0 + lo1, dp1 + lo1, (hi1 - lo1 + 1) * sizeof(int32_t));
      lo0 = lo1;
      hi0 = hi1;
    }
    memcpy(dp1 + next_lo, dp2 + next_lo, (next_hi - next_lo + 1) * sizeof(int32_t));
    lo1 = next_lo;
    hi1 = next_hi;
  }
  *out_best = best;
  *out_i = best_i;
  *out_j = best_j;
}

int main(void) {
  const size_t ref_len = 65536;
  uint8_t *ref_seq = gen_dna(ref_len, 0x0561a001ULL);

  const size_t num_seeds = 192, q_len = 640;
  uint8_t *queries[192];
  size_t ref_starts[192];
  uint64_t rng = 0x0561b001ULL;
  for (size_t s = 0; s < num_seeds; s++) {
    rng = splitmix64(rng);
    size_t rpos = (size_t)(rng % (uint64_t)(ref_len - q_len - 128));
    ref_starts[s] = rpos;
    queries[s] = (uint8_t *)malloc(q_len);
    size_t ri = rpos;
    for (size_t i = 0; i < q_len; i++) {
      rng = splitmix64(rng);
      size_t p = (size_t)(rng & 31ULL);
      if (p < 2) {
        queries[s][i] = (uint8_t)((rng >> 8) & 3ULL);
        ri++;
      } else if (p == 2) {
        queries[s][i] = (uint8_t)((rng >> 8) & 3ULL);
      } else if (p == 3) {
        ri += 2;
        queries[s][i] = ref_seq[ri - 1];
      } else {
        queries[s][i] = ref_seq[ri++];
      }
    }
  }

  const size_t max_ext = 512;
  int32_t *dp0 = (int32_t *)malloc((max_ext + 2) * sizeof(int32_t));
  int32_t *dp1 = (int32_t *)malloc((max_ext + 2) * sizeof(int32_t));
  int32_t *dp2 = (int32_t *)malloc((max_ext + 2) * sizeof(int32_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 3; rep++) {
    for (size_t s = 0; s < num_seeds; s++) {
      size_t rpos = ref_starts[s];
      int32_t usc = 0, gsc = 0;
      size_t ulen = 0, gi = 0, gj = 0;
      ungapped_xdrop_fwd(queries[s], q_len, ref_seq, ref_len, 0, rpos, &usc, &ulen);
      gapped_xdrop_fwd(queries[s], q_len, ref_seq, ref_len, 0, rpos, max_ext,
                       dp0, dp1, dp2, &gsc, &gi, &gj);
      uint64_t mix = (uint64_t)(int64_t)usc ^ ((uint64_t)ulen << 12) ^
                     ((uint64_t)(int64_t)gsc << 24) ^ ((uint64_t)gi << 40) ^ (uint64_t)gj;
      checksum = (checksum ^ mix) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0277_seed_extend_xdrop checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  for (size_t s = 0; s < num_seeds; s++) free(queries[s]);
  free(ref_seq);
  free(dp0);
  free(dp1);
  free(dp2);
  return 0;
}
