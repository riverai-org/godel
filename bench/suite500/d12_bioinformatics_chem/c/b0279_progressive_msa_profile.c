#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
  N_SEQ = 16,
  SEQ_LEN = 96,
  MAX_PROF_LEN = 160,
  ALPH = 5,
  GAP_SYM = 4,
  GAP_PEN = -400,
  MATCH_SC = 300,
  MISMATCH_SC = -200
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

static uint8_t *gen_family(uint64_t seed) {
  uint8_t *seqs = (uint8_t *)calloc(N_SEQ * SEQ_LEN, 1);
  uint64_t rng = seed;
  for (size_t j = 0; j < SEQ_LEN; j++) {
    rng = splitmix64(rng);
    seqs[j] = (uint8_t)(rng & 3ULL);
  }
  for (size_t s = 1; s < N_SEQ; s++) {
    size_t parent = (s - 1) / 2;
    const uint8_t *pb = seqs + parent * SEQ_LEN;
    uint8_t *sb = seqs + s * SEQ_LEN;
    size_t src_j = 0;
    for (size_t j = 0; j < SEQ_LEN; j++) {
      rng = splitmix64(rng);
      size_t r = (size_t)(rng & 63ULL);
      if (r < 4) {
        sb[j] = (uint8_t)((rng >> 8) & 3ULL);
        if (src_j + 1 < SEQ_LEN) src_j++;
      } else if (r == 4 && src_j + 2 < SEQ_LEN) {
        src_j += 2;
        sb[j] = pb[src_j];
      } else {
        sb[j] = pb[src_j];
        if (src_j + 1 < SEQ_LEN) src_j++;
      }
    }
  }
  return seqs;
}

static inline int32_t col_score(const uint16_t *restrict pa, size_t ca,
                                const uint16_t *restrict pb, size_t cb,
                                int32_t na, int32_t nb) {
  const uint16_t *a = pa + ca * ALPH;
  const uint16_t *b = pb + cb * ALPH;
  int32_t sum = 0;
  for (size_t x = 0; x < ALPH; x++) {
    int32_t cx = a[x];
    if (cx == 0) continue;
    for (size_t y = 0; y < ALPH; y++) {
      int32_t cy = b[y];
      if (cy == 0) continue;
      int32_t w;
      if (x == GAP_SYM && y == GAP_SYM) w = 0;
      else if (x == GAP_SYM || y == GAP_SYM) w = GAP_PEN;
      else w = (x == y) ? MATCH_SC : MISMATCH_SC;
      sum += cx * cy * w;
    }
  }
  return sum / (na * nb);
}

static size_t align_profiles(const uint16_t *restrict pa, size_t la, int32_t na,
                             const uint16_t *restrict pb, size_t lb, int32_t nb,
                             int32_t *restrict dp, uint8_t *restrict tb,
                             uint16_t *restrict rev_cols, uint16_t *restrict out,
                             int32_t *out_score) {
  size_t stride = lb + 1;
  dp[0] = 0;
  tb[0] = 0;
  for (size_t j = 1; j <= lb; j++) {
    dp[j] = (int32_t)j * GAP_PEN;
    tb[j] = 2u;
  }
  for (size_t i = 1; i <= la; i++) {
    size_t row = i * stride, prev = (i - 1) * stride;
    dp[row] = (int32_t)i * GAP_PEN;
    tb[row] = 1u;
    for (size_t j = 1; j <= lb; j++) {
      int32_t sc = col_score(pa, i - 1, pb, j - 1, na, nb);
      int32_t d_val = dp[prev + j - 1] + sc;
      int32_t u_val = dp[prev + j] + GAP_PEN;
      int32_t l_val = dp[row + j - 1] + GAP_PEN;
      int32_t best = d_val;
      uint8_t dir = 0u;
      if (u_val > best) { best = u_val; dir = 1u; }
      if (l_val > best) { best = l_val; dir = 2u; }
      dp[row + j] = best;
      tb[row + j] = dir;
    }
  }
  *out_score = dp[la * stride + lb];
  size_t ci = la, cj = lb, out_len = 0;
  while ((ci > 0 || cj > 0) && out_len < MAX_PROF_LEN) {
    uint8_t dir = tb[ci * stride + cj];
    uint16_t *dst = rev_cols + out_len * ALPH;
    if (dir == 0 && ci > 0 && cj > 0) {
      for (size_t s = 0; s < ALPH; s++) dst[s] = (uint16_t)(pa[(ci - 1) * ALPH + s] + pb[(cj - 1) * ALPH + s]);
      ci--;
      cj--;
    } else if (dir == 1 || cj == 0) {
      for (size_t s = 0; s < ALPH; s++) dst[s] = pa[(ci - 1) * ALPH + s];
      dst[GAP_SYM] = (uint16_t)(dst[GAP_SYM] + (uint16_t)nb);
      ci--;
    } else {
      for (size_t s = 0; s < ALPH; s++) dst[s] = pb[(cj - 1) * ALPH + s];
      dst[GAP_SYM] = (uint16_t)(dst[GAP_SYM] + (uint16_t)na);
      cj--;
    }
    out_len++;
  }
  for (size_t k = 0; k < out_len; k++) {
    memcpy(out + k * ALPH, rev_cols + (out_len - 1 - k) * ALPH, ALPH * sizeof(uint16_t));
  }
  return out_len;
}

static uint64_t run_progressive_msa(const uint8_t *restrict seqs, int32_t *restrict dist,
                                    uint8_t *restrict active, int32_t *restrict cl_size,
                                    size_t *restrict prof_len, uint16_t *restrict profiles,
                                    int32_t *restrict dp, uint8_t *restrict tb,
                                    uint16_t *restrict rev_cols) {
  const size_t prof_stride = MAX_PROF_LEN * ALPH;
  for (size_t i = 0; i < N_SEQ; i++) {
    active[i] = 1;
    cl_size[i] = 1;
    prof_len[i] = SEQ_LEN;
    uint16_t *p = profiles + i * prof_stride;
    memset(p, 0, SEQ_LEN * ALPH * sizeof(uint16_t));
    for (size_t c = 0; c < SEQ_LEN; c++) p[c * ALPH + seqs[i * SEQ_LEN + c]] = 1;
    for (size_t j = i + 1; j < N_SEQ; j++) {
      int32_t mm = 0;
      for (size_t c = 0; c < SEQ_LEN; c++) {
        if (seqs[i * SEQ_LEN + c] != seqs[j * SEQ_LEN + c]) mm++;
      }
      dist[i * N_SEQ + j] = mm * 100;
      dist[j * N_SEQ + i] = mm * 100;
    }
  }

  uint64_t h = 0xcbf29ce484222325ULL;
  size_t root_idx = 0;
  for (size_t step = 0; step < N_SEQ - 1; step++) {
    int32_t best_d = 1000000000;
    size_t bi = 0, bj = 1;
    for (size_t i = 0; i < N_SEQ; i++) {
      if (!active[i]) continue;
      for (size_t j = i + 1; j < N_SEQ; j++) {
        if (!active[j]) continue;
        if (dist[i * N_SEQ + j] < best_d) {
          best_d = dist[i * N_SEQ + j];
          bi = i;
          bj = j;
        }
      }
    }
    int32_t sc = 0;
    size_t new_len = align_profiles(profiles + bi * prof_stride, prof_len[bi], cl_size[bi],
                                    profiles + bj * prof_stride, prof_len[bj], cl_size[bj],
                                    dp, tb, rev_cols, profiles + N_SEQ * prof_stride, &sc);
    memcpy(profiles + bi * prof_stride, profiles + N_SEQ * prof_stride, new_len * ALPH * sizeof(uint16_t));
    int32_t sa = cl_size[bi], sb = cl_size[bj];
    for (size_t k = 0; k < N_SEQ; k++) {
      if (active[k] && k != bi && k != bj) {
        int32_t nd = (dist[bi * N_SEQ + k] * sa + dist[bj * N_SEQ + k] * sb) / (sa + sb);
        dist[bi * N_SEQ + k] = nd;
        dist[k * N_SEQ + bi] = nd;
      }
    }
    prof_len[bi] = new_len;
    cl_size[bi] = sa + sb;
    active[bj] = 0;
    root_idx = bi;
    h = (h ^ (uint64_t)(int64_t)sc ^ ((uint64_t)new_len << 16) ^ ((uint64_t)bi << 8) ^ (uint64_t)bj) *
        0x100000001b3ULL;
  }

  size_t rlen = prof_len[root_idx];
  const uint16_t *rp = profiles + root_idx * prof_stride;
  for (size_t c = 0; c < rlen; c++) {
    uint64_t maj_sym = 0;
    uint16_t maj_cnt = 0;
    for (size_t s = 0; s < ALPH; s++) {
      if (rp[c * ALPH + s] > maj_cnt) {
        maj_cnt = rp[c * ALPH + s];
        maj_sym = s;
      }
    }
    h = (h ^ maj_sym ^ ((uint64_t)maj_cnt << 4)) * 0x100000001b3ULL;
  }
  return h;
}

int main(void) {
  const size_t num_fams = 12;
  uint8_t *fams[12];
  for (size_t f = 0; f < num_fams; f++) {
    fams[f] = gen_family(0x0565a000ULL + (uint64_t)f * 0x9e3779b9ULL);
  }
  const size_t prof_stride = MAX_PROF_LEN * ALPH;
  int32_t *dist = (int32_t *)calloc(N_SEQ * N_SEQ, sizeof(int32_t));
  uint8_t *active = (uint8_t *)malloc(N_SEQ);
  int32_t *cl_size = (int32_t *)malloc(N_SEQ * sizeof(int32_t));
  size_t *prof_len = (size_t *)malloc(N_SEQ * sizeof(size_t));
  uint16_t *profiles = (uint16_t *)calloc((N_SEQ + 1) * prof_stride, sizeof(uint16_t));
  int32_t *dp = (int32_t *)malloc((MAX_PROF_LEN + 1) * (MAX_PROF_LEN + 1) * sizeof(int32_t));
  uint8_t *tb = (uint8_t *)malloc((MAX_PROF_LEN + 1) * (MAX_PROF_LEN + 1));
  uint16_t *rev_cols = (uint16_t *)malloc(prof_stride * sizeof(uint16_t));

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t f = 0; f < num_fams; f++) {
    uint64_t h = run_progressive_msa(fams[f], dist, active, cl_size, prof_len, profiles, dp, tb, rev_cols);
    checksum = (checksum ^ h) * 0x100000001b3ULL;
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0279_progressive_msa_profile checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  for (size_t f = 0; f < num_fams; f++) free(fams[f]);
  free(dist);
  free(active);
  free(cl_size);
  free(prof_len);
  free(profiles);
  free(dp);
  free(tb);
  free(rev_cols);
  return 0;
}
