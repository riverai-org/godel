#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_TOK = 36, N_SENTS = 160 };
static const double NEG_INF = -1000000000.0;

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

static inline uint64_t quantize_1e3(double x) {
  return (uint64_t)(int64_t)llrint(x * 1000.0);
}

static inline size_t cidx(size_t s, size_t t, size_t st) {
  return ((s * N_TOK + t) << 2) | st;
}

typedef struct {
  double arc_sc[N_TOK * N_TOK];
  double dp[N_TOK * N_TOK * 4];
  uint8_t split[N_TOK * N_TOK * 4];
} EisnerChart;

static void fill_arcs(EisnerChart *restrict ch, size_t n, uint64_t seed) {
  uint64_t rng = seed;
  for (size_t h = 0; h < n; h++) {
    for (size_t m = 0; m < n; m++) {
      rng = splitmix64(rng);
      size_t dist = (h > m) ? (h - m) : (m - h);
      ch->arc_sc[h * N_TOK + m] = (double)((int64_t)(rng & 511ULL) - 200) * 0.01 - (double)dist * 0.15;
    }
  }
}

static void reconstruct(const EisnerChart *restrict ch, size_t s, size_t t, size_t st, uint8_t *restrict heads) {
  if (s == t) return;
  size_t r = ch->split[cidx(s, t, st)];
  if (st == 0) {
    heads[s] = (uint8_t)t;
    reconstruct(ch, s, r, 3, heads);
    reconstruct(ch, r + 1, t, 2, heads);
  } else if (st == 1) {
    heads[t] = (uint8_t)s;
    reconstruct(ch, s, r, 3, heads);
    reconstruct(ch, r + 1, t, 2, heads);
  } else if (st == 2) {
    reconstruct(ch, s, r, 2, heads);
    reconstruct(ch, r, t, 0, heads);
  } else {
    reconstruct(ch, s, r, 1, heads);
    reconstruct(ch, r, t, 3, heads);
  }
}

static uint64_t eisner_parse(EisnerChart *restrict ch, size_t n) {
  for (size_t i = 0; i < n; i++) {
    for (size_t st = 0; st < 4; st++) ch->dp[cidx(i, i, st)] = 0.0;
  }
  for (size_t span = 1; span < n; span++) {
    for (size_t s = 0; s + span < n; s++) {
      size_t t = s + span;
      double best_inc = NEG_INF;
      size_t best_r = s;
      for (size_t r = s; r < t; r++) {
        double v = ch->dp[cidx(s, r, 3)] + ch->dp[cidx(r + 1, t, 2)];
        if (v > best_inc) { best_inc = v; best_r = r; }
      }
      ch->dp[cidx(s, t, 0)] = (s == 0) ? NEG_INF : (best_inc + ch->arc_sc[t * N_TOK + s]);
      ch->split[cidx(s, t, 0)] = (uint8_t)best_r;
      ch->dp[cidx(s, t, 1)] = best_inc + ch->arc_sc[s * N_TOK + t];
      ch->split[cidx(s, t, 1)] = (uint8_t)best_r;

      double best_lc = NEG_INF;
      size_t best_lr = s;
      for (size_t r = s; r < t; r++) {
        double v = ch->dp[cidx(s, r, 2)] + ch->dp[cidx(r, t, 0)];
        if (v > best_lc) { best_lc = v; best_lr = r; }
      }
      ch->dp[cidx(s, t, 2)] = best_lc;
      ch->split[cidx(s, t, 2)] = (uint8_t)best_lr;

      double best_rc = NEG_INF;
      size_t best_rr = s + 1;
      for (size_t r = s + 1; r <= t; r++) {
        double v = ch->dp[cidx(s, r, 1)] + ch->dp[cidx(r, t, 3)];
        if (v > best_rc) { best_rc = v; best_rr = r; }
      }
      ch->dp[cidx(s, t, 3)] = best_rc;
      ch->split[cidx(s, t, 3)] = (uint8_t)best_rr;
    }
  }
  double best_sc = ch->dp[cidx(0, n - 1, 3)];
  uint8_t heads[N_TOK] = {0};
  reconstruct(ch, 0, n - 1, 3, heads);
  uint64_t th = 0xcbf29ce484222325ULL;
  for (size_t i = 1; i < n; i++) th = fnv_mix(th, heads[i]);
  return fnv_mix(th, quantize_1e3(best_sc));
}

int main(void) {
  EisnerChart *ch = (EisnerChart *)calloc(1, sizeof(EisnerChart));
  uint64_t checksum = 0xcbf29ce484222325ULL;
  uint64_t t0 = clock_ns();
  for (size_t s = 0; s < N_SENTS; s++) {
    fill_arcs(ch, N_TOK, 0x8900123456789abcULL ^ ((uint64_t)s * 0x9e3779b97f4a7c15ULL));
    checksum = fnv_mix(checksum, eisner_parse(ch, N_TOK));
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0448_eisner_dependency_parser checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));
  free(ch);
  return 0;
}
