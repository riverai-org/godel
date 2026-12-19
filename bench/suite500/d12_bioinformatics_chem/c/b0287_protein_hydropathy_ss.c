#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_PROTS = 128, PROT_LEN = 600, KD_WIN = 9, GOR_HALF = 8, GOR_WIN = 17, ALPH = 20 };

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

static inline uint64_t quantize(double x, double scale) {
  const uint64_t MAGIC_BITS = 0x4338000000000000ULL;
  double magic_round;
  memcpy(&magic_round, &MAGIC_BITS, sizeof(magic_round));
  double sh = x * scale + magic_round;
  uint64_t bits;
  memcpy(&bits, &sh, sizeof(bits));
  return bits - MAGIC_BITS;
}

static const double KD_VALS[ALPH] = {
    1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5,
    3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2,
};
static const double CF_H[ALPH] = {
    1.42, 0.98, 0.67, 1.01, 0.70, 1.11, 1.51, 0.57, 1.00, 1.08,
    1.21, 1.16, 1.45, 1.13, 0.57, 0.77, 0.83, 1.08, 0.69, 1.06,
};
static const double CF_E[ALPH] = {
    0.83, 0.93, 0.89, 0.54, 1.19, 1.10, 0.37, 0.75, 0.87, 1.60,
    1.30, 0.74, 1.05, 1.38, 0.55, 0.75, 1.19, 1.37, 1.47, 1.70,
};
static const double CF_C[ALPH] = {
    0.66, 0.95, 1.56, 1.46, 1.19, 0.98, 0.74, 1.56, 0.95, 0.47,
    0.59, 1.01, 0.60, 0.60, 1.52, 1.43, 0.96, 0.96, 1.14, 0.50,
};

static void init_gor(double *restrict gor) {
  for (size_t d = 0; d < GOR_WIN; d++) {
    size_t dist = d >= GOR_HALF ? d - GOR_HALF : GOR_HALF - d;
    double decay = 1.0 / (1.0 + 0.35 * (double)dist);
    for (size_t a = 0; a < ALPH; a++) {
      gor[(0 * GOR_WIN + d) * ALPH + a] = (CF_H[a] - 1.0) * decay;
      gor[(1 * GOR_WIN + d) * ALPH + a] = (CF_E[a] - 1.0) * decay;
      gor[(2 * GOR_WIN + d) * ALPH + a] = (CF_C[a] - 1.0) * decay;
    }
  }
}

static void analyze(const uint8_t *restrict seq, const double *restrict gor,
                    uint8_t *restrict pred_ss, double *out_mh, uint64_t *out_sh) {
  double wsum = 0.0;
  for (size_t i = 0; i < KD_WIN; i++) wsum += KD_VALS[seq[i]];
  double inv_w = 1.0 / (double)KD_WIN;
  double max_hydro = wsum * inv_w;
  uint64_t tm_windows = max_hydro >= 1.605 ? 1ULL : 0ULL;
  for (size_t i = KD_WIN; i < PROT_LEN; i++) {
    wsum += KD_VALS[seq[i]] - KD_VALS[seq[i - KD_WIN]];
    double avg = wsum * inv_w;
    if (avg > max_hydro) max_hydro = avg;
    if (avg >= 1.605) tm_windows++;
  }

  const double *gh = gor;
  const double *ge = gor + GOR_WIN * ALPH;
  const double *gc = gor + 2 * GOR_WIN * ALPH;
  for (size_t i = 0; i < PROT_LEN; i++) {
    double sh = 0.0, se = 0.0, sc = 0.0;
    size_t lo = i >= GOR_HALF ? i - GOR_HALF : 0;
    size_t hi = i + GOR_HALF < PROT_LEN ? i + GOR_HALF : PROT_LEN - 1;
    for (size_t j = lo; j <= hi; j++) {
      size_t off = (j + GOR_HALF - i) * ALPH + seq[j];
      sh += gh[off];
      se += ge[off];
      sc += gc[off];
    }
    pred_ss[i] = (sh >= se && sh >= sc) ? 0 : (se >= sc ? 1 : 2);
  }

  uint64_t n_helix = 0, n_sheet = 0, ss_hash = tm_windows;
  for (size_t i = 0; i < PROT_LEN; i++) {
    if (pred_ss[i] == 0) n_helix++;
    else if (pred_ss[i] == 1) n_sheet++;
    ss_hash = (ss_hash ^ (uint64_t)pred_ss[i]) * 0x100000001b3ULL;
  }
  *out_mh = max_hydro;
  *out_sh = (ss_hash ^ (n_helix << 16) ^ (n_sheet << 32)) * 0x100000001b3ULL;
}

int main(void) {
  double gor[3 * GOR_WIN * ALPH];
  init_gor(gor);
  uint8_t *prots = (uint8_t *)malloc(N_PROTS * PROT_LEN);
  uint64_t rng = 0x0586a001ULL;
  for (size_t i = 0; i < N_PROTS * PROT_LEN; i++) {
    rng = splitmix64(rng);
    prots[i] = (uint8_t)(rng % ALPH);
  }
  uint8_t pred_ss[PROT_LEN];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 4; rep++) {
    for (size_t p = 0; p < N_PROTS; p++) {
      double mh = 0.0;
      uint64_t sh = 0;
      analyze(prots + p * PROT_LEN, gor, pred_ss, &mh, &sh);
      checksum = (checksum ^ quantize(mh, 1000.0) ^ sh) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0287_protein_hydropathy_ss checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(prots);
  return 0;
}
