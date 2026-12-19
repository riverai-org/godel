#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_AA = 18, TOL_MDA = 25, MAX_PEAKS = 140 };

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

static const int32_t AA_MASSES[N_AA] = {
    57021,  71037,  87032,  97053,  99068,  101048, 103009, 113084, 114043,
    115027, 128059, 129043, 131040, 137059, 147068, 156101, 163063, 186079,
};

typedef struct {
  int32_t mass, intensity;
} Peak;

typedef struct {
  int32_t precursor_mass;
  size_t n_peaks;
  Peak peaks[MAX_PEAKS];
} Spectrum;

static void synthesize(size_t pep_len, uint64_t seed, Spectrum *out) {
  uint64_t rng = seed;
  int32_t prefix[32];
  prefix[0] = 0;
  int32_t total_m = 0;
  for (size_t i = 0; i < pep_len; i++) {
    rng = splitmix64(rng);
    total_m += AA_MASSES[rng % N_AA];
    prefix[i + 1] = total_m;
  }
  size_t np = 0;
  out->peaks[np++] = (Peak){0, 100};
  out->peaks[np++] = (Peak){total_m, 100};
  for (size_t i = 1; i < pep_len; i++) {
    rng = splitmix64(rng);
    int32_t jb = (int32_t)(rng % 21ULL) - 10;
    int32_t jy = (int32_t)((rng >> 8) % 21ULL) - 10;
    if ((rng & 7ULL) != 0) out->peaks[np++] = (Peak){prefix[i] + jb, 500 + (int32_t)((rng >> 16) & 255ULL)};
    if (((rng >> 4) & 7ULL) != 0) out->peaks[np++] = (Peak){total_m - prefix[i] + jy, 450 + (int32_t)((rng >> 24) & 255ULL)};
  }
  for (size_t n = 0; n < 48; n++) {
    rng = splitmix64(rng);
    int32_t nm = ((int32_t)(rng & 0x7fffffffULL)) % (total_m - 1000) + 500;
    out->peaks[np++] = (Peak){nm, 60 + (int32_t)((rng >> 20) & 127ULL)};
  }
  out->precursor_mass = total_m;
  out->n_peaks = np;
}

static void sequence_denovo(const Spectrum *restrict sp, int32_t *out_sc, uint64_t *out_h) {
  int32_t total = sp->precursor_mass;
  Peak nodes[MAX_PEAKS * 2 + 4];
  size_t raw_n = 0;
  nodes[raw_n++] = (Peak){0, 0};
  nodes[raw_n++] = (Peak){total, 0};
  for (size_t i = 0; i < sp->n_peaks; i++) {
    Peak pk = sp->peaks[i];
    if (pk.mass > 0 && pk.mass < total) {
      nodes[raw_n++] = pk;
      int32_t refl = total - pk.mass;
      if (refl > 0 && refl < total) nodes[raw_n++] = (Peak){refl, pk.intensity};
    }
  }
  for (size_t i = 1; i < raw_n; i++) {
    Peak key = nodes[i];
    size_t j = i;
    while (j > 0 && nodes[j - 1].mass > key.mass) {
      nodes[j] = nodes[j - 1];
      j--;
    }
    nodes[j] = key;
  }
  Peak merged[MAX_PEAKS * 2 + 4];
  size_t m = 0;
  merged[m++] = nodes[0];
  for (size_t i = 1; i < raw_n; i++) {
    if (nodes[i].mass - merged[m - 1].mass <= TOL_MDA) merged[m - 1].intensity += nodes[i].intensity;
    else merged[m++] = nodes[i];
  }

  int32_t dp[MAX_PEAKS * 2 + 4];
  int32_t pred[MAX_PEAKS * 2 + 4];
  uint8_t pred_aa[MAX_PEAKS * 2 + 4];
  const int32_t neg_inf = -1000000000;
  for (size_t i = 0; i < m; i++) { dp[i] = neg_inf; pred[i] = -1; pred_aa[i] = 0; }
  dp[0] = 0;

  for (size_t u = 0; u < m; u++) {
    int32_t du = dp[u];
    if (du < neg_inf / 2) continue;
    int32_t mu = merged[u].mass;
    for (size_t v = u + 1; v < m; v++) {
      int32_t diff = merged[v].mass - mu;
      if (diff > 186079 + TOL_MDA) break;
      if (diff < 57021 - TOL_MDA) continue;
      for (size_t aa = 0; aa < N_AA; aa++) {
        int32_t err = diff >= AA_MASSES[aa] ? diff - AA_MASSES[aa] : AA_MASSES[aa] - diff;
        if (err <= TOL_MDA) {
          int32_t cand = du + merged[v].intensity + (TOL_MDA - err) * 4;
          if (cand > dp[v]) {
            dp[v] = cand;
            pred[v] = (int32_t)u;
            pred_aa[v] = (uint8_t)aa;
          }
        }
      }
    }
  }

  uint64_t seq_hash = 0xcbf29ce484222325ULL;
  int32_t cur = (int32_t)(m - 1);
  for (size_t steps = 0; cur > 0 && steps < m; steps++) {
    size_t cu = (size_t)cur;
    seq_hash = (seq_hash ^ (uint64_t)pred_aa[cu] ^ ((uint64_t)(int64_t)merged[cu].mass << 8)) * 0x100000001b3ULL;
    cur = pred[cu];
  }
  uint64_t peak_sum = 0;
  for (size_t i = 0; i < m; i++) peak_sum += (uint64_t)merged[i].intensity;
  *out_sc = dp[m - 1];
  *out_h = (seq_hash ^ peak_sum) * 0x100000001b3ULL;
}

int main(void) {
  const size_t num_spectra = 160;
  Spectrum *spectra = (Spectrum *)malloc(num_spectra * sizeof(Spectrum));
  for (size_t s = 0; s < num_spectra; s++) {
    synthesize(14 + (s % 8), 0x0585a000ULL + (uint64_t)s * 0x9e3779b9ULL, &spectra[s]);
  }

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 3; rep++) {
    for (size_t s = 0; s < num_spectra; s++) {
      int32_t sc = 0;
      uint64_t sh = 0;
      sequence_denovo(&spectra[s], &sc, &sh);
      checksum = (checksum ^ (uint64_t)(int64_t)sc ^ sh) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0286_peptide_ms_spectrum_seq checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(spectra);
  return 0;
}
