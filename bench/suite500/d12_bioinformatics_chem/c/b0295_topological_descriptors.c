#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_MOLS = 320, N_ATOMS = 36, INF_D = 100000 };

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

typedef struct { uint8_t u, v; } Bond;
typedef struct {
  size_t nb;
  Bond bonds[N_ATOMS + 16];
  uint8_t deg[N_ATOMS];
} MolTopo;

static void gen_mol(uint64_t seed, MolTopo *m) {
  memset(m, 0, sizeof(*m));
  uint64_t rng = seed;
  for (size_t v = 1; v < N_ATOMS; v++) {
    rng = splitmix64(rng);
    size_t u = (size_t)(rng % (uint64_t)v);
    for (size_t tr = 0; tr < v; tr++) {
      if (m->deg[u] < 4) break;
      u = (u + 1) % v;
    }
    m->bonds[m->nb++] = (Bond){(uint8_t)u, (uint8_t)v};
    m->deg[u]++;
    m->deg[v]++;
  }
  for (size_t r = 0; r < 3; r++) {
    rng = splitmix64(rng);
    size_t u = (size_t)(rng % N_ATOMS);
    size_t v = (u + 5 + (size_t)((rng >> 8) % 6ULL)) % N_ATOMS;
    if (u != v && m->deg[u] < 4 && m->deg[v] < 4) {
      int exists = 0;
      for (size_t b = 0; b < m->nb; b++) {
        if ((m->bonds[b].u == u && m->bonds[b].v == v) || (m->bonds[b].u == v && m->bonds[b].v == u)) {
          exists = 1; break;
        }
      }
      if (!exists) {
        m->bonds[m->nb++] = (Bond){(uint8_t)u, (uint8_t)v};
        m->deg[u]++;
        m->deg[v]++;
      }
    }
  }
}

static void compute_descriptors(const MolTopo *restrict m, int32_t *restrict dist,
                                double *restrict row_s, uint64_t *out_w,
                                double *out_j, double *out_chi) {
  for (size_t i = 0; i < N_ATOMS; i++) {
    for (size_t j = 0; j < N_ATOMS; j++) dist[i * N_ATOMS + j] = (i == j) ? 0 : INF_D;
  }
  for (size_t b = 0; b < m->nb; b++) {
    dist[(size_t)m->bonds[b].u * N_ATOMS + m->bonds[b].v] = 1;
    dist[(size_t)m->bonds[b].v * N_ATOMS + m->bonds[b].u] = 1;
  }
  for (size_t k = 0; k < N_ATOMS; k++) {
    const int32_t *rk = dist + k * N_ATOMS;
    for (size_t i = 0; i < N_ATOMS; i++) {
      int32_t dik = dist[i * N_ATOMS + k];
      if (dik >= INF_D) continue;
      int32_t *ri = dist + i * N_ATOMS;
      for (size_t j = 0; j < N_ATOMS; j++) {
        int32_t cand = dik + rk[j];
        if (cand < ri[j]) ri[j] = cand;
      }
    }
  }
  uint64_t wiener = 0;
  for (size_t i = 0; i < N_ATOMS; i++) {
    const int32_t *ri = dist + i * N_ATOMS;
    int32_t si = 0;
    for (size_t j = 0; j < N_ATOMS; j++) {
      si += ri[j];
      if (j > i) wiener += (uint64_t)ri[j];
    }
    row_s[i] = (double)si;
  }
  size_t q = m->nb, mu = (q + 1 >= N_ATOMS) ? (q + 1 - N_ATOMS) : 0;
  double balaban_sum = 0.0, randic = 0.0;
  for (size_t b = 0; b < q; b++) {
    size_t u = m->bonds[b].u, v = m->bonds[b].v;
    balaban_sum += 1.0 / sqrt(row_s[u] * row_s[v]);
    randic += 1.0 / sqrt((double)((size_t)m->deg[u] * (size_t)m->deg[v]));
  }
  *out_w = wiener;
  *out_j = ((double)q / (double)(mu + 1)) * balaban_sum;
  *out_chi = randic;
}

int main(void) {
  MolTopo *mols = (MolTopo *)malloc(N_MOLS * sizeof(MolTopo));
  for (size_t m = 0; m < N_MOLS; m++) gen_mol(0x0596a000ULL + (uint64_t)m * 0x9e3779b9ULL, &mols[m]);
  int32_t dist[N_ATOMS * N_ATOMS];
  double row_s[N_ATOMS];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 2; rep++) {
    for (size_t m = 0; m < N_MOLS; m++) {
      uint64_t w = 0;
      double j = 0.0, chi = 0.0;
      compute_descriptors(&mols[m], dist, row_s, &w, &j, &chi);
      checksum = (checksum ^ w ^ (quantize(j, 10000.0) << 12) ^ (quantize(chi, 10000.0) << 28)) *
                 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0295_topological_descriptors checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(mols);
  return 0;
}
