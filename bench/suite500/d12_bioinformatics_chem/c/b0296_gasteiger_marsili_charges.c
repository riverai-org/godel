#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N_MOLS = 4096, N_ATOMS = 32, N_BONDS = 33, N_ITERS = 8 };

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

typedef struct { double a, b, c, d; } GmParam;
typedef struct { uint8_t u, v; } BondPair;
typedef struct {
  uint8_t atom_types[N_ATOMS];
  BondPair bonds[N_BONDS];
} ChargeMol;

static const GmParam GM_PARAMS[8] = {
    {7.17, 6.24, -0.56, 20.02},
    {7.98, 9.18, 1.88, 19.04},
    {8.79, 9.32, 1.51, 19.62},
    {11.54, 10.82, 1.36, 23.72},
    {12.87, 11.15, 0.85, 24.87},
    {14.18, 12.92, 1.39, 28.49},
    {17.07, 13.79, 0.47, 31.33},
    {11.00, 9.69, 1.35, 22.04},
};

static void gen_mol(uint64_t seed, ChargeMol *m) {
  uint64_t rng = seed;
  for (size_t a = 0; a < N_ATOMS; a++) {
    rng = splitmix64(rng);
    if (a < 16) m->atom_types[a] = (uint8_t)((rng % 6ULL) + 1ULL);
    else if ((rng & 3ULL) == 0) m->atom_types[a] = 7;
    else m->atom_types[a] = 0;
  }
  size_t nb = 0;
  for (size_t a = 1; a < 16; a++) {
    rng = splitmix64(rng);
    m->bonds[nb++] = (BondPair){(uint8_t)(rng % (uint64_t)a), (uint8_t)a};
  }
  m->bonds[nb++] = (BondPair){0, 5};
  m->bonds[nb++] = (BondPair){6, 11};
  for (size_t a = 16; a < N_ATOMS; a++) m->bonds[nb++] = (BondPair){(uint8_t)(a - 16), (uint8_t)a};
}

static void equilibrate(const ChargeMol *restrict m, double *restrict q, double *restrict chi,
                        double *restrict dq, double *out_aq, uint64_t *out_qh) {
  memset(q, 0, N_ATOMS * sizeof(double));
  double alpha = 0.5;
  for (size_t it = 0; it < N_ITERS; it++) {
    for (size_t i = 0; i < N_ATOMS; i++) {
      GmParam p = GM_PARAMS[m->atom_types[i]];
      double qi = q[i];
      chi[i] = p.a + p.b * qi + p.c * qi * qi;
      dq[i] = 0.0;
    }
    for (size_t b = 0; b < N_BONDS; b++) {
      size_t u = m->bonds[b].u, v = m->bonds[b].v;
      double diff = chi[v] - chi[u];
      size_t donor_ty = diff > 0.0 ? m->atom_types[u] : m->atom_types[v];
      double delta = alpha * (diff / GM_PARAMS[donor_ty].d);
      dq[u] += delta;
      dq[v] -= delta;
    }
    for (size_t i = 0; i < N_ATOMS; i++) q[i] += dq[i];
    alpha *= 0.5;
  }
  double aq = 0.0;
  uint64_t qh = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < N_ATOMS; i++) {
    aq += fabs(q[i]);
    qh = (qh ^ quantize(q[i], 10000.0)) * 0x100000001b3ULL;
  }
  *out_aq = aq;
  *out_qh = qh;
}

int main(void) {
  ChargeMol *mols = (ChargeMol *)malloc(N_MOLS * sizeof(ChargeMol));
  for (size_t m = 0; m < N_MOLS; m++) gen_mol(0x0597a000ULL + (uint64_t)m * 0x9e3779b9ULL, &mols[m]);
  double q[N_ATOMS], chi[N_ATOMS], dq[N_ATOMS];

  uint64_t t0 = clock_ns();
  uint64_t checksum = 0xcbf29ce484222325ULL;
  for (size_t rep = 0; rep < 6; rep++) {
    for (size_t m = 0; m < N_MOLS; m++) {
      double aq = 0.0;
      uint64_t qh = 0;
      equilibrate(&mols[m], q, chi, dq, &aq, &qh);
      checksum = (checksum ^ quantize(aq, 10000.0) ^ qh) * 0x100000001b3ULL;
    }
  }
  uint64_t t1 = clock_ns();
  printf("RESULT b0296_gasteiger_marsili_charges checksum=%llu ns=%llu\n",
         (unsigned long long)checksum, (unsigned long long)(t1 - t0));

  free(mols);
  return 0;
}
